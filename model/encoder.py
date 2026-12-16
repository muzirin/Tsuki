"""Stage 1: Shallow Geometry-Aware Patch Encoder & shared Local Window Block.

Pure PyTorch + stdlib implementation, 100% torch.compile(fullgraph=True) safe.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HiTNeuralGIConfig


class HeadRMSNorm(nn.Module):
    """Lightweight RMSNorm over the last dimension (used for BF16-safe QK-Norm)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm * self.weight.float()).to(x.dtype)


def build_2d_sincos_pos_embed(
    grid_h: int,
    grid_w: int,
    embed_dim: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build non-trainable 2D sinusoidal positional embeddings [1, H*W, D]."""
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim ({embed_dim}) must be divisible by 4 for 2D sin-cos PE")

    dim_quarter = embed_dim // 4
    omega = torch.arange(dim_quarter, device=device, dtype=torch.float32) / float(dim_quarter)
    omega = 1.0 / (10000.0 ** omega)  # [D/4]

    grid_y = torch.arange(grid_h, device=device, dtype=torch.float32)
    grid_x = torch.arange(grid_w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")  # [H, W]

    out_y = yy.reshape(-1, 1) * omega.unsqueeze(0)  # [N, D/4]
    out_x = xx.reshape(-1, 1) * omega.unsqueeze(0)  # [N, D/4]

    pe = torch.cat(
        [torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)],
        dim=-1,
    )  # [N, D]
    return pe.unsqueeze(0).to(dtype=dtype)


def build_normalized_grid_coords(
    grid_h: int,
    grid_w: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build pixel-center normalized 2D coordinates (u, v) in [-1, 1]^2, shape [1, H*W, 2]."""
    u = torch.linspace(
        -1.0 + 1.0 / float(grid_w),
        1.0 - 1.0 / float(grid_w),
        grid_w,
        device=device,
        dtype=torch.float32,
    )
    v = torch.linspace(
        -1.0 + 1.0 / float(grid_h),
        1.0 - 1.0 / float(grid_h),
        grid_h,
        device=device,
        dtype=torch.float32,
    )
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    coords = torch.stack([uu.reshape(-1), vv.reshape(-1)], dim=-1)  # [N, 2]
    return coords.unsqueeze(0).to(dtype=dtype)


class LocalWindowAttention(nn.Module):
    """Pre-LN 2D local window multi-head self-attention via PyTorch SDPA."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        window_size: int = 8,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.q_norm = HeadRMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = HeadRMSNorm(self.head_dim) if qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
        bsz, _, channels = x.shape
        gh, gw = grid_hw
        ws = self.window_size

        x_2d = x.view(bsz, gh, gw, channels)

        pad_h = (ws - gh % ws) % ws
        pad_w = (ws - gw % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x_2d = F.pad(x_2d, (0, 0, 0, pad_w, 0, pad_h))
        ph = gh + pad_h
        pw = gw + pad_w

        nh = ph // ws
        nw = pw // ws

        # Partition into non-overlapping [B * nh * nw, ws * ws, C] windows
        win = (
            x_2d.view(bsz, nh, ws, nw, ws, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(bsz * nh * nw, ws * ws, channels)
        )

        qkv = self.qkv(win).reshape(bsz * nh * nw, ws * ws, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B*nW, H, ws*ws, hd]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(bsz * nh * nw, ws * ws, channels)
        attn_out = self.proj(attn_out)

        # Unpartition back to [B, gh, gw, C]
        out_2d = (
            attn_out.view(bsz, nh, nw, ws, ws, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(bsz, ph, pw, channels)
        )
        if pad_h > 0 or pad_w > 0:
            out_2d = out_2d[:, :gh, :gw, :]
        return out_2d.reshape(bsz, gh * gw, channels)


class DWConvFFN(nn.Module):
    """Depthwise-Conv3x3 enhanced FFN matching docs/ARCHITECTURE.md §3.2."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden = int(round(dim * mlp_ratio))
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
        bsz, _, _ = x.shape
        gh, gw = grid_hw
        h = self.fc1(x)
        h_2d = h.transpose(1, 2).reshape(bsz, -1, gh, gw)
        h_2d = self.dwconv(h_2d)
        h = h_2d.flatten(2).transpose(1, 2)
        h = self.act(h)
        return self.fc2(h)


class LocalTransformerBlock(nn.Module):
    """Pre-LN local window attention + DWConv3x3 FFN block (used in Stage 1 & Stage 4)."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = LocalWindowAttention(
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            qk_norm=qk_norm,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = DWConvFFN(dim=dim, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), grid_hw)
        x = x + self.ffn(self.norm2(x), grid_hw)
        return x


class ShallowPatchEncoder(nn.Module):
    """Stage 1: Patchify Stem + 2D Sin-Cos PE + Local Geometry-Aware Blocks.

    When `config.router_input == "direct_only"` (Exp-3 No-Geometry Router ablation),
    computes dedicated routing features EXCLUSIVELY from Direct Lighting channels
    `x[:, 7:10]` (completely isolated from Albedo/Normal/Disparity channels `0..6`),
    while leaving the main encoder branch identical.
    """

    def __init__(self, config: HiTNeuralGIConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.in_channels = config.in_channels
        self.d_shallow = config.d_shallow
        self.router_input = config.router_input
        self.default_grid_hw = config.default_grid_size

        self.patch_embed = nn.Conv2d(
            config.in_channels,
            config.d_shallow,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

        # Non-trainable 2D sin-cos PE & normalized spatial coordinates for default resolution
        gh, gw = self.default_grid_hw
        self.register_buffer(
            "pos_embed",
            build_2d_sincos_pos_embed(gh, gw, config.d_shallow),
            persistent=False,
        )
        self.register_buffer(
            "grid_coords",
            build_normalized_grid_coords(gh, gw),
            persistent=False,
        )

        self.blocks = nn.ModuleList(
            [
                LocalTransformerBlock(
                    dim=config.d_shallow,
                    num_heads=config.shallow_heads,
                    window_size=config.window_size,
                    mlp_ratio=config.mlp_ratio,
                    qk_norm=config.qk_norm,
                )
                for _ in range(config.shallow_depth)
            ]
        )
        self.norm = nn.LayerNorm(config.d_shallow)

        # Dedicated decoupled router stem for Exp-3/Exp-5b (direct_only) and Exp-5c (full_decoupled)
        if self.router_input in ("direct_only", "full_decoupled") and config.router_type != "none":
            in_r = 3 if self.router_input == "direct_only" else config.in_channels
            self.direct_router_stem = nn.Sequential(
                nn.Conv2d(
                    in_r,
                    config.d_shallow,
                    kernel_size=config.patch_size,
                    stride=config.patch_size,
                ),
                nn.GELU(),
                nn.Conv2d(
                    config.d_shallow,
                    config.d_shallow,
                    kernel_size=3,
                    padding=1,
                    groups=config.d_shallow,
                ),
            )
            self.direct_router_norm = nn.LayerNorm(config.d_shallow)
        else:
            self.direct_router_stem = None
            self.direct_router_norm = None

    def _get_pos_and_coords(
        self,
        grid_hw: Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if grid_hw == self.default_grid_hw:
            return self.pos_embed.to(dtype=dtype), self.grid_coords
        gh, gw = grid_hw
        pe = build_2d_sincos_pos_embed(gh, gw, self.d_shallow, device=device, dtype=dtype)
        coords = build_normalized_grid_coords(gh, gw, device=device, dtype=torch.float32)
        return pe, coords

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
        """Encode input G-buffer + Direct `[B, C_in, H, W]`.

        Returns:
            x0: `[B, N, D_s]` main fine-grained tokens (also used as skip features)
            router_feats: `[B, N, D_s]` features visible to Stage 2 router
            coords: `[1, N, 2]` normalized (u, v) token center coordinates in `[-1, 1]^2`
            grid_hw: `(H // p, W // p)` static Python int tuple
        """
        _, _, height, width = x.shape
        gh = height // self.patch_size
        gw = width // self.patch_size
        grid_hw = (gh, gw)

        tokens = self.patch_embed(x)  # [B, D_s, gh, gw]
        tokens = tokens.flatten(2).transpose(1, 2)  # [B, N, D_s]

        pe, coords = self._get_pos_and_coords(grid_hw, x.device, tokens.dtype)
        tokens = tokens + pe

        for blk in self.blocks:
            tokens = blk(tokens, grid_hw)
        x0 = self.norm(tokens)

        if self.direct_router_stem is not None:
            # Decoupled router stem: either Direct-only (Exp-3/5b) or Full-G-buffer decoupled (Exp-5c)
            x_r = x[:, 7:10, :, :] if self.router_input == "direct_only" else x
            r_tok = self.direct_router_stem(x_r).flatten(2).transpose(1, 2)
            router_feats = self.direct_router_norm(r_tok + pe)
        else:
            router_feats = x0

        return x0, router_feats, coords, grid_hw
