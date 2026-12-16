"""Stage 3: Global Radiosity Transport Bottleneck Transformer (HiT-Small ~25.2M)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HiTNeuralGIConfig
from .encoder import HeadRMSNorm


class GlobalTransformerBlock(nn.Module):
    """Pre-LN global self-attention block with QK-Norm and soft-validity SDPA bias."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        hidden = int(round(dim * mlp_ratio))

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm = HeadRMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = HeadRMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim, bias=True)

        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        valid_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, channels = x.shape

        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, M, hd]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        bias = attn_bias.to(dtype=q.dtype) if attn_bias is not None else None
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, channels)
        attn_out = self.proj(attn_out)

        if valid_scale is not None:
            scale = valid_scale.to(dtype=x.dtype)
            x = x + attn_out * scale
            x = x + self.fc2(self.act(self.fc1(self.norm2(x)))) * scale
        else:
            x = x + attn_out
            x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
        return x


class BottleneckTransformer(nn.Module):
    """Stage 3: Linear D_s -> D_b + Area/Centroid Geometry Embed + 8x Global Transformer Blocks.

    Uses BF16-safe additive float attention bias `log(clamp(token_validity, 1e-4, 1.0))`
    so inactive slots are cleanly attenuated while preserving smooth gradients back to
    the router gate and guaranteeing no key row is ever all `-inf`.
    """

    def __init__(self, config: HiTNeuralGIConfig) -> None:
        super().__init__()
        self.config = config
        self.in_proj = nn.Linear(config.d_shallow, config.d_bottleneck)

        # Area-weighted centroid (u, v) + log(area) embedding (docs/ARCHITECTURE.md §3.2 Stage 3)
        self.group_geom_mlp = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, config.d_bottleneck),
        )

        self.blocks = nn.ModuleList(
            [
                GlobalTransformerBlock(
                    dim=config.d_bottleneck,
                    num_heads=config.bottleneck_heads,
                    mlp_ratio=config.mlp_ratio,
                    qk_norm=config.qk_norm,
                )
                for _ in range(config.bottleneck_depth)
            ]
        )
        self.norm = nn.LayerNorm(config.d_bottleneck)

    def forward(
        self,
        g_tokens: torch.Tensor,
        token_validity: Optional[torch.Tensor] = None,
        group_geom: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run global radiosity transport on group tokens `[B, M, D_s]`.

        Returns:
            g_out: `[B, M, D_b]` globally transported group tokens
            g_in: `[B, M, D_b]` lifted input group tokens (for intermediate auditing)
        """
        x = self.in_proj(g_tokens)  # [B, M, D_b]

        if group_geom is not None:
            x = x + self.group_geom_mlp(group_geom.to(dtype=x.dtype))

        attn_bias: Optional[torch.Tensor] = None
        valid_scale: Optional[torch.Tensor] = None
        if token_validity is not None:
            # BF16-safe finite additive bias in [-9.21, 0.0], never -inf on all keys
            v_clamped = token_validity.float().clamp(min=1e-4, max=1.0)
            attn_bias = torch.log(v_clamped).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, M]
            valid_scale = token_validity.unsqueeze(-1)  # [B, M, 1]
            x = x * valid_scale.to(dtype=x.dtype)

        g_in = x
        for blk in self.blocks:
            x = blk(x, attn_bias=attn_bias, valid_scale=valid_scale)

        g_out = self.norm(x)
        if valid_scale is not None:
            g_out = g_out * valid_scale.to(dtype=g_out.dtype)
        return g_out, g_in
