"""FP16-safe normalization, attention blocks, and zero-init FiLM layers for HiT-NeuralGI v2."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.encoder import HeadRMSNorm


class FP32LayerNorm(nn.Module):
    """LayerNorm that always accumulates mean and variance in FP32.

    Prevents variance/exponent overflow under TensorRT FP16 inference (observed on v1
    in MoerEngine) while remaining `torch.compile(fullgraph=True)` and ONNX safe.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.layer_norm(
            x.float(),
            (self.dim,),
            self.weight.float(),
            self.bias.float(),
            self.eps,
        )
        return out.to(dtype=x.dtype)


def make_norm(dim: int, fp16_safe: bool = True, eps: float = 1e-5) -> nn.Module:
    return FP32LayerNorm(dim, eps=eps) if fp16_safe else nn.LayerNorm(dim, eps=eps)


class SafeLocalWindowAttention(nn.Module):
    """Pre-LN 2D local window multi-head self-attention with FP16-safe QK-Norm."""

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

        win = (
            x_2d.view(bsz, nh, ws, nw, ws, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(bsz * nh * nw, ws * ws, channels)
        )

        qkv = self.qkv(win).reshape(bsz * nh * nw, ws * ws, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(bsz * nh * nw, ws * ws, channels)
        attn_out = self.proj(attn_out)

        out_2d = (
            attn_out.view(bsz, nh, nw, ws, ws, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(bsz, ph, pw, channels)
        )
        if pad_h > 0 or pad_w > 0:
            out_2d = out_2d[:, :gh, :gw, :]
        return out_2d.reshape(bsz, gh * gw, channels)


class SafeDWConvFFN(nn.Module):
    """Depthwise-Conv3x3 enhanced FFN matching Stage 1/4."""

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


class SafeLocalTransformerBlock(nn.Module):
    """Pre-LN local window attention + DWConv3x3 FFN with FP32LayerNorm."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        qk_norm: bool = True,
        fp16_safe: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = make_norm(dim, fp16_safe=fp16_safe)
        self.attn = SafeLocalWindowAttention(
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            qk_norm=qk_norm,
        )
        self.norm2 = make_norm(dim, fp16_safe=fp16_safe)
        self.ffn = SafeDWConvFFN(dim=dim, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), grid_hw)
        x = x + self.ffn(self.norm2(x), grid_hw)
        return x


class ZeroInitFiLM2d(nn.Module):
    """Zero-initialized feature-wise affine modulation (`x * (1 + gamma) + beta`).

    Strictly reduces to identity (`out == x`) whenever weights/bias start at zero
    or when `cond` is zero, preserving lossless PBR degradation for Soft Prompts.
    """

    def __init__(self, cond_dim: int, num_channels: int) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.proj = nn.Linear(cond_dim, 2 * num_channels, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.proj(cond.to(dtype=self.proj.weight.dtype)).to(dtype=x.dtype)
        gamma, beta = gamma_beta.split(self.num_channels, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + gamma) + beta
