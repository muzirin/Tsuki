"""Matched Non-ViT ConvNeXt U-Net Baseline (`exp6_conv_unet`) for HiT-NeuralGI.

Modern NCHW ConvNeXt-style 4-stage hierarchical U-Net with ~28.7M parameters
(matched to HiT-Small's ~30.1M) and GroupNorm + Depthwise 7x7 + Bilinear skip
fusion, returning the exact HiTNeuralGI output dict contract for full-graph
torch.compile and BF16 AMP compatibility.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HiTNeuralGIConfig


class ConvNeXtBlock2d(nn.Module):
    """NCHW ConvNeXt residual block with 7x7 depthwise conv and GroupNorm."""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        groups = min(8, dim)
        while dim % groups != 0 and groups > 1:
            groups -= 1
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=dim)
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), layer_scale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pw1(h)
        h = self.act(h)
        h = self.pw2(h)
        return x + self.gamma * h


class _UNetUpStage(nn.Module):
    """Bilinear 2x upsample + skip concatenation + 1x1 fusion + ConvNeXt blocks."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, depth: int) -> None:
        super().__init__()
        groups = min(8, out_ch)
        while out_ch % groups != 0 and groups > 1:
            groups -= 1
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=1),
            nn.GroupNorm(num_groups=groups, num_channels=out_ch),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[ConvNeXtBlock2d(out_ch) for _ in range(depth)])

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        h = self.fuse(torch.cat([up, skip], dim=1))
        return self.blocks(h)


class ConvUNetGI(nn.Module):
    """4-stage ConvNeXt U-Net for indirect diffuse radiance residual prediction."""

    def __init__(self, config: HiTNeuralGIConfig) -> None:
        super().__init__()
        self.config = config
        c0, c1, c2, c3 = 64, 128, 256, 512

        self.stem = nn.Sequential(
            nn.Conv2d(config.in_channels, c0, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=c0),
            nn.GELU(),
        )
        self.enc0 = nn.Sequential(*[ConvNeXtBlock2d(c0) for _ in range(2)])
        self.down0 = nn.Conv2d(c0, c1, kernel_size=2, stride=2)

        self.enc1 = nn.Sequential(*[ConvNeXtBlock2d(c1) for _ in range(2)])
        self.down1 = nn.Conv2d(c1, c2, kernel_size=2, stride=2)

        self.enc2 = nn.Sequential(*[ConvNeXtBlock2d(c2) for _ in range(3)])
        self.down2 = nn.Conv2d(c2, c3, kernel_size=2, stride=2)

        self.enc3 = nn.Sequential(*[ConvNeXtBlock2d(c3) for _ in range(4)])
        self.down3 = nn.Conv2d(c3, c3, kernel_size=2, stride=2)

        self.bottleneck = nn.Sequential(*[ConvNeXtBlock2d(c3) for _ in range(4)])

        self.dec3 = _UNetUpStage(c3, c3, c3, depth=3)
        self.dec2 = _UNetUpStage(c3, c2, c2, depth=2)
        self.dec1 = _UNetUpStage(c2, c1, c1, depth=2)
        self.dec0 = _UNetUpStage(c1, c0, c0, depth=2)

        self.head_pre = nn.Sequential(
            nn.Conv2d(c0, 32, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.head_out = nn.Conv2d(32, config.out_channels, kernel_size=1)
        self.softplus = nn.Softplus(beta=config.softplus_beta)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        bsz = x.shape[0]
        s0 = self.enc0(self.stem(x))
        s1 = self.enc1(self.down0(s0))
        s2 = self.enc2(self.down1(s1))
        s3 = self.enc3(self.down2(s2))

        b = self.bottleneck(self.down3(s3))

        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, s0)

        pred = self.softplus(self.head_out(self.head_pre(d0)))
        return {
            "pred_indirect_log": pred,
            "rho": torch.ones(bsz, device=x.device, dtype=torch.float32),
            "token_validity": None,
            "A_raw": None,
            "A_ungroup": None,
        }
