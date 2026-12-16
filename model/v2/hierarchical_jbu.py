"""Two-Stage Hierarchical Joint Bilateral Upsampler (256x144 / 256^2 -> 1080p / 4K).

Solves high-ratio (7.5x - 15x) edge haloing by cascading two 5x5 Normal/Depth-guided
JointBilateralUpsampler passes through a half-resolution intermediate guide stage.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from model.jbu import JointBilateralUpsampler


class HierarchicalJBU(nn.Module):
    """2-stage Normal/Depth-guided JBU for high-ratio upsampling (1080p / 4K)."""

    def __init__(
        self,
        stage1_kernel: int = 5,
        stage2_kernel: int = 5,
        sigma_spatial: float = 1.0,
        sigma_normal: float = 0.25,
        sigma_depth: float = 0.05,
    ) -> None:
        super().__init__()
        self.jbu1 = JointBilateralUpsampler(
            kernel_size=stage1_kernel,
            sigma_spatial=sigma_spatial,
            sigma_normal=sigma_normal,
            sigma_depth=sigma_depth,
        )
        self.jbu2 = JointBilateralUpsampler(
            kernel_size=stage2_kernel,
            sigma_spatial=sigma_spatial,
            sigma_normal=sigma_normal,
            sigma_depth=sigma_depth,
        )

    def forward(
        self,
        indirect_low: torch.Tensor,
        normal_full: torch.Tensor,
        depth_full: torch.Tensor,
        mask_full: Optional[torch.Tensor] = None,
        mid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Upsample `indirect_low [B, C, h, w]` to `[B, C, H, W]` via 2 guided stages."""
        _, _, h_full, w_full = normal_full.shape
        if mask_full is None:
            mask_full = ((depth_full > 0.0) & (depth_full < 1e4) & torch.isfinite(depth_full)).float()

        if mid_hw is None:
            mid_h = max(indirect_low.shape[-2] * 2, (h_full + 1) // 2)
            mid_w = max(indirect_low.shape[-1] * 2, (w_full + 1) // 2)
            mid_hw = (min(h_full, mid_h), min(w_full, mid_w))

        n_mid, d_mid, m_mid = JointBilateralUpsampler._downsample_guides(
            normal_full, depth_full, mask_full, mid_hw
        )
        mid_out = self.jbu1(
            indirect_low,
            normal_full=n_mid,
            depth_full=d_mid,
            mask_full=m_mid,
        )
        full_out = self.jbu2(
            mid_out,
            normal_full=normal_full,
            depth_full=depth_full,
            mask_full=mask_full,
            normal_low=n_mid,
            depth_low=d_mid,
            mask_low=m_mid,
        )
        return full_out
