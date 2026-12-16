"""Full-Resolution Normal/Depth-Guided Joint Bilateral Upsampler (JBU).

Pure PyTorch implementation matching docs/ARCHITECTURE.md §5.2:
  - Upsamples low-res `[B, C, h, w]` indirect radiance to full-res `[B, C, H, W]`
    using a `k x k` low-res neighborhood bilateral kernel (`k=3` default, `5` optional).
  - Weights:
      w_s(p, q) = exp(-||u_p - u_q||_2^2 / (2 * sigma_spatial^2))
      w_n(p, q) = exp(-(1 - clamp(n_full(p) . n_low(q), 0, 1))^2 / (2 * sigma_normal^2))
      w_d(p, q) = exp(-(|z_full(p) - z_low(q)| / (|z_full(p)| + 1e-4))^2 / (2 * sigma_depth^2))
      W(p, q)   = M_low(q) * w_s(p, q) * w_n(p, q) * w_d(p, q)
  - Explicit foreground gating M_full(p) guarantees background pixels (M_full == 0)
    output exact `0.0`.
  - Safe spatial-only foreground fallback when sum_q W(p, q) < eps prevents black halos.
  - Memory-efficient offset-accumulation loop: runs at 512^2 and 1080p without OOM.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class JointBilateralUpsampler(nn.Module):
    """Geometry-guided Joint Bilateral Upsampler for low-res neural GI -> full-res beauty."""

    def __init__(
        self,
        kernel_size: int = 3,
        sigma_spatial: float = 1.0,
        sigma_normal: float = 0.25,
        sigma_depth: float = 0.05,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
        if sigma_spatial <= 0.0 or sigma_normal <= 0.0 or sigma_depth <= 0.0:
            raise ValueError("sigma_spatial, sigma_normal, and sigma_depth must all be positive")

        self.kernel_size = kernel_size
        self.radius = kernel_size // 2
        self.sigma_spatial = float(sigma_spatial)
        self.sigma_normal = float(sigma_normal)
        self.sigma_depth = float(sigma_depth)
        self.eps = float(eps)

    @staticmethod
    def _downsample_guides(
        normal_full: torch.Tensor,
        depth_full: torch.Tensor,
        mask_full: torch.Tensor,
        low_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Derive low-res geometry guides when caller only supplies full-res G-buffer."""
        # Foreground-weighted average for normals (then re-normalize), area pool for depth/mask
        fg_f = (mask_full > 0.5).float()
        fg_low = F.interpolate(fg_f, size=low_hw, mode="area")
        mask_low = (fg_low > 0.5).float()

        n_low_sum = F.interpolate(normal_full.float() * fg_f, size=low_hw, mode="area")
        n_low = F.normalize(n_low_sum, p=2, dim=1, eps=1e-6) * mask_low

        # Nearest / area foreground-weighted depth
        d_low_num = F.interpolate(depth_full.float() * fg_f, size=low_hw, mode="area")
        d_low = d_low_num / fg_low.clamp_min(1e-6)
        d_low = torch.where(mask_low > 0.5, d_low, torch.zeros_like(d_low))
        return n_low, d_low, mask_low

    def forward(
        self,
        indirect_low: torch.Tensor,
        normal_full: torch.Tensor,
        depth_full: torch.Tensor,
        mask_full: Optional[torch.Tensor] = None,
        normal_low: Optional[torch.Tensor] = None,
        depth_low: Optional[torch.Tensor] = None,
        mask_low: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Upsample `indirect_low` `[B, C, h, w]` to `[B, C, H, W]`.

        Args:
            indirect_low: `[B, C, h, w]` low-res indirect radiance (linear HDR or log-space).
            normal_full: `[B, 3, H, W]` full-res camera-space unit normals.
            depth_full: `[B, 1, H, W]` full-res linear optical depth in meters (`z > 0` on fg).
            mask_full: optional `[B, 1, H, W]` foreground mask (`> 0.5` foreground, `0` background).
                If None, inferred from `(depth_full > 0) & (depth_full < 1e8)`.
            normal_low: optional `[B, 3, h, w]` low-res unit normals (auto-derived if None).
            depth_low: optional `[B, 1, h, w]` low-res linear depth (auto-derived if None).
            mask_low: optional `[B, 1, h, w]` low-res foreground mask (auto-derived if None).

        Returns:
            `[B, C, H, W]` upsampled indirect radiance in `indirect_low.dtype`, with exact
            `0.0` wherever `mask_full <= 0.5`.
        """
        out_dtype = indirect_low.dtype
        bsz, channels, h_low, w_low = indirect_low.shape
        _, _, h_full, w_full = normal_full.shape
        device = indirect_low.device

        # Work in FP32 for numerical stability of exp / division / relative depth
        ind_l = indirect_low.float()
        n_full = F.normalize(normal_full.float(), p=2, dim=1, eps=1e-6)
        z_full = depth_full.float()

        if mask_full is None:
            m_full = ((z_full > 0.0) & (z_full < 1e8)).float()
        else:
            m_full = (mask_full.float() > 0.5).float()

        if normal_low is None or depth_low is None or mask_low is None:
            auto_n, auto_d, auto_m = self._downsample_guides(
                n_full, z_full, m_full, (h_low, w_low)
            )
            n_low = auto_n if normal_low is None else F.normalize(normal_low.float(), p=2, dim=1, eps=1e-6)
            z_low = auto_d if depth_low is None else depth_low.float()
            m_low = auto_m if mask_low is None else (mask_low.float() > 0.5).float()
        else:
            n_low = F.normalize(normal_low.float(), p=2, dim=1, eps=1e-6)
            z_low = depth_low.float()
            m_low = (mask_low.float() > 0.5).float()

        # Pack low-res buffers `[B, C + 5, h_low, w_low]` for a single paired index_select per tap
        low_packed = torch.cat([ind_l, n_low, z_low, m_low], dim=1)

        # Continuous low-res pixel-center coordinates for each full-res row/column
        y_c = (torch.arange(h_full, device=device, dtype=torch.float32) + 0.5) * (
            float(h_low) / float(h_full)
        ) - 0.5
        x_c = (torch.arange(w_full, device=device, dtype=torch.float32) + 0.5) * (
            float(w_low) / float(w_full)
        ) - 0.5

        y0 = torch.floor(y_c + 0.5).long()
        x0 = torch.floor(x_c + 0.5).long()

        inv_2ss2 = -0.5 / (self.sigma_spatial * self.sigma_spatial)
        inv_2sn2 = -0.5 / (self.sigma_normal * self.sigma_normal)
        inv_2sd2 = -0.5 / (self.sigma_depth * self.sigma_depth)
        z_denom = z_full.abs() + 1e-4

        num = torch.zeros(bsz, channels, h_full, w_full, device=device, dtype=torch.float32)
        den = torch.zeros(bsz, 1, h_full, w_full, device=device, dtype=torch.float32)
        fb_num = torch.zeros_like(num)
        fb_den = torch.zeros_like(den)

        r = self.radius
        for dy in range(-r, r + 1):
            yq = (y0 + dy).clamp(0, h_low - 1)
            dy2 = (y_c - yq.float()).pow(2).view(1, 1, h_full, 1)
            row_sampled = low_packed.index_select(2, yq)  # [B, C+5, H_full, w_low]

            for dx in range(-r, r + 1):
                xq = (x0 + dx).clamp(0, w_low - 1)
                dx2 = (x_c - xq.float()).pow(2).view(1, 1, 1, w_full)
                tap = row_sampled.index_select(3, xq)  # [B, C+5, H_full, W_full]

                i_q = tap[:, :channels, :, :]
                n_q = tap[:, channels : channels + 3, :, :]
                z_q = tap[:, channels + 3 : channels + 4, :, :]
                m_q = tap[:, channels + 4 : channels + 5, :, :]

                # Spatial Gaussian weight
                w_s = torch.exp((dy2 + dx2) * inv_2ss2)

                # Normal similarity guard (prevent light bleeding across corners)
                cos_n = (n_full * n_q).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
                w_n = torch.exp((1.0 - cos_n).pow(2) * inv_2sn2)

                # Relative depth guard (prevent foreground-background halo bleeding)
                rel_d = (z_full - z_q).abs() / z_denom
                w_d = torch.exp(rel_d.pow(2) * inv_2sd2)

                w_bilateral = m_q * w_s * w_n * w_d
                num = num + w_bilateral * i_q
                den = den + w_bilateral

                # Spatial-only foreground fallback accumulator
                w_fb = m_q * w_s
                fb_num = fb_num + w_fb * i_q
                fb_den = fb_den + w_fb

        # Safe fallback when all geometry-guarded weights vanish on a foreground pixel
        out_bilateral = num / den.clamp_min(self.eps)
        out_fallback = fb_num / fb_den.clamp_min(self.eps)
        out = torch.where(den > self.eps, out_bilateral, out_fallback)

        # Strict foreground gating: background pixels (mask_full == 0) output exact 0.0
        out = torch.where(m_full > 0.5, out, torch.zeros_like(out))
        return out.to(dtype=out_dtype)
