"""Stage 4: Soft Ungrouping, Progressive Bilinear Decoder & High-Frequency Sub-Tile Expert.

Upgrades over v0.1 (addressing 8x8 PixelShuffle edge artifacts, RGB chroma ringing,
and weak color bleeding):
  1. Replaces 8x PixelShuffle RGB head with progressive Bilinear + Conv3x3 upsampling
     (zero checkerboard, zero magenta/green chroma fringing).
  2. Adds a dedicated `HighFreqDetailExpert` operating at sub-tile (H/2 x W/2) and
     pixel-exact (H x W) resolutions driven by full-res G-buffer + explicit geometric
     gradient map (normal + disparity + albedo edges).
  3. Applies physical Albedo demodulation prior (`L_ind = DiffInd * DiffCol`): the low-freq
     global radiosity branch predicts smooth diffuse irradiance modulated by pixel-exact
     full-res `albedo_01`, fused with the `hf_gate`-weighted High-Frequency Expert residual.
  4. 100% `torch.compile(fullgraph=True)` safe and prefix-compatible for 10ch -> 11ch.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HiTNeuralGIConfig
from .encoder import LocalTransformerBlock


class _ResDWBlock(nn.Module):
    """Lightweight depthwise-separable residual conv block for sub-tile/full-res HF refinement."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(channels * 2, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.norm(h)
        h = self.pw2(self.act(self.pw1(h)))
        return x + h


def _compute_geometry_hf_map(x_core: torch.Tensor) -> torch.Tensor:
    """Compute differentiable geometric & material high-frequency edge map `[B, 1, H, W]`.

    Uses full-resolution `albedo[0..2]`, `normal_cs[3..5]`, and `disparity[6]` finite
    differences to localize silhouettes, corners, crevices, and material boundaries.
    """
    albedo = x_core[:, 0:3]
    normal = x_core[:, 3:6]
    disp = x_core[:, 6:7]

    def _grad_l1(t: torch.Tensor) -> torch.Tensor:
        dx = (t[:, :, :, 1:] - t[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
        dy = (t[:, :, 1:, :] - t[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))
        return dx + dy

    g_n = _grad_l1(normal)
    g_d = _grad_l1(disp)
    g_a = _grad_l1(albedo)
    return (g_n + 2.0 * g_d + 0.5 * g_a).clamp(0.0, 4.0)


class HighFreqDetailExpert(nn.Module):
    """Multi-scale sub-tile (H/2) + pixel-exact (H) High-Frequency Detail Expert.

    Routes high-frequency geometric/material transitions (silhouettes, tight AO crevices,
    sharp color-bleeding transitions) through dedicated fine-scale conv experts gated by
    a learned frequency-aware expert gate `hf_gate in (0, 1)`.
    """

    def __init__(self, coarse_ch: int = 32, hf_ch: int = 32, out_channels: int = 3) -> None:
        super().__init__()
        # Fixed 10 core G-buffer + Direct channels + 1 explicit geometry HF map = 11 ch
        in_hf = 11

        # Sub-tile branch (H/2 x W/2 = 2x2 fine tiles)
        self.sub_stem = nn.Sequential(
            nn.Conv2d(in_hf, hf_ch, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hf_ch),
            nn.GELU(),
        )
        self.sub_fuse = nn.Conv2d(hf_ch + coarse_ch, hf_ch, kernel_size=1)
        self.sub_block1 = _ResDWBlock(hf_ch)
        self.sub_block2 = _ResDWBlock(hf_ch)

        # Pixel-exact branch (H x W)
        self.pix_stem = nn.Sequential(
            nn.Conv2d(in_hf, hf_ch, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, hf_ch),
            nn.GELU(),
        )
        self.pix_fuse = nn.Conv2d(hf_ch + hf_ch + coarse_ch, hf_ch, kernel_size=1)
        self.pix_block = _ResDWBlock(hf_ch)

        # Frequency-aware expert gate: blends low-freq planar radiosity & HF detail expert
        self.hf_gate_head = nn.Sequential(
            nn.Conv2d(in_hf + hf_ch, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        # Predicts signed high-frequency refinement residual in log-space (small init so gate gets grad at step 1)
        self.hf_out = nn.Conv2d(hf_ch, out_channels, kernel_size=3, padding=1)
        nn.init.normal_(self.hf_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.hf_out.bias)

    def forward(
        self,
        x_core: torch.Tensor,
        coarse_half: torch.Tensor,
        coarse_full: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(hf_residual [B, 3, H, W], hf_gate [B, 1, H, W])`."""
        hf_map = _compute_geometry_hf_map(x_core)
        hf_in = torch.cat([x_core, hf_map], dim=1)  # [B, 11, H, W]

        # Sub-tile H/2 expert
        sub = self.sub_stem(hf_in)
        sub = self.sub_fuse(torch.cat([sub, coarse_half], dim=1))
        sub = self.sub_block2(self.sub_block1(sub))
        sub_up = F.interpolate(sub, size=x_core.shape[-2:], mode="bilinear", align_corners=False)

        # Pixel-exact H expert
        pix = self.pix_stem(hf_in)
        pix = self.pix_fuse(torch.cat([pix, sub_up, coarse_full], dim=1))
        pix = self.pix_block(pix)

        hf_gate = torch.sigmoid(self.hf_gate_head(torch.cat([hf_in, pix], dim=1)))
        hf_residual = self.hf_out(pix)
        return hf_residual, hf_gate


class SoftUngroupDecoder(nn.Module):
    """Stage 4 decoder with smooth progressive Bilinear upsampling + Albedo prior + HF Expert."""

    def __init__(self, config: HiTNeuralGIConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.out_channels = config.out_channels
        self.softplus_beta = max(float(config.softplus_beta), 10.0)

        self.down_proj = nn.Linear(config.d_bottleneck, config.d_shallow)
        self.skip_proj = nn.Linear(config.d_shallow, config.d_shallow)
        self.gamma_skip = nn.Parameter(
            torch.full((config.d_shallow,), config.skip_init, dtype=torch.float32)
        )
        self.fuse_norm = nn.LayerNorm(config.d_shallow)

        self.blocks = nn.ModuleList(
            [
                LocalTransformerBlock(
                    dim=config.d_shallow,
                    num_heads=config.shallow_heads,
                    window_size=config.window_size,
                    mlp_ratio=config.mlp_ratio,
                    qk_norm=config.qk_norm,
                )
                for _ in range(config.refine_depth)
            ]
        )

        self.out_norm = nn.LayerNorm(config.d_shallow)

        # Smooth progressive Bilinear + Conv upsampler (zero PixelShuffle checkerboard!)
        coarse_ch = 32
        self.token_to_feat = nn.Linear(config.d_shallow, 64)
        self.up_stage1 = nn.Sequential(
            nn.Conv2d(64, 48, kernel_size=3, padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.up_stage2 = nn.Sequential(
            nn.Conv2d(48, coarse_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, coarse_ch),
            nn.GELU(),
        )
        self.up_stage3 = nn.Sequential(
            nn.Conv2d(coarse_ch, coarse_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, coarse_ch),
            nn.GELU(),
        )

        # Low-frequency global diffuse irradiance head (modulated by pixel-exact Albedo)
        self.low_irradiance_head = nn.Conv2d(coarse_ch, config.out_channels, kernel_size=3, padding=1)

        # Dedicated High-Frequency Sub-Tile + Pixel-Exact Detail Expert
        self.hf_expert = HighFreqDetailExpert(
            coarse_ch=coarse_ch, hf_ch=32, out_channels=config.out_channels
        )

    def forward(
        self,
        g_out: torch.Tensor,
        x_skip: torch.Tensor,
        a_ungroup: Optional[torch.Tensor],
        grid_hw: Tuple[int, int],
        x_input: Optional[torch.Tensor] = None,
        local_ungroup: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode globally transported group tokens into `[B, 3, H, W]` log-space indirect."""
        bsz = g_out.shape[0]
        gh, gw = grid_hw
        out_h = gh * self.patch_size
        out_w = gw * self.patch_size

        if local_ungroup is not None:
            # O(N) tile-local ungrouping for Exp-4 LocalBipartiteFastRouter (zero [M, N] bmm)
            th, tw = gh // 2, gw // 2
            d_b = g_out.shape[-1]
            g_tiles = g_out.view(bsz, th * tw, 2, d_b)
            u_tiles = torch.matmul(local_ungroup.transpose(-1, -2).to(g_out.dtype), g_tiles)  # [B, T, 4, D_b]
            u_ungroup = (
                u_tiles.view(bsz, th, tw, 2, 2, d_b)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(bsz, gh * gw, d_b)
            )
        elif a_ungroup is not None:
            u_ungroup = torch.bmm(a_ungroup.transpose(-1, -2).to(g_out.dtype), g_out)
        else:
            u_ungroup = g_out

        skip_out = self.skip_proj(x_skip)
        fused = self.down_proj(u_ungroup) + self.gamma_skip.to(skip_out.dtype) * skip_out
        y = self.fuse_norm(fused)

        for blk in self.blocks:
            y = blk(y, grid_hw)
        y_refine = self.out_norm(y)

        # [B, N, D_s] -> [B, 64, gh, gw] -> progressive Bilinear + Conv to H/4 -> H/2 -> H
        f0 = self.token_to_feat(y_refine).transpose(1, 2).reshape(bsz, 64, gh, gw)
        f_q = self.up_stage1(
            F.interpolate(f0, size=(out_h // 4, out_w // 4), mode="bilinear", align_corners=False)
        )
        coarse_half = self.up_stage2(
            F.interpolate(f_q, size=(out_h // 2, out_w // 2), mode="bilinear", align_corners=False)
        )
        coarse_full = self.up_stage3(
            F.interpolate(coarse_half, size=(out_h, out_w), mode="bilinear", align_corners=False)
        )

        # Smooth low-frequency irradiance prediction (in log-scale)
        low_irr = F.softplus(self.low_irradiance_head(coarse_full), beta=self.softplus_beta)

        if x_input is not None:
            x_core = x_input[:, :10].to(coarse_full.dtype)
            # Physical Albedo demodulation prior: DiffInd * DiffCol vanishes cleanly where DiffCol == 0
            albedo_01 = ((x_core[:, 0:3] + 1.0) * 0.5).clamp(0.0, 1.0)
            hf_residual, hf_gate = self.hf_expert(x_core, coarse_half, coarse_full)
            # Soft albedo gate prevents non-zero indirect bleed on pure metallic/black surfaces
            alb_energy = albedo_01.amax(dim=1, keepdim=True)
            alb_soft_mask = alb_energy / (alb_energy + 0.02)
            base_radiance = low_irr * albedo_01
            combined = base_radiance + alb_soft_mask * (hf_gate * hf_residual)
            pred_indirect_log = F.relu(combined)
        else:
            pred_indirect_log = low_irr

        return pred_indirect_log, u_ungroup, y_refine
