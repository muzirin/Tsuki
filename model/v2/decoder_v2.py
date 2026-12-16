"""Stage 4 (v2): Soft Ungrouping + Indirect-Full Metallic-Safe Decoder + FiLM + Temporal Blend."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HiTNeuralGIV2Config
from .layers import SafeLocalTransformerBlock, ZeroInitFiLM2d, make_norm
from .temporal_cache import TemporalBlendGate


class _ResDWBlockV2(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(channels * 2, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x))
        h = self.pw2(self.act(self.pw1(h)))
        return x + h


def _compute_geometry_hf_map_v2(x_core: torch.Tensor) -> torch.Tensor:
    albedo = x_core[:, 0:3]
    normal = x_core[:, 3:6]
    disp = x_core[:, 6:7]

    def _grad_l1(t: torch.Tensor) -> torch.Tensor:
        dx = (t[:, :, :, 1:] - t[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
        dy = (t[:, :, 1:, :] - t[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))
        return dx + dy

    return (_grad_l1(normal) + 2.0 * _grad_l1(disp) + 0.5 * _grad_l1(albedo)).clamp(0.0, 4.0)


class HighFreqDetailExpertV2(nn.Module):
    """14-channel aware sub-tile + pixel-exact HF expert with ZeroInit style FiLM."""

    def __init__(
        self,
        in_channels: int = 14,
        coarse_ch: int = 32,
        hf_ch: int = 32,
        style_dim: int = 256,
        out_channels: int = 3,
    ) -> None:
        super().__init__()
        in_hf = in_channels + 1
        self.sub_stem = nn.Sequential(
            nn.Conv2d(in_hf, hf_ch, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hf_ch),
            nn.GELU(),
        )
        self.sub_fuse = nn.Conv2d(hf_ch + coarse_ch, hf_ch, kernel_size=1)
        self.sub_block1 = _ResDWBlockV2(hf_ch)
        self.sub_block2 = _ResDWBlockV2(hf_ch)

        self.pix_stem = nn.Sequential(
            nn.Conv2d(in_hf, hf_ch, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, hf_ch),
            nn.GELU(),
        )
        self.pix_fuse = nn.Conv2d(hf_ch + hf_ch + coarse_ch, hf_ch, kernel_size=1)
        self.pix_block = _ResDWBlockV2(hf_ch)
        self.pix_style_film = ZeroInitFiLM2d(style_dim, hf_ch)

        self.hf_gate_head = nn.Sequential(
            nn.Conv2d(in_hf + hf_ch, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self.hf_out = nn.Conv2d(hf_ch, out_channels, kernel_size=3, padding=1)
        nn.init.normal_(self.hf_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.hf_out.bias)

    def forward(
        self,
        x_core: torch.Tensor,
        coarse_half: torch.Tensor,
        coarse_full: torch.Tensor,
        style_cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hf_map = _compute_geometry_hf_map_v2(x_core)
        hf_in = torch.cat([x_core, hf_map], dim=1)

        sub = self.sub_stem(hf_in)
        sub = self.sub_fuse(torch.cat([sub, coarse_half], dim=1))
        sub = self.sub_block2(self.sub_block1(sub))
        sub_up = F.interpolate(sub, size=x_core.shape[-2:], mode="bilinear", align_corners=False)

        pix = self.pix_stem(hf_in)
        pix = self.pix_fuse(torch.cat([pix, sub_up, coarse_full], dim=1))
        pix = self.pix_block(pix)
        if style_cond is not None:
            pix = self.pix_style_film(pix, style_cond)

        hf_gate = torch.sigmoid(self.hf_gate_head(torch.cat([hf_in, pix], dim=1)))
        hf_residual = self.hf_out(pix)
        return hf_residual, hf_gate


class SoftUngroupDecoderV2(nn.Module):
    """Stage 4 v2 decoder: Soft Ungroup -> U grid cache -> Metallic-safe indirect_full -> Temporal Blend."""

    def __init__(self, config: HiTNeuralGIV2Config) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.out_channels = config.out_channels
        self.target_mode = config.target_mode
        self.softplus_beta = max(float(config.softplus_beta), 10.0)

        self.down_proj = nn.Linear(config.d_bottleneck, config.d_shallow)
        self.skip_proj = nn.Linear(config.d_shallow, config.d_shallow)
        self.gamma_skip = nn.Parameter(
            torch.full((config.d_shallow,), config.skip_init, dtype=torch.float32)
        )
        self.fuse_norm = make_norm(config.d_shallow, fp16_safe=config.fp16_safe)

        self.blocks = nn.ModuleList(
            [
                SafeLocalTransformerBlock(
                    dim=config.d_shallow,
                    num_heads=config.shallow_heads,
                    window_size=config.window_size,
                    mlp_ratio=config.mlp_ratio,
                    qk_norm=config.qk_norm,
                    fp16_safe=config.fp16_safe,
                )
                for _ in range(config.refine_depth)
            ]
        )
        self.out_norm = make_norm(config.d_shallow, fp16_safe=config.fp16_safe)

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
        self.style_film2 = ZeroInitFiLM2d(config.d_shallow, coarse_ch)
        self.up_stage3 = nn.Sequential(
            nn.Conv2d(coarse_ch, coarse_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, coarse_ch),
            nn.GELU(),
        )
        self.style_film3 = ZeroInitFiLM2d(config.d_shallow, coarse_ch)

        # Diffuse irradiance head (modulated by pixel-exact DiffCol)
        self.low_irradiance_head = nn.Conv2d(coarse_ch, config.out_channels, kernel_size=3, padding=1)

        # Dedicated glossy/transmission indirect head (NOT zeroed by zero-albedo metals!)
        if config.target_mode == "indirect_full":
            self.low_gloss_head = nn.Sequential(
                nn.Conv2d(coarse_ch + 1, 16, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(16, config.out_channels, kernel_size=3, padding=1),
            )
            nn.init.normal_(self.low_gloss_head[-1].weight, std=0.01)
            nn.init.zeros_(self.low_gloss_head[-1].bias)
        else:
            self.low_gloss_head = None

        self.hf_expert = HighFreqDetailExpertV2(
            in_channels=config.in_channels,
            coarse_ch=coarse_ch,
            hf_ch=32,
            style_dim=config.d_shallow,
            out_channels=config.out_channels,
        )

        # Anti-ghosting temporal output gate
        self.temporal_gate = TemporalBlendGate(hidden_ch=24)

        # Reserved S2 stylized shading residual head (only created when enable_s2_head=True)
        if config.enable_s2_head:
            self.s2_style_film = ZeroInitFiLM2d(config.d_shallow, coarse_ch)
            self.s2_shading_head = nn.Conv2d(coarse_ch, config.out_channels, kernel_size=3, padding=1)
            nn.init.zeros_(self.s2_shading_head.weight)
            nn.init.zeros_(self.s2_shading_head.bias)
        else:
            self.s2_style_film = None
            self.s2_shading_head = None

    def forward(
        self,
        g_out: torch.Tensor,
        x_skip: torch.Tensor,
        a_ungroup: torch.Tensor,
        grid_hw: Tuple[int, int],
        x_input: torch.Tensor,
        style_cond: Optional[torch.Tensor] = None,
        prev_indirect_warped: Optional[torch.Tensor] = None,
        prev_direct_warped: Optional[torch.Tensor] = None,
        dirty_pix: Optional[torch.Tensor] = None,
        oob_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Decode globally transported tokens and optionally blend with advected history.

        Returns:
            pred_indirect_log: `[B, 3, H, W]` non-negative log-space indirect radiance
            u_grid: `[B, D_b, gh, gw]` regular spatial grid radiosity features for temporal cache
            temporal_alpha: `[B, 1, H, W]` blend confidence if temporal history provided else None
            s2_residual: `[B, 3, H, W]` if `enable_s2_head=True` else None
        """
        bsz = g_out.shape[0]
        gh, gw = grid_hw
        out_h = gh * self.patch_size
        out_w = gw * self.patch_size

        u_ungroup = torch.bmm(a_ungroup.transpose(-1, -2).to(g_out.dtype), g_out)  # [B, N, D_b]
        u_grid = u_ungroup.transpose(1, 2).reshape(bsz, g_out.shape[-1], gh, gw)

        skip_out = self.skip_proj(x_skip)
        fused = self.down_proj(u_ungroup) + self.gamma_skip.to(skip_out.dtype) * skip_out
        y = self.fuse_norm(fused)

        for blk in self.blocks:
            y = blk(y, grid_hw)
        y_refine = self.out_norm(y)

        f0 = self.token_to_feat(y_refine).transpose(1, 2).reshape(bsz, 64, gh, gw)
        f_q = self.up_stage1(
            F.interpolate(f0, size=(out_h // 4, out_w // 4), mode="bilinear", align_corners=False)
        )
        coarse_half = self.up_stage2(
            F.interpolate(f_q, size=(out_h // 2, out_w // 2), mode="bilinear", align_corners=False)
        )
        if style_cond is not None:
            coarse_half = self.style_film2(coarse_half, style_cond)

        coarse_full = self.up_stage3(
            F.interpolate(coarse_half, size=(out_h, out_w), mode="bilinear", align_corners=False)
        )
        if style_cond is not None:
            coarse_full = self.style_film3(coarse_full, style_cond)

        low_irr = F.softplus(self.low_irradiance_head(coarse_full), beta=self.softplus_beta)

        x_core = x_input[:, : self.config.in_channels].to(coarse_full.dtype)
        albedo_01 = ((x_core[:, 0:3] + 1.0) * 0.5).clamp(0.0, 1.0)
        # Foreground mask from unit camera-space normal (nonzero even on pitch-black metals!)
        n_mag = x_core[:, 3:6].float().pow(2).sum(dim=1, keepdim=True).sqrt()
        fg_soft_mask = (n_mag * 2.0).clamp(0.0, 1.0).to(coarse_full.dtype)

        hf_residual, hf_gate = self.hf_expert(x_core, coarse_half, coarse_full, style_cond=style_cond)
        base_radiance = low_irr * albedo_01

        if self.low_gloss_head is not None:
            rough_in = (
                x_core[:, 10:11]
                if self.config.in_channels >= 11
                else torch.zeros_like(fg_soft_mask)
            )
            low_gloss = F.softplus(
                self.low_gloss_head(torch.cat([coarse_full, rough_in], dim=1)),
                beta=self.softplus_beta,
            )
            # Glossy indirect applies across all foreground surfaces incl. DiffCol == 0 metals
            base_radiance = base_radiance + fg_soft_mask * low_gloss
            hf_mask = fg_soft_mask
        else:
            alb_energy = albedo_01.amax(dim=1, keepdim=True)
            hf_mask = alb_energy / (alb_energy + 0.02)

        pred_curr = F.relu(base_radiance + hf_mask * (hf_gate * hf_residual))

        temporal_alpha: Optional[torch.Tensor] = None
        if prev_indirect_warped is not None and dirty_pix is not None and oob_mask is not None:
            prev_dir_w = prev_direct_warped if prev_direct_warped is not None else x_core[:, 7:10]
            pred_indirect_log, temporal_alpha = self.temporal_gate(
                pred_curr=pred_curr,
                prev_warped=prev_indirect_warped,
                curr_direct=x_core[:, 7:10],
                prev_direct_w=prev_dir_w,
                curr_normal=x_core[:, 3:6],
                curr_disp=x_core[:, 6:7],
                dirty_pix=dirty_pix,
                oob_mask=oob_mask,
            )
            pred_indirect_log = F.relu(pred_indirect_log)
        else:
            pred_indirect_log = pred_curr

        s2_residual: Optional[torch.Tensor] = None
        if self.s2_shading_head is not None and self.s2_style_film is not None:
            s2_feat = (
                self.s2_style_film(coarse_full, style_cond)
                if style_cond is not None
                else coarse_full
            )
            s2_residual = self.s2_shading_head(s2_feat) * fg_soft_mask

        return pred_indirect_log, u_grid, temporal_alpha, s2_residual
