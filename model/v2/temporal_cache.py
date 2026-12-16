"""Temporal Radiosity Cache, Screen-Space Advection, Dirty Scoring & Blend Gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TemporalCacheState:
    """Recurrent per-frame state carried on regular spatial grids (`no slot-ID drift`)."""

    prev_u_grid: torch.Tensor         # [B, D_b, gh, gw] soft-ungrouped bottleneck radiosity grid
    prev_indirect_log: torch.Tensor   # [B, 3, H, W] predicted log indirect radiance
    prev_normal: torch.Tensor         # [B, 3, H, W] camera-space unit normals
    prev_disp: torch.Tensor           # [B, 1, H, W] normalized disparity [-1, 1]
    prev_direct: torch.Tensor         # [B, 3, H, W] direct log radiance
    prev_slot_keys: torch.Tensor      # [B, M_cap, d_k] normalized slot keys for EMA anchor
    age_map: torch.Tensor             # [B, 1, gh, gw] frames since last bottleneck refresh
    prev_exposure_k: Optional[torch.Tensor] = None  # [B, 1] optional smoothed exposure scalar

    def detach(self) -> "TemporalCacheState":
        return TemporalCacheState(
            prev_u_grid=self.prev_u_grid.detach(),
            prev_indirect_log=self.prev_indirect_log.detach(),
            prev_normal=self.prev_normal.detach(),
            prev_disp=self.prev_disp.detach(),
            prev_direct=self.prev_direct.detach(),
            prev_slot_keys=self.prev_slot_keys.detach(),
            age_map=self.age_map.detach(),
            prev_exposure_k=self.prev_exposure_k.detach() if self.prev_exposure_k is not None else None,
        )


def _build_base_grid(height: int, width: int, device: torch.device) -> torch.Tensor:
    """Return normalized [-1, 1] base sampling grid `[1, H, W, 2]` (align_corners=False)."""
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * (2.0 / float(width)) - 1.0
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * (2.0 / float(height)) - 1.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1).unsqueeze(0)


def warp_feature_map(
    feat: torch.Tensor,
    motion_uv: torch.Tensor,
    mode: str = "bilinear",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Advect `[B, C, H, W]` from frame `t-1` to frame `t` using normalized backward `motion_uv`.

    Convention: `motion_uv` has shape `[B, 2, H_mv, W_mv]` representing `(du, dv)` in
    normalized `[-1, 1]` sampling coordinates such that `sample_grid = base_grid + motion_uv`.
    Values of `sample_grid` outside `[-1, 1]` mark disocclusion / out-of-bounds (`oob_mask == 1.0`).
    """
    bsz, _, h, w = feat.shape
    if motion_uv.shape[-2:] != (h, w):
        mv = F.interpolate(motion_uv.float(), size=(h, w), mode="bilinear", align_corners=False)
    else:
        mv = motion_uv.float()

    base = _build_base_grid(h, w, feat.device)  # [1, H, W, 2]
    grid = base + mv.permute(0, 2, 3, 1)  # [B, H, W, 2]

    oob = ((grid[..., 0] < -1.0) | (grid[..., 0] > 1.0) | (grid[..., 1] < -1.0) | (grid[..., 1] > 1.0))
    oob_mask = oob.unsqueeze(1).to(dtype=torch.float32)  # [B, 1, H, W]

    warped = F.grid_sample(
        feat.float(),
        grid.clamp(-1.0, 1.0),
        mode=mode,
        padding_mode="border",
        align_corners=False,
    ).to(dtype=feat.dtype)
    return warped, oob_mask


def warp_packed_history(
    prev_indirect: torch.Tensor,
    prev_normal: torch.Tensor,
    prev_disp: torch.Tensor,
    prev_direct: torch.Tensor,
    prev_u_grid: torch.Tensor,
    motion_uv: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 2-call screen-space history advection (replaces 6 separate grid_sample kernels).

    Packs pixel-level history `[prev_indirect(3), prev_normal(3), prev_disp(1), prev_direct(3)]`
    into a single `[B, 10, H, W]` tensor for 1 bilinear `grid_sample`, plus 1 low-res `grid_sample`
    for `prev_u_grid [B, D_b, gh, gw]`.
    """
    packed = torch.cat([prev_indirect, prev_normal, prev_disp, prev_direct], dim=1)
    packed_w, oob_mask = warp_feature_map(packed, motion_uv, mode="bilinear")
    ind_w, norm_w, disp_w, dir_w = packed_w.split([3, 3, 1, 3], dim=1)
    u_w, _ = warp_feature_map(prev_u_grid, motion_uv, mode="bilinear")
    return ind_w, norm_w, disp_w, dir_w, u_w, oob_mask


def compute_rigid_motion_uv(
    depth_curr: torch.Tensor,
    cam_curr_w2c: torch.Tensor,
    cam_prev_w2c: torch.Tensor,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> torch.Tensor:
    """Analytical backward `motion_uv [B, 2, H, W]` from current depth & Blender camera matrices.

    Useful for unit testing and reprojecting static-geometry camera sequences (`Vector` pass
    remains authoritative for animated actors such as the Intel Knight).
    Expects Blender RHS camera coordinates (`+X` right, `+Y` up, `-Z` forward, `depth > 0`).
    """
    bsz, _, h, w = depth_curr.shape
    device = depth_curr.device
    z = depth_curr.float().clamp_min(1e-4)  # [B, 1, H, W]

    u_px = torch.arange(w, device=device, dtype=torch.float32) + 0.5
    v_px = torch.arange(h, device=device, dtype=torch.float32) + 0.5
    vv, uu = torch.meshgrid(v_px, u_px, indexing="ij")  # [H, W]

    # Blender camera-space coords (image top-down v corresponds to +Y up flipped)
    x_cs = ((uu - cx) / fx).unsqueeze(0).unsqueeze(0) * z
    y_cs = (-(vv - cy) / fy).unsqueeze(0).unsqueeze(0) * z
    z_cs = -z
    ones = torch.ones_like(z)
    p_curr = torch.cat([x_cs, y_cs, z_cs, ones], dim=1).reshape(bsz, 4, h * w)

    # M_curr_to_prev = W2C_prev @ C2W_curr
    c2w_curr = torch.linalg.inv(cam_curr_w2c.float())
    rel = torch.bmm(cam_prev_w2c.float(), c2w_curr)  # [B, 4, 4]
    p_prev = torch.bmm(rel, p_curr)  # [B, 4, H*W]

    z_p = (-p_prev[:, 2, :]).clamp_min(1e-4)
    u_prev = (p_prev[:, 0, :] / z_p) * fx + cx
    v_prev = (-p_prev[:, 1, :] / z_p) * fy + cy

    u_norm_prev = u_prev.reshape(bsz, h, w) * (2.0 / float(w)) - 1.0
    v_norm_prev = v_prev.reshape(bsz, h, w) * (2.0 / float(h)) - 1.0

    base = _build_base_grid(h, w, device)
    du = u_norm_prev - base[..., 0]
    dv = v_norm_prev - base[..., 1]
    return torch.stack([du, dv], dim=1)


def compute_physics_dirty_score(
    curr_normal: torch.Tensor,
    curr_disp: torch.Tensor,
    curr_direct: torch.Tensor,
    prev_normal_w: torch.Tensor,
    prev_disp_w: torch.Tensor,
    prev_direct_w: torch.Tensor,
    oob_mask: torch.Tensor,
    age_map: torch.Tensor,
    grid_hw: Tuple[int, int],
    age_max_frames: int = 3,
    patch_size: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-pixel dirty confidence and per-patch refresh priority.

    Any patch whose `age >= age_max_frames - 1` receives a strong guaranteed refresh bonus
    (`>= 2.5`) so every spatial region rotates completely within `age_max_frames` frames.

    Returns:
        dirty_pix: `[B, 1, H, W]` in `[0, 1]` (controls TemporalBlendGate anti-ghosting)
        prio_patch: `[B, N]` continuous priority used for static `topk(K_upd)`
        phys_patch: `[B, N]` pure physical change in `[0, 1]` (without age bonus)
    """
    gh, gw = grid_hw
    d_disp = (curr_disp.float() - prev_disp_w.float()).abs()
    cos_n = (curr_normal.float() * prev_normal_w.float()).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
    d_norm = (1.0 - cos_n).clamp(0.0, 2.0) * 0.5
    d_dir = (curr_direct.float() - prev_direct_w.float()).abs().mean(dim=1, keepdim=True)

    raw_dirty = 1.5 * d_disp + 1.5 * d_norm + 2.0 * d_dir + 1.5 * oob_mask.float()
    dirty_pix = raw_dirty.clamp(0.0, 1.0)

    phys_grid = F.avg_pool2d(dirty_pix, kernel_size=patch_size, stride=patch_size)  # [B, 1, gh, gw]
    age_f = age_map.float()
    # Normalized continuous age + hard threshold guarantee for patches hitting age_max - 1
    age_ramp = (age_f / float(max(age_max_frames, 1))).clamp(0.0, 1.5)
    age_force = (age_f >= float(max(age_max_frames - 1, 1))).float() * 2.5

    prio_grid = phys_grid + 0.5 * age_ramp + age_force
    return dirty_pix, prio_grid.flatten(1), phys_grid.flatten(1)


class TemporalBlendGate(nn.Module):
    """Lightweight anti-ghosting temporal output gate in log-radiance space.

    Blends current prediction `pred_curr` with advected history `prev_warped`:
        `out = alpha * pred_curr + (1 - alpha) * prev_warped`
    where `alpha` is clamped above `dirty_pix` so disocclusions, fast shadows, or
    moving objects never ghost (`alpha -> 1.0`).
    """

    def __init__(self, hidden_ch: int = 24) -> None:
        super().__init__()
        # Inputs: pred_curr(3) + prev_w(3) + curr_direct(3) + prev_direct_w(3)
        #         + curr_normal(3) + curr_disp(1) + dirty_pix(1) + oob(1) = 18 ch
        self.net = nn.Sequential(
            nn.Conv2d(18, hidden_ch, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_ch, 1, kernel_size=1),
        )
        # Initialize bias moderately positive so initial blend trusts current ~0.73 before tuning
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 1.0)

    def forward(
        self,
        pred_curr: torch.Tensor,
        prev_warped: torch.Tensor,
        curr_direct: torch.Tensor,
        prev_direct_w: torch.Tensor,
        curr_normal: torch.Tensor,
        curr_disp: torch.Tensor,
        dirty_pix: torch.Tensor,
        oob_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = torch.cat(
            [
                pred_curr,
                prev_warped.to(dtype=pred_curr.dtype),
                curr_direct.to(dtype=pred_curr.dtype),
                prev_direct_w.to(dtype=pred_curr.dtype),
                curr_normal.to(dtype=pred_curr.dtype),
                curr_disp.to(dtype=pred_curr.dtype),
                dirty_pix.to(dtype=pred_curr.dtype),
                oob_mask.to(dtype=pred_curr.dtype),
            ],
            dim=1,
        )
        raw_alpha = torch.sigmoid(self.net(feat))
        d = dirty_pix.to(dtype=raw_alpha.dtype).clamp(0.0, 1.0)
        alpha = (raw_alpha + d * (1.0 - raw_alpha)).clamp(0.0, 1.0)
        blended = alpha * pred_curr + (1.0 - alpha) * prev_warped.to(dtype=pred_curr.dtype)
        return blended, alpha
