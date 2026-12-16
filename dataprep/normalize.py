"""Per-channel physical normalization, inverse transforms, augmentation invariants,
and linear-float QC gates per docs/DATA_SPEC.md (§2, §3, §7).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

DEFAULT_S_HDR = 4.0
DEFAULT_CLAMP_MAX = 11.0


def rec709_luminance_np(rgb: np.ndarray) -> np.ndarray:
    """Compute Rec.709 luminance from [3, H, W] linear RGB -> [1, H, W] float32."""
    rgb32 = np.asarray(rgb, dtype=np.float32)
    return (0.2126 * rgb32[0:1] + 0.7152 * rgb32[1:2] + 0.0722 * rgb32[2:3]).astype(np.float32)


def compute_exposure_k_np(
    direct_linear: np.ndarray,
    fg_mask: np.ndarray,
    target_gray: float = 0.18,
    k_min: float = 0.1,
    k_max: float = 10.0,
) -> float:
    """Per-frame clipped-mean foreground exposure factor k (DATA_SPEC.md §3.2)."""
    lum = rec709_luminance_np(direct_linear)[0]  # [H, W]
    mask = np.asarray(fg_mask, dtype=np.float32)
    if mask.ndim == 3:
        mask = mask[0]
    fg = lum[mask > 0.5]
    if fg.size == 0:
        return 1.0
    p99 = float(np.percentile(fg, 99.0))
    l_ref = float(np.mean(np.clip(fg, 0.0, max(p99, 0.0))))
    k = target_gray / (l_ref + 1e-3)
    return float(np.clip(k, k_min, k_max))


def log1p_compress_np(x: np.ndarray, exposure_k: float = 1.0, s_hdr: float = DEFAULT_S_HDR) -> np.ndarray:
    """y = log1p(k * max(x, 0)) / S_hdr in float32."""
    x32 = np.maximum(np.asarray(x, dtype=np.float32), 0.0)
    return (np.log1p(float(exposure_k) * x32) / float(s_hdr)).astype(np.float32)


def expm1_decompress_np(
    y: np.ndarray,
    exposure_k: float = 1.0,
    s_hdr: float = DEFAULT_S_HDR,
    clamp_max: float = DEFAULT_CLAMP_MAX,
) -> np.ndarray:
    """x = expm1(clamp(S_hdr * y, 0, clamp_max)) / k in float32."""
    y32 = np.asarray(y, dtype=np.float32)
    return (np.expm1(np.clip(float(s_hdr) * y32, 0.0, float(clamp_max))) / float(exposure_k)).astype(np.float32)


def normalize_disparity_np(depth: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """Convert linear view-axis depth [1, H, W] -> quantile-normalized disparity [-1, 1]."""
    z = np.asarray(depth, dtype=np.float32)
    if z.ndim == 2:
        z = z[None, :, :]
    mask = np.asarray(fg_mask, dtype=np.float32)
    if mask.ndim == 2:
        mask = mask[None, :, :]
    fg = mask > 0.5

    disp = np.zeros_like(z, dtype=np.float32)
    valid = fg & np.isfinite(z) & (z > 0.0)
    disp[valid] = 1.0 / (z[valid] + 1e-3)

    if not np.any(valid):
        return np.full_like(z, -1.0, dtype=np.float32)

    fg_disp = disp[valid]
    q_lo = float(np.percentile(fg_disp, 1.0))
    q_hi = float(np.percentile(fg_disp, 99.0))
    if (q_hi - q_lo) < 1e-6:
        out = np.zeros_like(z, dtype=np.float32)
    else:
        out = np.clip(2.0 * (disp - q_lo) / (q_hi - q_lo + 1e-6) - 1.0, -1.0, 1.0)
    out[~fg] = -1.0
    return out.astype(np.float32)


def normalize_frame_np(
    albedo: np.ndarray,
    normal_cs: np.ndarray,
    depth: np.ndarray,
    direct_linear: np.ndarray,
    indirect_linear: np.ndarray,
    fg_mask: np.ndarray,
    s_hdr: float = DEFAULT_S_HDR,
    roughness: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Build normalized model tensors (CHW float32) + exposure_k per DATA_SPEC.md §2–§3."""
    mask = np.asarray(fg_mask, dtype=np.float32)
    if mask.ndim == 2:
        mask = mask[None, :, :]
    fg = mask > 0.5

    alb = 2.0 * np.clip(np.asarray(albedo, dtype=np.float32), 0.0, 1.0) - 1.0
    alb = np.where(fg, alb, -1.0).astype(np.float32)

    nrm = np.asarray(normal_cs, dtype=np.float32).copy()
    norm_len = np.linalg.norm(nrm, axis=0, keepdims=True)
    nrm = np.where(fg & (norm_len > 1e-6), nrm / np.maximum(norm_len, 1e-6), 0.0).astype(np.float32)

    disp = normalize_disparity_np(depth, mask)
    k = compute_exposure_k_np(direct_linear, mask)

    dir_log = log1p_compress_np(direct_linear, exposure_k=k, s_hdr=s_hdr)
    ind_log = log1p_compress_np(indirect_linear, exposure_k=k, s_hdr=s_hdr)

    out: Dict[str, np.ndarray] = {
        "albedo": alb,                  # [3, H, W] in [-1, 1]
        "normal_cs": nrm,               # [3, H, W] unit RH camera-space
        "disparity": disp,              # [1, H, W] in [-1, 1]
        "direct_log": dir_log,          # [3, H, W] log1p/S_hdr
        "indirect_log": ind_log,        # [3, H, W] log1p/S_hdr
        "direct_linear": np.maximum(np.asarray(direct_linear, dtype=np.float32), 0.0),
        "mask": (mask > 0.5).astype(np.uint8),  # [1, H, W] {0, 1}
        "exposure_k": np.array(k, dtype=np.float32),
    }
    if roughness is not None:
        r = np.asarray(roughness, dtype=np.float32)
        if r.ndim == 2:
            r = r[None, :, :]
        r_norm = np.where(fg, 2.0 * np.clip(r, 0.0, 1.0) - 1.0, 0.0).astype(np.float32)
        out["roughness"] = r_norm
    return out


def hflip_sample_np(sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Horizontal flip augmentation: flips W axis and negates normal_cs[0] (n_x)."""
    flipped: Dict[str, np.ndarray] = {}
    for k, v in sample.items():
        if v.ndim == 3:
            fv = np.flip(v, axis=-1).copy()
            if k == "normal_cs":
                fv[0] = -fv[0]
            flipped[k] = fv
        else:
            flipped[k] = v.copy()
    return flipped


def qc_frame_np(
    albedo: np.ndarray,
    normal_cs: np.ndarray,
    depth: np.ndarray,
    direct_linear: np.ndarray,
    indirect_linear: np.ndarray,
    final_linear: np.ndarray,
    fg_mask: np.ndarray,
    environment: Optional[np.ndarray] = None,
    s_hdr: float = DEFAULT_S_HDR,
) -> Tuple[bool, Dict[str, float]]:
    """Run blocking linear-float QC gates per DATA_SPEC.md §7."""
    metrics: Dict[str, float] = {}
    arrays = [albedo, normal_cs, depth, direct_linear, indirect_linear, final_linear]
    non_finite = int(sum(int((~np.isfinite(a)).sum()) for a in arrays))
    metrics["non_finite"] = float(non_finite)

    mask = np.asarray(fg_mask, dtype=np.float32)
    if mask.ndim == 3:
        mask = mask[0]
    fg = mask > 0.5
    coverage = float(fg.mean())
    metrics["fg_coverage"] = coverage

    # Composite energy identity: |F - (L_dir + L_ind + Env)| / max(mean(F), 1e-6)
    recon = np.asarray(direct_linear, dtype=np.float32) + np.asarray(indirect_linear, dtype=np.float32)
    if environment is not None:
        recon = recon + np.asarray(environment, dtype=np.float32)
    f32 = np.asarray(final_linear, dtype=np.float32)
    denom = max(float(np.mean(np.abs(f32))), 1e-6)
    energy_rel_err = float(np.mean(np.abs(f32 - recon)) / denom)
    metrics["energy_rel_err"] = energy_rel_err

    # Normal unit length & camera-facing check on foreground
    if np.any(fg):
        n_fg = np.asarray(normal_cs, dtype=np.float32)[:, fg]  # [3, N_fg]
        n_len = np.linalg.norm(n_fg, axis=0)
        bad_norm_frac = float(np.mean(np.abs(n_len - 1.0) > 0.1))
        med_nz = float(np.median(n_fg[2]))
        alb_min = float(np.min(albedo[:, fg]))
        alb_max = float(np.max(albedo[:, fg]))
    else:
        bad_norm_frac, med_nz, alb_min, alb_max = 1.0, -1.0, -1.0, 2.0

    metrics["bad_norm_frac"] = bad_norm_frac
    metrics["med_nz"] = med_nz
    metrics["albedo_min"] = alb_min
    metrics["albedo_max"] = alb_max

    # Post-pack fp16 round-trip relative MAE on indirect
    k = compute_exposure_k_np(direct_linear, mask)
    ind_log_fp16 = log1p_compress_np(indirect_linear, k, s_hdr).astype(np.float16)
    ind_rt = expm1_decompress_np(ind_log_fp16.astype(np.float32), k, s_hdr)
    ind_pos = np.maximum(np.asarray(indirect_linear, dtype=np.float32), 0.0)
    rt_rel_mae = float(np.mean(np.abs(ind_rt - ind_pos)) / max(float(np.mean(ind_pos)), 1e-6))
    metrics["fp16_rt_rel_mae"] = rt_rel_mae

    passed = (
        non_finite == 0
        and 0.15 <= coverage <= 1.0
        and energy_rel_err < 0.05
        and bad_norm_frac < 0.03
        and med_nz > 0.0
        and alb_min >= -0.005
        and alb_max <= 1.005
        and rt_rel_mae < 0.01
    )
    return passed, metrics
