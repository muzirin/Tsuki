"""V2 14-channel physical normalization, indirect_full/SH9/roughness QC, and motion_uv utilities."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .normalize import (
    DEFAULT_S_HDR,
    compute_exposure_k_np,
    log1p_compress_np,
    normalize_disparity_np,
    qc_frame_np,
)


def qc_frame_v2_np(
    albedo: np.ndarray,
    normal_cs: np.ndarray,
    depth: np.ndarray,
    direct_linear: np.ndarray,
    indirect_full: np.ndarray,
    final_linear: np.ndarray,
    fg_mask: np.ndarray,
    roughness: np.ndarray,
    env_hint_linear: np.ndarray,
    environment: Optional[np.ndarray] = None,
    motion_uv: Optional[np.ndarray] = None,
    s_hdr: float = DEFAULT_S_HDR,
) -> Tuple[bool, Dict[str, float]]:
    """Run blocking linear-float QC gates for HiT-NeuralGI v2 raw frames."""
    passed_core, metrics = qc_frame_np(
        albedo=albedo,
        normal_cs=normal_cs,
        depth=depth,
        direct_linear=direct_linear,
        indirect_linear=indirect_full,
        final_linear=final_linear,
        fg_mask=fg_mask,
        environment=environment,
        s_hdr=s_hdr,
    )

    extra_arrays = [roughness, env_hint_linear]
    if motion_uv is not None:
        extra_arrays.append(motion_uv)
    extra_non_finite = int(sum(int((~np.isfinite(a)).sum()) for a in extra_arrays))
    metrics["extra_non_finite"] = float(extra_non_finite)

    r32 = np.asarray(roughness, dtype=np.float32)
    env32 = np.asarray(env_hint_linear, dtype=np.float32)
    metrics["roughness_min"] = float(np.min(r32))
    metrics["roughness_max"] = float(np.max(r32))
    metrics["roughness_std"] = float(np.std(r32))
    metrics["env_hint_min"] = float(np.min(env32))
    metrics["env_hint_mean"] = float(np.mean(env32))

    passed = (
        passed_core
        and extra_non_finite == 0
        and metrics["roughness_min"] >= -0.01
        and metrics["roughness_max"] <= 1.01
        and metrics["env_hint_min"] >= -0.001
    )
    return passed, metrics


def normalize_frame_v2_np(
    albedo: np.ndarray,
    normal_cs: np.ndarray,
    depth: np.ndarray,
    direct_linear: np.ndarray,
    indirect_full: np.ndarray,
    indirect_diffuse: np.ndarray,
    roughness: np.ndarray,
    env_hint_linear: np.ndarray,
    fg_mask: np.ndarray,
    motion_uv: Optional[np.ndarray] = None,
    exposure_k_override: Optional[float] = None,
    s_hdr: float = DEFAULT_S_HDR,
) -> Dict[str, np.ndarray]:
    """Build normalized 14-ch v2 tensors (CHW float32) with optional shared clip exposure."""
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
    k = (
        float(exposure_k_override)
        if exposure_k_override is not None
        else compute_exposure_k_np(direct_linear, mask)
    )

    dir_pos = np.maximum(np.asarray(direct_linear, dtype=np.float32), 0.0)
    ind_full_pos = np.maximum(np.asarray(indirect_full, dtype=np.float32), 0.0)
    ind_diff_pos = np.maximum(np.asarray(indirect_diffuse, dtype=np.float32), 0.0)
    env_pos = np.maximum(np.asarray(env_hint_linear, dtype=np.float32), 0.0)
    env_pos = np.where(fg, env_pos, 0.0).astype(np.float32)

    dir_log = log1p_compress_np(dir_pos, exposure_k=k, s_hdr=s_hdr)
    ind_full_log = log1p_compress_np(ind_full_pos, exposure_k=k, s_hdr=s_hdr)
    ind_diff_log = log1p_compress_np(ind_diff_pos, exposure_k=k, s_hdr=s_hdr)
    env_hint_log = log1p_compress_np(env_pos, exposure_k=k, s_hdr=s_hdr)

    r = np.asarray(roughness, dtype=np.float32)
    if r.ndim == 2:
        r = r[None, :, :]
    r_norm = np.where(fg, 2.0 * np.clip(r, 0.0, 1.0) - 1.0, 0.0).astype(np.float32)

    mv = (
        np.asarray(motion_uv, dtype=np.float32)
        if motion_uv is not None
        else np.zeros((2, alb.shape[1], alb.shape[2]), dtype=np.float32)
    )

    return {
        "albedo": alb,                          # [3, H, W] in [-1, 1]
        "normal_cs": nrm,                       # [3, H, W] unit RH camera-space
        "disparity": disp,                      # [1, H, W] in [-1, 1]
        "direct_log": dir_log,                  # [3, H, W] log1p/S_hdr
        "roughness": r_norm,                    # [1, H, W] in [-1, 1]
        "env_hint_log": env_hint_log,           # [3, H, W] SH9 env irradiance log1p/S_hdr
        "env_hint_linear": env_pos,             # [3, H, W] linear for joint tint aug
        "indirect_full_log": ind_full_log,      # [3, H, W] log1p/S_hdr
        "indirect_diffuse_log": ind_diff_log,   # [3, H, W] log1p/S_hdr
        "direct_linear": dir_pos,               # [3, H, W] linear
        "motion_uv": mv,                        # [2, H, W] normalized [-1, 1] warp offset
        "mask": (mask > 0.5).astype(np.uint8),  # [1, H, W] {0, 1}
        "exposure_k": np.array(k, dtype=np.float32),
    }
