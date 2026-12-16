"""Publication-grade visualization & float-domain evaluation utilities for HiT-NeuralGI.

Produces paper-ready 6-panel comparison grids (zero third-party image libs required):
  Col 1: Direct Lighting (ACES+sRGB)
  Col 2: GT Indirect x2 (ACES+sRGB)
  Col 3: Pred Indirect x2 (ACES+sRGB)
  Col 4: Final Beauty = Direct + Pred Indirect (ACES+sRGB)
  Col 5: Super-Patch Grouping (mean predicted/albedo color per group + crisp boundaries — Hero Fig #1)
  Col 6: Token Density / Merge-Rate Heatmap (plasma colormap: dark = merged large planar patches,
         bright = unmerged high-detail edges/corners — Hero Fig #1b)

Also computes exact linear/log HDR + ACES-tonemapped metrics (Log-RMSE, HDR-PSNR, PSNR, SSIM).
"""

from __future__ import annotations

import os
import struct
import zlib
from typing import Dict, Sequence, Tuple

import numpy as np
import torch

from train.losses import ssim as torch_ssim
from train.tonemap import composite_beauty, expm1_decompress, tonemap_srgb


def save_rgb_png(rgb_u8: np.ndarray, path: str) -> None:
    """Write [H, W, 3] uint8 RGB image as PNG using only Python stdlib."""
    h, w, c = rgb_u8.shape
    assert c == 3 and rgb_u8.dtype == np.uint8
    raw = b"".join(b"\x00" + rgb_u8[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def _plasma_lut(v: np.ndarray) -> np.ndarray:
    """Map scalar [H, W] in [0, 1] to plasma-like RGB uint8 [H, W, 3]."""
    t = np.clip(v, 0.0, 1.0)
    # 5-stop perceptual plasma ramp: deep indigo -> purple -> magenta -> orange -> bright yellow
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [13, 8, 135],
            [126, 3, 168],
            [204, 71, 120],
            [248, 149, 64],
            [240, 249, 33],
        ],
        dtype=np.float32,
    )
    out = np.zeros((*t.shape, 3), dtype=np.float32)
    for ch in range(3):
        out[..., ch] = np.interp(t, stops, colors[:, ch])
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _build_group_and_density_u8(
    group_ids: np.ndarray,
    patch_area: np.ndarray,
    base_rgb_u8: np.ndarray,
    patch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build Super-Patch Grouping image and Plasma Token Density heatmap from `[gh, gw]` grids."""
    h, w, _ = base_rgb_u8.shape
    gh, gw = group_ids.shape
    density_grid = np.clip(1.0 / np.maximum(patch_area, 1.0), 0.0, 1.0)
    density_norm = np.clip((density_grid - 0.20) / 0.80, 0.0, 1.0)

    density_up = np.repeat(np.repeat(density_norm, patch_size, axis=0), patch_size, axis=1)[:h, :w]
    density_u8 = _plasma_lut(density_up)

    patch_rgb = base_rgb_u8.astype(np.float32).reshape(gh, patch_size, gw, patch_size, 3).mean(axis=(1, 3))
    super_grid = np.zeros_like(patch_rgb)
    for gid in np.unique(group_ids):
        m = (group_ids == gid)
        super_grid[m] = patch_rgb[m].mean(axis=0)
    super_u8 = np.repeat(
        np.repeat(np.clip(super_grid + 0.5, 0, 255).astype(np.uint8), patch_size, axis=0),
        patch_size,
        axis=1,
    )[:h, :w]

    gid_up = np.repeat(np.repeat(group_ids, patch_size, axis=0), patch_size, axis=1)[:h, :w]
    edge = np.zeros((h, w), dtype=bool)
    edge[:, :-1] |= (gid_up[:, :-1] != gid_up[:, 1:])
    edge[:-1, :] |= (gid_up[:-1, :] != gid_up[1:, :])
    super_u8[edge] = (super_u8[edge].astype(np.float32) * 0.25).astype(np.uint8)
    return super_u8, density_u8


def render_superpatch_and_density(
    a_raw: torch.Tensor,
    base_rgb_u8: np.ndarray,
    patch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build Hero Figure #1 visualizations from global router assignment A_raw [M, N]."""
    h, w, _ = base_rgb_u8.shape
    gh, gw = h // patch_size, w // patch_size
    a_np = a_raw.detach().float().cpu().numpy()  # [M, N]
    group_ids = a_np.argmax(axis=0).reshape(gh, gw)  # [gh, gw]
    group_areas = a_np.sum(axis=1)  # [M]
    patch_area = group_areas[group_ids]  # [gh, gw]
    return _build_group_and_density_u8(group_ids, patch_area, base_rgb_u8, patch_size)


def render_local_superpatch_and_density(
    local_ungroup: torch.Tensor,
    base_rgb_u8: np.ndarray,
    patch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build Hero Figure #1 visualizations from Exp-4 `local_ungroup` [T, 2, 4]."""
    h, w, _ = base_rgb_u8.shape
    gh, gw = h // patch_size, w // patch_size
    th, tw = gh // 2, gw // 2
    w_tile = local_ungroup.detach().float().cpu().numpy().reshape(th, tw, 2, 4)
    slot_local = w_tile.argmax(axis=2)  # [th, tw, 4]
    slot_areas = w_tile.sum(axis=-1)    # [th, tw, 2]
    area_local = np.take_along_axis(slot_areas, slot_local, axis=-1)  # [th, tw, 4]

    tile_ids = np.arange(th * tw, dtype=np.int64).reshape(th, tw, 1, 1)
    group_ids = (tile_ids * 2 + slot_local.reshape(th, tw, 2, 2)).transpose(0, 2, 1, 3).reshape(gh, gw)
    patch_area = area_local.reshape(th, tw, 2, 2).transpose(0, 2, 1, 3).reshape(gh, gw)
    return _build_group_and_density_u8(group_ids, patch_area, base_rgb_u8, patch_size)


@torch.no_grad()
def compute_eval_metrics(
    pred_ind_log: torch.Tensor,
    gt_ind_log: torch.Tensor,
    direct_linear: torch.Tensor,
    fg_mask: torch.Tensor,
    exposure_k: torch.Tensor,
    s_hdr: float = 4.0,
) -> Dict[str, float]:
    """Compute float-domain metrics per ARCHITECTURE.md §7.3 (Log-RMSE, HDR-PSNR, Tonemapped PSNR/SSIM)."""
    p_log = pred_ind_log.float()
    g_log = gt_ind_log.float()
    fg = fg_mask.float()
    denom = fg.sum().clamp_min(1.0) * 3.0

    log_mse = (((p_log - g_log) ** 2) * fg).sum() / denom
    log_rmse = float(torch.sqrt(log_mse.clamp_min(1e-12)).item())

    p_lin = expm1_decompress(p_log, exposure_k=exposure_k, s_hdr=s_hdr)
    g_lin = expm1_decompress(g_log, exposure_k=exposure_k, s_hdr=s_hdr)

    # HDR-PSNR normalized by 99th-percentile GT indirect range
    gt_peak = float(torch.quantile(g_lin.reshape(-1), 0.99).clamp_min(1.0).item())
    lin_mse = float(((((p_lin - g_lin) ** 2) * fg).sum() / denom).clamp_min(1e-12).item())
    hdr_psnr = float(10.0 * np.log10((gt_peak ** 2) / lin_mse))

    f_pred = tonemap_srgb(composite_beauty(direct_linear.float(), p_lin, fg))
    f_gt = tonemap_srgb(composite_beauty(direct_linear.float(), g_lin, fg))
    tm_mse = float(((f_pred - f_gt) ** 2).mean().clamp_min(1e-12).item())
    tm_psnr = float(10.0 * np.log10(1.0 / tm_mse))
    tm_ssim = float(torch_ssim(f_pred, f_gt).item())

    return {
        "log_rmse": log_rmse,
        "hdr_psnr": hdr_psnr,
        "psnr": tm_psnr,
        "ssim": tm_ssim,
    }


@torch.no_grad()
def render_six_panel(
    model,
    dataset,
    device: torch.device,
    indices: Sequence[int] = (0, 1, 2, 3),
    s_hdr: float = 4.0,
) -> np.ndarray:
    """Render 6-panel publication grid:
    [Direct | GT Indirect x2 | Pred Indirect x2 | Final Beauty | Super-Patch Groups | Token Density]
    """
    was_training = model.training
    model.eval()
    rows = []
    for idx in indices:
        if idx >= len(dataset):
            continue
        item = dataset[idx]
        x = item["x"].unsqueeze(0).to(device)
        k = item["exposure_k"].unsqueeze(0).to(device)
        fg = item["fg_mask"].unsqueeze(0).to(device)
        d_lin = item["direct_linear"].unsqueeze(0).to(device)
        gt_ind_log = item["target_indirect_log"].unsqueeze(0).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x)

        pred_ind_lin = expm1_decompress(out["pred_indirect_log"], exposure_k=k, s_hdr=s_hdr)
        gt_ind_lin = expm1_decompress(gt_ind_log, exposure_k=k, s_hdr=s_hdr)
        beauty_pred = composite_beauty(d_lin, pred_ind_lin, fg)

        def to_u8(t: torch.Tensor) -> np.ndarray:
            img = tonemap_srgb(t)[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
            return (img * 255.0 + 0.5).astype(np.uint8)

        p_direct = to_u8(d_lin)
        p_gt_ind = to_u8(gt_ind_lin * 2.0)
        p_pr_ind = to_u8(pred_ind_lin * 2.0)
        p_beauty = to_u8(beauty_pred)

        if out["A_raw"] is not None:
            p_super, p_dens = render_superpatch_and_density(
                out["A_raw"][0], p_beauty, patch_size=model.config.patch_size
            )
        elif out.get("local_ungroup") is not None:
            p_super, p_dens = render_local_superpatch_and_density(
                out["local_ungroup"][0], p_beauty, patch_size=model.config.patch_size
            )
        else:
            p_super = p_beauty.copy()
            p_dens = np.full_like(p_beauty, 240)  # 100% uniform dense tokens

        rows.append(np.concatenate([p_direct, p_gt_ind, p_pr_ind, p_beauty, p_super, p_dens], axis=1))
    if was_training:
        model.train()
    return np.concatenate(rows, axis=0)
