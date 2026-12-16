"""HiT-NeuralGI v2 Blind Evaluation & Visual Audit Suite (V2-2C).

Evaluates Phase-1 `v2-Base` (8L Keyframe) and Phase-2 `v2-Temporal` (8L Keyframe vs
2L Deep-Skip Delta, BF16 vs pure FP16) across unseen `val_breakfast_bright` and
`test_sponza` single-frame & 4-frame clip splits.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import lpips
import numpy as np
import torch
from torch.utils.data import DataLoader

from model.v2 import HiTNeuralGIV2, HiTNeuralGIV2Config, warp_feature_map
from train.losses import ssim as torch_ssim
from train.tonemap import composite_beauty, expm1_decompress, tonemap_srgb
from train.train_v2 import V2ShardDataset, _resolve_v2_shards
from train.vis import render_superpatch_and_density, save_rgb_png


def _load_v2_ckpt(
    ckpt_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[HiTNeuralGIV2, HiTNeuralGIV2Config, int]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = HiTNeuralGIV2Config.from_dict(ck["config"])
    model = HiTNeuralGIV2(cfg).to(device=device, dtype=dtype).eval()
    model.load_state_dict(ck["model"], strict=True)
    return model, cfg, int(ck.get("step", -1))


def _compute_gt_peak(ds: V2ShardDataset, is_clip: bool) -> float:
    peaks: List[float] = []
    for i in range(len(ds)):
        it = ds[i]
        t_log = it["target_indirect_log"]
        k = it["exposure_k"]
        if is_clip:
            t_log = t_log[0]
        i_lin = expm1_decompress(t_log.unsqueeze(0), exposure_k=k.unsqueeze(0), s_hdr=ds.s_hdr)
        peaks.append(float(torch.quantile(i_lin.reshape(-1), 0.99).item()))
    return max(float(np.median(peaks)) if peaks else 1.0, 1.0)


def _slot_utilization(a_raw: torch.Tensor) -> Tuple[float, float]:
    """Return `(active_slots_hard, active_slots_1pct)` averaged over batch."""
    bsz, m_cap, n_tok = a_raw.shape
    a_np = a_raw.detach().float().cpu().numpy()
    hard_cnts = []
    soft_1pct_cnts = []
    thresh = 0.01 * float(n_tok) / max(float(m_cap), 1.0)
    for b in range(bsz):
        ab = a_np[b]
        hard_gid = ab.argmax(axis=0)
        counts = np.bincount(hard_gid, minlength=m_cap)
        hard_cnts.append(float((counts > 0).sum()))
        soft_areas = ab.sum(axis=1)
        soft_1pct_cnts.append(float((soft_areas > thresh).sum()))
    return float(np.mean(hard_cnts)), float(np.mean(soft_1pct_cnts))


@torch.no_grad()
def eval_single_split(
    model: HiTNeuralGIV2,
    ds: V2ShardDataset,
    gt_peak: float,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
    batch_size: int = 16,
    pure_fp16: bool = False,
    ref_preds: Optional[List[torch.Tensor]] = None,
) -> Tuple[Dict[str, float | bool], List[torch.Tensor]]:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    log_sq_sum = 0.0
    lin_sq_sum = 0.0
    tm_sq_sum = 0.0
    px_sum = 0.0
    ssim_sum = 0.0
    lpips_sum = 0.0
    hard_slot_sum = 0.0
    soft_slot_sum = 0.0
    total_samples = 0
    total_px = 0.0
    all_finite = True
    preds_out: List[torch.Tensor] = []

    mae_diff_sum = 0.0
    max_abs_diff = 0.0
    diff_elems = 0

    for b_idx, batch in enumerate(loader):
        x = batch["x"].to(device)
        gt_log = batch["target_indirect_log"].to(device).float()
        d_lin = batch["direct_linear"].to(device).float()
        fg = batch["fg_mask"].to(device).float()
        k = batch["exposure_k"].to(device).float()
        log_k = batch["log_exposure_k"].to(device)
        bsz = int(x.shape[0])

        if pure_fp16:
            out = model(x.half(), log_exposure_k=log_k.half(), force_keyframe=True)
        else:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x, log_exposure_k=log_k, force_keyframe=True)

        pred_log = out["pred_indirect_log"].float()
        if not bool(torch.isfinite(pred_log).all().item()):
            all_finite = False
        pred_cpu = pred_log.cpu()
        preds_out.append(pred_cpu)
        if ref_preds is not None and b_idx < len(ref_preds):
            d_abs = (pred_cpu - ref_preds[b_idx]).abs()
            mae_diff_sum += float(d_abs.sum().item())
            max_abs_diff = max(max_abs_diff, float(d_abs.max().item()))
            diff_elems += d_abs.numel()

        pred_lin = expm1_decompress(pred_log, exposure_k=k, s_hdr=ds.s_hdr)
        gt_lin = expm1_decompress(gt_log, exposure_k=k, s_hdr=ds.s_hdr)
        f_pred = tonemap_srgb(composite_beauty(d_lin, pred_lin, fg))
        f_gt = tonemap_srgb(composite_beauty(d_lin, gt_lin, fg))

        ssim_sum += float(torch_ssim(f_pred, f_gt).item()) * bsz
        lpips_sum += float(lpips_fn(f_pred * 2.0 - 1.0, f_gt * 2.0 - 1.0).mean().item()) * bsz
        h_s, s_s = _slot_utilization(out["A_raw"])
        hard_slot_sum += h_s * bsz
        soft_slot_sum += s_s * bsz

        m = (fg > 0.5).float()
        px_sum += float(m.sum().item())
        log_sq_sum += float((((pred_log - gt_log) ** 2) * m).sum().item())
        lin_sq_sum += float((((pred_lin - gt_lin) ** 2) * m).sum().item())
        tm_sq_sum += float(((f_pred - f_gt) ** 2).sum().item())
        total_px += float(f_pred.shape[0] * f_pred.shape[2] * f_pred.shape[3])
        total_samples += bsz

    denom_fg = max(px_sum, 1.0) * 3.0
    denom_all = max(total_px, 1.0) * 3.0
    res: Dict[str, float | bool] = {
        "psnr": round(float(10.0 * np.log10(1.0 / max(tm_sq_sum / denom_all, 1e-12))), 2),
        "hdr_psnr": round(float(10.0 * np.log10((gt_peak ** 2) / max(lin_sq_sum / denom_fg, 1e-12))), 2),
        "log_rmse": round(float(np.sqrt(max(log_sq_sum / denom_fg, 1e-12))), 5),
        "ssim": round(ssim_sum / max(total_samples, 1), 4),
        "lpips": round(lpips_sum / max(total_samples, 1), 4),
        "active_slots": round(hard_slot_sum / max(total_samples, 1), 1),
        "active_slots_soft": round(soft_slot_sum / max(total_samples, 1), 1),
        "finite": all_finite,
    }
    if ref_preds is not None and diff_elems > 0:
        res["fp16_vs_bf16_mae"] = round(mae_diff_sum / float(diff_elems), 6)
        res["fp16_vs_bf16_max_abs_diff"] = round(max_abs_diff, 5)
    return res, preds_out


@torch.no_grad()
def eval_clip_split(
    model: HiTNeuralGIV2,
    ds: V2ShardDataset,
    gt_peak: float,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
    batch_size: int = 8,
    use_delta_cache: bool = True,
    pure_fp16: bool = False,
    ref_preds: Optional[List[torch.Tensor]] = None,
) -> Tuple[Dict[str, float | bool], List[torch.Tensor]]:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    log_sq_sum = 0.0
    lin_sq_sum = 0.0
    tm_sq_sum = 0.0
    px_sum = 0.0
    ssim_sum = 0.0
    lpips_sum = 0.0
    hard_slot_sum = 0.0
    soft_slot_sum = 0.0
    temp_l1_sum = 0.0
    dirty_sum = 0.0
    n_frames = 0
    n_temp = 0
    n_delta = 0
    total_px = 0.0
    all_finite = True
    preds_out: List[torch.Tensor] = []

    mae_diff_sum = 0.0
    max_abs_diff = 0.0
    diff_elems = 0

    for b_idx, batch in enumerate(loader):
        x = batch["x"].to(device)
        gt_log = batch["target_indirect_log"].to(device).float()
        d_lin = batch["direct_linear"].to(device).float()
        fg = batch["fg_mask"].to(device).float()
        mv = batch["motion_uv"].to(device).float()
        k = batch["exposure_k"].to(device).float()
        log_k = batch["log_exposure_k"].to(device)

        bsz, clip_len = int(x.shape[0]), int(x.shape[1])
        state = None
        prev_pred = None
        clip_preds = []

        for t in range(clip_len):
            force_kf = (t == 0) or (not use_delta_cache)
            if pure_fp16:
                out = model(
                    x[:, t].half(),
                    cache_state=None if force_kf else state,
                    motion_uv=mv[:, t],
                    log_exposure_k=log_k.half(),
                    force_keyframe=force_kf,
                )
            else:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(
                        x[:, t],
                        cache_state=None if force_kf else state,
                        motion_uv=mv[:, t],
                        log_exposure_k=log_k,
                        force_keyframe=force_kf,
                    )

            state = out["next_cache_state"]
            pred_log = out["pred_indirect_log"].float()
            if not bool(torch.isfinite(pred_log).all().item()):
                all_finite = False
            clip_preds.append(pred_log.cpu())

            pred_lin = expm1_decompress(pred_log, exposure_k=k, s_hdr=ds.s_hdr)
            gt_lin = expm1_decompress(gt_log[:, t], exposure_k=k, s_hdr=ds.s_hdr)
            f_pred = tonemap_srgb(composite_beauty(d_lin[:, t], pred_lin, fg[:, t]))
            f_gt = tonemap_srgb(composite_beauty(d_lin[:, t], gt_lin, fg[:, t]))

            ssim_sum += float(torch_ssim(f_pred, f_gt).item()) * bsz
            lpips_sum += float(lpips_fn(f_pred * 2.0 - 1.0, f_gt * 2.0 - 1.0).mean().item()) * bsz
            h_s, s_s = _slot_utilization(out["A_raw"])
            hard_slot_sum += h_s * bsz
            soft_slot_sum += s_s * bsz

            m = (fg[:, t] > 0.5).float()
            px_sum += float(m.sum().item())
            log_sq_sum += float((((pred_log - gt_log[:, t]) ** 2) * m).sum().item())
            lin_sq_sum += float((((pred_lin - gt_lin) ** 2) * m).sum().item())
            tm_sq_sum += float(((f_pred - f_gt) ** 2).sum().item())
            total_px += float(f_pred.shape[0] * f_pred.shape[2] * f_pred.shape[3])
            n_frames += bsz

            if t > 0:
                dirty_sum += float(out["dirty_ratio"].float().mean().item()) * bsz
                n_delta += bsz
                if prev_pred is not None:
                    p_w, oob = warp_feature_map(prev_pred, mv[:, t], mode="bilinear")
                    g_w, _ = warp_feature_map(gt_log[:, t - 1], mv[:, t], mode="bilinear")
                    valid = (fg[:, t] > 0.5) & (oob < 0.5)
                    tl1 = (torch.abs((pred_log - p_w) - (gt_log[:, t] - g_w)) * valid).sum()
                    tl1 = tl1 / (valid.sum().clamp_min(1.0) * 3.0)
                    temp_l1_sum += float(tl1.item()) * bsz
                    n_temp += bsz

            prev_pred = pred_log

        stacked_preds = torch.stack(clip_preds, dim=1)
        preds_out.append(stacked_preds)
        if ref_preds is not None and b_idx < len(ref_preds):
            d_abs = (stacked_preds - ref_preds[b_idx]).abs()
            mae_diff_sum += float(d_abs.sum().item())
            max_abs_diff = max(max_abs_diff, float(d_abs.max().item()))
            diff_elems += d_abs.numel()

    denom_fg = max(px_sum, 1.0) * 3.0
    denom_all = max(total_px, 1.0) * 3.0
    res: Dict[str, float | bool] = {
        "psnr": round(float(10.0 * np.log10(1.0 / max(tm_sq_sum / denom_all, 1e-12))), 2),
        "hdr_psnr": round(float(10.0 * np.log10((gt_peak ** 2) / max(lin_sq_sum / denom_fg, 1e-12))), 2),
        "log_rmse": round(float(np.sqrt(max(log_sq_sum / denom_fg, 1e-12))), 5),
        "ssim": round(ssim_sum / max(n_frames, 1), 4),
        "lpips": round(lpips_sum / max(n_frames, 1), 4),
        "temp_l1": round(temp_l1_sum / max(n_temp, 1), 5),
        "active_slots": round(hard_slot_sum / max(n_frames, 1), 1),
        "active_slots_soft": round(soft_slot_sum / max(n_frames, 1), 1),
        "dirty_ratio": round(dirty_sum / max(n_delta, 1), 4) if use_delta_cache else 1.0,
        "finite": all_finite,
    }
    if ref_preds is not None and diff_elems > 0:
        res["fp16_vs_bf16_mae"] = round(mae_diff_sum / float(diff_elems), 6)
        res["fp16_vs_bf16_max_abs_diff"] = round(max_abs_diff, 5)
    return res, preds_out


def _to_u8(t: torch.Tensor) -> np.ndarray:
    return (tonemap_srgb(t)[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


@torch.no_grad()
def save_six_panel_grid(
    model: HiTNeuralGIV2,
    ds: V2ShardDataset,
    device: torch.device,
    out_path: str,
    indices: Tuple[int, ...],
) -> None:
    rows = []
    for idx in indices:
        if idx >= len(ds):
            continue
        it = ds[idx]
        x = it["x"].unsqueeze(0).to(device)
        gt = it["target_indirect_log"].unsqueeze(0).to(device).float()
        d_lin = it["direct_linear"].unsqueeze(0).to(device).float()
        fg = it["fg_mask"].unsqueeze(0).to(device).float()
        k = it["exposure_k"].unsqueeze(0).to(device).float()
        log_k = it["log_exposure_k"].unsqueeze(0).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x, log_exposure_k=log_k, force_keyframe=True)
        p_lin = expm1_decompress(out["pred_indirect_log"], exposure_k=k, s_hdr=ds.s_hdr)
        g_lin = expm1_decompress(gt, exposure_k=k, s_hdr=ds.s_hdr)
        beauty = composite_beauty(d_lin, p_lin, fg)
        p_bty = _to_u8(beauty)
        p_sup, p_den = render_superpatch_and_density(out["A_raw"][0], p_bty, patch_size=model.config.patch_size)
        rows.append(np.concatenate([_to_u8(d_lin), _to_u8(g_lin * 2.0), _to_u8(p_lin * 2.0), p_bty, p_sup, p_den], axis=1))
    save_rgb_png(np.concatenate(rows, axis=0), out_path)


@torch.no_grad()
def save_temporal_kf_vs_delta_grid(
    model: HiTNeuralGIV2,
    ds: V2ShardDataset,
    device: torch.device,
    out_path: str,
    clip_indices: Tuple[int, ...] = (0, 20),
) -> None:
    """Save 2 clips x 4 frames grid: GT Beauty | v2-KF(8L) | v2-Delta(2L) | 5x AbsDiff."""
    rows = []
    for cidx in clip_indices:
        if cidx >= len(ds):
            continue
        it = ds[cidx]
        x = it["x"].unsqueeze(0).to(device)
        gt = it["target_indirect_log"].unsqueeze(0).to(device).float()
        d_lin = it["direct_linear"].unsqueeze(0).to(device).float()
        fg = it["fg_mask"].unsqueeze(0).to(device).float()
        mv = it["motion_uv"].unsqueeze(0).to(device).float()
        k = it["exposure_k"].unsqueeze(0).to(device).float()
        log_k = it["log_exposure_k"].unsqueeze(0).to(device)

        state = None
        clip_len = int(x.shape[1])
        for t in range(clip_len):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out_kf = model(x[:, t], log_exposure_k=log_k, force_keyframe=True)
                out_dl = model(
                    x[:, t],
                    cache_state=None if t == 0 else state,
                    motion_uv=mv[:, t],
                    log_exposure_k=log_k,
                    force_keyframe=(t == 0),
                )
            state = out_dl["next_cache_state"]

            g_lin = expm1_decompress(gt[:, t], exposure_k=k, s_hdr=ds.s_hdr)
            kf_lin = expm1_decompress(out_kf["pred_indirect_log"], exposure_k=k, s_hdr=ds.s_hdr)
            dl_lin = expm1_decompress(out_dl["pred_indirect_log"], exposure_k=k, s_hdr=ds.s_hdr)

            tm_gt = tonemap_srgb(composite_beauty(d_lin[:, t], g_lin, fg[:, t]))
            tm_kf = tonemap_srgb(composite_beauty(d_lin[:, t], kf_lin, fg[:, t]))
            tm_dl = tonemap_srgb(composite_beauty(d_lin[:, t], dl_lin, fg[:, t]))
            diff5 = (tm_dl - tm_kf).abs() * 5.0

            def _tm_u8(t_srgb: torch.Tensor) -> np.ndarray:
                return (t_srgb[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)

            rows.append(np.concatenate([_tm_u8(tm_gt), _tm_u8(tm_kf), _tm_u8(tm_dl), _tm_u8(diff5)], axis=1))
    save_rgb_png(np.concatenate(rows, axis=0), out_path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--phase1-ckpt", default="runs/v2_phase1_base/ckpt_best.pt")
    p.add_argument("--phase2-best-ckpt", default="runs/v2_phase2_temporal/ckpt_best.pt")
    p.add_argument("--phase2-last-ckpt", default="runs/v2_phase2_temporal/ckpt_latest.pt")
    p.add_argument("--single-val", default="shards/v3_single/val")
    p.add_argument("--single-test", default="shards/v3_single/test")
    p.add_argument("--clips-val", default="shards/v3_clips/val")
    p.add_argument("--clips-test", default="shards/v3_clips/test")
    p.add_argument("--out-dir", default="data/v2_eval")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    ds_s_val = V2ShardDataset(_resolve_v2_shards(args.single_val), augment=False)
    ds_s_test = V2ShardDataset(_resolve_v2_shards(args.single_test), augment=False)
    ds_c_val = V2ShardDataset(_resolve_v2_shards(args.clips_val), augment=False)
    ds_c_test = V2ShardDataset(_resolve_v2_shards(args.clips_test), augment=False)

    peak_s_val = _compute_gt_peak(ds_s_val, is_clip=False)
    peak_s_test = _compute_gt_peak(ds_s_test, is_clip=False)
    peak_c_val = _compute_gt_peak(ds_c_val, is_clip=True)
    peak_c_test = _compute_gt_peak(ds_c_test, is_clip=True)

    m_p1, cfg_p1, step_p1 = _load_v2_ckpt(args.phase1_ckpt, device, torch.float32)
    m_p2b, cfg_p2b, step_p2b = _load_v2_ckpt(args.phase2_best_ckpt, device, torch.float32)
    m_p2b_fp16, _, _ = _load_v2_ckpt(args.phase2_best_ckpt, device, torch.float16)
    m_p2l, _, step_p2l = _load_v2_ckpt(args.phase2_last_ckpt, device, torch.float32)

    report = {
        "checkpoints": {
            "phase1_best": {"path": args.phase1_ckpt, "step": step_p1, "config": cfg_p1.name},
            "phase2_best": {"path": args.phase2_best_ckpt, "step": step_p2b, "config": cfg_p2b.name},
            "phase2_last": {"path": args.phase2_last_ckpt, "step": step_p2l},
        },
        "single_splits": {},
        "clip_splits": {},
    }

    for split_name, ds, pk in [("val_breakfast_bright", ds_s_val, peak_s_val), ("test_sponza", ds_s_test, peak_s_test)]:
        r_p1, _ = eval_single_split(m_p1, ds, pk, device, lpips_fn, args.batch_size, pure_fp16=False)
        r_p2_kf, ref_kf = eval_single_split(m_p2b, ds, pk, device, lpips_fn, args.batch_size, pure_fp16=False)
        r_p2_fp16, _ = eval_single_split(m_p2b_fp16, ds, pk, device, lpips_fn, args.batch_size, pure_fp16=True, ref_preds=ref_kf)
        report["single_splits"][split_name] = {
            "num_frames": len(ds),
            "gt_peak_p99": round(pk, 4),
            "v2_phase1_base_best": r_p1,
            "v2_phase2_temporal_best_kf": r_p2_kf,
            "v2_phase2_temporal_best_kf_fp16": r_p2_fp16,
        }
        print(f"[eval_v2] single/{split_name}: P1={r_p1['psnr']}dB | P2_KF={r_p2_kf['psnr']}dB | FP16={r_p2_fp16['psnr']}dB finite={r_p2_fp16['finite']}")

    for split_name, ds, pk in [("val_breakfast_bright_clips", ds_c_val, peak_c_val), ("test_sponza_clips", ds_c_test, peak_c_test)]:
        r_p1_kf, _ = eval_clip_split(m_p1, ds, pk, device, lpips_fn, max(1, args.batch_size // 2), use_delta_cache=False)
        r_p2_kf, _ = eval_clip_split(m_p2b, ds, pk, device, lpips_fn, max(1, args.batch_size // 2), use_delta_cache=False)
        r_p2_dl, ref_dl = eval_clip_split(m_p2b, ds, pk, device, lpips_fn, max(1, args.batch_size // 2), use_delta_cache=True)
        r_p2_dl_fp16, _ = eval_clip_split(m_p2b_fp16, ds, pk, device, lpips_fn, max(1, args.batch_size // 2), use_delta_cache=True, pure_fp16=True, ref_preds=ref_dl)
        r_p2_last, _ = eval_clip_split(m_p2l, ds, pk, device, lpips_fn, max(1, args.batch_size // 2), use_delta_cache=True)
        report["clip_splits"][split_name] = {
            "num_clips": len(ds),
            "gt_peak_p99": round(pk, 4),
            "v2_phase1_base_best_kf_all": r_p1_kf,
            "v2_phase2_temporal_best_kf_all": r_p2_kf,
            "v2_phase2_temporal_best_delta_bf16": r_p2_dl,
            "v2_phase2_temporal_best_delta_fp16": r_p2_dl_fp16,
            "v2_phase2_temporal_last_delta_bf16": r_p2_last,
        }
        print(
            f"[eval_v2] clips/{split_name}: P1_KF={r_p1_kf['psnr']}dB (temp={r_p1_kf['temp_l1']}) | "
            f"P2_KF={r_p2_kf['psnr']}dB (temp={r_p2_kf['temp_l1']}) | "
            f"P2_Delta={r_p2_dl['psnr']}dB (temp={r_p2_dl['temp_l1']}, dirty={r_p2_dl['dirty_ratio']}) | "
            f"FP16={r_p2_dl_fp16['psnr']}dB finite={r_p2_dl_fp16['finite']}"
        )

    grids_dir = os.path.join(args.out_dir, "grids")
    os.makedirs(grids_dir, exist_ok=True)
    save_six_panel_grid(m_p1, ds_s_test, device, os.path.join(grids_dir, "sponza_v2_base_6panel.png"), (0, 60, 140, 220))
    save_six_panel_grid(m_p2b, ds_s_val, device, os.path.join(grids_dir, "breakfast_bright_v2_temporal_6panel.png"), (0, 60, 140, 220))
    save_temporal_kf_vs_delta_grid(m_p2b, ds_c_test, device, os.path.join(grids_dir, "sponza_v2_temporal_kf_vs_delta.png"), (0, 20))

    os.makedirs(args.out_dir, exist_ok=True)
    report_path = os.path.join(args.out_dir, "v2_eval_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"[PASS] eval_v2 wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
