"""Unified blind evaluation suite for Stage-3 v2 HiT-NeuralGI ablations.

Evaluates all 5 runs (`exp1_uniform_vit`, `exp2_hit_neuralgi_40`, `exp3_no_geom_router`,
`exp5b_slot_no_geom`, `exp5c_bal`) under `--runs-dir`:
  1. 256^2 multi-domain blind metrics (BOTH `ckpt_best.pt` and `ckpt_latest.pt`) across
     `test_sponza` (overall + 4 regions), `val_breakfast` (overall + 4 regions), and
     `ood_monster` (overall).
  2. 512^2 JBU vs Bilinear upsampling on `test_512` (sponza) and `val_512` (breakfast_room),
     measuring full-res PSNR, SSIM, HDR-PSNR, and High-Grad edge PSNR.
  3. Slot utilization & region token-density diagnosis on 64-frame uniform subsets.
  4. Single-frame (B=1, BF16 AMP) eager & torch.compile inference latency, FPS, and peak VRAM,
     plus 256->512 end-to-end JBU latency.
  5. Paper-ready 6-panel comparison grids and 512^2 JBU error maps.

Usage:
  python -m eval.eval_stage3_v2 --runs-dir runs/stage3_v2 --shards-dir shards/v2 \
      --shards-512-dir shards/v2_512 --out-dir runs/stage3_v2/eval_report
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from typing import Dict, List, Optional, Sequence

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from eval.diagnose_slots import _group_stats_and_region_density
from eval.eval_regions import REGION_NAMES, compute_region_masks
from model import HiTNeuralGI, HiTNeuralGIConfig, JointBilateralUpsampler
from train.losses import ssim as torch_ssim
from train.tonemap import composite_beauty, expm1_decompress, tonemap_srgb
from train.train import MultiShardDataset, resolve_shards
from train.vis import render_six_panel, save_rgb_png

RUN_ORDER = (
    "exp5c_bal",
    "exp5b_slot_no_geom",
    "exp1_uniform_vit",
    "exp3_no_geom_router",
    "exp2_hit_neuralgi_40",
    "exp6_conv_unet",
)


def _discover_runs(runs_dir: str) -> List[str]:
    ordered = [r for r in RUN_ORDER if os.path.isdir(os.path.join(runs_dir, r))]
    extras = sorted(
        os.path.basename(d)
        for d in glob.glob(os.path.join(runs_dir, "exp*"))
        if os.path.isdir(d) and os.path.basename(d) not in ordered
    )
    return ordered + extras


def _load_model_ckpt(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = HiTNeuralGIConfig.from_dict(ckpt["config"])
    model = HiTNeuralGI(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, cfg, int(ckpt.get("step", -1))


def _compute_dataset_gt_peak(ds: MultiShardDataset) -> float:
    i_lin = expm1_decompress(
        ds.data["indirect_log"].float(),
        exposure_k=ds.data["exposure_k"].float().view(-1, 1, 1, 1),
        s_hdr=ds.s_hdr,
    )
    peak = float(np.percentile(i_lin.numpy().reshape(-1), 99.0))
    return max(peak, 1.0)


@torch.no_grad()
def eval_dataset_256(
    ckpt_path: str,
    ds: MultiShardDataset,
    gt_peak: float,
    device: torch.device,
    lpips_fn: Optional[torch.nn.Module] = None,
    batch_size: int = 16,
    with_regions: bool = True,
) -> Dict:
    model, _, step = _load_model_ckpt(ckpt_path, device)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    target_regions = REGION_NAMES if with_regions else ("overall",)
    log_sq_sum = {r: 0.0 for r in target_regions}
    lin_sq_sum = {r: 0.0 for r in target_regions}
    tm_sq_sum = {r: 0.0 for r in target_regions}
    px_sum = {r: 0.0 for r in target_regions}
    ssim_weighted = 0.0
    lpips_weighted = 0.0
    rho_weighted = 0.0
    total_px = float(ds.n * ds.data["albedo"].shape[-2] * ds.data["albedo"].shape[-1])
    total_samples = 0

    for batch in loader:
        x = batch["x"].to(device)
        gt_log = batch["target_indirect_log"].to(device).float()
        d_lin = batch["direct_linear"].to(device).float()
        nrm = batch["normal_cs"].to(device).float()
        disp = batch["disparity"].to(device).float()
        fg = batch["fg_mask"].to(device).float()
        k = batch["exposure_k"].to(device).float()
        bsz = int(x.shape[0])

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x)

        pred_log = out["pred_indirect_log"].float()
        pred_lin = expm1_decompress(pred_log, exposure_k=k, s_hdr=ds.s_hdr)
        gt_lin = expm1_decompress(gt_log, exposure_k=k, s_hdr=ds.s_hdr)

        f_pred = tonemap_srgb(composite_beauty(d_lin, pred_lin, fg))
        f_gt = tonemap_srgb(composite_beauty(d_lin, gt_lin, fg))

        ssim_weighted += float(torch_ssim(f_pred, f_gt).item()) * bsz
        if lpips_fn is not None:
            lp_val = lpips_fn(f_pred * 2.0 - 1.0, f_gt * 2.0 - 1.0).mean().item()
            lpips_weighted += float(lp_val) * bsz
        rho_weighted += float(out["rho"].float().mean().item()) * bsz
        total_samples += bsz

        if with_regions:
            masks = compute_region_masks(nrm, disp, d_lin, gt_lin, gt_log, fg)
        else:
            masks = {"overall": fg > 0.5}

        d_log = (pred_log - gt_log) ** 2
        d_lin_sq = (pred_lin - gt_lin) ** 2
        d_tm = (f_pred - f_gt) ** 2

        for rname in target_regions:
            m = masks[rname].float()
            px_cnt = float(m.sum().item())
            if px_cnt <= 0.0:
                continue
            px_sum[rname] += px_cnt
            log_sq_sum[rname] += float((d_log * m).sum().item())
            lin_sq_sum[rname] += float((d_lin_sq * m).sum().item())
            tm_sq_sum[rname] += float((d_tm * m).sum().item())

    regions: Dict[str, Dict[str, float]] = {}
    for rname in target_regions:
        denom = max(px_sum[rname], 1.0) * 3.0
        log_mse = log_sq_sum[rname] / denom
        lin_mse = lin_sq_sum[rname] / denom
        tm_mse = tm_sq_sum[rname] / denom
        regions[rname] = {
            "log_rmse": round(float(np.sqrt(max(log_mse, 1e-12))), 5),
            "hdr_psnr": round(float(10.0 * np.log10((gt_peak ** 2) / max(lin_mse, 1e-12))), 2),
            "psnr": round(float(10.0 * np.log10(1.0 / max(tm_mse, 1e-12))), 2),
            "pixel_frac": round(px_sum[rname] / max(total_px, 1.0), 4),
        }

    del model
    res_dict: Dict = {
        "step": step,
        "num_frames": total_samples,
        "rho_budget_telemetry": round(rho_weighted / max(total_samples, 1), 4),
        "ssim": round(ssim_weighted / max(total_samples, 1), 4),
        "regions": regions,
    }
    if lpips_fn is not None:
        res_dict["lpips"] = round(lpips_weighted / max(total_samples, 1), 4)
    return res_dict


def _downsample_x_512_to_256(x_512: torch.Tensor, fg_512: torch.Tensor) -> torch.Tensor:
    """Downsample [B, 10, 512, 512] input cleanly with fg-weighted normal renormalization."""
    fg_f = (fg_512 > 0.5).float()
    fg_low = (F.interpolate(fg_f, size=(256, 256), mode="area") > 0.5).float()

    alb_low = F.interpolate(x_512[:, 0:3].float(), size=(256, 256), mode="area")
    nrm_sum = F.interpolate(x_512[:, 3:6].float() * fg_f, size=(256, 256), mode="area")
    nrm_low = F.normalize(nrm_sum, p=2, dim=1, eps=1e-6) * fg_low
    disp_low = F.interpolate(x_512[:, 6:7].float(), size=(256, 256), mode="area")
    dlog_low = F.interpolate(x_512[:, 7:10].float(), size=(256, 256), mode="area")
    return torch.cat([alb_low, nrm_low, disp_low, dlog_low], dim=1)


def _disparity_to_depth_proxy(disp: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
    fg_b = fg > 0.5
    return torch.where(fg_b, 1.0 / ((disp.float() + 1.0) * 0.5 + 0.05), torch.zeros_like(disp.float()))


@torch.no_grad()
def eval_jbu_512(
    ckpt_path: str,
    ds: MultiShardDataset,
    gt_peak: float,
    device: torch.device,
    lpips_fn: Optional[torch.nn.Module] = None,
    low_res: int = 256,
    jbu_kernel: int = 3,
    sigma_spatial: float = 1.0,
    batch_size: int = 8,
) -> Dict:
    model, _, step = _load_model_ckpt(ckpt_path, device)
    jbu = JointBilateralUpsampler(
        kernel_size=jbu_kernel,
        sigma_spatial=sigma_spatial,
        sigma_normal=0.25,
        sigma_depth=0.08,
    ).to(device).eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    acc: Dict[str, Dict[str, float]] = {}
    for mode in ("bilinear", "jbu"):
        acc[mode] = {
            "tm_sq": 0.0,
            "lin_sq": 0.0,
            "px": 0.0,
            "hg_tm_sq": 0.0,
            "hg_px": 0.0,
            "ssim_sum": 0.0,
            "lpips_sum": 0.0,
        }
    total_samples = 0

    for batch in loader:
        x_512 = batch["x"].to(device)
        gt_log_512 = batch["target_indirect_log"].to(device).float()
        d_lin_512 = batch["direct_linear"].to(device).float()
        nrm_512 = batch["normal_cs"].to(device).float()
        disp_512 = batch["disparity"].to(device).float()
        fg_512 = batch["fg_mask"].to(device).float()
        k = batch["exposure_k"].to(device).float()
        bsz = int(x_512.shape[0])

        x_256 = _downsample_x_512_to_256(x_512, fg_512)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x_256)

        pred_ind_low = expm1_decompress(out["pred_indirect_log"].float(), exposure_k=k, s_hdr=ds.s_hdr)
        if low_res != 256:
            pred_ind_low = F.interpolate(pred_ind_low, size=(low_res, low_res), mode="area")
        gt_ind_512 = expm1_decompress(gt_log_512, exposure_k=k, s_hdr=ds.s_hdr)
        f_gt = tonemap_srgb(composite_beauty(d_lin_512, gt_ind_512, fg_512))

        masks = compute_region_masks(nrm_512, disp_512, d_lin_512, gt_ind_512, gt_log_512, fg_512)
        m_ov = masks["overall"].float()
        m_hg = masks["high_grad"].float()
        z_proxy = _disparity_to_depth_proxy(disp_512, fg_512)

        pred_bili = F.interpolate(pred_ind_low, size=(512, 512), mode="bilinear", align_corners=False) * m_ov
        pred_jbu = jbu(pred_ind_low, nrm_512, z_proxy, mask_full=fg_512)

        total_samples += bsz
        for mode, p_ind in (("bilinear", pred_bili), ("jbu", pred_jbu)):
            f_pred = tonemap_srgb(composite_beauty(d_lin_512, p_ind, fg_512))
            acc[mode]["ssim_sum"] += float(torch_ssim(f_pred, f_gt).item()) * bsz
            if lpips_fn is not None:
                acc[mode]["lpips_sum"] += float(lpips_fn(f_pred * 2.0 - 1.0, f_gt * 2.0 - 1.0).mean().item()) * bsz
            acc[mode]["px"] += float(m_ov.sum().item())
            acc[mode]["tm_sq"] += float((((f_pred - f_gt) ** 2) * m_ov).sum().item())
            acc[mode]["lin_sq"] += float((((p_ind - gt_ind_512) ** 2) * m_ov).sum().item())
            acc[mode]["hg_px"] += float(m_hg.sum().item())
            acc[mode]["hg_tm_sq"] += float((((f_pred - f_gt) ** 2) * m_hg).sum().item())

    out_stats: Dict = {"step": step, "num_frames": total_samples, "low_res": low_res}
    for mode in ("bilinear", "jbu"):
        ov_denom = max(acc[mode]["px"], 1.0) * 3.0
        hg_denom = max(acc[mode]["hg_px"], 1.0) * 3.0
        entry = {
            "psnr": round(float(10.0 * np.log10(1.0 / max(acc[mode]["tm_sq"] / ov_denom, 1e-12))), 2),
            "hdr_psnr": round(float(10.0 * np.log10((gt_peak ** 2) / max(acc[mode]["lin_sq"] / ov_denom, 1e-12))), 2),
            "ssim": round(acc[mode]["ssim_sum"] / max(total_samples, 1), 4),
            "high_grad_psnr": round(float(10.0 * np.log10(1.0 / max(acc[mode]["hg_tm_sq"] / hg_denom, 1e-12))), 2),
        }
        if lpips_fn is not None:
            entry["lpips"] = round(acc[mode]["lpips_sum"] / max(total_samples, 1), 4)
        out_stats[mode] = entry

    del model, jbu
    return out_stats


@torch.no_grad()
def diagnose_slots_subset(ckpt_path: str, ds: MultiShardDataset, device: torch.device, max_frames: int = 64) -> Dict | None:
    model, cfg, _ = _load_model_ckpt(ckpt_path, device)
    if cfg.router_type in ("none", "conv_unet"):
        del model
        return None
    step_stride = max(1, len(ds) // max_frames)
    idxs = list(range(0, len(ds), step_stride))[:max_frames]
    items = [ds[i] for i in idxs]
    x = torch.stack([it["x"] for it in items], dim=0).to(device)
    gt_log = torch.stack([it["target_indirect_log"] for it in items], dim=0).to(device)
    d_lin = torch.stack([it["direct_linear"] for it in items], dim=0).to(device)
    nrm = torch.stack([it["normal_cs"] for it in items], dim=0).to(device)
    disp = torch.stack([it["disparity"] for it in items], dim=0).to(device)
    fg = torch.stack([it["fg_mask"] for it in items], dim=0).to(device)
    k = torch.stack([it["exposure_k"] for it in items], dim=0).to(device)

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(x)
    a_raw = out["A_raw"]
    if a_raw is None:
        del model
        return None
    gt_lin = expm1_decompress(gt_log.float(), exposure_k=k.float(), s_hdr=ds.s_hdr)
    masks = compute_region_masks(nrm, disp, d_lin, gt_lin, gt_log, fg)
    stats = _group_stats_and_region_density(a_raw, masks, cfg.patch_size)
    del model
    return stats


def _time_cuda_fn(fn, warmup: int = 20, iters: int = 100) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start_evt.record()
        fn()
        end_evt.record()
        torch.cuda.synchronize()
        times_ms.append(float(start_evt.elapsed_time(end_evt)))
    arr = np.array(times_ms, dtype=np.float64)
    med = float(np.median(arr))
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(med, 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / max(med, 1e-6), 1),
    }


@torch.no_grad()
def benchmark_efficiency(ckpt_path: str, device: torch.device, run_jbu_e2e: bool = False) -> Dict:
    model, cfg, _ = _load_model_ckpt(ckpt_path, device)
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    x_dummy = torch.randn(1, cfg.in_channels, cfg.img_size, cfg.img_size, device=device)

    flop_counter = FlopCounterMode(display=False)
    with flop_counter:
        _ = model(x_dummy)
    gflops = round(float(flop_counter.get_total_flops()) / 1e9, 2)

    if device.type != "cuda":
        t0 = time.perf_counter()
        model(x_dummy)
        dt = (time.perf_counter() - t0) * 1000.0
        del model
        return {"params_m": params_m, "gflops": gflops, "eager_256": {"median_ms": round(dt, 2)}}

    def eager_step():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(x_dummy)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    eager_t = _time_cuda_fn(eager_step)
    eager_vram = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)

    compiled = torch.compile(model, fullgraph=True)

    def compiled_step():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            return compiled(x_dummy)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    comp_t = _time_cuda_fn(compiled_step, warmup=25, iters=100)
    comp_vram = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)

    res: Dict = {
        "params_m": params_m,
        "gflops": gflops,
        "eager_256": {**eager_t, "peak_vram_mb": eager_vram},
        "compile_256": {**comp_t, "peak_vram_mb": comp_vram},
    }

    if run_jbu_e2e:
        jbu = JointBilateralUpsampler(kernel_size=3, sigma_spatial=1.0, sigma_normal=0.25, sigma_depth=0.08).to(device).eval()
        n512 = F.normalize(torch.randn(1, 3, 512, 512, device=device), p=2, dim=1)
        d512 = torch.rand(1, 1, 512, 512, device=device) + 0.5
        m512 = torch.ones(1, 1, 512, 512, device=device)

        def e2e_512():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = compiled(x_dummy)
            return jbu(out["pred_indirect_log"].float(), n512, d512, mask_full=m512)

        res["compile_e2e_512_jbu"] = _time_cuda_fn(e2e_512, warmup=20, iters=80)
        del jbu

    del compiled, model
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def render_jbu_512_comparison(
    ckpt_path: str,
    ds: MultiShardDataset,
    indices: Sequence[int],
    out_png: str,
    device: torch.device,
    low_res: int = 256,
    jbu_kernel: int = 3,
    sigma_spatial: float = 1.0,
) -> None:
    model, _, _ = _load_model_ckpt(ckpt_path, device)
    jbu = JointBilateralUpsampler(
        kernel_size=jbu_kernel,
        sigma_spatial=sigma_spatial,
        sigma_normal=0.25,
        sigma_depth=0.08,
    ).to(device).eval()
    rows = []
    for idx in indices:
        if idx >= len(ds):
            continue
        it = ds[idx]
        x_512 = it["x"].unsqueeze(0).to(device)
        gt_log_512 = it["target_indirect_log"].unsqueeze(0).to(device).float()
        d_lin_512 = it["direct_linear"].unsqueeze(0).to(device).float()
        nrm_512 = it["normal_cs"].unsqueeze(0).to(device).float()
        disp_512 = it["disparity"].unsqueeze(0).to(device).float()
        fg_512 = it["fg_mask"].unsqueeze(0).to(device).float()
        k = it["exposure_k"].unsqueeze(0).to(device).float()

        x_256 = _downsample_x_512_to_256(x_512, fg_512)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x_256)
        pred_low = expm1_decompress(out["pred_indirect_log"].float(), exposure_k=k, s_hdr=ds.s_hdr)
        if low_res != 256:
            pred_low = F.interpolate(pred_low, size=(low_res, low_res), mode="area")
        gt_512 = expm1_decompress(gt_log_512, exposure_k=k, s_hdr=ds.s_hdr)

        m_ov = (fg_512 > 0.5).float()
        z_proxy = _disparity_to_depth_proxy(disp_512, fg_512)
        p_bili = F.interpolate(pred_low, size=(512, 512), mode="bilinear", align_corners=False) * m_ov
        p_jbu = jbu(pred_low, nrm_512, z_proxy, mask_full=fg_512)

        f_gt = tonemap_srgb(composite_beauty(d_lin_512, gt_512, fg_512))
        f_bi = tonemap_srgb(composite_beauty(d_lin_512, p_bili, fg_512))
        f_jb = tonemap_srgb(composite_beauty(d_lin_512, p_jbu, fg_512))
        err_bi = torch.clamp((f_bi - f_gt).abs() * 5.0, 0.0, 1.0)
        err_jb = torch.clamp((f_jb - f_gt).abs() * 5.0, 0.0, 1.0)

        def u8(t: torch.Tensor) -> np.ndarray:
            arr = t[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
            return (arr * 255.0 + 0.5).astype(np.uint8)

        rows.append(np.concatenate([u8(f_gt), u8(f_bi), u8(f_jb), u8(err_bi), u8(err_jb)], axis=1))
    save_rgb_png(np.concatenate(rows, axis=0), out_png)
    del model, jbu


def _try_load_shards(pattern: str) -> Optional[MultiShardDataset]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        return None
    return MultiShardDataset(paths)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--shards-dir", required=True)
    p.add_argument("--shards-512-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = _discover_runs(args.runs_dir)
    if not runs:
        raise FileNotFoundError(f"No runs found under {args.runs_dir}")

    print(f"[eval_v2] Device={device} | Runs={runs}")
    os.makedirs(os.path.join(args.out_dir, "grids"), exist_ok=True)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    # Load 256^2 datasets
    ds_test = MultiShardDataset(resolve_shards(os.path.join(args.shards_dir, "test_256_*.safetensors")))
    ds_val = MultiShardDataset(resolve_shards(os.path.join(args.shards_dir, "val_256_*.safetensors")))
    ds_val_bright = _try_load_shards(os.path.join(args.shards_dir, "val_bright_256_*.safetensors"))
    ds_ood = MultiShardDataset(resolve_shards(os.path.join(args.shards_dir, "val_ood_monster_*.safetensors")))
    peak_test = _compute_dataset_gt_peak(ds_test)
    peak_val = _compute_dataset_gt_peak(ds_val)
    peak_val_bright = _compute_dataset_gt_peak(ds_val_bright) if ds_val_bright is not None else 1.0
    peak_ood = _compute_dataset_gt_peak(ds_ood)

    # Load 512^2 datasets
    ds_test_512 = MultiShardDataset(resolve_shards(os.path.join(args.shards_512_dir, "test_512_*.safetensors")))
    ds_val_512 = MultiShardDataset(resolve_shards(os.path.join(args.shards_512_dir, "val_512_*.safetensors")))
    ds_val_bright_512 = _try_load_shards(os.path.join(args.shards_512_dir, "val_bright_512_*.safetensors"))
    peak_test_512 = _compute_dataset_gt_peak(ds_test_512)
    peak_val_512 = _compute_dataset_gt_peak(ds_val_512)
    peak_val_bright_512 = _compute_dataset_gt_peak(ds_val_bright_512) if ds_val_bright_512 is not None else 1.0

    report: Dict = {"runs": {}}

    for rname in runs:
        rdir = os.path.join(args.runs_dir, rname)
        print(f"\n[eval_v2] === Evaluating {rname} ===")
        rentry: Dict = {"256": {}, "512_jbu": {}, "512_jbu_4x": {}, "slot_diag": {}, "efficiency": {}}

        for tag, fname in (("best", "ckpt_best.pt"), ("last", "ckpt_latest.pt")):
            cpath = os.path.join(rdir, fname)
            if not os.path.isfile(cpath):
                continue
            print(f"  -> 256^2 ({tag}) on test_sponza / val_breakfast / val_breakfast_bright / ood_monster...")
            ev_256: Dict = {
                "test_sponza": eval_dataset_256(cpath, ds_test, peak_test, device, lpips_fn=lpips_fn, with_regions=True),
                "val_breakfast": eval_dataset_256(cpath, ds_val, peak_val, device, lpips_fn=lpips_fn, with_regions=True),
                "ood_monster": eval_dataset_256(cpath, ds_ood, peak_ood, device, lpips_fn=lpips_fn, with_regions=False),
            }
            if ds_val_bright is not None:
                ev_256["val_breakfast_bright"] = eval_dataset_256(
                    cpath, ds_val_bright, peak_val_bright, device, lpips_fn=lpips_fn, with_regions=True
                )
            rentry["256"][tag] = ev_256

        best_ckpt = os.path.join(rdir, "ckpt_best.pt")
        print("  -> 512^2 2x & 4x JBU vs Bilinear (best)...")
        jbu_2x: Dict = {
            "test_sponza": eval_jbu_512(best_ckpt, ds_test_512, peak_test_512, device, lpips_fn=lpips_fn, low_res=256, jbu_kernel=3, sigma_spatial=1.0),
            "val_breakfast": eval_jbu_512(best_ckpt, ds_val_512, peak_val_512, device, lpips_fn=lpips_fn, low_res=256, jbu_kernel=3, sigma_spatial=1.0),
        }
        jbu_4x: Dict = {
            "test_sponza": eval_jbu_512(best_ckpt, ds_test_512, peak_test_512, device, lpips_fn=lpips_fn, low_res=128, jbu_kernel=5, sigma_spatial=1.5),
        }
        if ds_val_bright_512 is not None:
            jbu_2x["val_breakfast_bright"] = eval_jbu_512(
                best_ckpt, ds_val_bright_512, peak_val_bright_512, device, lpips_fn=lpips_fn, low_res=256, jbu_kernel=3, sigma_spatial=1.0
            )
            jbu_4x["val_breakfast_bright"] = eval_jbu_512(
                best_ckpt, ds_val_bright_512, peak_val_bright_512, device, lpips_fn=lpips_fn, low_res=128, jbu_kernel=5, sigma_spatial=1.5
            )
        rentry["512_jbu"] = jbu_2x
        rentry["512_jbu_4x"] = jbu_4x

        print("  -> Slot utilization & region density (best, 64f subsets)...")
        s_test = diagnose_slots_subset(best_ckpt, ds_test, device, max_frames=64)
        s_val = diagnose_slots_subset(best_ckpt, ds_val, device, max_frames=64)
        slot_diag = {"test_sponza": s_test, "val_breakfast": s_val}
        if ds_val_bright is not None:
            slot_diag["val_breakfast_bright"] = diagnose_slots_subset(best_ckpt, ds_val_bright, device, max_frames=64)
        rentry["slot_diag"] = slot_diag

        print("  -> Inference latency, GFLOPs & peak VRAM (B=1, BF16 AMP)...")
        rentry["efficiency"] = benchmark_efficiency(
            best_ckpt,
            device,
            run_jbu_e2e=(rname in ("exp5c_bal", "exp5b_slot_no_geom", "exp1_uniform_vit", "exp6_conv_unet")),
        )
        report["runs"][rname] = rentry

    # Render visual galleries
    print("\n[eval_v2] Rendering visual comparison grids...")
    grids_dir = os.path.join(args.out_dir, "grids")
    sponza_idxs = [0, 60, 120, 200, 280, 350]
    breakfast_idxs = [0, 60, 120, 200, 280, 350]

    for rname in ("exp5c_bal", "exp5b_slot_no_geom", "exp1_uniform_vit", "exp2_hit_neuralgi_40", "exp6_conv_unet"):
        cpath = os.path.join(args.runs_dir, rname, "ckpt_best.pt")
        if os.path.isfile(cpath):
            m, _, _ = _load_model_ckpt(cpath, device)
            save_rgb_png(
                render_six_panel(m, ds_test, device, indices=sponza_idxs, s_hdr=ds_test.s_hdr),
                os.path.join(grids_dir, f"sponza_{rname}_6panel.png"),
            )
            if rname in ("exp5c_bal", "exp1_uniform_vit"):
                save_rgb_png(
                    render_six_panel(m, ds_val, device, indices=breakfast_idxs, s_hdr=ds_val.s_hdr),
                    os.path.join(grids_dir, f"breakfast_{rname}_6panel.png"),
                )
            if ds_val_bright is not None:
                save_rgb_png(
                    render_six_panel(m, ds_val_bright, device, indices=breakfast_idxs, s_hdr=ds_val_bright.s_hdr),
                    os.path.join(grids_dir, f"breakfast_bright_{rname}_6panel.png"),
                )
            del m

    best_5c = os.path.join(args.runs_dir, "exp5c_bal", "ckpt_best.pt")
    if os.path.isfile(best_5c):
        render_jbu_512_comparison(
            best_5c, ds_test_512, [0, 25, 50, 75], os.path.join(grids_dir, "jbu_512_comparison_sponza.png"), device
        )
        render_jbu_512_comparison(
            best_5c, ds_val_512, [0, 12, 24, 36], os.path.join(grids_dir, "jbu_512_comparison_breakfast.png"), device
        )
        render_jbu_512_comparison(
            best_5c,
            ds_test_512,
            [0, 25, 50, 75],
            os.path.join(grids_dir, "jbu_4x_comparison_sponza.png"),
            device,
            low_res=128,
            jbu_kernel=5,
            sigma_spatial=1.5,
        )
        if ds_val_bright_512 is not None:
            render_jbu_512_comparison(
                best_5c,
                ds_val_bright_512,
                [0, 12, 24, 36],
                os.path.join(grids_dir, "jbu_512_comparison_breakfast_bright.png"),
                device,
            )
            render_jbu_512_comparison(
                best_5c,
                ds_val_bright_512,
                [0, 12, 24, 36],
                os.path.join(grids_dir, "jbu_4x_comparison_breakfast_bright.png"),
                device,
                low_res=128,
                jbu_kernel=5,
                sigma_spatial=1.5,
            )

    for out_name in ("stage3_v2_eval_full.json", "stage3_v2_eval.json"):
        out_json = os.path.join(args.out_dir, out_name)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"[PASS] Unified Stage-3 v2 blind evaluation saved -> {os.path.join(args.out_dir, 'stage3_v2_eval_full.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
