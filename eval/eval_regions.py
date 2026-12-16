"""Region-stratified & Best-vs-Last evaluation for HiT-NeuralGI checkpoints.

Evaluates BOTH `ckpt_best.pt` and `ckpt_latest.pt` across every run under `--runs-dir` on a
held-out validation shard, reporting:
  1) Overall Best vs Last (`Log-RMSE`, `HDR-PSNR`, `PSNR`, `SSIM`) + `rho` as Compute-Budget Telemetry
  2) Deterministic foreground region-stratified metrics (masks derived strictly from GT & G-buffer):
       - `dark`       : bottom 30% foreground direct luminance (shadowed indirect regions)
       - `contact_ao` : bottom 25% GT indirect luminance within dark/mid direct (crevices & contact AO)
       - `color_bleed`: top 25% GT indirect log-chromaticity energy (color-bleeding edges/surfaces)
       - `high_grad`  : top 20% geometric gradient ||grad normal_cs||_1 + 2|grad disparity| (boundaries)

Usage:
  python -m eval.eval_regions --val-shard shards/mini_s3/val_0000.safetensors \
      --runs-dir runs/mini_s3 --out-json runs/mini_s3/region_eval.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from model import HiTNeuralGI, HiTNeuralGIConfig
from train.losses import ssim as torch_ssim
from train.overfit_50 import ShardDataset
from train.tonemap import composite_beauty, expm1_decompress, rec709_luminance, tonemap_srgb

REGION_NAMES = ("overall", "dark", "contact_ao", "color_bleed", "high_grad")


def _masked_quantile(vals_1d: torch.Tensor, q: float) -> float:
    if vals_1d.numel() == 0:
        return 0.0
    return float(torch.quantile(vals_1d.float(), q).item())


def compute_region_masks(
    normal_cs: torch.Tensor,
    disparity: torch.Tensor,
    direct_linear: torch.Tensor,
    gt_ind_linear: torch.Tensor,
    gt_ind_log: torch.Tensor,
    fg_mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute identical `[B, 1, H, W]` boolean masks per frame strictly from inputs & GT."""
    bsz, _, h, w = fg_mask.shape
    fg = fg_mask > 0.5
    lum_dir = rec709_luminance(direct_linear.float())  # [B, 1, H, W]
    lum_ind = rec709_luminance(gt_ind_linear.float())  # [B, 1, H, W]

    # Log-space chromaticity energy: ||y - mean_c(y)||_2
    y_f = gt_ind_log.float()
    chroma = (y_f - y_f.mean(dim=1, keepdim=True)).pow(2).sum(dim=1, keepdim=True).add(1e-12).sqrt()

    # Full-res geometric gradient: ||grad normal_cs||_1 + 2|grad disparity|
    n_f = normal_cs.float()
    d_f = disparity.float()
    dx_n = (n_f[:, :, :, 1:] - n_f[:, :, :, :-1]).abs().sum(dim=1, keepdim=True)
    dy_n = (n_f[:, :, 1:, :] - n_f[:, :, :-1, :]).abs().sum(dim=1, keepdim=True)
    dx_d = (d_f[:, :, :, 1:] - d_f[:, :, :, :-1]).abs()
    dy_d = (d_f[:, :, 1:, :] - d_f[:, :, :-1, :]).abs()
    geom_grad = (
        F.pad(dx_n, (0, 1, 0, 0))
        + F.pad(dy_n, (0, 0, 0, 1))
        + 2.0 * (F.pad(dx_d, (0, 1, 0, 0)) + F.pad(dy_d, (0, 0, 0, 1)))
    )

    m_dark = torch.zeros_like(fg)
    m_ao = torch.zeros_like(fg)
    m_bleed = torch.zeros_like(fg)
    m_hgrad = torch.zeros_like(fg)

    for b in range(bsz):
        fb = fg[b, 0]
        if not bool(fb.any().item()):
            continue
        ld_fg = lum_dir[b, 0][fb]
        li_fg = lum_ind[b, 0][fb]
        ch_fg = chroma[b, 0][fb]
        gg_fg = geom_grad[b, 0][fb]

        q_dir30 = _masked_quantile(ld_fg, 0.30)
        q_dir60 = _masked_quantile(ld_fg, 0.60)
        q_ind25 = _masked_quantile(li_fg, 0.25)
        q_ch75 = _masked_quantile(ch_fg, 0.75)
        q_gg80 = _masked_quantile(gg_fg, 0.80)

        m_dark[b, 0] = fb & (lum_dir[b, 0] <= q_dir30)
        ao_cand = fb & (lum_ind[b, 0] <= q_ind25) & (lum_dir[b, 0] <= q_dir60)
        m_ao[b, 0] = ao_cand if bool(ao_cand.any().item()) else (fb & (lum_ind[b, 0] <= q_ind25))
        m_bleed[b, 0] = fb & (chroma[b, 0] >= q_ch75)
        m_hgrad[b, 0] = fb & (geom_grad[b, 0] >= q_gg80)

    return {
        "overall": fg,
        "dark": m_dark,
        "contact_ao": m_ao,
        "color_bleed": m_bleed,
        "high_grad": m_hgrad,
    }


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str,
    ds: ShardDataset,
    device: torch.device,
) -> Dict:
    """Evaluate a checkpoint across overall + 4 stratified regions."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = HiTNeuralGIConfig.from_dict(ckpt["config"])
    model = HiTNeuralGI(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])

    # Stack whole validation shard in one batch if small (10 frames fits easily in 32 GB)
    items = [ds[i] for i in range(len(ds))]
    x = torch.stack([it["x"] for it in items], dim=0).to(device)
    gt_log = torch.stack([it["target_indirect_log"] for it in items], dim=0).to(device)
    d_lin = torch.stack([it["direct_linear"] for it in items], dim=0).to(device)
    nrm = torch.stack([it["normal_cs"] for it in items], dim=0).to(device)
    disp = torch.stack([it["disparity"] for it in items], dim=0).to(device)
    fg = torch.stack([it["fg_mask"] for it in items], dim=0).to(device)
    k = torch.stack([it["exposure_k"] for it in items], dim=0).to(device)

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(x)

    pred_log = out["pred_indirect_log"].float()
    gt_log_f = gt_log.float()
    rho_mean = float(out["rho"].float().mean().item())

    pred_lin = expm1_decompress(pred_log, exposure_k=k, s_hdr=ds.s_hdr)
    gt_lin = expm1_decompress(gt_log_f, exposure_k=k, s_hdr=ds.s_hdr)

    f_pred = tonemap_srgb(composite_beauty(d_lin.float(), pred_lin, fg))
    f_gt = tonemap_srgb(composite_beauty(d_lin.float(), gt_lin, fg))
    overall_ssim = float(torch_ssim(f_pred, f_gt).item())

    # Use overall 99th-percentile GT indirect peak so HDR-PSNR is directly comparable across regions
    gt_peak = float(torch.quantile(gt_lin.reshape(-1), 0.99).clamp_min(1.0).item())
    masks = compute_region_masks(nrm, disp, d_lin, gt_lin, gt_log_f, fg)

    regions: Dict[str, Dict[str, float]] = {}
    for rname in REGION_NAMES:
        m = masks[rname].float()  # [B, 1, H, W]
        denom = m.sum().clamp_min(1.0) * 3.0
        log_mse = float((((pred_log - gt_log_f) ** 2) * m).sum().item()) / float(denom.item())
        lin_mse = float((((pred_lin - gt_lin) ** 2) * m).sum().item()) / float(denom.item())
        tm_mse = float((((f_pred - f_gt) ** 2) * m).sum().item()) / float(denom.item())
        regions[rname] = {
            "log_rmse": round(float(np.sqrt(max(log_mse, 1e-12))), 5),
            "hdr_psnr": round(float(10.0 * np.log10((gt_peak ** 2) / max(lin_mse, 1e-12))), 2),
            "psnr": round(float(10.0 * np.log10(1.0 / max(tm_mse, 1e-12))), 2),
            "pixel_frac": round(float(m.mean().item()), 4),
        }

    del model
    return {
        "step": int(ckpt.get("step", -1)),
        "rho_budget_telemetry": round(rho_mean, 4),
        "ssim": round(overall_ssim, 4),
        "regions": regions,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--val-shard", required=True)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ShardDataset(args.val_shard)

    run_dirs = sorted([d for d in glob.glob(os.path.join(args.runs_dir, "exp*")) if os.path.isdir(d)])
    results: Dict[str, Dict] = {}

    for rdir in run_dirs:
        name = os.path.basename(rdir)
        entry: Dict[str, Dict] = {}
        for tag, fname in (("best", "ckpt_best.pt"), ("last", "ckpt_latest.pt")):
            cpath = os.path.join(rdir, fname)
            if os.path.isfile(cpath):
                entry[tag] = evaluate_checkpoint(cpath, ds, device)
        if entry:
            results[name] = entry

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("### Table A: Overall Best vs Last + Compute-Budget Telemetry (`rho`)\n")
    print("| Variant | Best@Step | Best PSNR / HDR-PSNR / Log-RMSE / SSIM | Last@Step | Last PSNR / HDR-PSNR / Log-RMSE / SSIM | `rho` (Budget) |")
    print("|---|---:|---|---:|---|---:|")
    for name, e in results.items():
        b = e.get("best", e["last"])
        l = e.get("last", e["best"])
        bo, lo = b["regions"]["overall"], l["regions"]["overall"]
        print(
            f"| {name} | {b['step']} | {bo['psnr']:.2f} / {bo['hdr_psnr']:.2f} / {bo['log_rmse']:.4f} / {b['ssim']:.4f} | "
            f"{l['step']} | {lo['psnr']:.2f} / {lo['hdr_psnr']:.2f} / {lo['log_rmse']:.4f} / {l['ssim']:.4f} | {l['rho_budget_telemetry']:.4f} |"
        )

    print("\n### Table B: Region-Stratified Held-Out Metrics (`last` checkpoint: `PSNR` / `HDR-PSNR` / `Log-RMSE`)\n")
    print("| Variant | Dark (30% dim) | Contact AO (25% low-ind) | Color-Bleed (25% high-chroma) | High-Grad (20% geom-edge) |")
    print("|---|---|---|---|---|")
    for name, e in results.items():
        l = e.get("last", e["best"])
        regs = l["regions"]
        cols = [
            f"{regs[r]['psnr']:.2f} / {regs[r]['hdr_psnr']:.2f} / {regs[r]['log_rmse']:.4f}"
            for r in ("dark", "contact_ao", "color_bleed", "high_grad")
        ]
        print(f"| {name} | " + " | ".join(cols) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
