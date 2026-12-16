"""Slot-utilization, region token-density, gradient-norm diagnosis & full 10-frame audit gallery."""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List

import numpy as np
import torch

from eval.eval_regions import REGION_NAMES, compute_region_masks
from model import HiTNeuralGI, HiTNeuralGIConfig
from train.losses import HiTNeuralGILoss
from train.overfit_50 import ShardDataset
from train.tonemap import composite_beauty, expm1_decompress, tonemap_srgb
from train.vis import _plasma_lut, save_rgb_png


def _load_batch(ds: ShardDataset, device: torch.device) -> Dict[str, torch.Tensor]:
    items = [ds[i] for i in range(len(ds))]
    return {k: torch.stack([it[k] for it in items], dim=0).to(device) for k in items[0]}


def _group_stats_and_region_density(
    a_raw: torch.Tensor,
    masks: Dict[str, torch.Tensor],
    patch_size: int,
) -> Dict:
    """Compute slot utilization, entropy, and mean group area / token density per region."""
    bsz, m_cap, n_tok = a_raw.shape
    a_np = a_raw.detach().float().cpu().numpy()  # [B, M, N]
    h, w = masks["overall"].shape[-2:]
    gh, gw = h // patch_size, w // patch_size

    active_counts = []
    top10_covs = []
    norm_entropies = []
    median_sizes = []
    max_sizes = []

    reg_area_sum = {r: 0.0 for r in REGION_NAMES}
    reg_dens_sum = {r: 0.0 for r in REGION_NAMES}
    reg_px_count = {r: 0.0 for r in REGION_NAMES}

    for b in range(bsz):
        ab = a_np[b]  # [M, N]
        hard_gid = ab.argmax(axis=0)  # [N]
        hard_counts = np.bincount(hard_gid, minlength=m_cap)
        soft_areas = ab.sum(axis=1)  # [M]

        active_counts.append(float((hard_counts > 0).sum()))
        sorted_c = np.sort(hard_counts)[::-1]
        top10_covs.append(float(sorted_c[:10].sum() / float(n_tok)))

        p = soft_areas / max(float(soft_areas.sum()), 1e-8)
        p_pos = p[p > 1e-12]
        ent = -float(np.sum(p_pos * np.log(p_pos))) / max(math.log(float(m_cap)), 1e-8)
        norm_entropies.append(ent)

        nz_sizes = hard_counts[hard_counts > 0]
        median_sizes.append(float(np.median(nz_sizes)) if nz_sizes.size else 0.0)
        max_sizes.append(float(nz_sizes.max()) if nz_sizes.size else 0.0)

        # Map patch group area [gh, gw] -> full-res [H, W]
        patch_area_2d = soft_areas[hard_gid].reshape(gh, gw)
        full_area = np.repeat(np.repeat(patch_area_2d, patch_size, axis=0), patch_size, axis=1)[:h, :w]
        full_dens = 1.0 / np.maximum(full_area, 1.0)

        for r in REGION_NAMES:
            mb = masks[r][b, 0].cpu().numpy().astype(bool)
            cnt = float(mb.sum())
            if cnt > 0:
                reg_area_sum[r] += float(full_area[mb].sum())
                reg_dens_sum[r] += float(full_dens[mb].sum())
                reg_px_count[r] += cnt

    return {
        "m_cap": int(m_cap),
        "active_slots_mean": round(float(np.mean(active_counts)), 1),
        "top10_slot_coverage": round(float(np.mean(top10_covs)), 4),
        "norm_entropy": round(float(np.mean(norm_entropies)), 4),
        "median_group_patches": round(float(np.mean(median_sizes)), 1),
        "max_group_patches": round(float(np.mean(max_sizes)), 1),
        "region_mean_group_area": {
            r: round(reg_area_sum[r] / max(reg_px_count[r], 1.0), 2) for r in REGION_NAMES
        },
        "region_mean_token_density": {
            r: round(reg_dens_sum[r] / max(reg_px_count[r], 1.0), 4) for r in REGION_NAMES
        },
    }


def _grad_norms_by_module(
    ckpt_path: str,
    train_batch: Dict[str, torch.Tensor],
    s_hdr: float,
    device: torch.device,
) -> Dict[str, float]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = HiTNeuralGIConfig.from_dict(ckpt["config"])
    model = HiTNeuralGI(cfg).to(device).train()
    model.load_state_dict(ckpt["model"])
    crit = HiTNeuralGILoss(s_hdr=s_hdr, use_lpips=False).to(device)

    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(train_batch["x"])
    loss, _ = crit(
        pred_indirect_log=out["pred_indirect_log"],
        target_indirect_log=train_batch["target_indirect_log"],
        direct_linear=train_batch["direct_linear"],
        normal_cs=train_batch["normal_cs"],
        disparity=train_batch["disparity"],
        fg_mask=train_batch["fg_mask"],
        exposure_k=train_batch["exposure_k"],
        rho=out["rho"],
        ratio_enabled=(cfg.router_type in ("bipartite_adaptive", "bipartite_local")),
        perc_weight_scale=1.0,
    )
    loss.backward()

    def _norm(mod) -> float:
        if mod is None:
            return 0.0
        sq = sum(float(p.grad.float().pow(2).sum().item()) for p in mod.parameters() if p.grad is not None)
        return round(math.sqrt(sq), 4)

    def _max_g(mod) -> float:
        if mod is None:
            return 0.0
        vals = [float(p.grad.float().abs().max().item()) for p in mod.parameters() if p.grad is not None]
        return round(max(vals) if vals else 0.0, 4)

    res = {
        "encoder_main_grad_l2": _norm(model.encoder.blocks),
        "router_stem_grad_l2": _norm(model.encoder.direct_router_stem),
        "router_grad_l2": _norm(model.router),
        "router_grad_max": _max_g(model.router),
        "bottleneck_grad_l2": _norm(model.bottleneck),
        "decoder_grad_l2": _norm(model.decoder),
    }
    del model, crit
    return res


@torch.no_grad()
def render_log_density_gallery(
    ckpt_path: str,
    ds: ShardDataset,
    device: torch.device,
    out_png: str,
) -> None:
    """Render ALL frames in `ds` into a 6-panel audit gallery using log-scaled token density."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = HiTNeuralGIConfig.from_dict(ckpt["config"])
    model = HiTNeuralGI(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])

    p = cfg.patch_size
    rows = []
    for idx in range(len(ds)):
        it = ds[idx]
        x = it["x"].unsqueeze(0).to(device)
        k = it["exposure_k"].unsqueeze(0).to(device)
        fg = it["fg_mask"].unsqueeze(0).to(device)
        d_lin = it["direct_linear"].unsqueeze(0).to(device)
        gt_log = it["target_indirect_log"].unsqueeze(0).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x)

        pr_lin = expm1_decompress(out["pred_indirect_log"], exposure_k=k, s_hdr=ds.s_hdr)
        gt_lin = expm1_decompress(gt_log, exposure_k=k, s_hdr=ds.s_hdr)
        beauty = composite_beauty(d_lin, pr_lin, fg)

        def to_u8(t: torch.Tensor) -> np.ndarray:
            arr = tonemap_srgb(t)[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
            return (arr * 255.0 + 0.5).astype(np.uint8)

        p_dir = to_u8(d_lin)
        p_gti = to_u8(gt_lin * 2.0)
        p_pri = to_u8(pr_lin * 2.0)
        p_bty = to_u8(beauty)

        h, w = p_dir.shape[:2]
        gh, gw = h // p, w // p
        a_np = out["A_raw"][0].detach().float().cpu().numpy()
        gids = a_np.argmax(axis=0).reshape(gh, gw)
        areas = a_np.sum(axis=1)
        patch_area = areas[gids]

        # Super-patch mean color + boundaries
        patch_rgb = p_bty.astype(np.float32).reshape(gh, p, gw, p, 3).mean(axis=(1, 3))
        sup_grid = np.zeros_like(patch_rgb)
        for gid in np.unique(gids):
            m = gids == gid
            sup_grid[m] = patch_rgb[m].mean(axis=0)
        p_sup = np.repeat(np.repeat(np.clip(sup_grid + 0.5, 0, 255).astype(np.uint8), p, axis=0), p, axis=1)[:h, :w]
        gid_up = np.repeat(np.repeat(gids, p, axis=0), p, axis=1)[:h, :w]
        edge = np.zeros((h, w), dtype=bool)
        edge[:, :-1] |= gid_up[:, :-1] != gid_up[:, 1:]
        edge[:-1, :] |= gid_up[:-1, :] != gid_up[1:, :]
        p_sup[edge] = (p_sup[edge].astype(np.float32) * 0.25).astype(np.uint8)

        # Log-scaled density: 1.0 = unmerged 1-patch fine detail (bright yellow), 0.0 = largest merged plane (indigo)
        max_log = max(math.log(max(float(patch_area.max()), 2.0)), 1.0)
        dens_log = np.clip(1.0 - np.log(np.maximum(patch_area, 1.0)) / max_log, 0.0, 1.0)
        dens_up = np.repeat(np.repeat(dens_log, p, axis=0), p, axis=1)[:h, :w]
        p_dens = _plasma_lut(dens_up)

        rows.append(np.concatenate([p_dir, p_gti, p_pri, p_bty, p_sup, p_dens], axis=1))

    save_rgb_png(np.concatenate(rows, axis=0), out_png)
    del model


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--val-shard", required=True)
    p.add_argument("--train-shard", required=True)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--gallery-dir", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = ShardDataset(args.val_shard)
    train_ds = ShardDataset(args.train_shard)
    val_b = _load_batch(val_ds, device)

    # First 8 training frames for gradient diagnostic
    tr_items = [train_ds[i] for i in range(min(8, len(train_ds)))]
    tr_b = {k: torch.stack([it[k] for it in tr_items], dim=0).to(device) for k in tr_items[0]}

    gt_lin = expm1_decompress(val_b["target_indirect_log"], exposure_k=val_b["exposure_k"], s_hdr=val_ds.s_hdr)
    masks = compute_region_masks(
        val_b["normal_cs"], val_b["disparity"], val_b["direct_linear"], gt_lin, val_b["target_indirect_log"], val_b["fg_mask"]
    )

    targets = [
        "exp2_hit_neuralgi_40",
        "exp5_slot_router_40",
        "exp5b_slot_no_geom",
        "exp5c_slot_decoupled_geom",
        "exp5b_3000",
        "exp5b_bal",
        "exp5c_bal",
    ]
    report: Dict[str, Dict] = {}
    for name in targets:
        ckpt_path = os.path.join(args.runs_dir, name, "ckpt_latest.pt")
        if not os.path.isfile(ckpt_path):
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = HiTNeuralGIConfig.from_dict(ckpt["config"])
        model = HiTNeuralGI(cfg).to(device).eval()
        model.load_state_dict(ckpt["model"])
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(val_b["x"])
        g_stats = _group_stats_and_region_density(out["A_raw"], masks, cfg.patch_size)
        del model
        grads = _grad_norms_by_module(ckpt_path, tr_b, val_ds.s_hdr, device)
        report[name] = {"step": int(ckpt["step"]), **g_stats, "grads": grads}

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    os.makedirs(args.gallery_dir, exist_ok=True)
    for gname in ("exp5b_slot_no_geom", "exp5b_3000", "exp5b_bal", "exp5c_bal"):
        ck = os.path.join(args.runs_dir, gname, "ckpt_latest.pt")
        if os.path.isfile(ck):
            render_log_density_gallery(ck, val_ds, device, os.path.join(args.gallery_dir, f"{gname}_all10.png"))

    print("### Slot Utilization & Region Mean Group Area (Patches/Group — smaller = finer tokens!)")
    print("| Variant | Active/M_cap | Top10 Cov | Entropy | Overall | Dark | Contact AO | Color-Bleed | High-Grad | Router Grad L2 / Max |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for name, d in report.items():
        ga = d["region_mean_group_area"]
        gr = d["grads"]
        print(
            f"| {name} | {d['active_slots_mean']:.1f}/{d['m_cap']} | {d['top10_slot_coverage']:.1%} | "
            f"{d['norm_entropy']:.3f} | {ga['overall']:.1f} | {ga['dark']:.1f} | {ga['contact_ao']:.1f} | "
            f"{ga['color_bleed']:.1f} | {ga['high_grad']:.1f} | {gr['router_grad_l2']:.4f} / {gr['router_grad_max']:.4f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
