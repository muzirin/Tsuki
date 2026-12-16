"""Generate Hero Figures #2, #3 & Architecture Schematic for HiT-NeuralGI Paper.

Outputs under `--out-dir`:
  - `hero2_pareto.png` / `hero2_pareto.svg`: Speed-vs-Quality Pareto across 6 baselines
  - `hero3_dynamic_light.gif` / `hero3_dynamic_light_strip.png`: 24-frame moving-sun demo
  - `fig_architecture.svg` / `fig_architecture.png`: End-to-end architecture schematic

Usage:
  python -m eval.make_paper_figures \
      --eval-json runs/stage3_v2/eval_report_full/stage3_v2_eval_full.json \
      --ckpt runs/stage3_v2/exp5c_bal/ckpt_best.pt \
      --dyn-dir data/raw/dynamic_light_classroom \
      --out-dir runs/stage3_v2/paper_figures
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Tuple

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw
import torch

from dataprep.normalize import (
    DEFAULT_S_HDR,
    compute_exposure_k_np,
    log1p_compress_np,
    normalize_frame_np,
)
from model import HiTNeuralGI, HiTNeuralGIConfig
from train.tonemap import composite_beauty, expm1_decompress, tonemap_srgb
from train.vis import render_superpatch_and_density, save_rgb_png


RUN_STYLE = {
    "exp5c_bal": {
        "label": "SlotRouter + L_bal (Ours, 40%)",
        "color": "#0072B2",
        "marker": "*",
        "size": 260,
        "offset_a": (-4, 14),
        "offset_b": (10, 4),
    },
    "exp5b_slot_no_geom": {
        "label": "SlotRouter No-Geom (40%)",
        "color": "#009E73",
        "marker": "D",
        "size": 110,
        "offset_a": (-8, 12),
        "offset_b": (-10, -18),
    },
    "exp1_uniform_vit": {
        "label": "Uniform ViT (100%)",
        "color": "#E69F00",
        "marker": "s",
        "size": 110,
        "offset_a": (12, -8),
        "offset_b": (-6, -24),
    },
    "exp6_conv_unet": {
        "label": "ConvNeXt U-Net (29.3M)",
        "color": "#CC79A7",
        "marker": "^",
        "size": 120,
        "offset_a": (10, -20),
        "offset_b": (6, 16),
    },
    "exp3_no_geom_router": {
        "label": "Bipartite No-Geom (40%)",
        "color": "#D55E00",
        "marker": "o",
        "size": 95,
        "offset_a": (10, 6),
        "offset_b": (10, -10),
    },
    "exp2_hit_neuralgi_40": {
        "label": "Bipartite Geom (40%)",
        "color": "#7F7F7F",
        "marker": "v",
        "size": 95,
        "offset_a": (10, -12),
        "offset_b": (10, 10),
    },
}


def make_hero2_pareto(eval_json_path: str, out_dir: str, ckpt_tag: str = "last") -> None:
    """Create 2-panel Latency-Quality Pareto plot (`hero2_pareto.png/.svg`)."""
    with open(eval_json_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    runs = report.get("runs", {})
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.5,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)

    pts_a: List[Tuple[float, float, str]] = []
    pts_b: List[Tuple[float, float, str]] = []
    bright_key = "val_breakfast_bright"

    for rname, st in RUN_STYLE.items():
        if rname not in runs:
            continue
        re = runs[rname]
        eff = re.get("efficiency", {})
        c256 = eff.get("compile_256", {})
        lat = float(c256.get("median_ms", 0.0))
        fps = float(c256.get("fps", 0.0))
        gflops = eff.get("gflops")
        tag_data = re.get("256", {}).get(ckpt_tag) or re.get("256", {}).get("best", {})
        if lat <= 0.0 or not tag_data:
            continue

        sp = tag_data.get("test_sponza", {})
        sp_psnr = float(sp.get("regions", {}).get("overall", {}).get("psnr", 0.0))
        gf_txt = f", {gflops:.1f} GF" if gflops is not None else ""

        ax1.scatter(
            lat,
            sp_psnr,
            s=st["size"],
            c=st["color"],
            marker=st["marker"],
            edgecolors="black",
            linewidths=0.9,
            zorder=4,
            label=st["label"],
        )
        dx, dy = st["offset_a"]
        ha_a = "center" if rname == "exp5c_bal" else ("right" if rname == "exp5b_slot_no_geom" else "left")
        ax1.annotate(
            f"{st['label'].split(' (')[0]}\n({lat:.2f}ms / {fps:.0f}FPS{gf_txt})",
            (lat, sp_psnr),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.0,
            color="#222222",
            ha=ha_a,
        )
        pts_a.append((lat, sp_psnr, rname))

        # Panel B: Prefer val_breakfast_bright LPIPS, fallback to test_sponza LPIPS
        ds_b = tag_data.get(bright_key) or tag_data.get("test_sponza", {})
        b_lpips = ds_b.get("lpips")
        if b_lpips is not None:
            ax2.scatter(
                lat,
                float(b_lpips),
                s=st["size"],
                c=st["color"],
                marker=st["marker"],
                edgecolors="black",
                linewidths=0.9,
                zorder=4,
            )
            dx2, dy2 = st["offset_b"]
            ha_b = "right" if dx2 < -8 else "left"
            ax2.annotate(
                f"{st['label'].split(' (')[0]}\n({float(b_lpips):.4f})",
                (lat, float(b_lpips)),
                textcoords="offset points",
                xytext=(dx2, dy2),
                fontsize=8.0,
                color="#222222",
                ha=ha_b,
            )
            pts_b.append((lat, float(b_lpips), rname))

    # Pareto frontiers
    if pts_a:
        pts_a.sort(key=lambda x: x[0])
        frontier_a = []
        best_y = -1e9
        for lat, y, _ in pts_a:
            if y >= best_y:
                frontier_a.append((lat, y))
                best_y = y
        if len(frontier_a) >= 2:
            ax1.plot(
                [p[0] for p in frontier_a],
                [p[1] for p in frontier_a],
                linestyle="--",
                color="#0072B2",
                alpha=0.65,
                linewidth=1.5,
                label="Pareto Frontier",
            )

    if pts_b:
        pts_b.sort(key=lambda x: x[0])
        frontier_b = []
        best_y = 1e9
        for lat, y, _ in pts_b:
            if y <= best_y:
                frontier_b.append((lat, y))
                best_y = y
        if len(frontier_b) >= 2:
            ax2.plot(
                [p[0] for p in frontier_b],
                [p[1] for p in frontier_b],
                linestyle="--",
                color="#0072B2",
                alpha=0.65,
                linewidth=1.5,
            )

    ax1.set_title("Unseen Sponza (400f, 256²): Latency vs PSNR ↑")
    ax1.set_xlabel("Compiled Inference Latency (ms / frame @ B=1, BF16 RTX 5090)")
    ax1.set_ylabel("Tonemapped PSNR ↑ (dB)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.margins(x=0.22, y=0.18)
    ax1.text(0.03, 0.94, "← Faster & Better ↑", transform=ax1.transAxes, fontsize=8.5, fontweight="bold", color="#0072B2")

    has_bright = any(bright_key in (r.get("256", {}).get(ckpt_tag) or {}) for r in runs.values())
    title_b = "Breakfast Room Bright (400f, 256²): Latency vs LPIPS ↓" if has_bright else "Unseen Sponza: Latency vs LPIPS ↓"
    ax2.set_title(title_b)
    ax2.set_xlabel("Compiled Inference Latency (ms / frame @ B=1, BF16 RTX 5090)")
    ax2.set_ylabel("Perceptual LPIPS ↓ (AlexNet)")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.margins(x=0.22, y=0.20)
    ax2.text(0.03, 0.06, "← Faster & Better ↓", transform=ax2.transAxes, fontsize=8.5, fontweight="bold", color="#0072B2")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("HiT-NeuralGI Efficiency–Quality Pareto Frontier (30k steps, 30M param budget)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.95])

    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out_dir, f"hero2_pareto.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[PASS] Saved hero2_pareto.png/.svg -> {out_dir}")


@torch.no_grad()
def make_hero3_dynamic_light(ckpt_path: str, dyn_dir: str, out_dir: str, device: torch.device) -> None:
    """Render 24-frame dynamic sunlight GIF + 6-row keyframe paper strip."""
    frame_dirs = sorted(glob.glob(os.path.join(dyn_dir, "frame_*")))
    if not frame_dirs:
        raise FileNotFoundError(f"No frame_* dirs found under {dyn_dir}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = HiTNeuralGIConfig.from_dict(ckpt["config"])
    model = HiTNeuralGI(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])

    # Compute fixed reference exposure across daytime sweep frames so lighting intensity changes stay authentic
    ks = []
    for fdir in frame_dirs[: max(1, len(frame_dirs) - 4)]:
        d = np.load(os.path.join(fdir, "frame.npz"))
        ks.append(compute_exposure_k_np(d["direct_linear"], d["mask"]))
    k_ref = float(np.median(ks))

    panels_gif: List[np.ndarray] = []
    panels_meta: List[Tuple[int, np.ndarray]] = []

    for idx, fdir in enumerate(frame_dirs):
        d = np.load(os.path.join(fdir, "frame.npz"))
        meta_p = os.path.join(fdir, "meta.json")
        az_str = f"frame {idx:02d}"
        if os.path.exists(meta_p):
            with open(meta_p, "r", encoding="utf-8") as mf:
                m = json.load(mf)
            az_str = f"f{idx:02d} | sun az={m.get('sun_azimuth_deg', 0.0):+.0f}° E={m.get('sun_energy', 0.0):.1f}"

        norm = normalize_frame_np(
            albedo=d["albedo"],
            normal_cs=d["normal_cs"],
            depth=d["depth"],
            direct_linear=d["direct_linear"],
            indirect_linear=d["indirect_linear"],
            fg_mask=d["mask"],
            s_hdr=DEFAULT_S_HDR,
        )
        # Override exposure to fixed k_ref for physically consistent sequence brightness
        dir_log_ref = log1p_compress_np(d["direct_linear"], exposure_k=k_ref, s_hdr=DEFAULT_S_HDR)
        x_np = np.concatenate([norm["albedo"], norm["normal_cs"], norm["disparity"], dir_log_ref], axis=0)
        x = torch.from_numpy(x_np).unsqueeze(0).to(device)
        k_t = torch.tensor([k_ref], device=device, dtype=torch.float32)
        fg = torch.from_numpy(norm["mask"].astype(np.float32)).unsqueeze(0).to(device)
        d_lin = torch.from_numpy(norm["direct_linear"]).unsqueeze(0).to(device)
        gt_lin = torch.from_numpy(np.maximum(d["indirect_linear"], 0.0)).unsqueeze(0).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x)
        pred_lin = expm1_decompress(out["pred_indirect_log"].float(), exposure_k=k_t, s_hdr=DEFAULT_S_HDR)

        def to_u8(t_hdr: torch.Tensor) -> np.ndarray:
            arr = tonemap_srgb(t_hdr * k_ref)[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
            return (arr * 255.0 + 0.5).astype(np.uint8)

        p_dir = to_u8(d_lin)
        p_gt = to_u8(composite_beauty(d_lin, gt_lin, fg))
        p_pred = to_u8(composite_beauty(d_lin, pred_lin, fg))
        if out["A_raw"] is not None:
            p_super, _ = render_superpatch_and_density(out["A_raw"][0], p_pred, patch_size=cfg.patch_size)
        else:
            p_super = p_pred.copy()

        row = np.concatenate([p_dir, p_gt, p_pred, p_super], axis=1)
        h, w, _ = row.shape

        # Header banner
        banner = Image.new("RGB", (w, 26), (22, 26, 33))
        draw = ImageDraw.Draw(banner)
        col_w = w // 4
        titles = [f"Direct Only ({az_str})", "GT Cycles (256 SPP)", "HiT-NeuralGI (exp5c_bal)", "Super-Patch Grouping (40%)"]
        for ci, title in enumerate(titles):
            draw.text((ci * col_w + 8, 6), title, fill=(235, 240, 245))
        frame_u8 = np.concatenate([np.array(banner), row], axis=0)
        panels_gif.append(frame_u8)
        panels_meta.append((idx, row))

    gif_path = os.path.join(out_dir, "hero3_dynamic_light.gif")
    imageio.mimsave(gif_path, panels_gif, duration=0.14, loop=0)

    key_idxs = [0, 4, 8, 12, 16, min(len(panels_meta) - 1, 22)]
    key_rows = [panels_meta[i][1] for i in key_idxs if i < len(panels_meta)]
    w_tot = key_rows[0].shape[1]
    hdr_img = Image.new("RGB", (w_tot, 28), (22, 26, 33))
    draw = ImageDraw.Draw(hdr_img)
    col_w = w_tot // 4
    for ci, t in enumerate(["Direct Only", "GT Cycles GI (256 SPP)", "HiT-NeuralGI (exp5c_bal)", "Super-Patch Grouping (40%)"]):
        draw.text((ci * col_w + 8, 7), t, fill=(240, 244, 248))
    strip = np.concatenate([np.array(hdr_img)] + key_rows, axis=0)
    save_rgb_png(strip, os.path.join(out_dir, "hero3_dynamic_light_strip.png"))
    del model
    print(f"[PASS] Saved hero3_dynamic_light.gif + strip -> {out_dir} (k_ref={k_ref:.2f})")


def make_architecture_diagram(out_dir: str) -> None:
    """Draw clean vector architecture diagram (`fig_architecture.svg/.png`)."""
    fig, ax = plt.subplots(figsize=(15.5, 5.4), dpi=300)
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec="#2C3E50"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=3,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1A252F", zorder=4)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.3, color="#34495E", zorder=4)

    def arrow(x1, y1, x2, y2, label="", color="#2C3E50", lpos=None):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3",
            color=color, linewidth=1.4, zorder=2,
        )
        ax.add_patch(arr)
        if label:
            lx, ly = lpos if lpos else ((x1 + x2) / 2, (y1 + y2) / 2 + 1.2)
            ax.text(lx, ly, label, ha="center", va="center", fontsize=7.2, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85), zorder=5)

    def orth_skip(pts, label, color, lpos, ls="--"):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=1.4, linestyle=ls, zorder=2)
        arr = FancyArrowPatch(
            pts[-2], pts[-1],
            arrowstyle="-|>,head_length=5,head_width=3",
            color=color, linewidth=1.4, linestyle=ls, zorder=2,
        )
        ax.add_patch(arr)
        ax.text(lpos[0], lpos[1], label, ha="center", va="center", fontsize=7.4, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92), zorder=5)

    # Main top backbone (y=16..25)
    box(1.5, 16.0, 12.0, 9.0, "G-Buffer + Direct", "Albedo, Normal_CS,\nDisparity, log1p(Direct)\n[B, 10, 256, 256]", "#EAF2F8")
    box(17.5, 16.0, 14.5, 9.0, "1. ShallowPatchEncoder", "PatchEmbed p=8 (N=1024)\n3x Window Local ViT\nD_s=256  [B, 1024, 256]", "#D4EFDF")
    box(36.0, 16.0, 15.0, 9.0, "2. SlotRouter (Primary)", "M=408 Fixed Slots (39.8%)\ntop-2 Soft Merge + L_bal\n-> Neural Radiosity Patches", "#FCF3CF", "#B7950B")
    box(55.0, 16.0, 15.0, 9.0, "3. Bottleneck ViT", "D_b=512, 8x Global Attn\nQK-Norm + Pos/Area Bias\nM=408  (38.7 GFLOPs)", "#FADBD8", "#943126")
    box(74.0, 16.0, 15.0, 9.0, "4. SoftUngroupDecoder", "A^T G_out + Skip Fusion\n2x Refine + HF Expert\n-> pred_indirect_log [256^2]", "#E8DAEF", "#5B2C6F")
    box(92.0, 16.0, 10.8, 9.0, "Full-Res JBU", "Normal/Depth Bilateral\n256^2 -> 512^2 / 1080p\nDirect + Ind -> ACES", "#D6EAF8", "#1B4F72")

    # Secondary branches (y=3.5..10.5)
    box(17.5, 3.5, 14.5, 6.8, "Geometry Key Branch", "Albedo + Normal + Disparity\n(Decoupled Routing Cue)", "#FEF9E7", "#9A7D0A")
    box(74.0, 3.5, 15.0, 6.8, "HighFreqDetailExpert", "Full-Res 3x3 Depthwise/Conv\nResidual + Softplus(beta=5)", "#F5EEF8", "#6C3483")

    arrow(13.9, 20.5, 17.1, 20.5)
    arrow(32.4, 20.5, 35.6, 20.5, "x_enc")
    arrow(51.4, 20.5, 54.6, 20.5, "G_in")
    arrow(70.4, 20.5, 73.6, 20.5, "G_out")
    arrow(89.4, 20.5, 91.6, 20.5, "L_ind")

    # Bottom orthogonal connectors
    orth_skip([(7.5, 15.6), (7.5, 6.9), (17.1, 6.9)], "G-Buffer", "#9A7D0A", (12.2, 8.2), ls="--")
    orth_skip([(32.4, 6.9), (43.5, 6.9), (43.5, 15.6)], "router_feats", "#9A7D0A", (38.0, 8.2), ls="-")
    arrow(81.5, 10.7, 81.5, 15.6, "", "#6C3483")

    # Top orthogonal skip connections (neatly stacked, zero overlap with title)
    orth_skip([(24.75, 25.4), (24.75, 29.2), (81.5, 29.2), (81.5, 25.4)], "Projected Skip (x_enc)", "#1E8449", (53.0, 29.2), ls="--")
    orth_skip([(7.5, 25.4), (7.5, 33.2), (97.4, 33.2), (97.4, 25.4)], "Direct + Full-Res Normal / Depth Guides", "#1B4F72", (53.0, 33.2), ls=":")

    ax.text(52.0, 37.8, "HiT-NeuralGI Architecture (30.18M Params | 4.24 ms @ 256² BF16, 6.85 ms E2E 512² w/ JBU)",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#1A252F")

    for ext in ("svg", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_architecture.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[PASS] Saved fig_architecture.svg/.png -> {out_dir}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-json", required=True)
    p.add_argument("--ckpt", default="")
    p.add_argument("--dyn-dir", default="")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    make_hero2_pareto(args.eval_json, args.out_dir)
    make_architecture_diagram(args.out_dir)
    if args.ckpt and args.dyn_dir and os.path.isdir(args.dyn_dir):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        make_hero3_dynamic_light(args.ckpt, args.dyn_dir, args.out_dir, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
