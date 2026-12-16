"""Inference, JBU Upsampling, Quantitative Blind Metrics & Showcase Video Encoder for Full Intel PBR Scenes.

Processes rendered raw frame sequences (`frame_XXXX/frame.npz`) at 512x512 with
`exp5c_bal` (256^2 model + 2x JBU) using a fixed scene-wide exposure `K_ref`
for flicker-free videos, saving under `--out-dir`:
  - `<scene>_4panel.mp4` (2048x544, 24fps H.264): Direct | GT Cycles | HiT-NeuralGI + JBU | Super-Patch Grouping
  - `<scene>_split_wipe.mp4` (512x544, 24fps H.264): Animated vertical wipe Direct <-> Ours <-> GT
  - `<scene>_keyframes.png`: 6-keyframe visual audit strip
  - `intel_pbr_showcase_metrics.json`: Full 120-frame PSNR / HDR-PSNR / SSIM / AlexNet LPIPS / High-Grad PSNR & active slot stats

Usage:
  python -m eval.make_intel_showcase_video \
      --ckpt runs/stage3_v2/exp5c_bal/ckpt_best.pt \
      --scenes intel_sponza_full=data/raw/intel_showcase/intel_sponza_full \
               jungle_ruins_full=data/raw/intel_showcase/jungle_ruins_full \
      --out-dir runs/stage3_v2/intel_pbr_showcase
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
from typing import Dict, List

import lpips
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from dataprep.normalize import (
    DEFAULT_S_HDR,
    compute_exposure_k_np,
    log1p_compress_np,
    normalize_frame_np,
)
from eval.eval_regions import compute_region_masks
from eval.eval_stage3_v2 import _disparity_to_depth_proxy, _downsample_x_512_to_256
from model import HiTNeuralGI, HiTNeuralGIConfig, JointBilateralUpsampler
from train.losses import ssim as torch_ssim
from train.tonemap import composite_beauty, expm1_decompress, tonemap_srgb
from train.vis import render_superpatch_and_density, save_rgb_png


def _find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("Neither system ffmpeg nor imageio_ffmpeg is available") from exc


def _encode_mp4_frames(frames_u8: List[np.ndarray], out_mp4: str, fps: int = 24) -> None:
    if not frames_u8:
        raise ValueError(f"No frames to encode for {out_mp4}")
    ffmpeg_exe = _find_ffmpeg()
    h, w, _ = frames_u8[0].shape
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "17",
        "-preset", "medium",
        "-movflags", "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames_u8:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (exit={ret}) for {out_mp4}:\n{stderr}")
    except Exception:
        proc.kill()
        raise


def _add_banner(img_u8: np.ndarray, labels: List[str], banner_h: int = 32) -> np.ndarray:
    h, w, _ = img_u8.shape
    bar = Image.new("RGB", (w, banner_h), (20, 24, 30))
    draw = ImageDraw.Draw(bar)
    col_w = w // max(1, len(labels))
    for i, text in enumerate(labels):
        draw.text((i * col_w + 10, 9), text, fill=(238, 242, 246))
    return np.concatenate([np.array(bar, dtype=np.uint8), img_u8], axis=0)


@torch.no_grad()
def process_scene(
    scene_name: str,
    raw_dir: str,
    model: HiTNeuralGI,
    cfg: HiTNeuralGIConfig,
    jbu: JointBilateralUpsampler,
    lpips_fn: lpips.LPIPS,
    device: torch.device,
    out_dir: str,
    fps: int = 24,
) -> Dict:
    frame_dirs = sorted(glob.glob(os.path.join(raw_dir, "frame_*")))
    if not frame_dirs:
        raise FileNotFoundError(f"No frame_* dirs found under {raw_dir}")

    # Pass 1: Fixed sequence exposure K_ref (median across all frames) + 99th pct GT indirect peak
    ks = []
    gt_inds_sample = []
    stride_peak = max(1, len(frame_dirs) // 30)
    for idx, fdir in enumerate(frame_dirs):
        d = np.load(os.path.join(fdir, "frame.npz"))
        ks.append(compute_exposure_k_np(d["direct_linear"], d["mask"]))
        if idx % stride_peak == 0:
            gt_inds_sample.append(np.maximum(d["indirect_linear"], 0.0))
    k_ref = float(np.median(ks))
    gt_peak = max(float(np.percentile(np.stack(gt_inds_sample).reshape(-1), 99.0)), 1.0)
    print(f"[intel_video] {scene_name}: {len(frame_dirs)} frames, fixed k_ref={k_ref:.3f}, gt_peak={gt_peak:.3f}")

    acc: Dict[str, Dict[str, float]] = {}
    for mode in ("bilinear", "jbu"):
        acc[mode] = {"tm_sq": 0.0, "lin_sq": 0.0, "px": 0.0, "hg_tm_sq": 0.0, "hg_px": 0.0, "ssim_sum": 0.0, "lpips_sum": 0.0}
    active_slots: List[float] = []

    frames_4panel: List[np.ndarray] = []
    frames_wipe: List[np.ndarray] = []
    n_total = len(frame_dirs)

    for idx, fdir in enumerate(frame_dirs):
        d = np.load(os.path.join(fdir, "frame.npz"))
        norm = normalize_frame_np(
            albedo=d["albedo"],
            normal_cs=d["normal_cs"],
            depth=d["depth"],
            direct_linear=d["direct_linear"],
            indirect_linear=d["indirect_linear"],
            fg_mask=d["mask"],
            s_hdr=DEFAULT_S_HDR,
        )
        # Override exposure_k to fixed k_ref for consistent sequence luminance
        dir_log_ref = log1p_compress_np(d["direct_linear"], exposure_k=k_ref, s_hdr=DEFAULT_S_HDR)
        ind_log_ref = log1p_compress_np(np.maximum(d["indirect_linear"], 0.0), exposure_k=k_ref, s_hdr=DEFAULT_S_HDR)
        x_np = np.concatenate([norm["albedo"], norm["normal_cs"], norm["disparity"], dir_log_ref], axis=0)

        x_full = torch.from_numpy(x_np).unsqueeze(0).to(device)
        gt_log_full = torch.from_numpy(ind_log_ref).unsqueeze(0).to(device).float()
        d_lin_full = torch.from_numpy(norm["direct_linear"]).unsqueeze(0).to(device).float()
        nrm_full = torch.from_numpy(norm["normal_cs"]).unsqueeze(0).to(device).float()
        disp_full = torch.from_numpy(norm["disparity"]).unsqueeze(0).to(device).float()
        fg_full = torch.from_numpy(norm["mask"].astype(np.float32)).unsqueeze(0).to(device).float()
        k_t = torch.tensor([k_ref], device=device, dtype=torch.float32)

        _, _, h_full, w_full = x_full.shape
        x_256 = _downsample_x_512_to_256(x_full, fg_full) if (h_full != 256 or w_full != 256) else x_full

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x_256)

        pred_ind_256 = expm1_decompress(out["pred_indirect_log"].float(), exposure_k=k_t, s_hdr=DEFAULT_S_HDR)
        gt_ind_full = expm1_decompress(gt_log_full, exposure_k=k_t, s_hdr=DEFAULT_S_HDR)
        f_gt = tonemap_srgb(composite_beauty(d_lin_full, gt_ind_full, fg_full) * k_ref)

        masks = compute_region_masks(nrm_full, disp_full, d_lin_full, gt_ind_full, gt_log_full, fg_full)
        m_ov = masks["overall"].float()
        m_hg = masks["high_grad"].float()
        z_proxy = _disparity_to_depth_proxy(disp_full, fg_full)

        pred_bili = F.interpolate(pred_ind_256, size=(h_full, w_full), mode="bilinear", align_corners=False) * m_ov
        pred_jbu = jbu(pred_ind_256, nrm_full, z_proxy, mask_full=fg_full)

        f_jbu = tonemap_srgb(composite_beauty(d_lin_full, pred_jbu, fg_full) * k_ref)
        f_bili = tonemap_srgb(composite_beauty(d_lin_full, pred_bili, fg_full) * k_ref)

        for mode, f_pred, p_ind in (("bilinear", f_bili, pred_bili), ("jbu", f_jbu, pred_jbu)):
            acc[mode]["ssim_sum"] += float(torch_ssim(f_pred, f_gt).item())
            acc[mode]["lpips_sum"] += float(lpips_fn(f_pred * 2.0 - 1.0, f_gt * 2.0 - 1.0).mean().item())
            acc[mode]["px"] += float(m_ov.sum().item())
            acc[mode]["tm_sq"] += float((((f_pred - f_gt) ** 2) * m_ov).sum().item())
            acc[mode]["lin_sq"] += float((((p_ind - gt_ind_full) ** 2) * m_ov).sum().item())
            acc[mode]["hg_px"] += float(m_hg.sum().item())
            acc[mode]["hg_tm_sq"] += float((((f_pred - f_gt) ** 2) * m_hg).sum().item())

        if out["A_raw"] is not None:
            hard_gid = out["A_raw"][0].detach().float().cpu().numpy().argmax(axis=0)
            active_slots.append(float((np.bincount(hard_gid, minlength=out["A_raw"].shape[1]) > 0).sum()))

        def to_u8(t: torch.Tensor) -> np.ndarray:
            arr = t[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
            return (arr * 255.0 + 0.5).astype(np.uint8)

        p_dir_u8 = to_u8(tonemap_srgb(d_lin_full * k_ref))
        p_gt_u8 = to_u8(f_gt)
        p_our_u8 = to_u8(f_jbu)

        if out["A_raw"] is not None:
            f_our_256 = F.interpolate(f_jbu, size=(256, 256), mode="area")
            p_our_256_u8 = to_u8(f_our_256)
            p_sup_256, _ = render_superpatch_and_density(out["A_raw"][0], p_our_256_u8, patch_size=cfg.patch_size)
            sx = max(1, w_full // 256)
            sy = max(1, h_full // 256)
            p_sup_u8 = np.repeat(np.repeat(p_sup_256, sy, axis=0), sx, axis=1)[:h_full, :w_full]
        else:
            p_sup_u8 = p_our_u8.copy()

        row_4p = np.concatenate([p_dir_u8, p_gt_u8, p_our_u8, p_sup_u8], axis=1)
        frames_4panel.append(
            _add_banner(
                row_4p,
                [
                    f"Direct Only ({scene_name} f{idx:03d}/{n_total})",
                    "GT Cycles (Full PBR, 128 SPP+OIDN)",
                    "HiT-NeuralGI (exp5c_bal) + 2x JBU",
                    "Super-Patch Grouping (40%)",
                ],
                banner_h=32,
            )
        )

        # Animated split-wipe (first half Direct <-> Ours, second half GT Cycles <-> Ours)
        half = max(1, n_total // 2)
        if idx < half:
            phase = float(idx) / float(max(1, half - 1))
            split_x = int(round((0.5 - 0.5 * math.cos(2.0 * math.pi * phase)) * (w_full - 1)))
            left_img, right_img = p_dir_u8, p_our_u8
            wipe_title = f"Split Wipe: Direct Only (L)  |  HiT-NeuralGI + JBU (R)  [f{idx:03d}]"
        else:
            phase = float(idx - half) / float(max(1, n_total - half - 1))
            split_x = int(round((0.5 - 0.5 * math.cos(2.0 * math.pi * phase)) * (w_full - 1)))
            left_img, right_img = p_gt_u8, p_our_u8
            wipe_title = f"Split Wipe: GT Cycles PBR (L)  |  HiT-NeuralGI + JBU (R)  [f{idx:03d}]"

        wipe_fr = right_img.copy()
        if split_x > 0:
            wipe_fr[:, :split_x] = left_img[:, :split_x]
        x0 = max(0, split_x - 1)
        x1 = min(w_full, split_x + 2)
        wipe_fr[:, x0:x1] = 255
        frames_wipe.append(_add_banner(wipe_fr, [wipe_title], banner_h=32))

    _encode_mp4_frames(frames_4panel, os.path.join(out_dir, f"{scene_name}_4panel.mp4"), fps=fps)
    _encode_mp4_frames(frames_wipe, os.path.join(out_dir, f"{scene_name}_split_wipe.mp4"), fps=fps)

    # Keyframes gallery PNG (6 evenly spaced frames, banner atop)
    key_idxs = sorted(set(min(n_total - 1, round(i * (n_total - 1) / 5.0)) for i in range(6)))
    raw_rows = [frames_4panel[i][32:, :, :] for i in key_idxs]
    key_sheet = _add_banner(
        np.concatenate(raw_rows, axis=0),
        [
            f"Direct Only ({scene_name})",
            "GT Cycles (Full PBR, 128 SPP+OIDN)",
            "HiT-NeuralGI (exp5c_bal) + 2x JBU",
            "Super-Patch Grouping (40%)",
        ],
        banner_h=32,
    )
    save_rgb_png(key_sheet, os.path.join(out_dir, f"{scene_name}_keyframes.png"))

    stats: Dict = {
        "num_frames": n_total,
        "fixed_exposure_k": round(k_ref, 4),
        "gt_peak_99": round(gt_peak, 4),
        "active_slots_mean": round(float(np.mean(active_slots)), 1) if active_slots else None,
    }
    for mode in ("bilinear", "jbu"):
        ov_d = max(acc[mode]["px"], 1.0) * 3.0
        hg_d = max(acc[mode]["hg_px"], 1.0) * 3.0
        stats[mode] = {
            "psnr": round(float(10.0 * np.log10(1.0 / max(acc[mode]["tm_sq"] / ov_d, 1e-12))), 2),
            "hdr_psnr": round(float(10.0 * np.log10((gt_peak ** 2) / max(acc[mode]["lin_sq"] / ov_d, 1e-12))), 2),
            "ssim": round(acc[mode]["ssim_sum"] / max(n_total, 1), 4),
            "lpips": round(acc[mode]["lpips_sum"] / max(n_total, 1), 4),
            "high_grad_psnr": round(float(10.0 * np.log10(1.0 / max(acc[mode]["hg_tm_sq"] / hg_d, 1e-12))), 2),
        }
    return stats


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--scenes", nargs="+", required=True, help="name=raw_dir pairs")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--fps", type=int, default=24)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = HiTNeuralGIConfig.from_dict(ckpt["config"])
    model = HiTNeuralGI(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])

    jbu = JointBilateralUpsampler(kernel_size=3, sigma_spatial=1.0, sigma_normal=0.25, sigma_depth=0.08).to(device).eval()
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    os.makedirs(args.out_dir, exist_ok=True)

    metrics: Dict = {"ckpt": args.ckpt, "step": int(ckpt.get("step", -1)), "scenes": {}}
    for spec in args.scenes:
        name, rdir = spec.split("=", 1)
        metrics["scenes"][name] = process_scene(
            name, rdir, model, cfg, jbu, lpips_fn, device, args.out_dir, fps=args.fps
        )

    out_json = os.path.join(args.out_dir, "intel_pbr_showcase_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[PASS] Saved Intel PBR showcase videos & metrics -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
