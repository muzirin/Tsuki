"""Visual & QC audit tool for rendered raw frames (`frame_XXXX/frame.npz`).

Generates a 4-column horizontal contact sheet:
  Direct ACES | Indirect ACES | Final Beauty ACES | Normal_CS

Usage:
  python -m src.render.preview_probe --in-dir /tmp/preview_5f/classroom --out-png /tmp/preview_5f/classroom_grid.png
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from PIL import Image

from dataprep.normalize import compute_exposure_k_np, qc_frame_np


def _aces_narkowicz_srgb(hdr_chw: np.ndarray, k: float) -> np.ndarray:
    x = np.maximum(hdr_chw.astype(np.float32) * float(k), 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    y = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    srgb = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1.0 / 2.4) - 0.055)
    hwc = np.transpose(np.clip(srgb, 0.0, 1.0), (1, 2, 0))
    return (hwc * 255.0 + 0.5).astype(np.uint8)


def _normal_to_u8(nrm_chw: np.ndarray) -> np.ndarray:
    vis = np.clip(nrm_chw.astype(np.float32) * 0.5 + 0.5, 0.0, 1.0)
    return (np.transpose(vis, (1, 2, 0)) * 255.0 + 0.5).astype(np.uint8)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", required=True)
    p.add_argument("--out-png", required=True)
    p.add_argument("--max-frames", type=int, default=8)
    args = p.parse_args()

    paths = sorted(glob.glob(os.path.join(args.in_dir, "frame_*", "frame.npz")))[: args.max_frames]
    if not paths:
        raise FileNotFoundError(f"No frame.npz files found under {args.in_dir}")

    rows = []
    n_pass = 0
    for fp in paths:
        d = np.load(fp)
        env = d["environment"] if "environment" in d else np.zeros_like(d["direct_linear"])
        ok, m = qc_frame_np(
            albedo=d["albedo"],
            normal_cs=d["normal_cs"],
            depth=d["depth"],
            direct_linear=d["direct_linear"],
            indirect_linear=d["indirect_linear"],
            final_linear=d["final_linear"],
            fg_mask=d["mask"],
            environment=env,
        )
        n_pass += int(ok)
        k = compute_exposure_k_np(d["direct_linear"], d["mask"])
        dir_mean = float(d["direct_linear"].mean())
        ind_mean = float(d["indirect_linear"].mean())
        print(
            f"[preview_probe] {os.path.basename(os.path.dirname(fp))} QC={ok} "
            f"fg={m['fg_coverage']:.3f} bad_n={m['bad_norm_frac']:.5f} "
            f"k={k:.2f} dir_mean={dir_mean:.3f} ind_mean={ind_mean:.3f}"
        )
        row_img = np.concatenate(
            [
                _aces_narkowicz_srgb(d["direct_linear"], k),
                _aces_narkowicz_srgb(d["indirect_linear"] * 2.5, k),
                _aces_narkowicz_srgb(d["final_linear"], k),
                _normal_to_u8(d["normal_cs"]),
            ],
            axis=1,
        )
        rows.append(row_img)

    sheet = np.concatenate(rows, axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_png)), exist_ok=True)
    Image.fromarray(sheet).save(args.out_png)
    print(f"[PASS] Saved {len(paths)}-frame preview ({n_pass}/{len(paths)} QC PASS) -> {args.out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
