"""Pack rendered raw frames (.npz) into fp16 Safetensors shards + stats.json + qc_report.json.

Usage:
  python -m dataprep.pack_shards --raw-dir data/raw/overfit_50 --out-dir data/shards/overfit_50 \
      --shard-prefix overfit_50_256 --shard-size 50 --s-hdr 4.0
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
from typing import Dict, List

import numpy as np

from .normalize import DEFAULT_S_HDR, normalize_frame_np, qc_frame_np
from .safetensors_io import save_safetensors_numpy


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_raw_npz_dir(
    raw_dir: str,
    out_dir: str,
    shard_prefix: str = "overfit_50_256",
    shard_size: int = 128,
    s_hdr: float = DEFAULT_S_HDR,
    include_roughness: bool = False,
    shuffle: bool = False,
    seed: int = 42,
) -> Dict:
    frame_paths = sorted(glob.glob(os.path.join(raw_dir, "**", "frame.npz"), recursive=True))
    if not frame_paths:
        raise FileNotFoundError(f"No frame.npz files found under {raw_dir}")
    if shuffle:
        random.Random(seed).shuffle(frame_paths)

    os.makedirs(out_dir, exist_ok=True)
    accepted: List[Dict[str, np.ndarray]] = []
    qc_records = []
    n_rejected = 0

    for fp in frame_paths:
        d = np.load(fp)
        passed, metrics = qc_frame_np(
            albedo=d["albedo"],
            normal_cs=d["normal_cs"],
            depth=d["depth"],
            direct_linear=d["direct_linear"],
            indirect_linear=d["indirect_linear"],
            final_linear=d["final_linear"],
            fg_mask=d["mask"],
            environment=d["environment"] if "environment" in d else None,
            s_hdr=s_hdr,
        )
        qc_records.append({"frame": os.path.relpath(fp, raw_dir), "passed": passed, "metrics": metrics})
        if not passed:
            n_rejected += 1
            continue

        norm = normalize_frame_np(
            albedo=d["albedo"],
            normal_cs=d["normal_cs"],
            depth=d["depth"],
            direct_linear=d["direct_linear"],
            indirect_linear=d["indirect_linear"],
            fg_mask=d["mask"],
            s_hdr=s_hdr,
            roughness=d["roughness"] if (include_roughness and "roughness" in d) else None,
        )
        accepted.append(norm)

    if not accepted:
        raise RuntimeError(f"0/{len(frame_paths)} frames passed QC!")

    shards_info = []
    for shard_idx, start in enumerate(range(0, len(accepted), shard_size)):
        chunk = accepted[start : start + shard_size]
        tensors = {
            "albedo": np.stack([c["albedo"] for c in chunk], axis=0).astype(np.float16),
            "normal_cs": np.stack([c["normal_cs"] for c in chunk], axis=0).astype(np.float16),
            "disparity": np.stack([c["disparity"] for c in chunk], axis=0).astype(np.float16),
            "direct_log": np.stack([c["direct_log"] for c in chunk], axis=0).astype(np.float16),
            "indirect_log": np.stack([c["indirect_log"] for c in chunk], axis=0).astype(np.float16),
            "direct_linear": np.stack([c["direct_linear"] for c in chunk], axis=0).astype(np.float16),
            "mask": np.stack([c["mask"] for c in chunk], axis=0).astype(np.uint8),
            "exposure_k": np.stack([c["exposure_k"] for c in chunk], axis=0).astype(np.float32),
        }
        if include_roughness and "roughness" in chunk[0]:
            tensors["roughness"] = np.stack([c["roughness"] for c in chunk], axis=0).astype(np.float16)

        shard_name = f"{shard_prefix}_{shard_idx:04d}.safetensors"
        shard_path = os.path.join(out_dir, shard_name)
        n_bytes = save_safetensors_numpy(
            tensors,
            shard_path,
            metadata={"s_hdr": str(s_hdr), "num_frames": str(len(chunk)), "format": "hit_neuralgi_dspec_v1.0"},
        )
        shards_info.append({
            "file": shard_name,
            "num_frames": len(chunk),
            "bytes": n_bytes,
            "sha256": _sha256_file(shard_path),
        })

    stats = {
        "dspec_version": "dspec-v1.0",
        "s_hdr": float(s_hdr),
        "num_total": len(frame_paths),
        "num_accepted": len(accepted),
        "num_rejected": n_rejected,
        "exposure_k_mean": float(np.mean([float(c["exposure_k"]) for c in accepted])),
        "shards": shards_info,
    }
    for fname in ("stats.json", f"stats_{shard_prefix}.json"):
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    qc_payload = {"num_accepted": len(accepted), "num_rejected": n_rejected, "frames": qc_records}
    for fname in ("qc_report.json", f"qc_report_{shard_prefix}.json"):
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            json.dump(qc_payload, f, indent=2)
    return stats


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--shard-prefix", default="overfit_50_256")
    p.add_argument("--shard-size", type=int, default=128)
    p.add_argument("--s-hdr", type=float, default=DEFAULT_S_HDR)
    p.add_argument("--include-roughness", action="store_true")
    p.add_argument("--shuffle", action="store_true", help="Shuffle discovered frame paths across scenes before sharding")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    stats = pack_raw_npz_dir(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        shard_prefix=args.shard_prefix,
        shard_size=args.shard_size,
        s_hdr=args.s_hdr,
        include_roughness=args.include_roughness,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    print(f"[PASS] Packed {stats['num_accepted']}/{stats['num_total']} frames into {len(stats['shards'])} shard(s) at {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
