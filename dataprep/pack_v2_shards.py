"""Pack V2 raw 14-ch frames & L-frame temporal clips into float16 Safetensors shards."""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
from typing import Dict, List

import numpy as np

from .normalize import DEFAULT_S_HDR, compute_exposure_k_np
from .normalize_v2 import normalize_frame_v2_np, qc_frame_v2_np
from .pack_shards import _sha256_file
from .safetensors_io import save_safetensors_numpy

_FLOAT16_KEYS_BASE = (
    "albedo",
    "normal_cs",
    "disparity",
    "direct_log",
    "roughness",
    "env_hint_log",
    "env_hint_linear",
    "indirect_full_log",
    "indirect_diffuse_log",
    "direct_linear",
    "motion_uv",
)


def _qc_raw(d: np.lib.npyio.NpzFile, s_hdr: float) -> tuple[bool, Dict[str, float]]:
    ind_full = d["indirect_full"] if "indirect_full" in d else d["indirect_linear"]
    return qc_frame_v2_np(
        albedo=d["albedo"],
        normal_cs=d["normal_cs"],
        depth=d["depth"],
        direct_linear=d["direct_linear"],
        indirect_full=ind_full,
        final_linear=d["final_linear"],
        fg_mask=d["mask"],
        roughness=d["roughness"],
        env_hint_linear=d["env_hint_linear"],
        environment=d["environment"] if "environment" in d else None,
        motion_uv=d["motion_uv"] if "motion_uv" in d else None,
        s_hdr=s_hdr,
    )


def _norm_raw(d: np.lib.npyio.NpzFile, s_hdr: float, exposure_k_override: float | None = None) -> Dict[str, np.ndarray]:
    ind_full = d["indirect_full"] if "indirect_full" in d else d["indirect_linear"]
    ind_diff = d["indirect_diffuse"] if "indirect_diffuse" in d else ind_full
    return normalize_frame_v2_np(
        albedo=d["albedo"],
        normal_cs=d["normal_cs"],
        depth=d["depth"],
        direct_linear=d["direct_linear"],
        indirect_full=ind_full,
        indirect_diffuse=ind_diff,
        roughness=d["roughness"],
        env_hint_linear=d["env_hint_linear"],
        fg_mask=d["mask"],
        motion_uv=d["motion_uv"] if "motion_uv" in d else None,
        exposure_k_override=exposure_k_override,
        s_hdr=s_hdr,
    )


def pack_v2_single_dir(
    raw_dir: str,
    out_dir: str,
    shard_prefix: str = "v3_single_256",
    shard_size: int = 128,
    s_hdr: float = DEFAULT_S_HDR,
    shuffle: bool = False,
    seed: int = 42,
) -> Dict:
    frame_paths = sorted(glob.glob(os.path.join(raw_dir, "**", "frame.npz"), recursive=True))
    if not frame_paths:
        raise FileNotFoundError(f"No frame.npz files found under {raw_dir}")
    if shuffle:
        random.Random(seed).shuffle(frame_paths)

    os.makedirs(out_dir, exist_ok=True)
    buf: List[Dict[str, np.ndarray]] = []
    qc_records = []
    n_accepted = 0
    n_rejected = 0
    k_sum = 0.0
    shards_info = []
    shard_idx = 0

    def _flush_single_shard(chunk: List[Dict[str, np.ndarray]], idx: int) -> None:
        tensors = {
            k: np.stack([c[k] for c in chunk], axis=0).astype(np.float16)
            for k in _FLOAT16_KEYS_BASE
        }
        tensors["mask"] = np.stack([c["mask"] for c in chunk], axis=0).astype(np.uint8)
        tensors["exposure_k"] = np.stack([c["exposure_k"] for c in chunk], axis=0).astype(np.float32)

        shard_name = f"{shard_prefix}_{idx:04d}.safetensors"
        shard_path = os.path.join(out_dir, shard_name)
        n_bytes = save_safetensors_numpy(
            tensors,
            shard_path,
            metadata={"s_hdr": str(s_hdr), "num_frames": str(len(chunk)), "format": "hit_neuralgi_v2_single"},
        )
        shards_info.append({
            "file": shard_name,
            "num_frames": len(chunk),
            "bytes": n_bytes,
            "sha256": _sha256_file(shard_path),
        })
        print(f"[pack_v2_shards] flushed {shard_name} ({len(chunk)} frames, {n_bytes / (1024 * 1024):.1f} MiB)", flush=True)

    for fp in frame_paths:
        with np.load(fp) as d:
            passed, metrics = _qc_raw(d, s_hdr)
            qc_records.append({"frame": os.path.relpath(fp, raw_dir), "passed": passed, "metrics": metrics})
            if not passed:
                n_rejected += 1
                continue
            item = _norm_raw(d, s_hdr)
            buf.append(item)
            n_accepted += 1
            k_sum += float(item["exposure_k"])
            if len(buf) >= shard_size:
                _flush_single_shard(buf, shard_idx)
                shard_idx += 1
                buf.clear()

    if buf:
        _flush_single_shard(buf, shard_idx)
        buf.clear()

    if n_accepted == 0:
        raise RuntimeError(f"0/{len(frame_paths)} v2 single frames passed QC!")

    stats = {
        "dspec_version": "hit_v2_single",
        "s_hdr": float(s_hdr),
        "num_total": len(frame_paths),
        "num_accepted": n_accepted,
        "num_rejected": n_rejected,
        "exposure_k_mean": float(k_sum / n_accepted),
        "shards": shards_info,
    }
    _write_manifests(out_dir, shard_prefix, stats, n_accepted, n_rejected, qc_records)
    return stats


def pack_v2_clip_dir(
    raw_dir: str,
    out_dir: str,
    clip_len: int = 4,
    shard_prefix: str = "v3_clip4_256",
    shard_size: int = 32,
    s_hdr: float = DEFAULT_S_HDR,
    shuffle: bool = False,
    seed: int = 42,
) -> Dict:
    clip_dirs = sorted(glob.glob(os.path.join(raw_dir, "**", "clip_*"), recursive=True))
    clip_dirs = [c for c in clip_dirs if os.path.isdir(c)]
    if not clip_dirs:
        raise FileNotFoundError(f"No clip_* directories found under {raw_dir}")
    if shuffle:
        random.Random(seed).shuffle(clip_dirs)

    os.makedirs(out_dir, exist_ok=True)
    buf: List[Dict[str, np.ndarray]] = []
    qc_records = []
    n_accepted = 0
    n_rejected = 0
    k_sum = 0.0
    shards_info = []
    shard_idx = 0

    def _flush_clip_shard(chunk: List[Dict[str, np.ndarray]], idx: int) -> None:
        tensors = {
            k: np.stack([c[k] for c in chunk], axis=0).astype(np.float16)
            for k in _FLOAT16_KEYS_BASE
        }
        tensors["mask"] = np.stack([c["mask"] for c in chunk], axis=0).astype(np.uint8)
        tensors["exposure_k"] = np.stack([c["exposure_k"] for c in chunk], axis=0).astype(np.float32)

        shard_name = f"{shard_prefix}_{idx:04d}.safetensors"
        shard_path = os.path.join(out_dir, shard_name)
        n_bytes = save_safetensors_numpy(
            tensors,
            shard_path,
            metadata={
                "s_hdr": str(s_hdr),
                "num_clips": str(len(chunk)),
                "clip_len": str(clip_len),
                "format": "hit_neuralgi_v2_clip",
            },
        )
        shards_info.append({
            "file": shard_name,
            "num_clips": len(chunk),
            "bytes": n_bytes,
            "sha256": _sha256_file(shard_path),
        })
        print(f"[pack_v2_shards] flushed {shard_name} ({len(chunk)} clips, {n_bytes / (1024 * 1024):.1f} MiB)", flush=True)

    for cdir in clip_dirs:
        fpaths = [os.path.join(cdir, f"frame_{t:04d}", "frame.npz") for t in range(clip_len)]
        if not all(os.path.isfile(fp) for fp in fpaths):
            n_rejected += 1
            qc_records.append({"clip": os.path.relpath(cdir, raw_dir), "passed": False, "reason": "missing_frames"})
            continue

        raw_list = [np.load(fp) for fp in fpaths]
        try:
            clip_ok = True
            k_vals = []
            for t, d in enumerate(raw_list):
                passed, metrics = _qc_raw(d, s_hdr)
                if not passed:
                    clip_ok = False
                    qc_records.append({
                        "clip": os.path.relpath(cdir, raw_dir),
                        "frame": t,
                        "passed": False,
                        "metrics": metrics,
                    })
                    break
                k_vals.append(compute_exposure_k_np(d["direct_linear"], d["mask"]))

            if not clip_ok:
                n_rejected += 1
                continue

            # Shared constant clip exposure eliminates frame-to-frame AE breathing inside L=4 clips
            k_clip = float(np.median(k_vals))
            norm_frames = [_norm_raw(d, s_hdr, exposure_k_override=k_clip) for d in raw_list]
        finally:
            for d in raw_list:
                d.close()

        clip_dict: Dict[str, np.ndarray] = {
            k: np.stack([nf[k] for nf in norm_frames], axis=0) for k in _FLOAT16_KEYS_BASE
        }
        clip_dict["mask"] = np.stack([nf["mask"] for nf in norm_frames], axis=0)
        clip_dict["exposure_k"] = np.array(k_clip, dtype=np.float32)
        buf.append(clip_dict)
        n_accepted += 1
        k_sum += k_clip
        qc_records.append({"clip": os.path.relpath(cdir, raw_dir), "passed": True, "exposure_k": k_clip})
        if len(buf) >= shard_size:
            _flush_clip_shard(buf, shard_idx)
            shard_idx += 1
            buf.clear()

    if buf:
        _flush_clip_shard(buf, shard_idx)
        buf.clear()

    if n_accepted == 0:
        raise RuntimeError(f"0/{len(clip_dirs)} v2 clips passed QC!")

    stats = {
        "dspec_version": "hit_v2_clip",
        "clip_len": clip_len,
        "s_hdr": float(s_hdr),
        "num_total_clips": len(clip_dirs),
        "num_accepted_clips": n_accepted,
        "num_rejected_clips": n_rejected,
        "exposure_k_mean": float(k_sum / n_accepted),
        "shards": shards_info,
    }
    _write_manifests(out_dir, shard_prefix, stats, n_accepted, n_rejected, qc_records)
    return stats


def _write_manifests(out_dir: str, prefix: str, stats: dict, n_acc: int, n_rej: int, qc_records: list) -> None:
    for fname in ("stats.json", f"stats_{prefix}.json"):
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    qc_payload = {"num_accepted": n_acc, "num_rejected": n_rej, "records": qc_records}
    for fname in ("qc_report.json", f"qc_report_{prefix}.json"):
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            json.dump(qc_payload, f, indent=2)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mode", default="single", choices=["single", "clip"])
    p.add_argument("--clip-len", type=int, default=4)
    p.add_argument("--shard-prefix", default="v3_single_256")
    p.add_argument("--shard-size", type=int, default=128)
    p.add_argument("--s-hdr", type=float, default=DEFAULT_S_HDR)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.mode == "single":
        stats = pack_v2_single_dir(
            raw_dir=args.raw_dir,
            out_dir=args.out_dir,
            shard_prefix=args.shard_prefix,
            shard_size=args.shard_size,
            s_hdr=args.s_hdr,
            shuffle=args.shuffle,
            seed=args.seed,
        )
        print(
            f"[pack_v2_shards] single accepted={stats['num_accepted']}/{stats['num_total']} "
            f"k_mean={stats['exposure_k_mean']:.3f} shards={len(stats['shards'])}"
        )
    else:
        stats = pack_v2_clip_dir(
            raw_dir=args.raw_dir,
            out_dir=args.out_dir,
            clip_len=args.clip_len,
            shard_prefix=args.shard_prefix,
            shard_size=args.shard_size,
            s_hdr=args.s_hdr,
            shuffle=args.shuffle,
            seed=args.seed,
        )
        print(
            f"[pack_v2_shards] clip({args.clip_len}) accepted={stats['num_accepted_clips']}/{stats['num_total_clips']} "
            f"k_mean={stats['exposure_k_mean']:.3f} shards={len(stats['shards'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
