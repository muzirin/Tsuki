"""Unit tests for Stage 2 dataprep: log1p/expm1 round-trip, RH normal, h-flip n_x negation,
QC gates, and zero-dep Safetensors binary round-trip.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from dataprep.normalize import (
    compute_exposure_k_np,
    expm1_decompress_np,
    hflip_sample_np,
    log1p_compress_np,
    normalize_frame_np,
    qc_frame_np,
)
from dataprep.safetensors_io import load_safetensors_numpy, save_safetensors_numpy


def main() -> int:
    rng = np.random.default_rng(42)
    H, W = 64, 64

    # 1. log1p <-> expm1 round-trip
    x = rng.exponential(scale=1.5, size=(3, H, W)).astype(np.float32)
    k = 0.75
    y = log1p_compress_np(x, exposure_k=k, s_hdr=4.0)
    x_rt = expm1_decompress_np(y, exposure_k=k, s_hdr=4.0)
    assert np.max(np.abs(x - x_rt)) < 1e-4, f"fp32 round-trip err {np.max(np.abs(x - x_rt))}"

    x_rt16 = expm1_decompress_np(y.astype(np.float16).astype(np.float32), exposure_k=k, s_hdr=4.0)
    rel_mae = float(np.mean(np.abs(x - x_rt16)) / np.mean(x))
    assert rel_mae < 1e-2, f"fp16 rel_mae {rel_mae}"
    print(f"[PASS] log1p<->expm1 round-trip: fp32 max_err={np.max(np.abs(x - x_rt)):.2e}, fp16 rel_mae={rel_mae:.4e}")

    # 2. Synthetic valid frame + QC gate + h-flip n_x negation
    albedo = rng.uniform(0.1, 0.9, size=(3, H, W)).astype(np.float32)
    normal_cs = np.zeros((3, H, W), dtype=np.float32)
    normal_cs[0] = 0.3
    normal_cs[1] = -0.4
    normal_cs[2] = np.sqrt(1.0 - 0.09 - 0.16)
    depth = rng.uniform(1.0, 8.0, size=(1, H, W)).astype(np.float32)
    direct = rng.uniform(0.05, 1.5, size=(3, H, W)).astype(np.float32)
    indirect = rng.uniform(0.01, 0.4, size=(3, H, W)).astype(np.float32)
    final = direct + indirect
    mask = np.ones((1, H, W), dtype=np.uint8)

    passed, metrics = qc_frame_np(albedo, normal_cs, depth, direct, indirect, final, mask)
    assert passed, f"Valid frame failed QC: {metrics}"
    assert metrics["med_nz"] > 0.3 and metrics["energy_rel_err"] < 1e-5
    print(f"[PASS] QC gate passed on valid frame: med_nz={metrics['med_nz']:.3f}, rt_mae={metrics['fp16_rt_rel_mae']:.2e}")

    # Reject corrupted energy identity
    passed_bad, _ = qc_frame_np(albedo, normal_cs, depth, direct, indirect, final * 2.0, mask)
    assert not passed_bad, "Corrupted energy frame should fail QC"

    norm = normalize_frame_np(albedo, normal_cs, depth, direct, indirect, mask)
    flipped = hflip_sample_np(norm)
    assert np.allclose(flipped["normal_cs"][0], -np.flip(norm["normal_cs"][0], axis=-1)), "h-flip must negate n_x"
    assert np.allclose(flipped["normal_cs"][1], np.flip(norm["normal_cs"][1], axis=-1)), "h-flip must keep n_y"
    assert np.allclose(flipped["normal_cs"][2], np.flip(norm["normal_cs"][2], axis=-1)), "h-flip must keep n_z"
    print("[PASS] h-flip normal_cs n_x negation verified")

    # 3. Safetensors binary round-trip
    with tempfile.TemporaryDirectory() as td:
        st_path = os.path.join(td, "test.safetensors")
        tensors = {
            "albedo": norm["albedo"][None].astype(np.float16),
            "mask": norm["mask"][None].astype(np.uint8),
            "exposure_k": np.array([float(norm["exposure_k"])], dtype=np.float32),
        }
        save_safetensors_numpy(tensors, st_path, metadata={"s_hdr": "4.0"})
        loaded, meta = load_safetensors_numpy(st_path)
        assert meta["s_hdr"] == "4.0"
        for k_name, arr in tensors.items():
            assert np.array_equal(loaded[k_name], arr), f"Safetensors mismatch on {k_name}"
    print("[PASS] Safetensors zero-dep binary round-trip verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
