"""Benchmark HiT-NeuralGI v2 (Keyframe & Sparse Delta K_upd=128/72) vs v1 on CUDA (sm_120).

Verifies:
  1. `torch.compile(fullgraph=True)` zero graph breaks for Keyframe & Delta modes
  2. CUDA FP16 & BF16 zero-NaN execution
  3. Latency (`ms` median/mean), throughput (`FPS`), and peak VRAM (`MiB`)
  4. Optional static ONNX export check for `forward_trt_delta`
  5. `HierarchicalJBU` reference timing (`144x256 -> 1080p`) on PyTorch CUDA
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.config import HiTNeuralGIConfig
from model.hit_neuralgi import HiTNeuralGI
from model.v2 import HiTNeuralGIV2, HiTNeuralGIV2Config, HierarchicalJBU


def _bench_fn(fn: Callable[[], Any], warmup: int = 15, iters: int = 60) -> Dict[str, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    mean_ms = sum(times_ms) / len(times_ms)
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return {
        "median_ms": round(median_ms, 3),
        "mean_ms": round(mean_ms, 3),
        "fps": round(1000.0 / median_ms, 1),
        "peak_vram_mib": round(peak_mib, 1),
    }


def _make_inputs(in_ch: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = torch.randn(1, in_ch, h, w, device=device, dtype=dtype) * 0.2
    x[:, 3:6] = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 3, 1, 1)
    x[:, 7:10] = x[:, 7:10].abs()
    if in_ch >= 14:
        x[:, 11:14] = x[:, 11:14].abs()
    return x


def _run_trt_delta_wrapper(model: HiTNeuralGIV2):
    class DeltaModule(torch.nn.Module):
        def __init__(self, m: HiTNeuralGIV2) -> None:
            super().__init__()
            self.m = m

        def forward(
            self,
            x,
            prev_u_grid,
            prev_indirect_log,
            prev_normal,
            prev_disp,
            prev_direct,
            prev_slot_keys,
            age_map,
            motion_uv,
            log_exposure_k,
            style_prompt,
        ):
            return self.m.forward_trt_delta(
                x,
                prev_u_grid,
                prev_indirect_log,
                prev_normal,
                prev_disp,
                prev_direct,
                prev_slot_keys,
                age_map,
                motion_uv,
                log_exposure_k,
                style_prompt,
            )

    return DeltaModule(model)


def _run_keyframe_wrapper(model: HiTNeuralGIV2):
    class KeyframeModule(torch.nn.Module):
        def __init__(self, m: HiTNeuralGIV2) -> None:
            super().__init__()
            self.m = m

        def forward(self, x, log_exposure_k, style_prompt):
            out = self.m(x, cache_state=None, log_exposure_k=log_exposure_k, style_prompt=style_prompt)
            return out["pred_indirect_log"]

    return KeyframeModule(model)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/v2_bench/v2_sm120_bench.json")
    p.add_argument("--no-compile", action="store_true")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for bench_v2_speed.py")

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    results: Dict[str, Any] = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "benchmarks": {},
        "onnx_export": {},
        "hierarchical_jbu": {},
    }

    # 1. Baseline v1 exp5c_bal @ 256x256 (BF16)
    v1_cfg = HiTNeuralGIConfig.from_json(os.path.join(ROOT, "configs/exp5c_slot_decoupled_geom.json"))
    v1_model = HiTNeuralGI(v1_cfg).to(device=device, dtype=torch.bfloat16).eval()
    x_v1 = _make_inputs(10, 256, 256, device, torch.bfloat16)

    class V1Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x)["pred_indirect_log"]

    v1_w = V1Wrap(v1_model)
    v1_run = (
        v1_w
        if args.no_compile
        else torch.compile(v1_w, fullgraph=True, dynamic=False, mode="reduce-overhead")
    )
    with torch.no_grad():
        results["benchmarks"]["v1_exp5c_256_bf16"] = _bench_fn(lambda: v1_run(x_v1))
    del v1_model, v1_w, v1_run
    torch._dynamo.reset()
    torch.cuda.empty_cache()

    # 2. v2 Keyframe & Sparse Delta benchmarks across BF16 / FP16 and 256x256 / 144x256
    cfg_v2 = HiTNeuralGIV2Config.from_json(os.path.join(ROOT, "configs/hit_v2_delta128.json"))

    for dtype_name, dt in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        for h, w in [(256, 256), (144, 256)]:
            m_v2 = HiTNeuralGIV2(cfg_v2).to(device=device, dtype=dt).eval()
            x_v2 = _make_inputs(14, h, w, device, dt)
            exp_k = torch.zeros(1, 1, device=device, dtype=dt)
            sp = torch.zeros(1, cfg_v2.prompt_tokens, cfg_v2.prompt_dim, device=device, dtype=dt)

            with torch.no_grad():
                init_out = m_v2(x_v2, log_exposure_k=exp_k, style_prompt=sp)
            st = init_out["next_cache_state"]
            mv = torch.zeros(1, 2, h, w, device=device, dtype=torch.float32)

            kf_w = _run_keyframe_wrapper(m_v2)
            dl_w = _run_trt_delta_wrapper(m_v2)
            kf_run = (
                kf_w
                if args.no_compile
                else torch.compile(kf_w, fullgraph=True, dynamic=False, mode="reduce-overhead")
            )
            dl_run = (
                dl_w
                if args.no_compile
                else torch.compile(dl_w, fullgraph=True, dynamic=False, mode="reduce-overhead")
            )

            with torch.no_grad():
                kf_res = _bench_fn(lambda: kf_run(x_v2, exp_k, sp))
                dl_args = (
                    x_v2,
                    st.prev_u_grid,
                    st.prev_indirect_log,
                    st.prev_normal,
                    st.prev_disp,
                    st.prev_direct,
                    st.prev_slot_keys,
                    st.age_map,
                    mv,
                    exp_k,
                    sp,
                )
                dl_res = _bench_fn(lambda: dl_run(*dl_args))
                y_kf = kf_run(x_v2, exp_k, sp)
                y_dl = dl_run(*dl_args)[0]
                kf_res["finite"] = bool(torch.isfinite(y_kf).all().item())
                dl_res["finite"] = bool(torch.isfinite(y_dl).all().item())
                dl_res["delta_depth"] = cfg_v2.delta_depth
                dl_res["bottleneck_depth"] = cfg_v2.bottleneck_depth
                dl_res["m_cap"] = cfg_v2.calc_m_cap((h // 8) * (w // 8))
                dl_res["speedup_vs_keyframe"] = round(kf_res["median_ms"] / dl_res["median_ms"], 3)

            results["benchmarks"][f"v2_kf_{h}x{w}_{dtype_name}"] = kf_res
            results["benchmarks"][f"v2_delta_{h}x{w}_{dtype_name}"] = dl_res

            # Baked-prompt production check (style_prompt=None, FP16)
            if dtype_name == "fp16":
                def _dl_baked(*a):
                    return dl_w(*a[:-1], None)

                dl_b_run = (
                    _dl_baked
                    if args.no_compile
                    else torch.compile(_dl_baked, fullgraph=True, dynamic=False, mode="reduce-overhead")
                )
                with torch.no_grad():
                    dl_b_res = _bench_fn(lambda: dl_b_run(*dl_args))
                    dl_b_res["finite"] = bool(torch.isfinite(dl_b_run(*dl_args)[0]).all().item())
                    dl_b_res["speedup_vs_keyframe"] = round(kf_res["median_ms"] / dl_b_res["median_ms"], 3)
                results["benchmarks"][f"v2_delta_{h}x{w}_fp16_baked"] = dl_b_res
                del dl_b_run

            del m_v2, kf_w, dl_w, kf_run, dl_run
            torch._dynamo.reset()
            torch.cuda.empty_cache()

    # 3. PyTorch reference HierarchicalJBU 144x256 -> 1080p
    jbu = HierarchicalJBU().to(device).eval()
    ind_low = torch.rand(1, 3, 144, 256, device=device, dtype=torch.float16)
    n_1080 = torch.zeros(1, 3, 1080, 1920, device=device, dtype=torch.float16)
    n_1080[:, 2] = 1.0
    d_1080 = torch.full((1, 1, 1080, 1920), 4.0, device=device, dtype=torch.float16)
    with torch.no_grad():
        results["hierarchical_jbu"]["144x256_to_1080p_fp16"] = _bench_fn(
            lambda: jbu(ind_low, n_1080, d_1080), warmup=5, iters=20
        )

    # 4. Static ONNX export test for forward_trt_delta
    try:
        import onnx  # noqa: F401

        m_exp = HiTNeuralGIV2(cfg_v2).to(device=device, dtype=torch.float16).eval()
        x_e = _make_inputs(14, 144, 256, device, torch.float16)
        exp_e = torch.zeros(1, 1, device=device, dtype=torch.float16)
        sp_e = torch.zeros(1, cfg_v2.prompt_tokens, cfg_v2.prompt_dim, device=device, dtype=torch.float16)
        with torch.no_grad():
            st_e = m_exp(x_e, log_exposure_k=exp_e, style_prompt=sp_e)["next_cache_state"]
        dl_mod = _run_trt_delta_wrapper(m_exp).eval()
        mv_e = torch.zeros(1, 2, 144, 256, device=device, dtype=torch.float32)
        with tempfile.TemporaryDirectory() as td:
            onnx_path = Path(td) / "hit_v2_delta_144x256_fp16.onnx"
            torch.onnx.export(
                dl_mod,
                (
                    x_e,
                    st_e.prev_u_grid,
                    st_e.prev_indirect_log,
                    st_e.prev_normal,
                    st_e.prev_disp,
                    st_e.prev_direct,
                    st_e.prev_slot_keys,
                    st_e.age_map,
                    mv_e,
                    exp_e,
                    sp_e,
                ),
                str(onnx_path),
                opset_version=17,
                input_names=[
                    "x",
                    "prev_u_grid",
                    "prev_indirect_log",
                    "prev_normal",
                    "prev_disp",
                    "prev_direct",
                    "prev_slot_keys",
                    "age_map",
                    "motion_uv",
                    "log_exposure_k",
                    "style_prompt",
                ],
                output_names=["pred_indirect_log", "next_u_grid", "next_age_map", "next_slot_keys"],
                dynamo=False,
            )
            results["onnx_export"] = {
                "status": "ok",
                "file_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 2),
            }
    except Exception as exc:
        results["onnx_export"] = {"status": "skipped_or_error", "detail": str(exc)}

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
