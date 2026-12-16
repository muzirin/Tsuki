"""Build and benchmark TensorRT 10.13+ FP16/BF16 .plan engines for HiT-NeuralGI v2."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorrt as trt


class CudaRT:
    """Minimal ctypes wrapper over cudart64_12.dll / libcudart.so."""

    H2D = 1
    D2H = 2

    def __init__(self, lib_path: Path) -> None:
        if os.name == "nt":
            self.lib = ctypes.WinDLL(str(lib_path))
        else:
            self.lib = ctypes.CDLL(str(lib_path))
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMalloc.restype = ctypes.c_int
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaFree.restype = ctypes.c_int
        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamCreate.restype = ctypes.c_int
        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.restype = ctypes.c_int
        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamSynchronize.restype = ctypes.c_int
        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.cudaMemcpyAsync.restype = ctypes.c_int

    def check(self, code: int, msg: str) -> None:
        if code != 0:
            raise RuntimeError(f"CUDA error {code} during {msg}")

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(ptr), nbytes), f"cudaMalloc({nbytes})")
        return ptr

    def free(self, ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            self.lib.cudaFree(ptr)

    def create_stream(self) -> ctypes.c_void_p:
        st = ctypes.c_void_p()
        self.check(self.lib.cudaStreamCreate(ctypes.byref(st)), "cudaStreamCreate")
        return st

    def destroy_stream(self, st: ctypes.c_void_p) -> None:
        if st and st.value:
            self.lib.cudaStreamDestroy(st)

    def sync(self, st: ctypes.c_void_p) -> None:
        self.check(self.lib.cudaStreamSynchronize(st), "cudaStreamSynchronize")

    def memcpy_h2d(self, dst_dev: ctypes.c_void_p, src_arr: np.ndarray, st: ctypes.c_void_p) -> None:
        arr = np.ascontiguousarray(src_arr)
        self.check(
            self.lib.cudaMemcpyAsync(dst_dev, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, self.H2D, st),
            "cudaMemcpyAsync H2D",
        )

    def memcpy_d2h(self, dst_arr: np.ndarray, src_dev: ctypes.c_void_p, st: ctypes.c_void_p) -> None:
        assert dst_arr.flags["C_CONTIGUOUS"]
        self.check(
            self.lib.cudaMemcpyAsync(dst_arr.ctypes.data_as(ctypes.c_void_p), src_dev, dst_arr.nbytes, self.D2H, st),
            "cudaMemcpyAsync D2H",
        )


def _trt_to_np_dtype(dt: trt.DataType) -> np.dtype:
    if dt == trt.DataType.HALF:
        return np.dtype(np.float16)
    if dt == trt.DataType.FLOAT:
        return np.dtype(np.float32)
    if dt == trt.DataType.INT32:
        return np.dtype(np.int32)
    if dt == trt.DataType.INT64:
        return np.dtype(np.int64)
    raise TypeError(f"Unsupported TRT dtype: {dt}")


def _pin_sensitive_layers_fp32(network: trt.INetworkDefinition) -> int:
    """Pin reduction/norm/softmax/gridsample/pow/div layers to FP32 to prevent NaN."""
    pin_types = set()
    for attr in ("REDUCE", "NORMALIZATION", "SOFTMAX", "GRID_SAMPLE"):
        if hasattr(trt.LayerType, attr):
            pin_types.add(getattr(trt.LayerType, attr))
    elem_type = getattr(trt.LayerType, "ELEMENTWISE", None)

    pinned = 0
    for idx in range(network.num_layers):
        layer = network.get_layer(idx)
        pin = layer.type in pin_types
        if not pin and elem_type is not None and layer.type == elem_type:
            lname = layer.name or ""
            if any(tok in lname for tok in ("Pow", "Div", "Sqrt", "pow", "div", "sqrt")):
                pin = True
        if pin:
            layer.precision = trt.DataType.FLOAT
            for oi in range(layer.num_outputs):
                out_t = layer.get_output(oi)
                if out_t is not None and out_t.dtype in (trt.DataType.HALF, trt.DataType.FLOAT):
                    layer.set_output_type(oi, trt.DataType.FLOAT)
            pinned += 1
    return pinned


def build_plan(
    onnx_path: Path,
    plan_path: Path,
    logger: trt.Logger,
    precision: str = "bf16",
    skip_if_exists: bool = False,
) -> None:
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Missing ONNX file: {onnx_path}")
    if skip_if_exists and plan_path.is_file():
        print(f"[build_plan] Skipping existing {plan_path.name} ({plan_path.stat().st_size / (1024*1024):.2f} MB)")
        return

    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"Failed parsing {onnx_path}:\n{errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if precision == "bf16":
        config.set_flag(trt.BuilderFlag.BF16)
        if hasattr(trt.BuilderFlag, "PREFER_PRECISION_CONSTRAINTS"):
            config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        pinned = _pin_sensitive_layers_fp32(network)
        print(f"[build_plan] {plan_path.name}: BF16 + FP32 pinned {pinned} sensitive layers")
    else:
        config.set_flag(trt.BuilderFlag.FP16)

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT build_serialized_network failed for {onnx_path}")
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    with plan_path.open("wb") as f:
        f.write(serialized)
    dt = time.perf_counter() - t0
    print(f"[build_plan] {plan_path.name}: {plan_path.stat().st_size / (1024*1024):.2f} MB in {dt:.1f}s")


def bench_plan(
    plan_path: Path,
    cuda: CudaRT,
    logger: trt.Logger,
    inputs_override: Dict[str, np.ndarray],
    warmup: int = 20,
    iters: int = 100,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan_path.read_bytes())
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    stream = cuda.create_stream()

    io_info: List[Dict] = []
    dev_ptrs: Dict[str, ctypes.c_void_p] = {}
    host_inputs: Dict[str, np.ndarray] = {}
    host_outputs: Dict[str, np.ndarray] = {}

    try:
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(name)
            shape = tuple(int(d) for d in engine.get_tensor_shape(name))
            trt_dt = engine.get_tensor_dtype(name)
            np_dt = _trt_to_np_dtype(trt_dt)
            io_info.append({"name": name, "mode": str(mode).split(".")[-1], "shape": list(shape), "dtype": str(np_dt)})

            if mode == trt.TensorIOMode.INPUT:
                arr = inputs_override[name].astype(np_dt, copy=False) if name in inputs_override else np.zeros(shape, dtype=np_dt)
                assert tuple(arr.shape) == shape, f"{name} shape mismatch {arr.shape} vs {shape}"
                host_inputs[name] = np.ascontiguousarray(arr)
                ptr = cuda.malloc(host_inputs[name].nbytes)
                cuda.memcpy_h2d(ptr, host_inputs[name], stream)
            else:
                arr = np.empty(shape, dtype=np_dt)
                host_outputs[name] = arr
                ptr = cuda.malloc(arr.nbytes)
            dev_ptrs[name] = ptr
            context.set_tensor_address(name, int(ptr.value))

        cuda.sync(stream)
        for _ in range(warmup):
            assert context.execute_async_v3(int(stream.value))
        cuda.sync(stream)

        times_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            assert context.execute_async_v3(int(stream.value))
            cuda.sync(stream)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        for name, arr in host_outputs.items():
            cuda.memcpy_d2h(arr, dev_ptrs[name], stream)
        cuda.sync(stream)

        finite = all(bool(np.isfinite(arr).all()) for arr in host_outputs.values())
        tensor_ranges = {
            name: [round(float(np.nanmin(arr)), 5), round(float(np.nanmax(arr)), 5), bool(np.isfinite(arr).all())]
            for name, arr in host_outputs.items()
        }
        times_ms.sort()
        med = times_ms[len(times_ms) // 2]
        p95 = times_ms[int(len(times_ms) * 0.95)]
        summary = {
            "file": plan_path.name,
            "file_mb": round(plan_path.stat().st_size / (1024 * 1024), 2),
            "median_ms": round(med, 3),
            "p95_ms": round(p95, 3),
            "fps": round(1000.0 / max(med, 1e-6), 1),
            "finite": finite,
            "tensor_ranges": tensor_ranges,
            "io_tensors": io_info,
        }
        return summary, host_outputs
    finally:
        for ptr in dev_ptrs.values():
            cuda.free(ptr)
        cuda.destroy_stream(stream)


def verify_chained_rollout(
    kf_out: Dict[str, np.ndarray],
    delta_plan: Path,
    cuda: CudaRT,
    logger: trt.Logger,
    x_sample: np.ndarray,
    exp_k: np.ndarray,
    mv: np.ndarray,
    steps: int = 3,
) -> List[Dict]:
    """Run KF(t=0) -> Delta(t=1..steps) feeding outputs forward at every step."""
    state = {
        "prev_u_grid": kf_out["next_u_grid"],
        "prev_indirect_log": kf_out["pred_indirect_log"],
        "prev_slot_keys": kf_out["next_slot_keys"],
        "age_map": kf_out["next_age_map"],
    }
    rollout = []
    for t in range(1, steps + 1):
        delta_inputs = {
            "x": x_sample,
            "prev_u_grid": state["prev_u_grid"],
            "prev_indirect_log": state["prev_indirect_log"],
            "prev_normal": x_sample[:, 3:6],
            "prev_disp": x_sample[:, 6:7],
            "prev_direct": x_sample[:, 7:10],
            "prev_slot_keys": state["prev_slot_keys"],
            "age_map": state["age_map"],
            "motion_uv": mv,
            "log_exposure_k": exp_k,
        }
        res, out = bench_plan(delta_plan, cuda, logger, delta_inputs, warmup=1, iters=1)
        rollout.append({"step": t, "finite": res["finite"], "tensor_ranges": res["tensor_ranges"]})
        state = {
            "prev_u_grid": out["next_u_grid"],
            "prev_indirect_log": out["pred_indirect_log"],
            "prev_slot_keys": out["next_slot_keys"],
            "age_map": out["next_age_map"],
        }
    return rollout


def main() -> int:
    parser = argparse.ArgumentParser(description="Build TensorRT .plan engines for HiT-NeuralGI v2 ONNX models")
    parser.add_argument("--onnx-dir", type=Path, required=True, help="Directory containing exported FP16 ONNX files")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for compiled .plan engines")
    parser.add_argument("--cudart", type=Path, default=None, help="Path to cudart64_12.dll or libcudart.so for --bench")
    parser.add_argument("--skip-existing", action="store_true", help="Skip building .plan files that already exist")
    parser.add_argument("--bench", action="store_true", help="Run latency & 3-step rollout parity benchmark after build")
    args = parser.parse_args()

    logger = trt.Logger(trt.Logger.WARNING)
    specs = [
        ("hit_v2_keyframe_144x256_fp16.onnx", "hit_v2_keyframe_144x256_fp16.plan", "fp16"),
        ("hit_v2_delta_144x256_fp16.onnx", "hit_v2_delta_144x256_fp16.plan", "bf16"),
        ("hit_v2_delta_144x256_fp16_cyber_neon.onnx", "hit_v2_delta_144x256_fp16_cyber_neon.plan", "bf16"),
    ]
    for onnx_name, plan_name, prec in specs:
        build_plan(
            args.onnx_dir / onnx_name,
            args.out_dir / plan_name,
            logger,
            precision=prec,
            skip_if_exists=args.skip_existing,
        )

    if not args.bench:
        return 0
    if args.cudart is None:
        raise ValueError("--cudart path is required when --bench is set")

    cuda = CudaRT(args.cudart)
    x_sample = np.zeros((1, 14, 144, 256), dtype=np.float16)
    x_sample[:, 5] = np.float16(1.0)
    x_sample[:, 7:10] = np.float16(0.15)
    exp_k = np.zeros((1, 1), dtype=np.float16)
    mv = np.zeros((1, 2, 144, 256), dtype=np.float32)

    kf_res, kf_out = bench_plan(
        args.out_dir / "hit_v2_keyframe_144x256_fp16.plan",
        cuda,
        logger,
        {"x": x_sample, "log_exposure_k": exp_k},
    )
    delta_inputs = {
        "x": x_sample,
        "prev_u_grid": kf_out["next_u_grid"],
        "prev_indirect_log": kf_out["pred_indirect_log"],
        "prev_normal": x_sample[:, 3:6],
        "prev_disp": x_sample[:, 6:7],
        "prev_direct": x_sample[:, 7:10],
        "prev_slot_keys": kf_out["next_slot_keys"],
        "age_map": kf_out["next_age_map"],
        "motion_uv": mv,
        "log_exposure_k": exp_k,
    }
    dl_res, _ = bench_plan(args.out_dir / "hit_v2_delta_144x256_fp16.plan", cuda, logger, delta_inputs)
    cy_res, _ = bench_plan(args.out_dir / "hit_v2_delta_144x256_fp16_cyber_neon.plan", cuda, logger, delta_inputs)
    dl_roll = verify_chained_rollout(
        kf_out, args.out_dir / "hit_v2_delta_144x256_fp16.plan", cuda, logger, x_sample, exp_k, mv, steps=3
    )
    cy_roll = verify_chained_rollout(
        kf_out, args.out_dir / "hit_v2_delta_144x256_fp16_cyber_neon.plan", cuda, logger, x_sample, exp_k, mv, steps=3
    )

    report = {
        "tensorrt_version": trt.__version__,
        "plans": [kf_res, dl_res, cy_res],
        "chained_rollout_pbr": dl_roll,
        "chained_rollout_cyber_neon": cy_roll,
    }
    bench_path = args.out_dir / "v2_plan_bench.json"
    bench_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all(r["finite"] for r in report["plans"]) and all(s["finite"] for s in dl_roll + cy_roll) else 1


if __name__ == "__main__":
    raise SystemExit(main())
