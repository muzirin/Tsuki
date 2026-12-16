"""V2-4 Production FP16 ONNX Exporter & Compiled Latency Verifier.

Exports 4 static FP16 ONNX models (opset 17) from real trained weights:
  - hit_v2_keyframe_144x256_fp16.onnx
  - hit_v2_delta_144x256_fp16.onnx
  - hit_v2_delta_144x256_fp16_cyber_neon.onnx (constant-baked S1 style prompt)
  - hit_v2_delta_256x256_fp16.onnx
Validates each with `onnx.checker.check_model`, measures FP16 finite outputs and
`torch.compile` latency/VRAM on real trained weights, and writes `onnx_export_report.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import onnx
import torch
import torch.nn as nn

from model.v2 import HiTNeuralGIV2, HiTNeuralGIV2Config
from model.v2.style_prompt import _load_single_tensor_safetensors


class KeyframeTRTWrapper(nn.Module):
    """Static Keyframe (8L) wrapper returning exact TRT state tensors."""

    def __init__(self, model: HiTNeuralGIV2, baked_prompt: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.model = model
        if baked_prompt is not None:
            self.register_buffer("baked_prompt", baked_prompt.half())
        else:
            self.baked_prompt = None

    def forward(
        self,
        x: torch.Tensor,
        log_exposure_k: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(
            x,
            log_exposure_k=log_exposure_k,
            style_prompt=self.baked_prompt,
            force_keyframe=True,
        )
        st = out["next_cache_state"]
        return out["pred_indirect_log"], st.prev_u_grid, st.age_map, st.prev_slot_keys


class DeltaTRTWrapper(nn.Module):
    """Static Deep-Skip Delta (2L) wrapper with optional constant-baked style prompt."""

    def __init__(self, model: HiTNeuralGIV2, baked_prompt: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.model = model
        if baked_prompt is not None:
            self.register_buffer("baked_prompt", baked_prompt.half())
        else:
            self.baked_prompt = None

    def forward(
        self,
        x: torch.Tensor,
        prev_u_grid: torch.Tensor,
        prev_indirect_log: torch.Tensor,
        prev_normal: torch.Tensor,
        prev_disp: torch.Tensor,
        prev_direct: torch.Tensor,
        prev_slot_keys: torch.Tensor,
        age_map: torch.Tensor,
        motion_uv: torch.Tensor,
        log_exposure_k: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.model.forward_trt_delta(
            x=x,
            prev_u_grid=prev_u_grid,
            prev_indirect_log=prev_indirect_log,
            prev_normal=prev_normal,
            prev_disp=prev_disp,
            prev_direct=prev_direct,
            prev_slot_keys=prev_slot_keys,
            age_map=age_map,
            motion_uv=motion_uv,
            log_exposure_k=log_exposure_k,
            style_prompt=self.baked_prompt,
        )


def _load_fp16_model(ckpt_path: str, device: torch.device) -> Tuple[HiTNeuralGIV2, HiTNeuralGIV2Config]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = HiTNeuralGIV2Config.from_dict(ck["config"])
    model = HiTNeuralGIV2(cfg).to(device=device, dtype=torch.float16).eval()
    model.load_state_dict(ck["model"], strict=True)
    return model, cfg


def _bench_compiled(fn, *args, warmup: int = 20, iters: int = 100) -> Dict[str, float]:
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(*args)
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fn(*args)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    med = times[len(times) // 2]
    p95 = times[int(len(times) * 0.95)]
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    finite = all(bool(torch.isfinite(t).all().item()) for t in out)
    return {
        "median_ms": round(med, 3),
        "p95_ms": round(p95, 3),
        "fps": round(1000.0 / max(med, 1e-6), 1),
        "peak_vram_mib": round(peak_mib, 1),
        "finite": finite,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--temporal-ckpt", default="runs/v2_phase2_temporal/ckpt_best.pt")
    p.add_argument("--style-ckpt", default="runs/v2_style_packs/model_with_style_adapter.pt")
    p.add_argument("--cyber-prompt", default="runs/v2_style_packs/style_cyber_neon.safetensors")
    p.add_argument("--out-dir", default="runs/v2_onnx")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    m_temp, cfg = _load_fp16_model(args.temporal_ckpt, device)
    m_style, _ = _load_fp16_model(args.style_ckpt, device)
    _, cyber_tensor = _load_single_tensor_safetensors(Path(args.cyber_prompt))
    cyber_tensor = cyber_tensor.to(device=device, dtype=torch.float16)

    def _make_sample_inputs(h: int, w: int):
        x = torch.zeros(1, cfg.in_channels, h, w, device=device, dtype=torch.float16)
        x[:, 5] = 1.0  # valid unit camera normal
        exp_k = torch.zeros(1, 1, device=device, dtype=torch.float16)
        mv = torch.zeros(1, 2, h, w, device=device, dtype=torch.float32)
        with torch.no_grad():
            st = m_temp(x, log_exposure_k=exp_k, force_keyframe=True)["next_cache_state"]
        return x, exp_k, mv, st

    exports = []

    specs = [
        ("hit_v2_keyframe_144x256_fp16.onnx", "kf", m_temp, None, 144, 256),
        ("hit_v2_delta_144x256_fp16.onnx", "delta", m_temp, None, 144, 256),
        ("hit_v2_delta_144x256_fp16_cyber_neon.onnx", "delta", m_style, cyber_tensor, 144, 256),
        ("hit_v2_delta_256x256_fp16.onnx", "delta", m_temp, None, 256, 256),
    ]

    for fname, kind, model_ref, prompt_buf, h, w in specs:
        x, exp_k, mv, st = _make_sample_inputs(h, w)
        onnx_path = out_dir / fname
        if kind == "kf":
            wrap = KeyframeTRTWrapper(model_ref, baked_prompt=prompt_buf).to(device).eval()
            in_args = (x, exp_k)
            in_names = ["x", "log_exposure_k"]
        else:
            wrap = DeltaTRTWrapper(model_ref, baked_prompt=prompt_buf).to(device).eval()
            in_args = (
                x,
                st.prev_u_grid,
                st.prev_indirect_log,
                st.prev_normal,
                st.prev_disp,
                st.prev_direct,
                st.prev_slot_keys,
                st.age_map,
                mv,
                exp_k,
            )
            in_names = [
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
            ]

        torch.onnx.export(
            wrap,
            in_args,
            str(onnx_path),
            opset_version=17,
            input_names=in_names,
            output_names=["pred_indirect_log", "next_u_grid", "next_age_map", "next_slot_keys"],
            dynamo=False,
        )
        onnx.checker.check_model(str(onnx_path))

        torch._dynamo.reset()
        compiled = torch.compile(wrap, fullgraph=True, dynamic=False, mode="reduce-overhead")
        bench = _bench_compiled(compiled, *in_args) if device.type == "cuda" else {}

        info = {
            "file": fname,
            "kind": kind,
            "resolution": f"{h}x{w}",
            "baked_style": "cyber_neon" if prompt_buf is not None else None,
            "file_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 2),
            "onnx_checker": "passed",
            "torch_compile_fp16": bench,
        }
        exports.append(info)
        print(f"[export_v2_onnx] {fname}: {info['file_mb']} MB | checker=OK | {bench}")

    report = {
        "temporal_ckpt": args.temporal_ckpt,
        "style_ckpt": args.style_ckpt,
        "opset": 17,
        "dtype": "fp16",
        "exports": exports,
    }
    report_path = out_dir / "onnx_export_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"[PASS] Exported {len(exports)} FP16 ONNX models -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
