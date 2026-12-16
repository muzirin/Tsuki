"""Stage 1 Comprehensive Unit Tests & FLOPs/Latency Benchmark for HiT-NeuralGI.

Verifies every Stage 1 Exit Gate in docs/ARCHITECTURE.md (§3, §5, §6, §7.2–§7.3)
and docs/PLAN.md (Stage 1):
  1. CLI options (--device, --dtype, --warmup, --iters, --skip-compile, --json-out)
  2. Shape & Parameter Audit (Table 3-1 shapes, p=8/16, C_in=10/11, 512x512/p=16,
     10-ch -> 11-ch prefix weight transfer, per-stage & total params in [27M, 34M])
  3. Forward + Backward & Gradient Flow Verification (Exp-1, Exp-2, Exp-2b strict,
     Exp-3, SlotRouter; 100% trainable param grads finite & non-None; Exp-3 strict
     geometry invariance; BipartiteSoftRouter Mode A zero-drop & rho in [0.25, 0.50])
  4. torch.compile(model, fullgraph=True) Verification (zero graph breaks + numerical
     match vs eager on Exp-2 & FixedCapacitySlotRouter)
  5. Physics, Tonemap, Loss & JBU Verification (log1p <-> expm1 fp32/fp16 round-trip,
     compute_exposure_k edge cases, ACES + sRGB bounds & finite grad at x=0,
     HiTNeuralGILoss terms, JointBilateralUpsampler 256^2 -> 512^2 & 1080p + exact
     0.0 background gating & edge preservation)
  6. FLOPs (PyTorch FlopCounterMode + analytical Table 3-2 effective GFLOPs at rho=0.40)
     & Single-Frame (B=1, 256^2) Eager + torch.compile Latency Benchmark + JBU timing,
     printing a paste-ready Markdown benchmark table.

Zero third-party dependencies beyond PyTorch and the Python standard library.

Usage:
    python test_model.py
    python -m model.test_model --device auto --dtype bf16 --warmup 20 --iters 100
    python test_model.py --json-out stage1_bench.json
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

# Ensure repo root is importable when invoked as `python model/test_model.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from model import (
    BipartiteSoftRouter,
    FixedCapacitySlotRouter,
    HiTNeuralGI,
    HiTNeuralGIConfig,
    JointBilateralUpsampler,
)
from train import (
    HiTNeuralGILoss,
    aces_tonemap,
    composite_beauty,
    compute_exposure_k,
    expm1_decompress,
    linear_to_srgb,
    log1p_compress,
    rec709_luminance,
    ssim,
    tonemap_srgb,
)


# ---------------------------------------------------------------------------
# Helpers: Environment, AMP, Configs, Synthetic Inputs
# ---------------------------------------------------------------------------


def _section_header(title: str) -> None:
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def resolve_device_and_dtype(
    device_arg: str, dtype_arg: str
) -> Tuple[torch.device, torch.dtype, bool]:
    """Resolve runtime device, target dtype, and whether AMP autocast is active."""
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")
        device = torch.device("cuda")
    elif device_arg == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported --device: {device_arg!r}")

    if dtype_arg == "bf16":
        if device.type == "cuda":
            return device, torch.bfloat16, True
        # CPU path uses FP32 per Stage 1 spec ("BF16 on CUDA, fp32 on CPU")
        return device, torch.float32, False
    if dtype_arg == "fp32":
        return device, torch.float32, False
    raise ValueError(f"Unsupported --dtype: {dtype_arg!r}")


@contextlib.contextmanager
def amp_context(device: torch.device, dtype: torch.dtype, use_amp: bool) -> Iterator[None]:
    """Enter BF16 autocast on CUDA when requested; no-op in FP32."""
    if use_amp and device.type == "cuda":
        with torch.amp.autocast(device_type="cuda", dtype=dtype):
            yield
    else:
        yield


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_dynamo() -> None:
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
        torch._dynamo.reset()


def load_stage1_configs(repo_root: Path) -> Dict[str, HiTNeuralGIConfig]:
    """Load the authoritative Stage 1/3 configs and construct strict/slot variants."""
    cfg_dir = repo_root / "configs"
    exp1 = HiTNeuralGIConfig.from_json(cfg_dir / "exp1_uniform_vit.json")
    exp2 = HiTNeuralGIConfig.from_json(cfg_dir / "exp2_hit_neuralgi_40.json")
    exp3 = HiTNeuralGIConfig.from_json(cfg_dir / "exp3_no_geom_router.json")
    exp4 = HiTNeuralGIConfig.from_json(cfg_dir / "exp4_local_fast_router.json")

    # Also verify hit_small_256.json loads cleanly and matches Exp-2 defaults
    hit_default = HiTNeuralGIConfig.from_json(cfg_dir / "hit_small_256.json")
    assert hit_default.in_channels == 10 and not hit_default.use_roughness
    assert hit_default.patch_size == 8 and hit_default.router_type == "bipartite_adaptive"

    exp2_strict = HiTNeuralGIConfig.from_dict(
        {
            **exp2.to_dict(),
            "name": "exp2_bipartite_strict_25",
            "router_type": "bipartite_strict",
            "rho_target": 0.25,
            "m_cap_ratio": 0.25,
        }
    )
    slot_cfg = HiTNeuralGIConfig.from_dict(
        {
            **exp2.to_dict(),
            "name": "slot_router_40",
            "router_type": "slot",
            "rho_target": 0.40,
            "slot_topk": 2,
        }
    )
    return {
        "exp1_uniform_vit": exp1,
        "exp2_hit_neuralgi_40": exp2,
        "exp2_bipartite_strict": exp2_strict,
        "exp3_no_geom_router": exp3,
        "exp4_local_fast_router": exp4,
        "slot_router_40": slot_cfg,
    }


def make_synthetic_batch(
    batch_size: int,
    in_channels: int,
    height: int,
    width: int,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Construct physically consistent synthetic G-buffer + Direct + Target batch."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # Foreground mask with a 10% sky border along the top edge
    fg_mask = torch.ones(batch_size, 1, height, width, dtype=torch.float32)
    sky_h = max(1, height // 10)
    fg_mask[:, :, :sky_h, :] = 0.0

    # Albedo in [-1, 1] on fg, -1.0 on bg
    albedo = (torch.rand(batch_size, 3, height, width, generator=gen) * 2.0 - 1.0)
    albedo = torch.where(fg_mask > 0.5, albedo, torch.full_like(albedo, -1.0))

    # Right-handed camera-space unit normals (nz >= 0 on fg, (0,0,0) on bg)
    n_raw = torch.randn(batch_size, 3, height, width, generator=gen)
    n_raw[:, 2:3] = n_raw[:, 2:3].abs() + 0.25
    normal_cs = F.normalize(n_raw, p=2, dim=1, eps=1e-6) * fg_mask

    # Linear optical depth in meters [0.5, 10.0] on fg, 0 on bg -> normalized disparity [-1, 1]
    depth = (0.5 + 9.5 * torch.rand(batch_size, 1, height, width, generator=gen)) * fg_mask
    disparity = (torch.rand(batch_size, 1, height, width, generator=gen) * 2.0 - 1.0)
    disparity = torch.where(fg_mask > 0.5, disparity, torch.full_like(disparity, -1.0))

    # Linear HDR direct & target indirect radiance
    direct_linear = (torch.rand(batch_size, 3, height, width, generator=gen).pow(2) * 2.5) * fg_mask
    indirect_linear = (torch.rand(batch_size, 3, height, width, generator=gen).pow(2) * 0.6) * fg_mask
    environment = (torch.rand(batch_size, 3, height, width, generator=gen) * 0.4) * (1.0 - fg_mask)

    exposure_k = compute_exposure_k(direct_linear, fg_mask)
    direct_log = log1p_compress(direct_linear, exposure_k=exposure_k, s_hdr=4.0) * fg_mask
    target_indirect_log = log1p_compress(indirect_linear, exposure_k=exposure_k, s_hdr=4.0) * fg_mask

    chans = [albedo, normal_cs, disparity, direct_log]
    if in_channels == 11:
        roughness = (torch.rand(batch_size, 1, height, width, generator=gen) * 2.0 - 1.0) * fg_mask
        chans.append(roughness)
    x = torch.cat(chans, dim=1)

    return {
        "x": x.to(device),
        "normal_cs": normal_cs.to(device),
        "depth": depth.to(device),
        "disparity": disparity.to(device),
        "fg_mask": fg_mask.to(device),
        "direct_linear": direct_linear.to(device),
        "indirect_linear": indirect_linear.to(device),
        "environment": environment.to(device),
        "exposure_k": exposure_k.to(device),
        "target_indirect_log": target_indirect_log.to(device),
    }


# ---------------------------------------------------------------------------
# Gate 2: Shape & Parameter Audit
# ---------------------------------------------------------------------------


def test_shape_and_param_audit(
    device: torch.device,
    configs: Dict[str, HiTNeuralGIConfig],
) -> Dict[str, Any]:
    _section_header("2. Shape & Parameter Audit (ARCHITECTURE.md Table 3-1)")
    audit_results: Dict[str, Any] = {"shape_checks": {}, "param_counts": {}}

    # 2a. Per-stage tensor shapes on (2, 10, 256, 256) p=8 (N=1024)
    x_256 = torch.randn(2, 10, 256, 256, device=device)

    shape_cases: List[Tuple[str, HiTNeuralGIConfig, torch.Tensor, int, int]] = [
        ("256x256 / p=8 / Exp-2 Adaptive (Mode A)", configs["exp2_hit_neuralgi_40"], x_256, 1024, 512),
        ("256x256 / p=8 / Exp-2b Strict (Mode B)", configs["exp2_bipartite_strict"], x_256, 1024, 256),
        ("256x256 / p=8 / Exp-4 Local Fast (O(N))", configs["exp4_local_fast_router"], x_256, 1024, 512),
        ("256x256 / p=8 / SlotRouter (40%)", configs["slot_router_40"], x_256, 1024, 408),
        ("256x256 / p=8 / Exp-1 Uniform ViT", configs["exp1_uniform_vit"], x_256, 1024, 1024),
        (
            "256x256 / p=16 / Adaptive (N=256)",
            HiTNeuralGIConfig(img_size=256, patch_size=16, router_type="bipartite_adaptive"),
            x_256,
            256,
            128,
        ),
        (
            "256x256 / p=8 / C_in=11 (use_roughness=True)",
            HiTNeuralGIConfig(img_size=256, patch_size=8, use_roughness=True),
            torch.randn(2, 11, 256, 256, device=device),
            1024,
            512,
        ),
        (
            "512x512 / p=16 / Adaptive (N=1024)",
            HiTNeuralGIConfig(img_size=512, patch_size=16, router_type="bipartite_adaptive"),
            torch.randn(1, 10, 512, 512, device=device),
            1024,
            512,
        ),
    ]

    print(f"{'Case':<44} | {'x_enc':<15} | {'g_in / g_out':<15} | {'u_ungroup':<15} | {'output':<18}")
    print("-" * 118)

    for label, cfg, x_in, exp_n, exp_m in shape_cases:
        model = HiTNeuralGI(cfg).to(device).eval()
        with torch.no_grad():
            out = model(x_in, return_intermediates=True)

        inter = out["intermediates"]
        bsz, _, h, w = x_in.shape
        x_enc_shape = tuple(inter["x_enc"].shape)
        g_in_shape = tuple(inter["g_in"].shape)
        g_out_shape = tuple(inter["g_out"].shape)
        u_shape = tuple(inter["u_ungroup"].shape)
        y_ref_shape = tuple(inter["y_refine"].shape)
        pred_shape = tuple(out["pred_indirect_log"].shape)

        assert x_enc_shape == (bsz, exp_n, cfg.d_shallow), f"{label}: bad x_enc {x_enc_shape}"
        assert g_in_shape == (bsz, exp_m, cfg.d_bottleneck), f"{label}: bad g_in {g_in_shape}"
        assert g_out_shape == (bsz, exp_m, cfg.d_bottleneck), f"{label}: bad g_out {g_out_shape}"
        assert u_shape == (bsz, exp_n, cfg.d_bottleneck), f"{label}: bad u_ungroup {u_shape}"
        assert y_ref_shape == (bsz, exp_n, cfg.d_shallow), f"{label}: bad y_refine {y_ref_shape}"
        assert pred_shape == (bsz, 3, h, w), f"{label}: bad output {pred_shape}"
        assert tuple(out["rho"].shape) == (bsz,), f"{label}: bad rho shape {out['rho'].shape}"
        assert tuple(out["token_validity"].shape) == (bsz, exp_m), (
            f"{label}: bad token_validity {out['token_validity'].shape}"
        )

        if cfg.router_type == "bipartite_local":
            assert out["A_raw"] is None and out["A_ungroup"] is None
            assert tuple(out["local_ungroup"].shape) == (bsz, exp_n // 4, 2, 4)
        elif cfg.router_type != "none":
            assert tuple(out["A_raw"].shape) == (bsz, exp_m, exp_n)
            assert tuple(out["A_ungroup"].shape) == (bsz, exp_m, exp_n)
            gmap = HiTNeuralGI.get_group_map(out["A_raw"], inter["grid_hw"])
            assert tuple(gmap.shape) == (bsz, inter["grid_hw"][0], inter["grid_hw"][1])
        else:
            assert out["A_raw"] is None and out["A_ungroup"] is None

        print(
            f"{label:<44} | {str(list(x_enc_shape)):<15} | {str(list(g_in_shape)):<15} | "
            f"{str(list(u_shape)):<15} | {str(list(pred_shape)):<18}"
        )
        audit_results["shape_checks"][label] = {
            "x_enc": list(x_enc_shape),
            "g_in": list(g_in_shape),
            "g_out": list(g_out_shape),
            "u_ungroup": list(u_shape),
            "y_refine": list(y_ref_shape),
            "pred": list(pred_shape),
            "pass": True,
        }
        del model

    # 2b. Verify 10-ch -> 11-ch prefix weight transfer (`load_10ch_prefix_state_dict`)
    cfg_10 = configs["exp2_hit_neuralgi_40"]
    cfg_11 = HiTNeuralGIConfig.from_dict({**cfg_10.to_dict(), "in_channels": 11, "use_roughness": True})
    assert cfg_11.in_channels == 11 and cfg_11.use_roughness is True

    m10 = HiTNeuralGI(cfg_10).to(device).eval()
    m11 = HiTNeuralGI(cfg_11).to(device).eval()
    m11.load_10ch_prefix_state_dict(m10.state_dict(), strict=True)

    # Confirm ch-10 weights are exact zeros
    assert torch.all(m11.encoder.patch_embed.weight[:, 10] == 0.0), "ch-10 weight must be zero-initialized"

    x10 = torch.randn(2, 10, 256, 256, device=device)
    x11_zero = torch.cat([x10, torch.zeros(2, 1, 256, 256, device=device)], dim=1)
    x11_rand = torch.cat([x10, torch.randn(2, 1, 256, 256, device=device)], dim=1)

    with torch.no_grad():
        y10 = m10(x10)["pred_indirect_log"]
        y11_zero = m11(x11_zero)["pred_indirect_log"]
        y11_rand = m11(x11_rand)["pred_indirect_log"]

    diff_zero = float((y10 - y11_zero).abs().max().item())
    diff_rand = float((y10 - y11_rand).abs().max().item())
    assert diff_zero < 1e-5, f"10->11 prefix transfer mismatch (zero ch10): {diff_zero}"
    assert diff_rand < 1e-5, f"10->11 prefix transfer mismatch (rand ch10): {diff_rand}"
    print(
        f"\n[PASS] 10-ch -> 11-ch prefix transfer: max|diff|={diff_zero:.2e} (ch10=0), "
        f"{diff_rand:.2e} (ch10=randn)"
    )
    audit_results["prefix_transfer_10_to_11"] = {
        "max_abs_diff_zero_ch10": diff_zero,
        "max_abs_diff_rand_ch10": diff_rand,
        "pass": True,
    }
    del m10, m11

    # 2c. Per-stage & total parameter audit for Exp-1, Exp-2, Exp-3, SlotRouter
    print("\nParameter Audit (HiT-Small target ~30.1M, valid range [27M, 34M]):")
    print(
        f"{'Variant':<28} | {'Encoder':>10} | {'Router':>10} | {'Bottleneck':>11} | "
        f"{'Decoder':>10} | {'Total (M)':>10}"
    )
    print("-" * 92)

    param_variants = [
        ("Exp-1: Uniform ViT", configs["exp1_uniform_vit"]),
        ("Exp-2: HiT-NeuralGI 40%", configs["exp2_hit_neuralgi_40"]),
        ("Exp-2b: Bipartite Strict", configs["exp2_bipartite_strict"]),
        ("Exp-3: No-Geometry Router", configs["exp3_no_geom_router"]),
        ("Exp-4: Local Fast Router", configs["exp4_local_fast_router"]),
        ("SlotRouter (40%)", configs["slot_router_40"]),
    ]
    for name, cfg in param_variants:
        model = HiTNeuralGI(cfg)
        counts = model.stage_param_counts()
        total = counts["total"]
        assert 27_000_000 <= total <= 34_000_000, (
            f"{name}: total params {total:,} outside [27M, 34M]"
        )
        print(
            f"{name:<28} | {counts['encoder']:>10,} | {counts['router']:>10,} | "
            f"{counts['bottleneck']:>11,} | {counts['decoder']:>10,} | {total / 1e6:>9.2f}M"
        )
        audit_results["param_counts"][name] = counts
        del model

    print("[PASS] All Shape & Parameter Audit gates passed.")
    return audit_results


# ---------------------------------------------------------------------------
# Gate 3: Forward + Backward, Gradient Flow & Routing Invariants
# ---------------------------------------------------------------------------


def test_forward_backward_and_routing_invariants(
    device: torch.device,
    dtype: torch.dtype,
    use_amp: bool,
    configs: Dict[str, HiTNeuralGIConfig],
) -> Dict[str, Any]:
    _section_header("3. Forward + Backward, Gradient Flow & Routing Invariants")
    results: Dict[str, Any] = {"variants": {}}

    batch = make_synthetic_batch(2, 10, 256, 256, device=device, seed=101)
    criterion = HiTNeuralGILoss(use_lpips=True).to(device)
    print(f"HiTNeuralGILoss initialized (has_lpips={criterion.has_lpips})")

    variants = [
        ("Exp-1: Uniform ViT", configs["exp1_uniform_vit"], False, []),
        (
            "Exp-2: HiT-NeuralGI 40%",
            configs["exp2_hit_neuralgi_40"],
            True,
            ["router.key_mlp", "router.gate_mlp", "router.theta_2", "router.log_tau"],
        ),
        (
            "Exp-2b: Bipartite Strict",
            configs["exp2_bipartite_strict"],
            False,
            ["router.key_mlp", "router.log_tau"],
        ),
        (
            "Exp-3: No-Geometry Router",
            configs["exp3_no_geom_router"],
            True,
            [
                "encoder.direct_router_stem",
                "router.key_mlp",
                "router.gate_mlp",
                "router.theta_2",
                "router.log_tau",
            ],
        ),
        (
            "Exp-4: Local Fast Router",
            configs["exp4_local_fast_router"],
            True,
            ["router.key_mlp", "router.gate_mlp", "router.theta_2", "router.log_tau"],
        ),
        (
            "SlotRouter (40%)",
            configs["slot_router_40"],
            False,
            ["router.key_mlp", "router.slot_proj", "router.slot_embed", "router.log_tau"],
        ),
    ]

    for name, cfg, ratio_enabled, key_router_prefixes in variants:
        model = HiTNeuralGI(cfg).to(device).train()
        model.zero_grad(set_to_none=True)

        with amp_context(device, dtype, use_amp):
            out = model(batch["x"])

        pred = out["pred_indirect_log"]
        rho = out["rho"]
        a_raw = out["A_raw"]
        a_ungroup = out["A_ungroup"]

        assert tuple(pred.shape) == (2, 3, 256, 256), f"{name}: wrong pred shape {pred.shape}"
        assert torch.isfinite(pred).all(), f"{name}: NaN/Inf in pred_indirect_log"
        assert float(pred.min().item()) >= 0.0, f"{name}: negative log-space pred"
        assert torch.isfinite(rho).all(), f"{name}: NaN/Inf in rho"

        # Check routing invariants
        if cfg.router_type in ("bipartite_adaptive", "bipartite_local"):
            rho_min = float(rho.min().item())
            rho_max = float(rho.max().item())
            assert 0.25 - 1e-5 <= rho_min and rho_max <= 0.50 + 1e-5, (
                f"{name}: rho [{rho_min:.4f}, {rho_max:.4f}] outside [0.25, 0.50]"
            )
        elif cfg.router_type == "bipartite_strict":
            assert torch.allclose(rho, torch.full_like(rho, 0.25), atol=1e-5), (
                f"{name}: strict rho expected 0.25, got {rho}"
            )

        if a_raw is not None:
            assert torch.isfinite(a_raw).all() and float(a_raw.min().item()) >= 0.0, (
                f"{name}: A_raw must be finite and non-negative"
            )
            col_sums = a_raw.sum(dim=-2)  # [B, N]
            assert bool((col_sums > 0.0).all().item()), (
                f"{name}: ZERO-DROP VIOLATION — found dropped patch column with sum == 0"
            )
            a_tol = 2e-2 if (use_amp or a_raw.dtype in (torch.bfloat16, torch.float16)) else 1e-4
            assert torch.allclose(col_sums, torch.ones_like(col_sums), atol=a_tol), (
                f"{name}: A_raw column sums deviate from 1.0 (min={col_sums.min().item():.6f}, "
                f"max={col_sums.max().item():.6f})"
            )
            # Verify A_ungroup matches column-normalized A_raw (NOT column-normalized A_agg)
            expected_a_ungroup = a_raw.float() / (a_raw.float().sum(dim=-2, keepdim=True) + 1e-6)
            u_tol = 1e-2 if (use_amp or a_ungroup.dtype in (torch.bfloat16, torch.float16)) else 1e-5
            assert torch.allclose(a_ungroup.float(), expected_a_ungroup, atol=u_tol), (
                f"{name}: A_ungroup does not match column-normalized A_raw"
            )

        total_loss, loss_dict = criterion(
            pred_indirect_log=pred,
            target_indirect_log=batch["target_indirect_log"],
            direct_linear=batch["direct_linear"],
            normal_cs=batch["normal_cs"],
            disparity=batch["disparity"],
            fg_mask=batch["fg_mask"],
            exposure_k=batch["exposure_k"],
            environment=batch["environment"],
            rho=rho if ratio_enabled else None,
            ratio_enabled=ratio_enabled,
            perc_weight_scale=1.0,
        )
        assert torch.isfinite(total_loss).all(), f"{name}: non-finite total_loss"
        for k_loss, v_loss in loss_dict.items():
            assert torch.isfinite(v_loss).all(), f"{name}: non-finite loss term {k_loss}"

        total_loss.backward()

        # Audit 100% of trainable parameters
        trainable_params = [(p_name, p) for p_name, p in model.named_parameters() if p.requires_grad]
        missing_grad = []
        nonfinite_grad = []
        zero_grad = []
        router_grad_norms: Dict[str, float] = {}

        for p_name, p in trainable_params:
            if p.grad is None:
                missing_grad.append(p_name)
                continue
            if not torch.isfinite(p.grad).all():
                nonfinite_grad.append(p_name)
                continue
            gnorm = float(p.grad.detach().float().norm().item())
            if gnorm == 0.0:
                zero_grad.append(p_name)
            for prefix in key_router_prefixes:
                if p_name.startswith(prefix):
                    router_grad_norms[prefix] = router_grad_norms.get(prefix, 0.0) + gnorm

        assert not missing_grad, f"{name}: trainable params with grad=None: {missing_grad[:10]}"
        assert not nonfinite_grad, f"{name}: params with NaN/Inf grad: {nonfinite_grad[:10]}"
        for prefix in key_router_prefixes:
            assert prefix in router_grad_norms and router_grad_norms[prefix] > 0.0, (
                f"{name}: router module {prefix!r} received zero/missing gradient!"
            )

        warn_str = f" (zero-grad params: {len(zero_grad)})" if zero_grad else ""
        print(
            f"[PASS] {name:<26} | loss={float(total_loss.item()):.4f} | "
            f"rho={float(rho.mean().item()):.3f} | "
            f"grads={len(trainable_params)}/{len(trainable_params)} ok{warn_str}"
        )
        if router_grad_norms:
            r_str = ", ".join(f"{k}={v:.2e}" for k, v in router_grad_norms.items())
            print(f"       router grad norms: {r_str}")

        results["variants"][name] = {
            "total_loss": float(total_loss.item()),
            "loss_terms": {k: float(v.item()) for k, v in loss_dict.items()},
            "rho_mean": float(rho.mean().item()),
            "trainable_param_tensors": len(trainable_params),
            "router_grad_norms": router_grad_norms,
            "pass": True,
        }
        del model

    # 3b. Exp-3 (No-Geometry Router) strict invariance to Normal/Disparity/Albedo ch 0..6
    exp3 = HiTNeuralGI(configs["exp3_no_geom_router"]).to(device).eval()
    exp2 = HiTNeuralGI(configs["exp2_hit_neuralgi_40"]).to(device).eval()

    x_base = batch["x"].clone()
    x_perturbed = x_base.clone()
    # Perturb Albedo (0..2), Normal (3..5), Disparity (6) strongly; keep Direct (7..9) identical
    x_perturbed[:, 0:7] = torch.randn_like(x_perturbed[:, 0:7]) * 3.0 + 1.5

    with torch.no_grad():
        out3_a = exp3(x_base)
        out3_b = exp3(x_perturbed)
        out2_a = exp2(x_base)
        out2_b = exp2(x_perturbed)

    diff_a_raw = float((out3_a["A_raw"] - out3_b["A_raw"]).abs().max().item())
    diff_rho = float((out3_a["rho"] - out3_b["rho"]).abs().max().item())
    diff_val = float((out3_a["token_validity"] - out3_b["token_validity"]).abs().max().item())
    diff_pred = float((out3_a["pred_indirect_log"] - out3_b["pred_indirect_log"]).abs().max().item())

    assert diff_a_raw == 0.0, f"Exp-3 A_raw NOT invariant to geometry ch 0..6: max diff={diff_a_raw}"
    assert diff_rho == 0.0, f"Exp-3 rho NOT invariant to geometry ch 0..6: max diff={diff_rho}"
    assert diff_val == 0.0, f"Exp-3 validity NOT invariant to geometry ch 0..6: max diff={diff_val}"
    assert diff_pred > 1e-4, "Exp-3 main shading output should still depend on ch 0..6"

    # Conversely, Exp-2 geometry-guided router MUST react to ch 0..6 perturbations
    exp2_router_delta = float((out2_a["rho"] - out2_b["rho"]).abs().max().item()) + float(
        (out2_a["A_raw"] - out2_b["A_raw"]).abs().max().item()
    )
    assert exp2_router_delta > 1e-4, "Exp-2 geometry-guided router did not respond to ch 0..6!"

    print(
        f"[PASS] Exp-3 geometry-blind invariance: max|dA_raw|={diff_a_raw:.1e}, "
        f"max|drho|={diff_rho:.1e}, shading delta={diff_pred:.3e}; "
        f"Exp-2 geometry response={exp2_router_delta:.3e}"
    )
    results["exp3_geometry_invariance"] = {
        "max_diff_A_raw": diff_a_raw,
        "max_diff_rho": diff_rho,
        "max_diff_token_validity": diff_val,
        "main_shading_delta": diff_pred,
        "exp2_geometry_response": exp2_router_delta,
        "pass": True,
    }
    del exp3, exp2
    return results


# ---------------------------------------------------------------------------
# Gate 4: torch.compile(model, fullgraph=True) Verification
# ---------------------------------------------------------------------------


def test_torch_compile_fullgraph(
    device: torch.device,
    dtype: torch.dtype,
    use_amp: bool,
    configs: Dict[str, HiTNeuralGIConfig],
    skip_compile: bool,
) -> Dict[str, Any]:
    _section_header("4. torch.compile(model, fullgraph=True) Verification")
    if skip_compile:
        print("[SKIP] --skip-compile set; skipping torch.compile(fullgraph=True) check.")
        return {"skipped": True}

    results: Dict[str, Any] = {"skipped": False, "variants": {}}
    x = torch.randn(1, 10, 256, 256, device=device)

    atol = 3e-2 if use_amp else 1e-4
    rtol = 3e-2 if use_amp else 1e-4

    compile_targets = [
        ("Exp-2: HiT-NeuralGI 40%", configs["exp2_hit_neuralgi_40"]),
        ("Exp-4: Local Fast Router", configs["exp4_local_fast_router"]),
        ("SlotRouter (40%)", configs["slot_router_40"]),
    ]

    for name, cfg in compile_targets:
        _reset_dynamo()
        model = HiTNeuralGI(cfg).to(device).eval()

        with torch.no_grad(), amp_context(device, dtype, use_amp):
            eager_out = model(x)

        compiled_model = torch.compile(model, fullgraph=True)
        t0 = time.perf_counter()
        with torch.no_grad(), amp_context(device, dtype, use_amp):
            comp_out = compiled_model(x)
            _sync_if_cuda(device)
        compile_sec = time.perf_counter() - t0

        diff_tensor = (
            eager_out["pred_indirect_log"].float() - comp_out["pred_indirect_log"].float()
        ).abs()
        pred_diff = float(diff_tensor.max().item())
        pred_mae = float(diff_tensor.mean().item())
        rho_diff = float((eager_out["rho"].float() - comp_out["rho"].float()).abs().max().item())

        assert torch.isfinite(comp_out["pred_indirect_log"]).all(), f"{name}: compiled output non-finite"
        if use_amp:
            # In BF16, discrete Top-1 argmax in BipartiteSoftRouter can flip 1-2 near-tie indices
            # on random noise due to 1-ULP fused matmul rounding; verify global MAE stays tight.
            assert pred_mae < 5e-2, (
                f"{name}: compiled vs eager BF16 MAE too large (mae={pred_mae:.4e}, max={pred_diff:.4e})"
            )
        else:
            assert torch.allclose(
                eager_out["pred_indirect_log"].float(),
                comp_out["pred_indirect_log"].float(),
                atol=atol,
                rtol=rtol,
            ), f"{name}: compiled vs eager mismatch (max_abs_diff={pred_diff:.4e}, atol={atol})"
        assert rho_diff < atol, f"{name}: compiled rho mismatch ({rho_diff:.4e})"

        print(
            f"[PASS] {name:<26} | fullgraph=True zero graph breaks | "
            f"compile+1st={compile_sec:.2f}s | mae={pred_mae:.2e} | max|dPred|={pred_diff:.2e} | max|dRho|={rho_diff:.2e}"
        )
        results["variants"][name] = {
            "compile_and_first_run_s": round(compile_sec, 3),
            "max_abs_diff_pred": pred_diff,
            "max_abs_diff_rho": rho_diff,
            "dtype": str(dtype),
            "pass": True,
        }
        del compiled_model, model

    return results


# ---------------------------------------------------------------------------
# Gate 5: Physics, Tonemap, Loss & JBU Verification
# ---------------------------------------------------------------------------


def test_physics_tonemap_loss_and_jbu(device: torch.device) -> Dict[str, Any]:
    _section_header("5. Physics, Tonemap, Loss & JBU Verification")
    results: Dict[str, Any] = {}

    # 5a. log1p <-> expm1 round-trip (FP32 < 1e-5; FP16 shard storage < 1e-2 rel MAE)
    x_hdr = torch.tensor(
        [0.0, 1e-4, 1e-2, 0.18, 0.5, 1.0, 4.0, 20.0, 100.0],
        device=device,
        dtype=torch.float32,
    ).view(1, 3, 1, 3)
    k_vec = torch.tensor([1.75], device=device, dtype=torch.float32)

    y_fp32 = log1p_compress(x_hdr, exposure_k=k_vec, s_hdr=4.0)
    x_rec_fp32 = expm1_decompress(y_fp32, exposure_k=k_vec, s_hdr=4.0)
    fp32_rel_err = float(
        ((x_rec_fp32 - x_hdr).abs() / x_hdr.clamp_min(1.0)).max().item()
    )
    assert fp32_rel_err < 1e-5, f"log1p<->expm1 fp32 round-trip error too high: {fp32_rel_err}"

    # Simulate FP16 Safetensors shard quantization
    x_rand_hdr = torch.rand(2, 3, 64, 64, device=device).pow(2) * 10.0 + 1e-3
    y_fp16 = log1p_compress(x_rand_hdr, exposure_k=1.5, s_hdr=4.0).to(torch.float16)
    x_rec_fp16 = expm1_decompress(y_fp16, exposure_k=1.5, s_hdr=4.0)
    assert x_rec_fp16.dtype == torch.float32
    fp16_rel_mae = float(((x_rec_fp16 - x_rand_hdr).abs() / x_rand_hdr.clamp_min(1e-3)).mean().item())
    assert fp16_rel_mae < 1e-2, f"log1p<->expm1 fp16 rel MAE too high: {fp16_rel_mae}"

    # Overflow clamp guard check (y=100 -> clamped at 11.0 -> expm1(11) ~= 59873)
    x_clamped = expm1_decompress(torch.tensor([100.0], device=device), exposure_k=1.0, s_hdr=4.0)
    assert torch.isfinite(x_clamped).all()
    assert abs(float(x_clamped.item()) - math.expm1(11.0)) < 1e-1
    print(
        f"[PASS] log1p <-> expm1 round-trip: fp32 max_err={fp32_rel_err:.2e} (<1e-5), "
        f"fp16 rel_MAE={fp16_rel_mae:.2e} (<1e-2), clamp_max=11.0 safe"
    )
    results["log1p_roundtrip"] = {
        "fp32_max_err": fp32_rel_err,
        "fp16_rel_mae": fp16_rel_mae,
        "pass": True,
    }

    # 5b. compute_exposure_k on normal, >50%-shadowed, all-shadowed, and empty-fg scenes
    fg = torch.ones(4, 1, 32, 32, device=device)
    fg[3].zero_()  # sample 3: empty foreground
    direct = torch.zeros(4, 3, 32, 32, device=device)
    direct[0] = 0.5  # normal lit scene -> k ~= 0.18 / 0.501 ~= 0.359
    direct[1, :, :10, :] = 1.0  # >68% shadowed indoor scene (clipped mean still > 0!)
    direct[2] = 0.0  # all-shadowed scene -> clamps to k_max=10.0
    direct[3] = 5.0  # empty fg -> safely returns 1.0

    k_out = compute_exposure_k(direct, fg)
    assert tuple(k_out.shape) == (4, 1, 1, 1) and k_out.dtype == torch.float32
    assert torch.isfinite(k_out).all()
    k_vals = [float(k_out[i].item()) for i in range(4)]
    assert 0.1 <= k_vals[0] <= 10.0 and abs(k_vals[0] - 0.18 / 0.501) < 1e-2
    assert 0.1 < k_vals[1] < 10.0, f"70% shadowed scene collapsed exposure_k: {k_vals[1]}"
    assert abs(k_vals[2] - 10.0) < 1e-5, f"all-shadowed scene expected k=10.0, got {k_vals[2]}"
    assert abs(k_vals[3] - 1.0) < 1e-5, f"empty fg expected k=1.0, got {k_vals[3]}"
    print(
        f"[PASS] compute_exposure_k: normal={k_vals[0]:.3f}, 69%-shadow={k_vals[1]:.3f}, "
        f"all-shadow={k_vals[2]:.3f}, empty-fg={k_vals[3]:.3f}"
    )
    results["compute_exposure_k"] = {"k_values": k_vals, "pass": True}

    # 5c. aces_tonemap & linear_to_srgb bounds [0, 1] and finite gradient at x = 0
    probe = torch.tensor(
        [-0.5, 0.0, 1e-8, 0.0031308, 0.18, 1.0, 10.0, 1e4],
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    aces_y = aces_tonemap(probe)
    assert float(aces_y.min().item()) >= 0.0 and float(aces_y.max().item()) <= 1.0
    aces_y.sum().backward()
    assert probe.grad is not None and torch.isfinite(probe.grad).all()
    aces_grad_zero = float(probe.grad[1].item())

    probe2 = torch.tensor(
        [0.0, 1e-8, 0.0031308, 0.2, 0.5, 1.0],
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    srgb_y = linear_to_srgb(probe2)
    assert float(srgb_y.min().item()) >= 0.0 and float(srgb_y.max().item()) <= 1.0
    srgb_y.sum().backward()
    assert probe2.grad is not None and torch.isfinite(probe2.grad).all()
    srgb_grad_zero = float(probe2.grad[0].item())
    assert srgb_grad_zero > 0.0, f"linear_to_srgb grad at 0 should be 12.92, got {srgb_grad_zero}"

    probe3 = torch.tensor([0.0, 0.5, 5.0], device=device, dtype=torch.float32, requires_grad=True)
    tm_y = tonemap_srgb(probe3)
    assert float(tm_y.min().item()) >= 0.0 and float(tm_y.max().item()) <= 1.0
    tm_y.sum().backward()
    assert probe3.grad is not None and torch.isfinite(probe3.grad).all()
    print(
        f"[PASS] ACES + sRGB bounds [0, 1] & finite grad@0: "
        f"dACES/dx(0)={aces_grad_zero:.3f}, dsRGB/dx(0)={srgb_grad_zero:.3f}"
    )
    results["tonemap_srgb"] = {
        "aces_grad_at_0": aces_grad_zero,
        "srgb_grad_at_0": srgb_grad_zero,
        "pass": True,
    }

    # 5d. HiTNeuralGILoss sanity (identity, warmup perc_weight_scale=0, composite_beauty bg mask)
    b = make_synthetic_batch(1, 10, 64, 64, device=device, seed=7)
    loss_fn = HiTNeuralGILoss(use_lpips=True).to(device)
    rho_exact = torch.tensor([0.40], device=device)
    l_id, d_id = loss_fn(
        pred_indirect_log=b["target_indirect_log"],
        target_indirect_log=b["target_indirect_log"],
        direct_linear=b["direct_linear"],
        normal_cs=b["normal_cs"],
        disparity=b["disparity"],
        fg_mask=b["fg_mask"],
        exposure_k=b["exposure_k"],
        environment=b["environment"],
        rho=rho_exact,
        ratio_enabled=True,
        perc_weight_scale=1.0,
    )
    assert abs(float(d_id["charb"].item()) - 1e-3) < 1e-5
    assert float(d_id["grad"].item()) < 1e-6
    assert float(d_id["ratio"].item()) < 1e-6
    assert abs(float(d_id["ssim"].item()) - 1.0) < 1e-4

    # Verify composite_beauty zeroes indirect on background
    bg_ind = torch.ones_like(b["direct_linear"]) * 5.0
    comp = composite_beauty(b["direct_linear"], bg_ind, b["fg_mask"], environment=b["environment"])
    bg_sel = (b["fg_mask"] <= 0.5).expand_as(comp)
    assert torch.allclose(comp[bg_sel], b["environment"][bg_sel], atol=1e-6)
    print(
        f"[PASS] HiTNeuralGILoss identity & beauty mask check: "
        f"charb={float(d_id['charb'].item()):.4f}, ssim={float(d_id['ssim'].item()):.5f}, "
        f"grad={float(d_id['grad'].item()):.2e}, ratio={float(d_id['ratio'].item()):.2e}"
    )
    results["loss_sanity"] = {"has_lpips": loss_fn.has_lpips, "pass": True}

    # 5e. JointBilateralUpsampler: 256^2 -> 512^2 and 256^2 -> 1080p + exact 0.0 on bg + edge guard
    jbu = JointBilateralUpsampler(kernel_size=3).to(device).eval()
    jbu_results: Dict[str, Any] = {}

    for tag, (h_full, w_full) in [("256->512", (512, 512)), ("256->1080p", (1080, 1920))]:
        ind_low = torch.rand(1, 3, 256, 256, device=device, dtype=torch.float32) + 0.25
        # Construct two-half scene with sharp normal + depth discontinuity + sky background strip
        n_full = torch.zeros(1, 3, h_full, w_full, device=device, dtype=torch.float32)
        n_full[:, 2, :, : w_full // 2] = 1.0  # facing camera (0, 0, 1)
        n_full[:, 0, :, w_full // 2 :] = 1.0  # orthogonal wall (1, 0, 0)

        z_full = torch.full((1, 1, h_full, w_full), 2.0, device=device, dtype=torch.float32)
        z_full[:, :, :, w_full // 2 :] = 8.0

        m_full = torch.ones(1, 1, h_full, w_full, device=device, dtype=torch.float32)
        m_full[:, :, : h_full // 8, :] = 0.0  # top 12.5% sky background

        # Set left half bright indirect (1.0), right half dark indirect (0.0) to check edge guard
        ind_low[:, :, :, :128] = 1.0
        ind_low[:, :, :, 128:] = 0.0

        _sync_if_cuda(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            up = jbu(ind_low, n_full, z_full, mask_full=m_full)
        _sync_if_cuda(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        assert tuple(up.shape) == (1, 3, h_full, w_full), f"JBU {tag}: bad shape {up.shape}"
        assert torch.isfinite(up).all(), f"JBU {tag}: non-finite output"

        bg_vals = up[(m_full == 0.0).expand_as(up)]
        bg_max = float(bg_vals.abs().max().item())
        assert bg_max == 0.0, f"JBU {tag}: background not exact 0.0 (max={bg_max})"

        # Check edge guard: right foreground strip just past center stays < 0.05 (no cross-wall bleed)
        right_edge = up[:, :, h_full // 2, w_full // 2 + 2 : w_full // 2 + 10]
        left_edge = up[:, :, h_full // 2, w_full // 2 - 10 : w_full // 2 - 2]
        right_bleed = float(right_edge.max().item())
        left_min = float(left_edge.min().item())
        assert right_bleed < 0.05 and left_min > 0.95, (
            f"JBU {tag}: edge bleed detected (left_min={left_min:.3f}, right_bleed={right_bleed:.3f})"
        )

        print(
            f"[PASS] JBU {tag:<10} | out={list(up.shape)} | bg_max={bg_max:.1f} (exact 0.0) | "
            f"edge left={left_min:.3f}/right={right_bleed:.4f} | single-run={dt_ms:.2f} ms"
        )
        jbu_results[tag] = {
            "out_shape": list(up.shape),
            "bg_max_abs": bg_max,
            "edge_left_min": left_min,
            "edge_right_max": right_bleed,
            "single_run_ms": round(dt_ms, 3),
            "pass": True,
        }

    results["jbu"] = jbu_results
    return results


# ---------------------------------------------------------------------------
# Gate 6: FLOPs (FlopCounterMode + Analytical Table 3-2) & Latency Benchmark
# ---------------------------------------------------------------------------


def compute_analytical_flops(
    cfg: HiTNeuralGIConfig,
    height: int = 256,
    width: int = 256,
    m_bottleneck_override: Optional[int] = None,
) -> Dict[str, float]:
    """Exact analytical 2*MACs FLOPs (GFLOPs) matching docs/ARCHITECTURE.md Table 3-2."""
    p = cfg.patch_size
    gh, gw = height // p, width // p
    n_tok = gh * gw
    d_s = cfg.d_shallow
    d_b = cfg.d_bottleneck
    h_s = int(round(d_s * cfg.mlp_ratio))
    h_b = int(round(d_b * cfg.mlp_ratio))
    d_k = cfg.router_key_dim
    ws = cfg.window_size
    pad_h = (ws - gh % ws) % ws
    pad_w = (ws - gw % ws) % ws
    n_win_tok = (gh + pad_h) * (gw + pad_w)
    win_area = ws * ws

    def _local_block_flops() -> float:
        # QKV (3*d_s) + SDPA (2 * N * win_area * d_s * 2) + proj + DWConvFFN
        qkv_proj = 2.0 * n_win_tok * (4.0 * d_s * d_s)
        sdpa = 4.0 * n_win_tok * win_area * d_s
        ffn = 2.0 * n_tok * (2.0 * d_s * h_s + 9.0 * h_s)
        return qkv_proj + sdpa + ffn

    # Stage 1: ShallowPatchEncoder
    patch_embed = 2.0 * n_tok * cfg.in_channels * p * p * d_s
    enc_blocks = cfg.shallow_depth * _local_block_flops()
    direct_stem = 0.0
    if cfg.router_input == "direct_only" and cfg.router_type != "none":
        direct_stem = 2.0 * n_tok * (3.0 * p * p * d_s + 9.0 * d_s)
    stage1 = patch_embed + enc_blocks + direct_stem

    # Determine static capacity M_cap and effective bottleneck sequence length M_eff
    if cfg.router_type == "none":
        m_cap = n_tok
    elif cfg.router_type in ("bipartite_adaptive", "bipartite_local"):
        m_cap = n_tok // 2
    elif cfg.router_type == "bipartite_strict":
        m_cap = n_tok // 4
    elif cfg.router_type == "slot":
        m_cap = max(8, min(n_tok, int(round((cfg.rho_target * n_tok) / 8.0)) * 8))
    else:
        raise ValueError(cfg.router_type)

    m_eff = m_cap if m_bottleneck_override is None else int(m_bottleneck_override)

    # Stage 2: Router
    router_flops = 0.0
    if cfg.router_type in ("bipartite_adaptive", "bipartite_strict"):
        n1 = n_tok // 2
        n2 = n_tok // 4
        k_mlp_1 = 2.0 * n_tok * ((d_s + 2) * d_s + d_s * d_k)
        s1_bmm = 2.0 * n1 * n1 * d_k
        agg1 = 2.0 * n1 * n_tok * (d_s + 2)
        k_mlp_2 = 2.0 * n1 * ((d_s + 2) * d_s + d_s * d_k)
        s2_bmm = 2.0 * n2 * n2 * d_k
        gate_extra = 0.0
        if cfg.router_type == "bipartite_adaptive":
            gate_extra = 2.0 * n2 * n2 * (d_s + 2) + 2.0 * n2 * (3 * 64 + 64 * 1)
        a_compose = 2.0 * m_cap * n1 * n_tok
        agg_final = 2.0 * m_cap * n_tok * (d_s + 2)
        router_flops = k_mlp_1 + s1_bmm + agg1 + k_mlp_2 + s2_bmm + gate_extra + a_compose + agg_final
    elif cfg.router_type == "bipartite_local":
        n_tiles = n_tok // 4
        k_mlp = 2.0 * n_tok * ((d_s + 2) * (d_s // 2) + (d_s // 2) * d_k)
        local_l1 = 2.0 * n_tiles * (4 * d_k + 8 * d_s)
        local_l2 = 2.0 * n_tiles * (3 * 32 + 32 + 8 * d_s)
        router_flops = k_mlp + local_l1 + local_l2
    elif cfg.router_type == "slot":
        k_mlp = 2.0 * n_tok * ((d_s + 2) * d_s + d_s * d_k)
        slot_proj = 2.0 * m_cap * d_s * d_k
        sim_bmm = 2.0 * m_cap * n_tok * d_k
        agg_final = 2.0 * m_cap * n_tok * (d_s + 2)
        router_flops = k_mlp + slot_proj + sim_bmm + agg_final

    # Stage 3: BottleneckTransformer at M_eff
    in_proj = 2.0 * m_eff * d_s * d_b
    geom_mlp = 2.0 * m_eff * (3 * 128 + 128 * d_b)
    per_global_blk = (
        2.0 * m_eff * (4.0 * d_b * d_b)
        + 4.0 * m_eff * m_eff * d_b
        + 2.0 * m_eff * (2.0 * d_b * h_b)
    )
    bottleneck_flops = in_proj + geom_mlp + cfg.bottleneck_depth * per_global_blk

    # Stage 4: SoftUngroupDecoder
    if cfg.router_type == "bipartite_local":
        ungroup = 2.0 * (n_tok // 4) * 8.0 * d_b
    elif cfg.router_type != "none":
        ungroup = 2.0 * n_tok * m_cap * d_b
    else:
        ungroup = 0.0
    skip_down = 2.0 * n_tok * (d_b * d_s + d_s * d_s)
    dec_blocks = cfg.refine_depth * _local_block_flops()
    unpatch = 2.0 * n_tok * d_s * (cfg.out_channels * p * p)
    tail_conv = 2.0 * height * width * 9.0 * (cfg.out_channels * 16 + 16 * cfg.out_channels)
    stage4 = ungroup + skip_down + dec_blocks + unpatch + tail_conv

    shallow_plus_dec = (stage1 + stage4) / 1e9
    btn_plus_router = (router_flops + bottleneck_flops) / 1e9
    total = shallow_plus_dec + btn_plus_router

    return {
        "m_cap": float(m_cap),
        "m_eff": float(m_eff),
        "shallow_and_decoder_gflops": shallow_plus_dec,
        "bottleneck_and_router_gflops": btn_plus_router,
        "total_gflops": total,
    }


def measure_flops_native(model: nn.Module, x: torch.Tensor) -> float:
    """Measure exact forward GFLOPs using PyTorch native FlopCounterMode."""
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        _ = model(x)
    return float(fc.get_total_flops()) / 1e9


def benchmark_callable_ms(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int,
    iters: int,
) -> Dict[str, float]:
    """Benchmark a single-frame callable returning median, p95, mean ms & FPS."""
    for _ in range(max(1, warmup)):
        fn()
    _sync_if_cuda(device)

    times_ms: List[float] = []
    if device.type == "cuda":
        start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            start_events[i].record()
            fn()
            end_events[i].record()
        torch.cuda.synchronize(device)
        times_ms = [float(s.elapsed_time(e)) for s, e in zip(start_events, end_events)]
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_sorted = sorted(times_ms)
    median_ms = float(statistics.median(times_sorted))
    p95_idx = min(len(times_sorted) - 1, max(0, int(math.ceil(0.95 * len(times_sorted))) - 1))
    p95_ms = float(times_sorted[p95_idx])
    mean_ms = float(sum(times_sorted) / len(times_sorted))
    fps = 1000.0 / median_ms if median_ms > 0.0 else 0.0
    return {
        "median_ms": round(median_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "mean_ms": round(mean_ms, 3),
        "fps": round(fps, 1),
    }


def measure_peak_vram_mib(fn: Callable[[], Any], device: torch.device) -> float:
    """Measure peak allocated GPU VRAM in MiB during `fn()` execution."""
    if device.type != "cuda":
        return 0.0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    _ = fn()
    torch.cuda.synchronize(device)
    return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)


def run_flops_and_latency_benchmark(
    device: torch.device,
    dtype: torch.dtype,
    use_amp: bool,
    warmup: int,
    iters: int,
    skip_compile: bool,
    configs: Dict[str, HiTNeuralGIConfig],
) -> Dict[str, Any]:
    _section_header("6. FLOPs & Single-Frame Latency Benchmark (B=1, 256x256)")

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "CPU"
    dtype_label = "BF16" if (use_amp and dtype == torch.bfloat16) else "FP32"
    print(
        f"Hardware: {gpu_name} | Device: {device} | Dtype: {dtype_label} | "
        f"PyTorch: {torch.__version__} | Warmup: {warmup} | Iters: {iters}\n"
    )

    x_b1 = torch.randn(1, 10, 256, 256, device=device)

    bench_specs = [
        ("Exp-1: Uniform ViT (100%)", configs["exp1_uniform_vit"], None),
        ("Exp-2: HiT-NeuralGI Mode A (M_cap=512)", configs["exp2_hit_neuralgi_40"], 408),
        ("Exp-2b: Bipartite Strict (0.25N=256)", configs["exp2_bipartite_strict"], None),
        ("Exp-3: No-Geometry Router (M_cap=512)", configs["exp3_no_geom_router"], 408),
        ("Exp-4: Local Fast Router (O(N))", configs["exp4_local_fast_router"], 408),
        ("SlotRouter: FixedCapacity (0.40N=408)", configs["slot_router_40"], None),
    ]

    rows: List[Dict[str, Any]] = []
    baseline_measured_gflops: Optional[float] = None
    baseline_analytical_gflops: Optional[float] = None

    for label, cfg, eff_m_override in bench_specs:
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
        model = HiTNeuralGI(cfg).to(device).eval()
        params_m = model.stage_param_counts()["total"] / 1e6

        # (a) PyTorch native FlopCounterMode measured GFLOPs (static executed graph)
        measured_gflops = measure_flops_native(model, x_b1)

        # (b) Analytical static & effective (rho=0.40, M_eff=408) GFLOPs per Table 3-2
        ana_static = compute_analytical_flops(cfg, 256, 256, m_bottleneck_override=None)
        ana_eff = (
            compute_analytical_flops(cfg, 256, 256, m_bottleneck_override=eff_m_override)
            if eff_m_override is not None
            else ana_static
        )

        if baseline_measured_gflops is None:
            baseline_measured_gflops = measured_gflops
            baseline_analytical_gflops = ana_static["total_gflops"]

        meas_red_pct = (1.0 - measured_gflops / baseline_measured_gflops) * 100.0
        eff_red_pct = (1.0 - ana_eff["total_gflops"] / baseline_analytical_gflops) * 100.0

        # Eager latency & peak VRAM benchmark
        def _run_eager() -> Any:
            with torch.no_grad(), amp_context(device, dtype, use_amp):
                return model(x_b1)

        eager_stats = benchmark_callable_ms(_run_eager, device, warmup=warmup, iters=iters)
        eager_vram_mib = measure_peak_vram_mib(_run_eager, device)

        # torch.compile(fullgraph=True) latency & peak VRAM benchmark
        comp_stats: Optional[Dict[str, float]] = None
        comp_vram_mib: Optional[float] = None
        if not skip_compile:
            _reset_dynamo()
            compiled = torch.compile(model, fullgraph=True)

            def _run_compiled() -> Any:
                with torch.no_grad(), amp_context(device, dtype, use_amp):
                    return compiled(x_b1)

            # Trigger compilation before timed warmup
            _run_compiled()
            _run_compiled()
            _sync_if_cuda(device)
            comp_stats = benchmark_callable_ms(_run_compiled, device, warmup=warmup, iters=iters)
            comp_vram_mib = measure_peak_vram_mib(_run_compiled, device)
            del compiled

        rows.append(
            {
                "variant": label,
                "params_m": round(params_m, 2),
                "m_cap": int(ana_static["m_cap"]),
                "m_eff": int(ana_eff["m_eff"]),
                "measured_gflops": round(measured_gflops, 2),
                "measured_reduction_pct": round(meas_red_pct, 1),
                "analytical_static_gflops": round(ana_static["total_gflops"], 2),
                "analytical_eff_gflops": round(ana_eff["total_gflops"], 2),
                "analytical_eff_reduction_pct": round(eff_red_pct, 1),
                "shallow_dec_gflops": round(ana_eff["shallow_and_decoder_gflops"], 2),
                "btn_router_gflops": round(ana_eff["bottleneck_and_router_gflops"], 2),
                "eager_ms": eager_stats,
                "compiled_ms": comp_stats,
                "eager_vram_mib": eager_vram_mib,
                "compiled_vram_mib": comp_vram_mib,
            }
        )
        del model
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    # Verify SlotRouter & Strict FLOPs reduction vs Uniform ViT is substantial (~55-69%)
    slot_row = next(r for r in rows if "SlotRouter" in r["variant"])
    strict_row = next(r for r in rows if "Strict" in r["variant"])
    assert slot_row["measured_reduction_pct"] > 45.0, (
        f"Expected >45% measured FLOPs cut for SlotRouter, got {slot_row['measured_reduction_pct']}%"
    )
    assert strict_row["measured_reduction_pct"] > 55.0, (
        f"Expected >55% measured FLOPs cut for Strict 0.25N, got {strict_row['measured_reduction_pct']}%"
    )

    # Benchmark JBU (256^2 -> 512^2 and 256^2 -> 1080p)
    jbu = JointBilateralUpsampler(kernel_size=3).to(device).eval()
    jbu_bench: Dict[str, Any] = {}
    for jbu_label, (hf, wf) in [("JBU (256^2 -> 512^2)", (512, 512)), ("JBU (256^2 -> 1080p)", (1080, 1920))]:
        ind_l = torch.rand(1, 3, 256, 256, device=device)
        n_f = F.normalize(torch.randn(1, 3, hf, wf, device=device), p=2, dim=1)
        z_f = torch.rand(1, 1, hf, wf, device=device) * 5.0 + 0.5
        m_f = torch.ones(1, 1, hf, wf, device=device)

        def _run_jbu_eager() -> Any:
            with torch.no_grad():
                return jbu(ind_l, n_f, z_f, mask_full=m_f)

        eager_jbu = benchmark_callable_ms(_run_jbu_eager, device, warmup=warmup, iters=iters)
        comp_jbu: Optional[Dict[str, float]] = None
        if not skip_compile:
            _reset_dynamo()
            jbu_comp = torch.compile(jbu, fullgraph=True)

            def _run_jbu_comp() -> Any:
                with torch.no_grad():
                    return jbu_comp(ind_l, n_f, z_f, mask_full=m_f)

            _run_jbu_comp()
            _run_jbu_comp()
            _sync_if_cuda(device)
            comp_jbu = benchmark_callable_ms(_run_jbu_comp, device, warmup=warmup, iters=iters)
            del jbu_comp

        jbu_bench[jbu_label] = {"eager_ms": eager_jbu, "compiled_ms": comp_jbu}

    # Analytical p=16 reference (Table 3-2)
    p16_vit = compute_analytical_flops(
        HiTNeuralGIConfig(img_size=256, patch_size=16, router_type="none"), 256, 256
    )
    p16_slot = compute_analytical_flops(
        HiTNeuralGIConfig(img_size=256, patch_size=16, router_type="slot", rho_target=0.40), 256, 256
    )
    p16_red = (1.0 - p16_slot["total_gflops"] / p16_vit["total_gflops"]) * 100.0

    # Print paste-ready Markdown benchmark table
    print("### Stage 1 Measured FLOPs & Latency Benchmark (`B=1`, `256×256`)\n")
    print(
        f"> **Hardware**: `{gpu_name}` | **Precision**: `{dtype_label}` | "
        f"**PyTorch**: `{torch.__version__}` | **CUDA**: `{torch.version.cuda}` | "
        f"**Warmup/Iters**: `{warmup}/{iters}`\n"
    )
    print(
        "| Variant | Params (M) | M_cap / M_eff | Measured GFLOPs (`FlopCounter`) | "
        "Analytical Eff. GFLOPs (ρ=0.40) | Eager p50 / p95 (ms) | Compiled p50 / p95 (ms) | Peak VRAM Eager / Comp (MiB) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        m_col = f"{r['m_cap']} / {r['m_eff']}"
        meas_col = f"{r['measured_gflops']:.2f} ({-r['measured_reduction_pct']:+.1f}%)"
        eff_col = f"{r['analytical_eff_gflops']:.2f} ({-r['analytical_eff_reduction_pct']:+.1f}%)"
        eager_col = f"{r['eager_ms']['median_ms']:.2f} / {r['eager_ms']['p95_ms']:.2f}"
        if r["compiled_ms"] is not None:
            comp_col = f"{r['compiled_ms']['median_ms']:.2f} / {r['compiled_ms']['p95_ms']:.2f}"
            vram_col = f"{r['eager_vram_mib']:.1f} / {r['compiled_vram_mib']:.1f}"
        else:
            comp_col = "skipped"
            vram_col = f"{r['eager_vram_mib']:.1f} / skipped"
        print(
            f"| {r['variant']} | {r['params_m']:.2f} | {m_col} | "
            f"{meas_col} | {eff_col} | {eager_col} | {comp_col} | {vram_col} |"
        )
    for jbu_label, jb in jbu_bench.items():
        eager_col = f"{jb['eager_ms']['median_ms']:.2f} / {jb['eager_ms']['p95_ms']:.2f}"
        comp_col = (
            f"{jb['compiled_ms']['median_ms']:.2f} / {jb['compiled_ms']['p95_ms']:.2f}"
            if jb["compiled_ms"] is not None
            else "skipped"
        )
        print(f"| {jbu_label} | 0.00 | — | — | — | {eager_col} | {comp_col} | — |")

    print(
        f"\nAnalytical p=16 reference (Table 3-2): Uniform ViT = {p16_vit['total_gflops']:.2f} GFLOPs, "
        f"Slot 40% (K=104) = {p16_slot['total_gflops']:.2f} GFLOPs ({-p16_red:+.1f}%)"
    )

    compute_bound: Dict[str, Any] = {}
    if device.type == "cuda" and not skip_compile:
        _section_header("6b. Compute-Bound Throughput & High-Res Benchmark (B=16@256^2 & B=1@512^2 p=8)")
        cb_targets = [
            ("Exp-1: Uniform ViT (100%)", configs["exp1_uniform_vit"]),
            ("Exp-2: HiT-NeuralGI Mode A", configs["exp2_hit_neuralgi_40"]),
            ("Exp-4: Local Fast Router (O(N))", configs["exp4_local_fast_router"]),
            ("SlotRouter (0.40N)", configs["slot_router_40"]),
        ]
        for regime_name, (cb_b, cb_res) in [("B=16 @ 256x256 (Training/Batch)", (16, 256)), ("B=1 @ 512x512 p=8 (N=4096)", (1, 512))]:
            x_cb = torch.randn(cb_b, 10, cb_res, cb_res, device=device)
            regime_rows = []
            base_ms: Optional[float] = None
            for label, cfg in cb_targets:
                _reset_dynamo()
                m_cb = HiTNeuralGI(cfg).to(device).eval()
                m_comp = torch.compile(m_cb, fullgraph=True)

                def _run_cb() -> Any:
                    with torch.no_grad(), amp_context(device, dtype, use_amp):
                        return m_comp(x_cb)

                _run_cb()
                _run_cb()
                _sync_if_cuda(device)
                st = benchmark_callable_ms(_run_cb, device, warmup=max(5, warmup // 2), iters=max(20, iters // 2))
                cb_vram = measure_peak_vram_mib(_run_cb, device)
                if base_ms is None:
                    base_ms = st["median_ms"]
                speedup = base_ms / st["median_ms"] if st["median_ms"] > 0 else 1.0
                fps_total = (cb_b * 1000.0) / st["median_ms"] if st["median_ms"] > 0 else 0.0
                regime_rows.append({
                    "variant": label,
                    "median_ms": st["median_ms"],
                    "p95_ms": st["p95_ms"],
                    "fps": round(fps_total, 1),
                    "speedup": round(speedup, 2),
                    "peak_vram_mib": cb_vram,
                })
                del m_comp, m_cb
                gc.collect()
                torch.cuda.empty_cache()
            compute_bound[regime_name] = regime_rows
            print(f"\n#### {regime_name}\n")
            print("| Variant | Compiled p50 / p95 (ms) | Throughput (FPS) | Speedup vs Exp-1 | Peak VRAM (MiB) |")
            print("|---|---:|---:|---:|---:|")
            for rr in regime_rows:
                print(
                    f"| {rr['variant']} | {rr['median_ms']:.2f} / {rr['p95_ms']:.2f} | "
                    f"{rr['fps']:.1f} | {rr['speedup']:.2f}x | {rr['peak_vram_mib']:.1f} |"
                )

    return {
        "hardware": gpu_name,
        "device": str(device),
        "dtype": dtype_label,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "warmup": warmup,
        "iters": iters,
        "models": rows,
        "jbu": jbu_bench,
        "compute_bound": compute_bound,
        "analytical_p16_reference": {
            "uniform_vit_gflops": round(p16_vit["total_gflops"], 2),
            "slot_40_gflops": round(p16_slot["total_gflops"], 2),
            "reduction_pct": round(p16_red, 1),
        },
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HiT-NeuralGI Stage 1 Unit Tests & FLOPs/Latency Benchmark"
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Target device (default: auto -> cuda if available else cpu).",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp32"),
        default="bf16",
        help="Inference/AMP dtype on CUDA (default: bf16; CPU always runs fp32).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Benchmark warmup iterations (default: 20).",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=100,
        help="Benchmark timed iterations (default: 100).",
    )
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        default=False,
        help="Skip torch.compile(fullgraph=True) verification & compiled timing (default: False).",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write structured JSON verification & benchmark summary.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device, dtype, use_amp = resolve_device_and_dtype(args.device, args.dtype)
    configs = load_stage1_configs(_REPO_ROOT)

    summary: Dict[str, Any] = {
        "status": "running",
        "device": str(device),
        "dtype": "bf16" if use_amp else "fp32",
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }

    t_start = time.perf_counter()
    summary["gate2_shape_and_params"] = test_shape_and_param_audit(device, configs)
    summary["gate3_forward_backward_invariants"] = test_forward_backward_and_routing_invariants(
        device, dtype, use_amp, configs
    )
    summary["gate4_torch_compile_fullgraph"] = test_torch_compile_fullgraph(
        device, dtype, use_amp, configs, skip_compile=args.skip_compile
    )
    summary["gate5_physics_tonemap_loss_jbu"] = test_physics_tonemap_loss_and_jbu(device)
    summary["gate6_flops_and_latency"] = run_flops_and_latency_benchmark(
        device=device,
        dtype=dtype,
        use_amp=use_amp,
        warmup=args.warmup,
        iters=args.iters,
        skip_compile=args.skip_compile,
        configs=configs,
    )
    summary["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    summary["status"] = "PASS"

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
        print(f"\nBenchmark summary JSON written to: {out_path}")

    _section_header(f"ALL STAGE 1 EXIT GATES PASSED ({summary['total_elapsed_s']:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
