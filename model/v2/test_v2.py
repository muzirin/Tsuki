"""Unit tests for HiT-NeuralGI v2 (Temporal Cache + Sparse Delta + Soft Prompt + FP16-safe)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.v2 import (
    HiTNeuralGIV2,
    HiTNeuralGIV2Config,
    HierarchicalJBU,
    OfflineTextPromptBridge,
    StylePromptBank,
    compute_rigid_motion_uv,
)


def _make_dummy_input(
    bsz: int,
    in_ch: int,
    h: int,
    w: int,
    device: torch.device,
    metallic_patch: bool = False,
) -> torch.Tensor:
    x = torch.zeros(bsz, in_ch, h, w, device=device, dtype=torch.float32)
    # Albedo [-1, 1]
    x[:, 0:3] = torch.rand(bsz, 3, h, w, device=device) * 1.6 - 0.8
    if metallic_patch:
        # Pure black diffuse albedo region (DiffCol == 0 -> -1.0) representing metal
        x[:, 0:3, h // 4 : h // 2, w // 4 : w // 2] = -1.0
    # Unit camera-space normal [+Z facing camera] on foreground; center strip sky=0
    n = torch.randn(bsz, 3, h, w, device=device) * 0.2
    n[:, 2] = n[:, 2].abs() + 0.8
    n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-6)
    x[:, 3:6] = n
    x[:, 6:7] = torch.rand(bsz, 1, h, w, device=device) * 1.8 - 0.9
    x[:, 7:10] = torch.rand(bsz, 3, h, w, device=device) * 1.5
    if in_ch >= 11:
        x[:, 10:11] = torch.rand(bsz, 1, h, w, device=device) * 2.0 - 1.0
    if in_ch == 14:
        x[:, 11:14] = torch.rand(bsz, 3, h, w, device=device) * 0.8
    return x


def test_params_and_configs() -> None:
    cfg_base = HiTNeuralGIV2Config.from_json(os.path.join(ROOT, "configs/hit_v2_base_14ch.json"))
    cfg_delta = HiTNeuralGIV2Config.from_json(os.path.join(ROOT, "configs/hit_v2_delta128.json"))
    assert cfg_delta.calc_m_cap(1024) == 408
    assert cfg_delta.calc_k_upd(408) == 128
    assert cfg_delta.calc_m_cap(18 * 32) == 232
    assert cfg_delta.calc_k_upd(232) == 72
    assert cfg_base.calc_k_upd(408) == 408

    model = HiTNeuralGIV2(cfg_delta)
    counts = model.stage_param_counts()
    print(f"[test_v2] Param counts: {counts}")
    assert 29_000_000 < counts["total"] < 33_000_000
    assert counts["style_adapter"] < 1_000_000


def test_zero_prompt_and_exposure_identity() -> None:
    cfg = HiTNeuralGIV2Config(name="test_id")
    model = HiTNeuralGIV2(cfg).eval()
    x = _make_dummy_input(1, 14, 256, 256, torch.device("cpu"))
    with torch.no_grad():
        out_none = model(x, style_prompt=None, log_exposure_k=None)["pred_indirect_log"]
        sp_zero = torch.zeros(1, cfg.prompt_tokens, cfg.prompt_dim)
        exp_zero = torch.zeros(1, 1)
        out_zero = model(x, style_prompt=sp_zero, log_exposure_k=exp_zero)["pred_indirect_log"]
        diff = (out_none - out_zero).abs().max().item()
    print(f"[test_v2] Zero-prompt/exposure max_abs_diff = {diff:.6e}")
    assert diff < 1e-4, f"Expected <1e-4 diff, got {diff}"


def test_shapes_and_wide_aspect() -> None:
    cfg = HiTNeuralGIV2Config()
    model = HiTNeuralGIV2(cfg).eval()

    for h, w, exp_m, exp_k in [(256, 256, 408, 128), (144, 256, 232, 72)]:
        x1 = _make_dummy_input(2, 14, h, w, torch.device("cpu"))
        mv = torch.zeros(2, 2, h, w)
        with torch.no_grad():
            o1 = model(x1)
            assert o1["pred_indirect_log"].shape == (2, 3, h, w)
            assert o1["A_raw"].shape[1] == exp_m
            assert o1["updated_slots"] == exp_m
            assert o1["updated_layers"] == cfg.bottleneck_depth

            o2 = model(x1, cache_state=o1["next_cache_state"], motion_uv=mv)
            assert o2["pred_indirect_log"].shape == (2, 3, h, w)
            assert o2["updated_slots"] == exp_k
            assert o2["updated_layers"] == cfg.delta_depth

            # Static TRT delta wrapper
            trt_out = model.forward_trt_delta(
                x1,
                o1["next_cache_state"].prev_u_grid,
                o1["next_cache_state"].prev_indirect_log,
                o1["next_cache_state"].prev_normal,
                o1["next_cache_state"].prev_disp,
                o1["next_cache_state"].prev_direct,
                o1["next_cache_state"].prev_slot_keys,
                o1["next_cache_state"].age_map,
                mv,
                torch.zeros(2, 1),
                torch.zeros(2, cfg.prompt_tokens, cfg.prompt_dim),
            )
            assert trt_out[0].shape == (2, 3, h, w)
    print("[test_v2] 256x256 (K_upd=128) & 144x256 (K_upd=72) Keyframe/Delta/TRT shapes OK")


def test_aging_rotation_and_s2_and_style_bank() -> None:
    cfg = HiTNeuralGIV2Config(enable_s2_head=True, age_max_frames=3)
    model = HiTNeuralGIV2(cfg).eval()
    x = _make_dummy_input(1, 14, 256, 256, torch.device("cpu"))
    mv = torch.zeros(1, 2, 256, 256)

    with torch.no_grad():
        out = model(x)
        assert "s2_shading_residual" in out
        assert out["s2_shading_residual"].abs().max().item() == 0.0
        state = out["next_cache_state"]
        max_age_seen = 0.0
        for _ in range(5):
            out = model(x, cache_state=state, motion_uv=mv)
            state = out["next_cache_state"]
            max_age_seen = max(max_age_seen, float(state.age_map.max().item()))
    # Since ceil(M_cap / K_upd) = ceil(408 / 128) = 4, age is strictly bounded <= 3.0
    print(f"[test_v2] 5-frame static delta max age observed = {max_age_seen:.1f}")
    assert max_age_seen <= 3.0

    bank = StylePromptBank(cfg.prompt_tokens, cfg.prompt_dim)
    bank.add_style("anime_warm")
    blended = bank.blend("pbr_default", "anime_warm", 0.5)
    assert blended.shape == (1, cfg.prompt_tokens, cfg.prompt_dim)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "anime_warm.safetensors"
        sz = bank.save_style("anime_warm", p)
        assert sz < 32_768
        loaded = bank.load_style("anime_warm_reloaded", p)
        assert loaded.shape == (1, cfg.prompt_tokens, cfg.prompt_dim)

    bridge = OfflineTextPromptBridge(text_dim=512, prompt_tokens=cfg.prompt_tokens, prompt_dim=cfg.prompt_dim)
    sp_text = bridge(torch.randn(2, 512))
    assert sp_text.shape == (2, cfg.prompt_tokens, cfg.prompt_dim)
    print(f"[test_v2] S2 head, StylePromptBank ({sz} bytes), OfflineTextPromptBridge OK")


def test_metallic_indirect_and_gradients() -> None:
    cfg = HiTNeuralGIV2Config()
    model = HiTNeuralGIV2(cfg)
    x0 = _make_dummy_input(1, 14, 256, 256, torch.device("cpu"), metallic_patch=True)
    x1 = _make_dummy_input(1, 14, 256, 256, torch.device("cpu"), metallic_patch=True)
    mv = torch.zeros(1, 2, 256, 256)

    o0 = model(x0)
    # Metallic region (DiffCol==0 on foreground) should allow non-zero glossy indirect_full
    metal_pred = o0["pred_indirect_log"][:, :, 64:128, 64:128]
    assert metal_pred.max().item() > 0.0, "indirect_full must not zero out DiffCol==0 foreground metal!"

    # Unrolled 2-step gradient flow across temporal cache (Keyframe 8L -> Delta tail 2L)
    o1 = model(x1, cache_state=o0["next_cache_state"], motion_uv=mv)
    loss = o1["pred_indirect_log"].mean() + 0.05 * o1["slot_balance_loss"]
    loss.backward()
    assert model.bottleneck.blocks[0].qkv.weight.grad is not None
    assert model.bottleneck.blocks[-1].qkv.weight.grad is not None
    assert model.decoder.temporal_gate.net[0].weight.grad is not None

    # Frozen backbone + Soft Prompt gradient isolation
    model.zero_grad(set_to_none=True)
    model.freeze_backbone_for_style()
    sp = torch.randn(1, cfg.prompt_tokens, cfg.prompt_dim, requires_grad=True) * 0.05
    sp_in = sp.detach().clone().requires_grad_(True)
    out_s = model(x0, style_prompt=sp_in)
    out_s["pred_indirect_log"].mean().backward()
    assert sp_in.grad is not None and sp_in.grad.abs().sum().item() > 0.0
    for p in model.parameters():
        assert p.grad is None
    print("[test_v2] Metallic indirect_full, unrolled temporal backward & Soft Prompt isolation OK")


def test_fp16_stress_and_jbu_and_rigid_mv() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = HiTNeuralGIV2Config()
    model = HiTNeuralGIV2(cfg).to(device).eval()

    x = _make_dummy_input(1, 14, 144, 256, device, metallic_patch=True)
    # Extreme stress values: huge direct radiance + far depth disparity + out-of-bounds motion
    x[:, 7:10] = 8.0
    mv_oob = torch.full((1, 2, 144, 256), 3.5, device=device)

    if device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.float16):
            with torch.no_grad():
                o1 = model(x)
                o2 = model(x, cache_state=o1["next_cache_state"], motion_uv=mv_oob)
                assert torch.isfinite(o1["pred_indirect_log"]).all(), "FP16 Keyframe produced NaN/Inf!"
                assert torch.isfinite(o2["pred_indirect_log"]).all(), "FP16 Delta produced NaN/Inf!"
        print("[test_v2] CUDA FP16 extreme-stress zero-NaN check OK")
    else:
        print("[test_v2] CUDA unavailable locally; skipping GPU FP16 stress check")

    # Hierarchical JBU 144x256 -> 1080x1920 background=0 check
    jbu = HierarchicalJBU().to(device).eval()
    ind_low = torch.rand(1, 3, 144, 256, device=device)
    n_full = torch.zeros(1, 3, 1080, 1920, device=device)
    d_full = torch.zeros(1, 1, 1080, 1920, device=device)
    # Top half foreground, bottom half background (mask=0)
    n_full[:, 2, :540, :] = 1.0
    d_full[:, 0, :540, :] = 3.5
    with torch.no_grad():
        up = jbu(ind_low, n_full, d_full)
    assert up.shape == (1, 3, 1080, 1920)
    assert up[:, :, 540:, :].abs().max().item() == 0.0
    assert torch.isfinite(up).all()

    # Analytical rigid motion_uv identity check
    ident = torch.eye(4, device=device).unsqueeze(0)
    mv_id = compute_rigid_motion_uv(torch.full((1, 1, 64, 64), 4.0, device=device), ident, ident, 50.0, 50.0, 32.0, 32.0)
    assert mv_id.abs().max().item() < 1e-5
    print("[test_v2] HierarchicalJBU 144x256->1080p & compute_rigid_motion_uv OK")


if __name__ == "__main__":
    test_params_and_configs()
    test_zero_prompt_and_exposure_identity()
    test_shapes_and_wide_aspect()
    test_aging_rotation_and_s2_and_style_bank()
    test_metallic_indirect_and_gradients()
    test_fp16_stress_and_jbu_and_rigid_mv()
    print("=== ALL V2 UNIT TESTS PASSED ===")
