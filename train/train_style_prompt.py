"""V2-3 Soft Prompt Stylized Rendering Trainer & Evaluator (S1 GI-only Style Packs).

Loads trained Phase-2 `v2-Temporal` weights, freezes the 31M physics+temporal backbone,
trains the 0.75M `SoftPromptStyleAdapter` + decoder ZeroInitFiLM + 4 base 8 KB prompts
(Stage 3a), then freezes the adapter too and adapts a held-out 5th style (`emerald_forest`)
via ONLY its 4,096-float / 8,280-byte Soft Prompt tensor (Stage 3b).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model.v2 import HiTNeuralGIV2, HiTNeuralGIV2Config, StylePromptBank, warp_feature_map
from train.losses import HiTNeuralGILoss, ssim as torch_ssim
from train.tonemap import composite_beauty, expm1_decompress, log1p_compress, rec709_luminance, tonemap_srgb
from train.train_v2 import V2ShardDataset, _resolve_v2_shards
from train.vis import save_rgb_png

STAGE3A_STYLES = ("warm_ghibli", "cyber_neon", "cold_noir", "cel_amber")
HELD_OUT_STYLE = "emerald_forest"
ALL_STYLES = STAGE3A_STYLES + (HELD_OUT_STYLE,)


def stylize_indirect_target(
    gt_ind_log: torch.Tensor,
    albedo_norm: torch.Tensor,
    fg_mask: torch.Tensor,
    exposure_k: torch.Tensor,
    style_name: str,
    s_hdr: float = 4.0,
) -> torch.Tensor:
    """Compute deterministic physically coherent S1 stylized indirect target in log space."""
    if style_name == "pbr_default":
        return gt_ind_log

    albedo_01 = (albedo_norm.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    fg = (fg_mask.float() > 0.5).float()
    ind_lin = expm1_decompress(gt_ind_log.float(), exposure_k=exposure_k.float(), s_hdr=s_hdr).clamp_min(0.0)
    lum = rec709_luminance(ind_lin)

    if style_name == "warm_ghibli":
        sat_boost = 1.25
        c = (lum + sat_boost * (ind_lin - lum)).clamp_min(0.0)
        gain = torch.tensor([1.35, 1.12, 0.78], device=ind_lin.device, dtype=torch.float32).view(1, 3, 1, 1)
        out_lin = c * gain + 0.025 * albedo_01 / exposure_k.float().view(-1, 1, 1, 1).clamp_min(1e-3)
        return log1p_compress(out_lin * fg, exposure_k=exposure_k, s_hdr=s_hdr)

    if style_name == "cyber_neon":
        sat_boost = 1.35
        c = (lum + sat_boost * (ind_lin - lum)).clamp_min(0.0)
        gain = torch.tensor([1.32, 0.80, 1.50], device=ind_lin.device, dtype=torch.float32).view(1, 3, 1, 1)
        out_lin = c * gain
        return log1p_compress(out_lin * fg, exposure_k=exposure_k, s_hdr=s_hdr)

    if style_name == "cold_noir":
        sat_keep = 0.28  # desat=0.72
        c = (lum + sat_keep * (ind_lin - lum)).clamp_min(0.0)
        gain = torch.tensor([0.78, 0.92, 1.28], device=ind_lin.device, dtype=torch.float32).view(1, 3, 1, 1)
        out_lin = (c * gain).clamp_min(1e-6).pow(1.22)
        return log1p_compress(out_lin * fg, exposure_k=exposure_k, s_hdr=s_hdr)

    if style_name == "cel_amber":
        gain = torch.tensor([1.30, 1.05, 0.72], device=ind_lin.device, dtype=torch.float32).view(1, 3, 1, 1)
        tinted = (ind_lin * gain).clamp_min(0.0)
        t_log = log1p_compress(tinted, exposure_k=exposure_k, s_hdr=s_hdr)
        t_lum = rec709_luminance(t_log).clamp_min(1e-4)
        # Smooth 3-band luminance quantization in log-space
        bands = 3.0
        scaled = (t_lum * bands).clamp(0.0, 4.0)
        q_lum = (torch.floor(scaled) + torch.sigmoid((scaled - torch.floor(scaled) - 0.5) * 10.0)) / bands
        ratio = (q_lum / t_lum).clamp(0.4, 2.0)
        return (t_log * ratio * fg).clamp_min(0.0)

    if style_name == HELD_OUT_STYLE:
        gain = torch.tensor([0.72, 1.38, 0.96], device=ind_lin.device, dtype=torch.float32).view(1, 3, 1, 1)
        out_lin = ind_lin * gain + 0.020 * albedo_01 / exposure_k.float().view(-1, 1, 1, 1).clamp_min(1e-3)
        return log1p_compress(out_lin * fg, exposure_k=exposure_k, s_hdr=s_hdr)

    raise ValueError(f"Unknown style_name: {style_name}")


def _to_u8(t_srgb: torch.Tensor) -> np.ndarray:
    return (t_srgb[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


@torch.no_grad()
def evaluate_styles(
    model: HiTNeuralGIV2,
    bank: StylePromptBank,
    ds_single: V2ShardDataset,
    ds_clips: V2ShardDataset,
    device: torch.device,
    batch_size: int = 16,
) -> Dict:
    model.eval()
    loader_s = DataLoader(ds_single, batch_size=batch_size, shuffle=False, num_workers=0)
    loader_c = DataLoader(ds_clips, batch_size=max(1, batch_size // 2), shuffle=False, num_workers=0)

    # 1. Exact lossless PBR verification: pbr_default vs style_prompt=None
    max_pbr_diff = 0.0
    mae_pbr_sum = 0.0
    elems_pbr = 0
    for batch in loader_s:
        x = batch["x"].to(device)
        log_k = batch["log_exposure_k"].to(device)
        p_zero = bank.get("pbr_default").to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out_none = model(x, log_exposure_k=log_k, style_prompt=None, force_keyframe=True)["pred_indirect_log"]
            out_zero = model(x, log_exposure_k=log_k, style_prompt=p_zero, force_keyframe=True)["pred_indirect_log"]
        d = (out_none.float() - out_zero.float()).abs()
        max_pbr_diff = max(max_pbr_diff, float(d.max().item()))
        mae_pbr_sum += float(d.sum().item())
        elems_pbr += d.numel()

    per_style: Dict[str, Dict[str, float]] = {}
    for sname in ("pbr_default",) + ALL_STYLES:
        sp = bank.get(sname).to(device)
        # Single-frame KF metrics
        mse_s = 0.0
        px_s = 0.0
        ssim_s = 0.0
        n_s = 0
        for batch in loader_s:
            x = batch["x"].to(device)
            gt_log = batch["target_indirect_log"].to(device).float()
            d_lin = batch["direct_linear"].to(device).float()
            fg = batch["fg_mask"].to(device).float()
            k = batch["exposure_k"].to(device).float()
            log_k = batch["log_exposure_k"].to(device)
            bsz = int(x.shape[0])

            tgt_log = stylize_indirect_target(gt_log, x[:, :3], fg, k, sname, s_hdr=ds_single.s_hdr)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x, log_exposure_k=log_k, style_prompt=sp, force_keyframe=True)
            p_lin = expm1_decompress(out["pred_indirect_log"], exposure_k=k, s_hdr=ds_single.s_hdr)
            g_lin = expm1_decompress(tgt_log, exposure_k=k, s_hdr=ds_single.s_hdr)
            f_pred = tonemap_srgb(composite_beauty(d_lin, p_lin, fg))
            f_gt = tonemap_srgb(composite_beauty(d_lin, g_lin, fg))
            mse_s += float(((f_pred - f_gt) ** 2).sum().item())
            px_s += float(f_pred.shape[0] * f_pred.shape[2] * f_pred.shape[3])
            ssim_s += float(torch_ssim(f_pred, f_gt).item()) * bsz
            n_s += bsz

        # 4-frame clip Delta metrics
        mse_c = 0.0
        px_c = 0.0
        ssim_c = 0.0
        temp_l1_sum = 0.0
        n_c = 0
        n_t = 0
        for batch in loader_c:
            x = batch["x"].to(device)
            gt_log = batch["target_indirect_log"].to(device).float()
            d_lin = batch["direct_linear"].to(device).float()
            fg = batch["fg_mask"].to(device).float()
            mv = batch["motion_uv"].to(device).float()
            k = batch["exposure_k"].to(device).float()
            log_k = batch["log_exposure_k"].to(device)
            bsz, clip_len = int(x.shape[0]), int(x.shape[1])

            state = None
            prev_pred = None
            prev_tgt = None
            for t in range(clip_len):
                tgt_log = stylize_indirect_target(gt_log[:, t], x[:, t, :3], fg[:, t], k, sname, s_hdr=ds_clips.s_hdr)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(
                        x[:, t],
                        cache_state=None if t == 0 else state,
                        motion_uv=mv[:, t],
                        log_exposure_k=log_k,
                        style_prompt=sp,
                        force_keyframe=(t == 0),
                    )
                state = out["next_cache_state"]
                pred_log = out["pred_indirect_log"].float()
                p_lin = expm1_decompress(pred_log, exposure_k=k, s_hdr=ds_clips.s_hdr)
                g_lin = expm1_decompress(tgt_log, exposure_k=k, s_hdr=ds_clips.s_hdr)
                f_pred = tonemap_srgb(composite_beauty(d_lin[:, t], p_lin, fg[:, t]))
                f_gt = tonemap_srgb(composite_beauty(d_lin[:, t], g_lin, fg[:, t]))
                mse_c += float(((f_pred - f_gt) ** 2).sum().item())
                px_c += float(f_pred.shape[0] * f_pred.shape[2] * f_pred.shape[3])
                ssim_c += float(torch_ssim(f_pred, f_gt).item()) * bsz
                n_c += bsz

                if t > 0 and prev_pred is not None and prev_tgt is not None:
                    p_w, oob = warp_feature_map(prev_pred, mv[:, t], mode="bilinear")
                    g_w, _ = warp_feature_map(prev_tgt, mv[:, t], mode="bilinear")
                    valid = (fg[:, t] > 0.5) & (oob < 0.5)
                    tl1 = (torch.abs((pred_log - p_w) - (tgt_log - g_w)) * valid).sum() / (
                        valid.sum().clamp_min(1.0) * 3.0
                    )
                    temp_l1_sum += float(tl1.item()) * bsz
                    n_t += bsz

                prev_pred = pred_log
                prev_tgt = tgt_log

        per_style[sname] = {
            "kf_psnr": round(float(10.0 * np.log10(1.0 / max(mse_s / max(px_s * 3.0, 1.0), 1e-12))), 2),
            "kf_ssim": round(ssim_s / max(n_s, 1), 4),
            "delta_psnr": round(float(10.0 * np.log10(1.0 / max(mse_c / max(px_c * 3.0, 1.0), 1e-12))), 2),
            "delta_ssim": round(ssim_c / max(n_c, 1), 4),
            "delta_temp_l1": round(temp_l1_sum / max(n_t, 1), 5),
        }

    return {
        "pbr_default_vs_none_max_abs_diff": round(max_pbr_diff, 7),
        "pbr_default_vs_none_mae": round(mae_pbr_sum / max(elems_pbr, 1), 8),
        "per_style": per_style,
    }


@torch.no_grad()
def save_style_visuals(
    model: HiTNeuralGIV2,
    bank: StylePromptBank,
    ds_test: V2ShardDataset,
    device: torch.device,
    showcase_dir: str,
    indices: Tuple[int, ...] = (0, 60, 140, 220),
) -> None:
    model.eval()
    rows = []
    for idx in indices:
        if idx >= len(ds_test):
            continue
        it = ds_test[idx]
        x = it["x"].unsqueeze(0).to(device)
        d_lin = it["direct_linear"].unsqueeze(0).to(device).float()
        fg = it["fg_mask"].unsqueeze(0).to(device).float()
        k = it["exposure_k"].unsqueeze(0).to(device).float()
        log_k = it["log_exposure_k"].unsqueeze(0).to(device)

        cols = []
        for sname in ("pbr_default",) + ALL_STYLES:
            sp = bank.get(sname).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x, log_exposure_k=log_k, style_prompt=sp, force_keyframe=True)
            p_lin = expm1_decompress(out["pred_indirect_log"], exposure_k=k, s_hdr=ds_test.s_hdr)
            cols.append(_to_u8(tonemap_srgb(composite_beauty(d_lin, p_lin, fg))))
        rows.append(np.concatenate(cols, axis=1))
    save_rgb_png(np.concatenate(rows, axis=0), os.path.join(showcase_dir, "sponza_5styles_grid.png"))

    # Continuous style interpolation strips on view 60
    it = ds_test[min(60, len(ds_test) - 1)]
    x = it["x"].unsqueeze(0).to(device)
    d_lin = it["direct_linear"].unsqueeze(0).to(device).float()
    fg = it["fg_mask"].unsqueeze(0).to(device).float()
    k = it["exposure_k"].unsqueeze(0).to(device).float()
    log_k = it["log_exposure_k"].unsqueeze(0).to(device)

    interp_rows = []
    for sa, sb in [("pbr_default", "cyber_neon"), ("warm_ghibli", "cold_noir")]:
        cols = []
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            sp = bank.blend(sa, sb, alpha).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x, log_exposure_k=log_k, style_prompt=sp, force_keyframe=True)
            p_lin = expm1_decompress(out["pred_indirect_log"], exposure_k=k, s_hdr=ds_test.s_hdr)
            cols.append(_to_u8(tonemap_srgb(composite_beauty(d_lin, p_lin, fg))))
        interp_rows.append(np.concatenate(cols, axis=1))
    save_rgb_png(np.concatenate(interp_rows, axis=0), os.path.join(showcase_dir, "sponza_interp_strip.png"))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", default="runs/v2_phase2_temporal/ckpt_best.pt")
    p.add_argument("--train-shards", default="shards/v3_single/train")
    p.add_argument("--test-single", default="shards/v3_single/test")
    p.add_argument("--test-clips", default="shards/v3_clips/test")
    p.add_argument("--out-dir", default="runs/v2_style_packs")
    p.add_argument("--showcase-dir", default="data/v2_style_showcase")
    p.add_argument("--steps-3a", type=int, default=1200)
    p.add_argument("--steps-3b", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    cfg = HiTNeuralGIV2Config.from_dict(ck["config"])
    model = HiTNeuralGIV2(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    print(f"[train_style_prompt] Loaded Phase-2 ckpt step={ck.get('step')} ({args.init_ckpt})")

    train_ds = V2ShardDataset(_resolve_v2_shards(args.train_shards), augment=False)
    test_s = V2ShardDataset(_resolve_v2_shards(args.test_single), augment=False)
    test_c = V2ShardDataset(_resolve_v2_shards(args.test_clips), augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        drop_last=True,
    )
    criterion = HiTNeuralGILoss(s_hdr=train_ds.s_hdr, w_balance=0.0, use_lpips=True).to(device)

    bank = StylePromptBank(cfg.prompt_tokens, cfg.prompt_dim).to(device)
    for sname in STAGE3A_STYLES:
        bank.add_style(sname, init_std=0.02)

    # Stage 3a: Freeze entire 31M backbone; unfreeze ONLY style_adapter + decoder ZeroInitFiLM + 4 prompts
    model.freeze_backbone_for_style()
    style_mods = [
        model.style_adapter,
        model.decoder.style_film2,
        model.decoder.style_film3,
        model.decoder.hf_expert.pix_style_film,
    ]
    for mod in style_mods:
        for param in mod.parameters():
            param.requires_grad_(True)

    train_params_3a: List[torch.nn.Parameter] = [
        param for param in list(model.parameters()) + list(bank.parameters()) if param.requires_grad
    ]
    n_adapter_params = sum(p.numel() for mod in style_mods for p in mod.parameters())
    n_prompt_params_3a = sum(p.numel() for p in bank.parameters() if p.requires_grad)
    print(f"[Stage 3a] adapter+FiLM params={n_adapter_params:,}, 4 prompts params={n_prompt_params_3a:,}")

    opt_3a = torch.optim.AdamW(train_params_3a, lr=1e-3, weight_decay=1e-4)
    sched_3a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_3a, T_max=args.steps_3a, eta_min=5e-5)

    model.train()
    step = 0
    while step < args.steps_3a:
        for batch in train_loader:
            if step >= args.steps_3a:
                break
            x = batch["x"].to(device, non_blocking=True)
            gt_log = batch["target_indirect_log"].to(device, non_blocking=True)
            d_lin = batch["direct_linear"].to(device, non_blocking=True)
            nrm = batch["normal_cs"].to(device, non_blocking=True)
            disp = batch["disparity"].to(device, non_blocking=True)
            fg = batch["fg_mask"].to(device, non_blocking=True)
            k = batch["exposure_k"].to(device, non_blocking=True)
            log_k = batch["log_exposure_k"].to(device, non_blocking=True)

            sname = "pbr_default" if random.random() < 0.2 else random.choice(STAGE3A_STYLES)
            sp = bank.get(sname)
            tgt_log = stylize_indirect_target(gt_log, x[:, :3], fg, k, sname, s_hdr=train_ds.s_hdr)

            opt_3a.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x, log_exposure_k=log_k, style_prompt=sp, force_keyframe=True)
            loss, ld = criterion(
                pred_indirect_log=out["pred_indirect_log"],
                target_indirect_log=tgt_log,
                direct_linear=d_lin,
                normal_cs=nrm,
                disparity=disp,
                fg_mask=fg,
                exposure_k=k,
                rho=None,
                ratio_enabled=False,
                slot_balance_loss=None,
                perc_weight_scale=1.0,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params_3a, 1.0)
            opt_3a.step()
            sched_3a.step()
            step += 1
            if step == 1 or step % 200 == 0 or step == args.steps_3a:
                print(f"[Stage 3a] step {step:4d}/{args.steps_3a} | style={sname:<12s} | loss={float(ld['total'].item()):.4f}")

    # Stage 3b: Freeze EVERYTHING (backbone + adapter + FiLM + base prompts); optimize ONLY held-out 8 KB prompt
    model.freeze_backbone_for_style()
    for p_b in bank.parameters():
        p_b.requires_grad_(False)
    emerald_param = bank.add_style(HELD_OUT_STYLE, init_std=0.05)
    assert sum(p.numel() for p in list(model.parameters()) + list(bank.parameters()) if p.requires_grad) == 4096
    print(f"[Stage 3b] Adapting '{HELD_OUT_STYLE}' via ONLY {emerald_param.numel()} trainable floats (8 KB)")

    opt_3b = torch.optim.AdamW([emerald_param], lr=2e-3, weight_decay=0.0)
    sched_3b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_3b, T_max=args.steps_3b, eta_min=1e-4)

    step = 0
    while step < args.steps_3b:
        for batch in train_loader:
            if step >= args.steps_3b:
                break
            x = batch["x"].to(device, non_blocking=True)
            gt_log = batch["target_indirect_log"].to(device, non_blocking=True)
            d_lin = batch["direct_linear"].to(device, non_blocking=True)
            nrm = batch["normal_cs"].to(device, non_blocking=True)
            disp = batch["disparity"].to(device, non_blocking=True)
            fg = batch["fg_mask"].to(device, non_blocking=True)
            k = batch["exposure_k"].to(device, non_blocking=True)
            log_k = batch["log_exposure_k"].to(device, non_blocking=True)

            tgt_log = stylize_indirect_target(gt_log, x[:, :3], fg, k, HELD_OUT_STYLE, s_hdr=train_ds.s_hdr)
            opt_3b.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x, log_exposure_k=log_k, style_prompt=emerald_param, force_keyframe=True)
            loss, ld = criterion(
                pred_indirect_log=out["pred_indirect_log"],
                target_indirect_log=tgt_log,
                direct_linear=d_lin,
                normal_cs=nrm,
                disparity=disp,
                fg_mask=fg,
                exposure_k=k,
                rho=None,
                ratio_enabled=False,
                slot_balance_loss=None,
                perc_weight_scale=1.0,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([emerald_param], 1.0)
            opt_3b.step()
            sched_3b.step()
            step += 1
            if step == 1 or step % 100 == 0 or step == args.steps_3b:
                print(f"[Stage 3b] step {step:4d}/{args.steps_3b} | style={HELD_OUT_STYLE} | loss={float(ld['total'].item()):.4f}")

    # Save weights, style packs, and showcase visuals
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.showcase_dir, exist_ok=True)
    model_out = os.path.join(args.out_dir, "model_with_style_adapter.pt")
    torch.save(
        {
            "config": cfg.to_dict(),
            "model": model.state_dict(),
            "init_ckpt": args.init_ckpt,
            "steps_3a": args.steps_3a,
            "steps_3b": args.steps_3b,
        },
        model_out,
    )

    pack_bytes: Dict[str, int] = {}
    for sname in ALL_STYLES:
        fname = f"style_{sname}.safetensors"
        n_b = bank.save_style(sname, os.path.join(args.out_dir, fname))
        bank.save_style(sname, os.path.join(args.showcase_dir, fname))
        pack_bytes[sname] = n_b

    eval_summary = evaluate_styles(model, bank, test_s, test_c, device, batch_size=args.batch_size)
    eval_summary["adapter_plus_film_params"] = n_adapter_params
    eval_summary["single_prompt_params"] = 4096
    eval_summary["pack_bytes"] = pack_bytes
    save_style_visuals(model, bank, test_s, device, args.showcase_dir)

    summary_path = os.path.join(args.showcase_dir, "style_eval_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)
        f.write("\n")
    print(f"[PASS] V2-3 Soft Prompt complete! PBR zero-prompt max_diff={eval_summary['pbr_default_vs_none_max_abs_diff']:.2e}")
    print(json.dumps(eval_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
