"""Stage 3 Production Training & Ablation Harness for HiT-NeuralGI.

Supports Exp-1 (Uniform ViT), Exp-2 (HiT-NeuralGI 40%), Exp-3 (No-Geometry Router),
SlotRouter, and resumable GPU training (BF16 AMP on RTX / Blackwell sm_120).

Features (per docs/ARCHITECTURE.md, DATA_SPEC.md):
  - Multi-shard fp16 Safetensors dataset loader with in-RAM caching
  - Physically exact training augmentations:
      * Horizontal flip with `normal_cs[0]` (`n_x`) negation
      * Joint Direct & Indirect linear exposure jitter (`×[0.7, 1.4]`) recomputed in log1p space
  - AdamW (betas=(0.9, 0.95), wd=1e-2), linear warmup (2k steps) + Cosine decay (3e-4 -> 1e-5)
  - BF16 AMP + FP32 loss/expm1/ACES + 2k-step linear `L_perc` warmup + grad clip 1.0
  - Every `save_every` (default 2,000 steps):
      * Resumable checkpoint (`ckpt_latest.pt` + `ckpt_best.pt` + optional CephFS backup)
      * Validation metrics (`Log-RMSE`, `HDR-PSNR`, `PSNR`, `SSIM`, `rho`) logged to CSV + JSON
      * Publication-grade 6-panel PNG grid (`Direct | GT Ind | Pred Ind | Beauty | Super-Patch | Density`)
      * Optional WandB logging if `wandb` is installed and `--wandb-project` is set.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import shutil
import time
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from dataprep.safetensors_io import load_safetensors_torch
from model import HiTNeuralGI, HiTNeuralGIConfig
from train.losses import HiTNeuralGILoss
from train.tonemap import expm1_decompress, log1p_compress
from train.vis import compute_eval_metrics, render_six_panel, save_rgb_png


class MultiShardDataset(Dataset):
    """Loads one or more fp16 .safetensors shards into RAM with optional physics-safe augs."""

    def __init__(
        self,
        shard_paths: List[str],
        augment: bool = False,
        use_roughness: bool = False,
    ):
        if not shard_paths:
            raise FileNotFoundError("MultiShardDataset received empty shard_paths")
        self.augment = augment
        self.use_roughness = use_roughness

        chunks: Dict[str, List[torch.Tensor]] = {
            k: []
            for k in (
                "albedo",
                "normal_cs",
                "disparity",
                "direct_log",
                "indirect_log",
                "direct_linear",
                "mask",
                "exposure_k",
            )
        }
        if use_roughness:
            chunks["roughness"] = []

        self.s_hdr = 4.0
        for sp in sorted(shard_paths):
            tensors, meta = load_safetensors_torch(sp)
            if "s_hdr" in meta:
                self.s_hdr = float(meta["s_hdr"])
            for k in chunks:
                if k not in tensors:
                    raise KeyError(f"Shard {sp} missing required key '{k}'")
                chunks[k].append(tensors[k])

        self.data = {k: torch.cat(v, dim=0) for k, v in chunks.items()}
        self.n = int(self.data["albedo"].shape[0])

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        alb = self.data["albedo"][idx].float()
        nrm = self.data["normal_cs"][idx].float()
        disp = self.data["disparity"][idx].float()
        d_log = self.data["direct_log"][idx].float()
        i_log = self.data["indirect_log"][idx].float()
        d_lin = self.data["direct_linear"][idx].float()
        fg = self.data["mask"][idx].float()
        k = self.data["exposure_k"][idx].float().view(1, 1, 1)
        rough = self.data["roughness"][idx].float() if self.use_roughness else None

        if self.augment:
            # 1. Horizontal flip (MUST negate normal_cs x-component)
            if torch.rand(1).item() < 0.5:
                alb = torch.flip(alb, dims=[-1])
                nrm = torch.flip(nrm, dims=[-1]).clone()
                nrm[0] = -nrm[0]
                disp = torch.flip(disp, dims=[-1])
                d_log = torch.flip(d_log, dims=[-1])
                i_log = torch.flip(i_log, dims=[-1])
                d_lin = torch.flip(d_lin, dims=[-1])
                fg = torch.flip(fg, dims=[-1])
                if rough is not None:
                    rough = torch.flip(rough, dims=[-1])

            # 2. Physics-exact RGB channel permutation (decoupled linear radiosity invariance)
            if torch.rand(1).item() < 0.5:
                perm = torch.randperm(3)
                alb = alb[perm]
                d_lin = d_lin[perm]
                d_log = d_log[perm]
                i_log = i_log[perm]

            # 3. Joint per-channel light-tint + exposure jitter (linearity of rendering equation)
            if torch.rand(1).item() < 0.7:
                scale = float(0.65 + 0.80 * torch.rand(1).item())  # [0.65, 1.45]
                tint = (0.80 + 0.45 * torch.rand(3)).view(3, 1, 1)  # [0.80, 1.25] per RGB channel
                gain = scale * tint
                i_lin = expm1_decompress(i_log, exposure_k=k, s_hdr=self.s_hdr)
                d_lin = d_lin * gain
                i_lin = i_lin * gain
                d_log = log1p_compress(d_lin, exposure_k=k, s_hdr=self.s_hdr)
                i_log = log1p_compress(i_lin, exposure_k=k, s_hdr=self.s_hdr)

        in_list = [alb, nrm, disp, d_log]
        if rough is not None:
            in_list.append(rough)
        x = torch.cat(in_list, dim=0)

        return {
            "x": x,
            "target_indirect_log": i_log,
            "direct_linear": d_lin,
            "normal_cs": nrm,
            "disparity": disp,
            "fg_mask": fg,
            "exposure_k": k,
        }


def resolve_shards(spec: str) -> List[str]:
    if os.path.isfile(spec):
        return [spec]
    matches = sorted(glob.glob(spec))
    if not matches and os.path.isdir(spec):
        matches = sorted(glob.glob(os.path.join(spec, "*.safetensors")))
    return matches


def lr_lambda_cosine(step: int, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate(model: HiTNeuralGI, loader: DataLoader, device: torch.device, s_hdr: float) -> Dict[str, float]:
    model.eval()
    acc = {"log_rmse": 0.0, "hdr_psnr": 0.0, "psnr": 0.0, "ssim": 0.0, "rho": 0.0}
    n_samples = 0
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        target = batch["target_indirect_log"].to(device, non_blocking=True)
        d_lin = batch["direct_linear"].to(device, non_blocking=True)
        fg = batch["fg_mask"].to(device, non_blocking=True)
        k = batch["exposure_k"].to(device, non_blocking=True)
        bs = int(x.shape[0])

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x)
        ev = compute_eval_metrics(out["pred_indirect_log"], target, d_lin, fg, k, s_hdr=s_hdr)
        for mk, mv in ev.items():
            acc[mk] += mv * bs
        acc["rho"] += float(out["rho"].float().mean().item()) * bs
        n_samples += bs
    model.train()
    return {k: v / max(1, n_samples) for k, v in acc.items()}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Model JSON config (e.g. configs/exp2_hit_neuralgi_40.json)")
    p.add_argument("--train-shards", required=True, help="Glob, dir, or single .safetensors path")
    p.add_argument("--val-shards", required=True, help="Glob, dir, or single .safetensors path")
    p.add_argument("--out-dir", required=True, help="Local run directory (ckpt, csv, grids)")
    p.add_argument("--backup-dir", default="", help="Optional secondary backup dir for checkpoints")
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--perc-warmup-steps", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--w-balance", type=float, default=0.05, help="Weight for SlotRouter load-balancing loss")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile(model, fullgraph=True)")
    p.add_argument("--resume", default="", help="Optional checkpoint path to resume")
    p.add_argument("--wandb-project", default="", help="Optional WandB project name (ignored if wandb not installed)")
    p.add_argument("--run-name", default="")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = HiTNeuralGIConfig.from_json(args.config)

    train_paths = resolve_shards(args.train_shards)
    val_paths = resolve_shards(args.val_shards)
    train_ds = MultiShardDataset(train_paths, augment=True, use_roughness=cfg.use_roughness)
    val_ds = MultiShardDataset(val_paths, augment=False, use_roughness=cfg.use_roughness)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) >= args.batch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(args.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=min(2, args.num_workers),
        pin_memory=(device.type == "cuda"),
    )

    model = HiTNeuralGI(cfg).to(device)
    criterion = HiTNeuralGILoss(s_hdr=train_ds.s_hdr, w_balance=args.w_balance, use_lpips=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-2)
    min_ratio = args.min_lr / max(args.lr, 1e-12)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: lr_lambda_cosine(s, args.warmup_steps, args.steps, min_ratio),
    )

    start_step = 0
    best_psnr = -1e9
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        start_step = int(ckpt["step"])
        best_psnr = float(ckpt.get("best_psnr", -1e9))
        print(f"[train] Resumed from {args.resume} at step {start_step} (best_psnr={best_psnr:.2f})")

    train_model = torch.compile(model, fullgraph=True) if args.compile else model

    wb = None
    if args.wandb_project:
        try:
            import wandb  # type: ignore

            wb = wandb.init(
                project=args.wandb_project,
                name=args.run_name or cfg.name,
                config={**cfg.to_dict(), **vars(args)},
            )
        except Exception as exc:
            print(f"[train] WandB disabled ({exc}); logging to local CSV/JSON.")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "grids"), exist_ok=True)
    if args.backup_dir:
        os.makedirs(args.backup_dir, exist_ok=True)

    train_csv = os.path.join(args.out_dir, "train_metrics.csv")
    val_csv = os.path.join(args.out_dir, "val_metrics.csv")
    if not os.path.exists(train_csv):
        with open(train_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["step", "elapsed_s", "lr", "total", "charb", "perc", "ssim", "grad", "ratio", "rho"])
    if not os.path.exists(val_csv):
        with open(val_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["step", "elapsed_s", "log_rmse", "hdr_psnr", "psnr", "ssim", "rho"])

    print(
        f"[train] Starting {cfg.name} ({cfg.router_type}/{cfg.router_input}) | "
        f"train={len(train_ds)} frames ({len(train_paths)} shards), val={len(val_ds)} frames | "
        f"steps={start_step}->{args.steps}, bs={args.batch_size}, lpips={criterion.has_lpips}"
    )

    t0 = time.perf_counter()
    step = start_step
    ratio_enabled = cfg.router_type in ("bipartite_adaptive", "bipartite_local")

    while step < args.steps:
        for batch in train_loader:
            if step >= args.steps:
                break
            step += 1

            x = batch["x"].to(device, non_blocking=True)
            target = batch["target_indirect_log"].to(device, non_blocking=True)
            d_lin = batch["direct_linear"].to(device, non_blocking=True)
            nrm = batch["normal_cs"].to(device, non_blocking=True)
            disp = batch["disparity"].to(device, non_blocking=True)
            fg = batch["fg_mask"].to(device, non_blocking=True)
            k = batch["exposure_k"].to(device, non_blocking=True)

            perc_scale = min(1.0, float(step) / float(max(1, args.perc_warmup_steps)))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = train_model(x)
            loss, ldict = criterion(
                pred_indirect_log=out["pred_indirect_log"],
                target_indirect_log=target,
                direct_linear=d_lin,
                normal_cs=nrm,
                disparity=disp,
                fg_mask=fg,
                exposure_k=k,
                rho=out["rho"],
                ratio_enabled=ratio_enabled,
                slot_balance_loss=out.get("slot_balance_loss"),
                perc_weight_scale=perc_scale,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed = time.perf_counter() - t0
                lr_now = float(sched.get_last_lr()[0])
                row = [
                    step,
                    round(elapsed, 2),
                    round(lr_now, 7),
                    round(float(ldict["total"].item()), 5),
                    round(float(ldict["charb"].item()), 5),
                    round(float(ldict["perc"].item()), 5),
                    round(float(ldict["ssim"].item()), 4),
                    round(float(ldict["grad"].item()), 5),
                    round(float(ldict["ratio"].item()), 5),
                    round(float(ldict["rho_mean"].item()), 4),
                ]
                with open(train_csv, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
                print(
                    f"[train] step {step:6d}/{args.steps} | {elapsed:7.1f}s | lr={lr_now:.2e} | "
                    f"loss={row[3]:.4f} charb={row[4]:.4f} ssim={row[6]:.4f} "
                    f"bal={float(ldict['balance'].item()):.4f} rho={row[9]:.3f}"
                )
                if wb is not None:
                    wb.log(
                        {
                            "train/loss": row[3],
                            "train/charb": row[4],
                            "train/perc": row[5],
                            "train/ssim": row[6],
                            "train/grad": row[7],
                            "train/ratio": row[8],
                            "train/rho": row[9],
                            "train/lr": lr_now,
                        },
                        step=step,
                    )

            if step % args.save_every == 0 or step == args.steps:
                elapsed = time.perf_counter() - t0
                val_m = evaluate(model, val_loader, device, s_hdr=val_ds.s_hdr)
                with open(val_csv, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([
                        step,
                        round(elapsed, 2),
                        round(val_m["log_rmse"], 5),
                        round(val_m["hdr_psnr"], 2),
                        round(val_m["psnr"], 2),
                        round(val_m["ssim"], 4),
                        round(val_m["rho"], 4),
                    ])
                print(
                    f"[VAL]   step {step:6d} | log_rmse={val_m['log_rmse']:.4f} | "
                    f"hdr_psnr={val_m['hdr_psnr']:.2f}dB | psnr={val_m['psnr']:.2f}dB | "
                    f"ssim={val_m['ssim']:.4f} | rho={val_m['rho']:.3f}"
                )

                grid_path = os.path.join(args.out_dir, "grids", f"step_{step:06d}.png")
                grid = render_six_panel(model, val_ds, device, indices=(0, 1, 2, 3), s_hdr=val_ds.s_hdr)
                save_rgb_png(grid, grid_path)

                ckpt_obj = {
                    "step": step,
                    "config": cfg.to_dict(),
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "val_metrics": val_m,
                    "best_psnr": max(best_psnr, val_m["psnr"]),
                }
                latest_path = os.path.join(args.out_dir, "ckpt_latest.pt")
                torch.save(ckpt_obj, latest_path)
                is_best = val_m["psnr"] > best_psnr
                if is_best:
                    best_psnr = val_m["psnr"]
                    torch.save(ckpt_obj, os.path.join(args.out_dir, "ckpt_best.pt"))

                if args.backup_dir:
                    shutil.copy2(latest_path, os.path.join(args.backup_dir, "ckpt_latest.pt"))
                    if is_best:
                        shutil.copy2(
                            os.path.join(args.out_dir, "ckpt_best.pt"),
                            os.path.join(args.backup_dir, "ckpt_best.pt"),
                        )
                    shutil.copy2(val_csv, os.path.join(args.backup_dir, "val_metrics.csv"))
                    shutil.copy2(grid_path, os.path.join(args.backup_dir, f"grid_step_{step:06d}.png"))

                if wb is not None:
                    wb.log({f"val/{k}": v for k, v in val_m.items()}, step=step)

    summary_path = os.path.join(args.out_dir, "run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {"config": cfg.to_dict(), "steps": args.steps, "best_val_psnr": best_psnr, "elapsed_s": time.perf_counter() - t0},
            f,
            indent=2,
        )
    if wb is not None:
        wb.finish()
    print(f"[PASS] Stage 3 run complete ({cfg.name}): best_val_psnr={best_psnr:.2f}dB -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
