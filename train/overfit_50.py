"""Stage 2: 50-frame overfit sanity check trainer + publication-grade 6-panel grid.

Usage:
  python -m train.overfit_50 --shard data/shards/overfit_50/overfit_50_256_0000.safetensors \
      --out-dir runs/overfit_50 --steps 1200 --batch-size 8
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import torch
from torch.utils.data import DataLoader, Dataset

from dataprep.safetensors_io import load_safetensors_torch
from model import HiTNeuralGI, HiTNeuralGIConfig
from train.losses import HiTNeuralGILoss
from train.vis import compute_eval_metrics, render_six_panel, save_rgb_png


class ShardDataset(Dataset):
    """In-memory single-shard dataset loaded from fp16 .safetensors."""

    def __init__(self, shard_path: str):
        tensors, meta = load_safetensors_torch(shard_path)
        self.s_hdr = float(meta.get("s_hdr", "4.0"))
        self.albedo = tensors["albedo"]
        self.normal_cs = tensors["normal_cs"]
        self.disparity = tensors["disparity"]
        self.direct_log = tensors["direct_log"]
        self.indirect_log = tensors["indirect_log"]
        self.direct_linear = tensors["direct_linear"]
        self.mask = tensors["mask"]
        self.exposure_k = tensors["exposure_k"]
        self.n = int(self.albedo.shape[0])

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        x = torch.cat(
            [self.albedo[idx], self.normal_cs[idx], self.disparity[idx], self.direct_log[idx]],
            dim=0,
        ).float()
        return {
            "x": x,
            "target_indirect_log": self.indirect_log[idx].float(),
            "direct_linear": self.direct_linear[idx].float(),
            "normal_cs": self.normal_cs[idx].float(),
            "disparity": self.disparity[idx].float(),
            "fg_mask": self.mask[idx].float(),
            "exposure_k": self.exposure_k[idx].float().view(1, 1, 1),
        }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--shard", required=True)
    p.add_argument("--config", default="configs/exp2_hit_neuralgi_40.json")
    p.add_argument("--out-dir", default="runs/overfit_50")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ShardDataset(args.shard)
    loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=True, drop_last=False)

    cfg = HiTNeuralGIConfig.from_json(args.config)
    model = HiTNeuralGI(cfg).to(device)
    criterion = HiTNeuralGILoss(s_hdr=ds.s_hdr, use_lpips=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.perf_counter()
    step = 0
    history = []

    while step < args.steps:
        for batch in loader:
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

            perc_scale = min(1.0, step / 150.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x)
            loss, ldict = criterion(
                pred_indirect_log=out["pred_indirect_log"],
                target_indirect_log=target,
                direct_linear=d_lin,
                normal_cs=nrm,
                disparity=disp,
                fg_mask=fg,
                exposure_k=k,
                rho=out["rho"],
                ratio_enabled=(cfg.router_type in ("bipartite_adaptive", "bipartite_local")),
                perc_weight_scale=perc_scale,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                ev = compute_eval_metrics(out["pred_indirect_log"], target, d_lin, fg, k, s_hdr=ds.s_hdr)
                rec = {
                    "step": step,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "lr": round(float(sched.get_last_lr()[0]), 6),
                    "total": round(float(ldict["total"].item()), 5),
                    "charb": round(float(ldict["charb"].item()), 5),
                    "log_rmse": round(ev["log_rmse"], 5),
                    "psnr": round(ev["psnr"], 2),
                    "ssim": round(ev["ssim"], 4),
                    "rho": round(float(ldict["rho_mean"].item()), 4),
                }
                history.append(rec)
                print(
                    f"step {step:4d}/{args.steps} | {rec['elapsed_s']:5.1f}s | "
                    f"loss={rec['total']:.4f} | charb={rec['charb']:.4f} | "
                    f"psnr={rec['psnr']:.2f}dB | ssim={rec['ssim']:.4f} | rho={rec['rho']:.3f}"
                )

    grid = render_six_panel(model, ds, device, indices=(0, 1, 2, 3), s_hdr=ds.s_hdr)
    grid_path = os.path.join(args.out_dir, "overfit_50_grid_6panel.png")
    save_rgb_png(grid, grid_path)
    with open(os.path.join(args.out_dir, "overfit_50_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"shard": args.shard, "config": args.config, "steps": args.steps, "history": history}, f, indent=2)
    with open(os.path.join(args.out_dir, "overfit_50_curve.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    print(f"[PASS] Overfit check finished in {time.perf_counter() - t0:.1f}s -> {grid_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
