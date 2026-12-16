"""HiT-NeuralGI v2 Training Harness: Phase-1 (`v2-Base` 14-ch) & Phase-2 (`Deep-Skip Temporal`).

Reuses `train.losses.HiTNeuralGILoss`, `train.tonemap`, `train.vis`, and `train.train`
helpers while leaving v1 `train/train.py` untouched. Supports gradient accumulation
(`--grad-accum`) so full effective batch size 32 fits comfortably in 16 GB VRAM.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import mmap
import os
import struct
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dataprep.safetensors_io import _ST_TO_NP_DTYPE
from model.v2 import HiTNeuralGIV2, HiTNeuralGIV2Config, warp_feature_map
from train.losses import HiTNeuralGILoss
from train.tonemap import composite_beauty, expm1_decompress, log1p_compress, tonemap_srgb
from train.train import lr_lambda_cosine
from train.vis import compute_eval_metrics, render_superpatch_and_density, save_rgb_png


def _resolve_v2_shards(spec: str) -> List[str]:
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, "*.safetensors")))
    if os.path.isfile(spec):
        return [spec]
    return sorted(glob.glob(spec))

_V2_KEYS = (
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
    "mask",
    "exposure_k",
)


def _apply_physics_augs_nd(
    alb: torch.Tensor,
    nrm: torch.Tensor,
    disp: torch.Tensor,
    d_log: torch.Tensor,
    d_lin: torch.Tensor,
    env_log: torch.Tensor,
    env_lin: torch.Tensor,
    rough: torch.Tensor,
    target_log: torch.Tensor,
    fg: torch.Tensor,
    mv: torch.Tensor,
    k: torch.Tensor,
    s_hdr: float,
) -> Tuple[torch.Tensor, ...]:
    """Apply consistent physics-exact augmentations to `[C, H, W]` or `[L, C, H, W]`."""
    # 1. Horizontal flip (negates normal_cs[0] and motion_uv[0])
    if torch.rand(1).item() < 0.5:
        alb = torch.flip(alb, dims=[-1])
        nrm = torch.flip(nrm, dims=[-1]).clone()
        nrm[..., 0, :, :] = -nrm[..., 0, :, :]
        disp = torch.flip(disp, dims=[-1])
        d_log = torch.flip(d_log, dims=[-1])
        d_lin = torch.flip(d_lin, dims=[-1])
        env_log = torch.flip(env_log, dims=[-1])
        env_lin = torch.flip(env_lin, dims=[-1])
        rough = torch.flip(rough, dims=[-1])
        target_log = torch.flip(target_log, dims=[-1])
        fg = torch.flip(fg, dims=[-1])
        mv = torch.flip(mv, dims=[-1]).clone()
        mv[..., 0, :, :] = -mv[..., 0, :, :]

    # 2. Physics-exact RGB channel permutation
    if torch.rand(1).item() < 0.5:
        perm = torch.randperm(3)
        alb = alb[..., perm, :, :]
        d_lin = d_lin[..., perm, :, :]
        d_log = d_log[..., perm, :, :]
        env_lin = env_lin[..., perm, :, :]
        env_log = env_log[..., perm, :, :]
        target_log = target_log[..., perm, :, :]

    # 3. Joint per-channel tint + exposure jitter in linear space
    if torch.rand(1).item() < 0.7:
        scale = float(0.65 + 0.80 * torch.rand(1).item())
        tint = (0.80 + 0.45 * torch.rand(3)).view(*([1] * (alb.ndim - 3)), 3, 1, 1)
        gain = scale * tint
        k_b = k.view(*([1] * (alb.ndim - 2)), 1, 1) if k.ndim > 0 else k.view(1, 1, 1)
        t_lin = expm1_decompress(target_log, exposure_k=k_b, s_hdr=s_hdr)
        d_lin = d_lin * gain
        env_lin = env_lin * gain
        t_lin = t_lin * gain
        d_log = log1p_compress(d_lin, exposure_k=k_b, s_hdr=s_hdr)
        env_log = log1p_compress(env_lin, exposure_k=k_b, s_hdr=s_hdr)
        target_log = log1p_compress(t_lin, exposure_k=k_b, s_hdr=s_hdr)

    return alb, nrm, disp, d_log, d_lin, env_log, env_lin, rough, target_log, fg, mv


class V2ShardDataset(Dataset):
    """Zero-copy mmap reader for v2 single `[N, C, H, W]` or clip `[N_clips, L, C, H, W]` shards."""

    def __init__(
        self,
        shard_paths: List[str],
        augment: bool = False,
        target_mode: str = "indirect_full",
        in_channels: int = 14,
    ) -> None:
        if not shard_paths:
            raise FileNotFoundError("V2ShardDataset received empty shard_paths")
        self.augment = augment
        self.target_mode = target_mode
        self.in_channels = in_channels
        self.s_hdr = 4.0

        self.shards: List[Dict[str, Any]] = []
        self.index: List[Tuple[int, int]] = []
        self._mmaps: Dict[Tuple[int, int], Tuple[Any, mmap.mmap]] = {}
        first_alb_ndim: Optional[int] = None

        for shard_idx, sp in enumerate(sorted(shard_paths)):
            with open(sp, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            meta = header.pop("__metadata__", {})
            if "s_hdr" in meta:
                self.s_hdr = float(meta["s_hdr"])

            specs: Dict[str, Tuple[np.dtype, Tuple[int, ...], int, int, int]] = {}
            for k in _V2_KEYS:
                if k not in header:
                    raise KeyError(f"V2 shard {sp} missing key '{k}'")
                info = header[k]
                st_dt = info["dtype"]
                if st_dt not in _ST_TO_NP_DTYPE:
                    raise TypeError(f"Unsupported safetensors dtype '{st_dt}' for '{k}' in {sp}")
                np_dt = _ST_TO_NP_DTYPE[st_dt].newbyteorder("<")
                shape = tuple(int(s) for s in info["shape"])
                start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                item_shape = shape[1:]
                item_elems = int(np.prod(item_shape)) if item_shape else 1
                item_bytes = item_elems * np_dt.itemsize
                if (end - start) != shape[0] * item_bytes:
                    raise ValueError(f"Corrupt byte span for '{k}' in {sp}: {end - start} vs {shape[0] * item_bytes}")
                specs[k] = (np_dt, item_shape, start, item_elems, item_bytes)

            alb_shape = tuple(int(s) for s in header["albedo"]["shape"])
            if first_alb_ndim is None:
                first_alb_ndim = len(alb_shape)
            n_items = alb_shape[0]
            self.shards.append({"path": sp, "data_base": data_base, "specs": specs})
            for local_idx in range(n_items):
                self.index.append((shard_idx, local_idx))

        self.is_clip = (first_alb_ndim == 5)
        self.n = len(self.index)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_mmaps"] = {}
        return state

    def __del__(self) -> None:
        mmaps = getattr(self, "_mmaps", None)
        if mmaps:
            for f, mm in mmaps.values():
                try:
                    mm.close()
                except Exception:
                    pass
                try:
                    f.close()
                except Exception:
                    pass
            mmaps.clear()

    def _get_mmap(self, shard_idx: int) -> mmap.mmap:
        key = (os.getpid(), shard_idx)
        entry = self._mmaps.get(key)
        if entry is None:
            f = open(self.shards[shard_idx]["path"], "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmaps[key] = (f, mm)
            return mm
        return entry[1]

    def _read_item_tensor(self, shard_idx: int, local_idx: int, key: str) -> torch.Tensor:
        shard = self.shards[shard_idx]
        np_dt, item_shape, start, item_elems, item_bytes = shard["specs"][key]
        mm = self._get_mmap(shard_idx)
        offset = shard["data_base"] + start + local_idx * item_bytes
        arr = np.frombuffer(mm, dtype=np_dt, offset=offset, count=item_elems).reshape(item_shape).copy()
        return torch.from_numpy(arr).float()

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        shard_idx, local_idx = self.index[idx]
        alb = self._read_item_tensor(shard_idx, local_idx, "albedo")
        nrm = self._read_item_tensor(shard_idx, local_idx, "normal_cs")
        disp = self._read_item_tensor(shard_idx, local_idx, "disparity")
        d_log = self._read_item_tensor(shard_idx, local_idx, "direct_log")
        d_lin = self._read_item_tensor(shard_idx, local_idx, "direct_linear")
        rough = self._read_item_tensor(shard_idx, local_idx, "roughness")
        env_log = self._read_item_tensor(shard_idx, local_idx, "env_hint_log")
        env_lin = self._read_item_tensor(shard_idx, local_idx, "env_hint_linear")
        t_key = "indirect_full_log" if self.target_mode == "indirect_full" else "indirect_diffuse_log"
        t_log = self._read_item_tensor(shard_idx, local_idx, t_key)
        fg = self._read_item_tensor(shard_idx, local_idx, "mask")
        mv = self._read_item_tensor(shard_idx, local_idx, "motion_uv")
        k = self._read_item_tensor(shard_idx, local_idx, "exposure_k")

        if self.augment:
            alb, nrm, disp, d_log, d_lin, env_log, env_lin, rough, t_log, fg, mv = _apply_physics_augs_nd(
                alb, nrm, disp, d_log, d_lin, env_log, env_lin, rough, t_log, fg, mv, k, self.s_hdr
            )

        ch_list = [alb, nrm, disp, d_log]
        if self.in_channels >= 11:
            ch_list.append(rough)
        if self.in_channels >= 14:
            ch_list.append(env_log)
        x = torch.cat(ch_list, dim=-3)

        k_scalar = k.view(1, 1, 1) if k.ndim == 0 else k.view(1, 1, 1)
        log_k = torch.log(k.clamp_min(1e-3)).view(1)
        return {
            "x": x,
            "target_indirect_log": t_log,
            "direct_linear": d_lin,
            "normal_cs": nrm,
            "disparity": disp,
            "fg_mask": fg,
            "motion_uv": mv,
            "exposure_k": k_scalar,
            "log_exposure_k": log_k,
        }


@torch.no_grad()
def evaluate_v2(
    model: HiTNeuralGIV2,
    loader: DataLoader,
    device: torch.device,
    s_hdr: float,
    temporal_mode: bool = False,
) -> Dict[str, float]:
    model.eval()
    acc = {"log_rmse": 0.0, "hdr_psnr": 0.0, "psnr": 0.0, "ssim": 0.0, "temp_l1": 0.0}
    n_samples = 0
    n_temp = 0

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        target = batch["target_indirect_log"].to(device, non_blocking=True)
        d_lin = batch["direct_linear"].to(device, non_blocking=True)
        fg = batch["fg_mask"].to(device, non_blocking=True)
        k = batch["exposure_k"].to(device, non_blocking=True)
        log_k = batch["log_exposure_k"].to(device, non_blocking=True)
        bs = int(x.shape[0])

        if not temporal_mode:
            if x.ndim == 5:
                x = x[:, 0]
                target = target[:, 0]
                d_lin = d_lin[:, 0]
                fg = fg[:, 0]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x, log_exposure_k=log_k, force_keyframe=True)
            ev = compute_eval_metrics(out["pred_indirect_log"], target, d_lin, fg, k, s_hdr=s_hdr)
            for mk, mv_v in ev.items():
                acc[mk] += mv_v * bs
            n_samples += bs
        else:
            mv = batch["motion_uv"].to(device, non_blocking=True)
            clip_len = int(x.shape[1])
            state = None
            prev_pred = None
            for t in range(clip_len):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(
                        x[:, t],
                        cache_state=state,
                        motion_uv=mv[:, t],
                        log_exposure_k=log_k,
                        force_keyframe=(t == 0),
                    )
                state = out["next_cache_state"]
                ev = compute_eval_metrics(out["pred_indirect_log"], target[:, t], d_lin[:, t], fg[:, t], k, s_hdr=s_hdr)
                for mk, mv_v in ev.items():
                    acc[mk] += mv_v * bs
                n_samples += bs
                if t > 0 and prev_pred is not None:
                    p_w, oob = warp_feature_map(prev_pred.float(), mv[:, t], mode="bilinear")
                    g_w, _ = warp_feature_map(target[:, t - 1].float(), mv[:, t], mode="bilinear")
                    valid = (fg[:, t] > 0.5) & (oob < 0.5)
                    tl1 = (torch.abs((out["pred_indirect_log"].float() - p_w) - (target[:, t].float() - g_w)) * valid).sum()
                    tl1 = tl1 / (valid.sum().clamp_min(1.0) * 3.0)
                    acc["temp_l1"] += float(tl1.item()) * bs
                    n_temp += bs
                prev_pred = out["pred_indirect_log"]

    model.train()
    res = {k_m: acc[k_m] / max(1, n_samples) for k_m in ("log_rmse", "hdr_psnr", "psnr", "ssim")}
    res["temp_l1"] = acc["temp_l1"] / max(1, n_temp)
    return res


@torch.no_grad()
def render_v2_six_panel(
    model: HiTNeuralGIV2,
    dataset: V2ShardDataset,
    device: torch.device,
    indices=(0, 1, 2, 3),
    s_hdr: float = 4.0,
) -> np.ndarray:
    model.eval()
    rows = []
    for idx in indices:
        if idx >= len(dataset):
            continue
        item = dataset[idx]
        x = item["x"][0].unsqueeze(0).to(device) if item["x"].ndim == 4 else item["x"].unsqueeze(0).to(device)
        gt = item["target_indirect_log"][0].unsqueeze(0).to(device) if item["target_indirect_log"].ndim == 4 else item["target_indirect_log"].unsqueeze(0).to(device)
        d_lin = item["direct_linear"][0].unsqueeze(0).to(device) if item["direct_linear"].ndim == 4 else item["direct_linear"].unsqueeze(0).to(device)
        fg = item["fg_mask"][0].unsqueeze(0).to(device) if item["fg_mask"].ndim == 4 else item["fg_mask"].unsqueeze(0).to(device)
        k = item["exposure_k"].unsqueeze(0).to(device)
        log_k = item["log_exposure_k"].unsqueeze(0).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x, log_exposure_k=log_k, force_keyframe=True)
        p_lin = expm1_decompress(out["pred_indirect_log"], exposure_k=k, s_hdr=s_hdr)
        g_lin = expm1_decompress(gt, exposure_k=k, s_hdr=s_hdr)
        beauty = composite_beauty(d_lin, p_lin, fg)

        def to_u8(t: torch.Tensor) -> np.ndarray:
            return (tonemap_srgb(t)[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)

        p_dir = to_u8(d_lin)
        p_gt = to_u8(g_lin * 2.0)
        p_pr = to_u8(p_lin * 2.0)
        p_bty = to_u8(beauty)
        p_sup, p_den = render_superpatch_and_density(out["A_raw"][0], p_bty, patch_size=model.config.patch_size)
        rows.append(np.concatenate([p_dir, p_gt, p_pr, p_bty, p_sup, p_den], axis=1))
    model.train()
    return np.concatenate(rows, axis=0)


def _compute_batch_loss(
    model: HiTNeuralGIV2,
    criterion: HiTNeuralGILoss,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    phase: str,
    w_temp: float,
    perc_scale: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    x = batch["x"].to(device, non_blocking=True)
    target = batch["target_indirect_log"].to(device, non_blocking=True)
    d_lin = batch["direct_linear"].to(device, non_blocking=True)
    nrm = batch["normal_cs"].to(device, non_blocking=True)
    disp = batch["disparity"].to(device, non_blocking=True)
    fg = batch["fg_mask"].to(device, non_blocking=True)
    k = batch["exposure_k"].to(device, non_blocking=True)
    log_k = batch["log_exposure_k"].to(device, non_blocking=True)

    if phase == "base":
        if x.ndim == 5:
            x, target, d_lin, nrm, disp, fg = (
                x[:, 0], target[:, 0], d_lin[:, 0], nrm[:, 0], disp[:, 0], fg[:, 0]
            )
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x, log_exposure_k=log_k, force_keyframe=True)
        loss, ldict = criterion(
            pred_indirect_log=out["pred_indirect_log"],
            target_indirect_log=target,
            direct_linear=d_lin,
            normal_cs=nrm,
            disparity=disp,
            fg_mask=fg,
            exposure_k=k,
            rho=None,
            ratio_enabled=False,
            slot_balance_loss=out.get("slot_balance_loss"),
            perc_weight_scale=perc_scale,
        )
        return loss, {
            "total": float(ldict["total"].item()),
            "charb": float(ldict["charb"].item()),
            "ssim": float(ldict["ssim"].item()),
            "bal": float(ldict["balance"].item()),
            "temp": 0.0,
        }

    # Phase-2 Temporal: unroll t=0 (Keyframe 8L) -> t=1..L-1 (Deep-Skip Delta 2L)
    if x.ndim != 5:
        raise ValueError("Phase-2 temporal training requires clip shards [N, L, C, H, W]")
    mv = batch["motion_uv"].to(device, non_blocking=True)
    clip_len = int(x.shape[1])

    state = None
    prev_pred = None
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    acc_charb = 0.0
    acc_ssim = 0.0
    acc_bal = 0.0
    acc_temp = 0.0

    for t in range(clip_len):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                x[:, t],
                cache_state=state,
                motion_uv=mv[:, t],
                log_exposure_k=log_k,
                force_keyframe=(t == 0),
            )
        state = out["next_cache_state"]
        l_t, ld_t = criterion(
            pred_indirect_log=out["pred_indirect_log"],
            target_indirect_log=target[:, t],
            direct_linear=d_lin[:, t],
            normal_cs=nrm[:, t],
            disparity=disp[:, t],
            fg_mask=fg[:, t],
            exposure_k=k,
            rho=None,
            ratio_enabled=False,
            slot_balance_loss=out.get("slot_balance_loss"),
            perc_weight_scale=perc_scale,
        )
        total_loss = total_loss + (l_t / float(clip_len))
        acc_charb += float(ld_t["charb"].item()) / float(clip_len)
        acc_ssim += float(ld_t["ssim"].item()) / float(clip_len)
        acc_bal += float(ld_t["balance"].item()) / float(clip_len)

        if t > 0 and prev_pred is not None and w_temp > 0.0:
            p_w, oob = warp_feature_map(prev_pred.float(), mv[:, t], mode="bilinear")
            g_w, _ = warp_feature_map(target[:, t - 1].float(), mv[:, t], mode="bilinear")
            valid = (fg[:, t] > 0.5) & (oob < 0.5)
            l_temp_t = (
                torch.abs((out["pred_indirect_log"].float() - p_w) - (target[:, t].float() - g_w))
                * valid
            ).sum() / (valid.sum().clamp_min(1.0) * 3.0)
            total_loss = total_loss + (w_temp / float(max(1, clip_len - 1))) * l_temp_t
            acc_temp += float(l_temp_t.item()) / float(max(1, clip_len - 1))

        prev_pred = out["pred_indirect_log"]

    return total_loss, {
        "total": float(total_loss.detach().item()),
        "charb": acc_charb,
        "ssim": acc_ssim,
        "bal": acc_bal,
        "temp": acc_temp,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", default="base", choices=["base", "temporal"])
    p.add_argument("--config", required=True)
    p.add_argument("--train-shards", required=True)
    p.add_argument("--val-shards", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--init-from", default="", help="Optional Phase-1 checkpoint to warm-start Phase-2")
    p.add_argument("--resume", default="", help="Optional resumable checkpoint path")
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--perc-warmup-steps", type=int, default=2000)
    p.add_argument("--w-balance", type=float, default=0.05)
    p.add_argument("--w-temp", type=float, default=0.25)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = HiTNeuralGIV2Config.from_json(args.config)

    train_paths = _resolve_v2_shards(args.train_shards)
    val_paths = _resolve_v2_shards(args.val_shards)
    train_ds = V2ShardDataset(
        train_paths, augment=True, target_mode=cfg.target_mode, in_channels=cfg.in_channels
    )
    val_ds = V2ShardDataset(
        val_paths, augment=False, target_mode=cfg.target_mode, in_channels=cfg.in_channels
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=(len(train_ds) >= args.batch_size),
    )
    val_num_workers = min(2, args.num_workers)
    val_loader = DataLoader(
        val_ds,
        batch_size=min(args.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=val_num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(val_num_workers > 0),
    )

    model = HiTNeuralGIV2(cfg).to(device)
    if args.init_from and os.path.isfile(args.init_from):
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        print(f"[train_v2] Warm-started from {args.init_from} (strict=True)")

    criterion = HiTNeuralGILoss(s_hdr=train_ds.s_hdr, w_balance=args.w_balance, use_lpips=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-2)
    min_ratio = args.min_lr / max(args.lr, 1e-12)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: lr_lambda_cosine(s, args.warmup_steps, args.steps, min_ratio)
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
        print(f"[train_v2] Resumed from {args.resume} at step {start_step}")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "grids"), exist_ok=True)
    train_csv = os.path.join(args.out_dir, "train_metrics.csv")
    val_csv = os.path.join(args.out_dir, "val_metrics.csv")
    if not os.path.exists(train_csv):
        with open(train_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["step", "elapsed_s", "lr", "total", "charb", "ssim", "bal", "temp"])
    if not os.path.exists(val_csv):
        with open(val_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["step", "elapsed_s", "log_rmse", "hdr_psnr", "psnr", "ssim", "temp_l1"])

    print(
        f"[train_v2] phase={args.phase} | {cfg.name} | items={len(train_ds)} ({len(train_paths)} shards) "
        f"| steps={start_step}->{args.steps} bs={args.batch_size}x{args.grad_accum}"
    )

    t0 = time.perf_counter()
    step = start_step
    accum = max(1, int(args.grad_accum))
    micro_idx = 0
    opt.zero_grad(set_to_none=True)

    while step < args.steps:
        for batch in train_loader:
            if step >= args.steps:
                break
            next_step = step + 1
            perc_scale = min(1.0, float(next_step) / float(max(1, args.perc_warmup_steps)))
            loss, metrics = _compute_batch_loss(
                model, criterion, batch, device, args.phase, args.w_temp, perc_scale
            )
            (loss / float(accum)).backward()
            micro_idx += 1
            if micro_idx % accum != 0:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed = time.perf_counter() - t0
                lr_now = float(sched.get_last_lr()[0])
                row = [
                    step,
                    round(elapsed, 2),
                    round(lr_now, 7),
                    round(metrics["total"], 5),
                    round(metrics["charb"], 5),
                    round(metrics["ssim"], 4),
                    round(metrics["bal"], 5),
                    round(metrics["temp"], 5),
                ]
                with open(train_csv, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
                print(
                    f"[train_v2] step {step:6d}/{args.steps} | {elapsed:7.1f}s | "
                    f"loss={row[3]:.4f} charb={row[4]:.4f} ssim={row[5]:.4f} temp={row[7]:.4f}"
                )

            if step % args.save_every == 0 or step == args.steps:
                elapsed = time.perf_counter() - t0
                val_m = evaluate_v2(
                    model, val_loader, device, s_hdr=val_ds.s_hdr, temporal_mode=(args.phase == "temporal")
                )
                with open(val_csv, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([
                        step,
                        round(elapsed, 2),
                        round(val_m["log_rmse"], 5),
                        round(val_m["hdr_psnr"], 2),
                        round(val_m["psnr"], 2),
                        round(val_m["ssim"], 4),
                        round(val_m["temp_l1"], 5),
                    ])
                print(
                    f"[VAL_V2] step {step:6d} | psnr={val_m['psnr']:.2f}dB | "
                    f"hdr_psnr={val_m['hdr_psnr']:.2f}dB | ssim={val_m['ssim']:.4f} | temp_l1={val_m['temp_l1']:.5f}"
                )
                grid = render_v2_six_panel(model, val_ds, device, indices=(0, 1, 2, 3), s_hdr=val_ds.s_hdr)
                save_rgb_png(grid, os.path.join(args.out_dir, "grids", f"step_{step:06d}.png"))

                ckpt_obj = {
                    "step": step,
                    "phase": args.phase,
                    "config": cfg.to_dict(),
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "val_metrics": val_m,
                    "best_psnr": max(best_psnr, val_m["psnr"]),
                }
                torch.save(ckpt_obj, os.path.join(args.out_dir, "ckpt_latest.pt"))
                if val_m["psnr"] > best_psnr:
                    best_psnr = val_m["psnr"]
                    torch.save(ckpt_obj, os.path.join(args.out_dir, "ckpt_best.pt"))

    with open(os.path.join(args.out_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "phase": args.phase,
                "config": cfg.to_dict(),
                "steps": args.steps,
                "best_val_psnr": best_psnr,
                "elapsed_s": time.perf_counter() - t0,
            },
            f,
            indent=2,
        )
    print(f"[PASS] train_v2 ({args.phase}) complete: best_val_psnr={best_psnr:.2f}dB -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
