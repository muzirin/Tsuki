"""Stage 1 (v2) ShallowPatchEncoderV2 + Stage 2 3D-Aware Decoupled SlotRouter3D."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.encoder import build_2d_sincos_pos_embed, build_normalized_grid_coords

from .config import HiTNeuralGIV2Config
from .layers import SafeLocalTransformerBlock, make_norm


class ShallowPatchEncoderV2(nn.Module):
    """Stage 1 v2: 14-channel G-buffer+Direct+Roughness+EnvHint patch encoder.

    Uses FP16-safe `FP32LayerNorm` + `HeadRMSNorm` throughout and produces both
    main fine-grained tokens `x0` and decoupled full-input `router_feats`.
    """

    def __init__(self, config: HiTNeuralGIV2Config) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.in_channels = config.in_channels
        self.d_shallow = config.d_shallow
        self.default_grid_hw = config.default_grid_size

        self.patch_embed = nn.Conv2d(
            config.in_channels,
            config.d_shallow,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

        gh, gw = self.default_grid_hw
        self.register_buffer(
            "pos_embed",
            build_2d_sincos_pos_embed(gh, gw, config.d_shallow),
            persistent=False,
        )
        self.register_buffer(
            "grid_coords",
            build_normalized_grid_coords(gh, gw),
            persistent=False,
        )

        self.blocks = nn.ModuleList(
            [
                SafeLocalTransformerBlock(
                    dim=config.d_shallow,
                    num_heads=config.shallow_heads,
                    window_size=config.window_size,
                    mlp_ratio=config.mlp_ratio,
                    qk_norm=config.qk_norm,
                    fp16_safe=config.fp16_safe,
                )
                for _ in range(config.shallow_depth)
            ]
        )
        self.norm = make_norm(config.d_shallow, fp16_safe=config.fp16_safe)

        # Decoupled full-feature router stem (isolates router gradients from bottleneck, per Exp-5c)
        self.router_stem = nn.Sequential(
            nn.Conv2d(
                config.in_channels,
                config.d_shallow,
                kernel_size=config.patch_size,
                stride=config.patch_size,
            ),
            nn.GELU(),
            nn.Conv2d(
                config.d_shallow,
                config.d_shallow,
                kernel_size=3,
                padding=1,
                groups=config.d_shallow,
            ),
        )
        self.router_norm = make_norm(config.d_shallow, fp16_safe=config.fp16_safe)

    def _get_pos_and_coords(
        self,
        grid_hw: Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if grid_hw == self.default_grid_hw:
            return self.pos_embed.to(dtype=dtype), self.grid_coords
        gh, gw = grid_hw
        pe = build_2d_sincos_pos_embed(gh, gw, self.d_shallow, device=device, dtype=dtype)
        coords = build_normalized_grid_coords(gh, gw, device=device, dtype=torch.float32)
        return pe, coords

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
        _, _, height, width = x.shape
        gh = height // self.patch_size
        gw = width // self.patch_size
        grid_hw = (gh, gw)

        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        pe, coords = self._get_pos_and_coords(grid_hw, x.device, tokens.dtype)
        tokens = tokens + pe

        for blk in self.blocks:
            tokens = blk(tokens, grid_hw)
        x0 = self.norm(tokens)

        r_tok = self.router_stem(x).flatten(2).transpose(1, 2)
        router_feats = self.router_norm(r_tok + pe)
        return x0, router_feats, coords, grid_hw


class SlotRouter3D(nn.Module):
    """3D-Aware Decoupled Static-Capacity Top-k_s Slot Router with Temporal EMA Anchor.

    Fixes v1 occlusion leakage (foreground curtain vs background wall) by augmenting
    token routing keys with camera-space pseudo-3D coordinates `[u*z, v*z, disp, n_cs]`.
    Maintains Tensor-Core 8-aligned slots (`M_cap=408` @ 256^2, `232` @ 256x144).
    """

    def __init__(self, config: HiTNeuralGIV2Config) -> None:
        super().__init__()
        self.config = config
        self.d_shallow = config.d_shallow
        self.key_dim = config.router_key_dim
        self.rho_target = config.rho_target
        self.slot_topk = config.slot_topk
        self.ema_beta = float(config.slot_ema_beta)
        self.default_m_cap = config.calc_m_cap(config.num_patches)
        h_s_def = int(self.default_m_cap ** 0.5)
        w_s_def = (self.default_m_cap + h_s_def - 1) // h_s_def
        self.default_pool_hw = (h_s_def, w_s_def)

        # router_feats (D_s) + 2D coords (2) + pseudo-3D coords [u*z, v*z, disp] (3) + normal_cs (3)
        self.key_mlp = nn.Sequential(
            nn.Linear(config.d_shallow + 8, config.d_shallow),
            nn.GELU(),
            nn.Linear(config.d_shallow, config.router_key_dim),
            make_norm(config.router_key_dim, fp16_safe=config.fp16_safe),
        )
        self.slot_proj = nn.Linear(config.d_shallow, config.router_key_dim)
        self.slot_embed = nn.Parameter(
            torch.randn(1, self.default_m_cap, config.router_key_dim) * 0.02
        )
        self.log_tau = nn.Parameter(
            torch.tensor(math.log(config.router_tau), dtype=torch.float32)
        )

    def _calc_m_cap(self, n_tokens: int) -> int:
        return self.config.calc_m_cap(n_tokens)

    def forward(
        self,
        x_main: torch.Tensor,
        router_feats: torch.Tensor,
        coords: torch.Tensor,
        grid_hw: Tuple[int, int],
        normal_map: torch.Tensor,
        disp_map: torch.Tensor,
        prev_slot_keys: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Route `[B, N, D_s]` patches to `M_cap` 3D-aware radiosity patches.

        Returns:
            g_tokens: `[B, M_cap, D_s]`
            a_raw: `[B, M_cap, N]`
            a_agg: `[B, M_cap, N]` (row-normalized, reused for cache advection aggregation)
            a_ungroup: `[B, M_cap, N]` (col-normalized from raw, reused for soft ungrouping)
            group_geom: `[B, M_cap, 3]` (centroid u, v + log(area))
            q_slot: `[B, M_cap, d_k]` (normalized slot keys for next-frame EMA stabilization)
            slot_balance_loss: scalar tensor
        """
        bsz, n_tokens, _ = x_main.shape
        gh, gw = grid_hw
        device = x_main.device
        m_cap = self._calc_m_cap(n_tokens)

        coords_f = coords.to(device=device, dtype=torch.float32).expand(bsz, -1, -1)
        tau = self.log_tau.float().exp().clamp(min=0.05, max=1.0)

        # Pool 3D geometry cues per patch (all in FP32 for numerical stability)
        p = int(self.config.patch_size)
        disp_tok = (
            F.avg_pool2d(disp_map.float(), kernel_size=p, stride=p)
            .flatten(2)
            .transpose(1, 2)
        )  # [B, N, 1] in [-1, 1]
        norm_tok = (
            F.avg_pool2d(normal_map.float(), kernel_size=p, stride=p)
            .flatten(2)
            .transpose(1, 2)
        )  # [B, N, 3]
        norm_tok = F.normalize(norm_tok, p=2, dim=-1, eps=1e-5)

        # Smooth positive depth proxy from normalized disparity [-1, 1]
        z_proxy = (1.0 / (disp_tok + 1.25).clamp(min=0.25, max=2.5)).clamp(min=0.4, max=4.0)
        geom_3d = torch.cat([coords_f * z_proxy, disp_tok, norm_tok], dim=-1)  # [B, N, 6]

        key_in = torch.cat(
            [router_feats.float(), coords_f, geom_3d], dim=-1
        ).to(dtype=self.key_mlp[0].weight.dtype)
        k_tok = self.key_mlp(key_in).float()
        k_tok = F.normalize(k_tok, p=2, dim=-1, eps=1e-6)  # [B, N, d_k]

        # Spatial pooling onto M_cap slots + learnable slot embeddings
        if m_cap == self.default_m_cap:
            h_s, w_s = self.default_pool_hw
        else:
            h_s = int(m_cap ** 0.5)
            w_s = (m_cap + h_s - 1) // h_s
        r_2d = router_feats.transpose(1, 2).reshape(bsz, self.d_shallow, gh, gw)
        pooled = F.interpolate(r_2d, size=(h_s, w_s), mode="bilinear", align_corners=False)
        pooled = pooled.flatten(2).transpose(1, 2)[:, :m_cap, :]  # [B, M_cap, D_s]

        if m_cap == self.default_m_cap:
            slot_emb = self.slot_embed
        else:
            slot_emb = F.interpolate(
                self.slot_embed.transpose(1, 2),
                size=m_cap,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)

        q_slot_raw = (self.slot_proj(pooled) + slot_emb.to(pooled.dtype)).float()
        q_slot_raw = F.normalize(q_slot_raw, p=2, dim=-1, eps=1e-6)

        if prev_slot_keys is not None and prev_slot_keys.shape == q_slot_raw.shape:
            beta = self.ema_beta
            q_slot = F.normalize(
                (1.0 - beta) * q_slot_raw + beta * prev_slot_keys.float(),
                p=2,
                dim=-1,
                eps=1e-6,
            )
        else:
            q_slot = q_slot_raw

        sim = torch.bmm(q_slot, k_tok.transpose(-1, -2)).float() / tau  # [B, M_cap, N]
        p_dense = F.softmax(sim, dim=-2)
        k = min(self.slot_topk, m_cap)
        top_vals, top_idx = torch.topk(sim, k=k, dim=-2, largest=True, sorted=True)
        top_weights = F.softmax(top_vals, dim=-2)
        a_raw = torch.zeros_like(sim).scatter(dim=-2, index=top_idx, src=top_weights)

        # Load-balancing entropy + Switch regularizer
        p_slot = p_dense.mean(dim=(0, 2))
        f_slot = a_raw.mean(dim=(0, 2)).detach()
        h_norm = -(p_slot * p_slot.clamp_min(1e-8).log()).sum() / math.log(float(m_cap))
        l_ent = (1.0 - h_norm).clamp_min(0.0)
        l_switch = (float(m_cap) * (f_slot * p_slot).sum() - 1.0).clamp_min(0.0)
        slot_balance_loss = l_ent + 0.05 * torch.log1p(l_switch)

        row_sum = a_raw.sum(dim=-1, keepdim=True)
        a_agg = a_raw / (row_sum + 1e-6)
        col_sum = a_raw.sum(dim=-2, keepdim=True)
        a_ungroup = a_raw / (col_sum + 1e-6)

        g_tokens = torch.bmm(a_agg.to(x_main.dtype), x_main)

        centroid = torch.bmm(a_agg, coords_f).float()
        log_area = torch.log(row_sum.clamp_min(1e-4))
        group_geom = torch.cat([centroid, log_area], dim=-1)

        return g_tokens, a_raw, a_agg, a_ungroup, group_geom, q_slot, slot_balance_loss
