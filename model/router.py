"""Stage 2: Geometry-Guided Parallel Dynamic Token Routers.

Implements:
  - BipartiteSoftRouter:
      * Mode A (`bipartite_adaptive`, [Confirmed Default]): Level 1 deterministic
        N -> 0.5N + Level 2 adaptive soft-gated 0.5N -> [0.25N, 0.5N] with static
        capacity M_cap = 0.5N and continuous per-slot validity v_m in (0, 1].
      * Mode B (`bipartite_strict`): deterministic two-level N -> 0.5N -> 0.25N
        with zero padding (M_cap = 0.25N).
  - FixedCapacitySlotRouter (`slot`):
      * Drop-in static-capacity Top-k_s slot router (M_cap aligned to multiple of 8
        near rho_target * N, e.g., 408 for N=1024, 104 for N=256).

All routers share an identical 6-tuple return contract:
    (G, A_raw, A_ungroup, token_validity, rho, router_aux)

CRITICAL invariants (docs/ARCHITECTURE.md §3.2, §3.4, §4.1):
  1. 100% torch.compile(fullgraph=True) safe: zero .item(), zero boolean indexing,
     zero torch.nonzero(), zero data-dependent control flow, static tensor shapes.
  2. Zero-drop invariant: A_raw is non-negative and column-stochastic (every patch
     column sums to 1.0 > 0).
  3. Normalization disambiguation: A_agg is row-normalized from A_raw; A_ungroup is
     column-normalized directly from A_raw (NEVER from A_agg).
  4. Exp-3 isolation: ALL routing decisions (keys, similarity, feature diffs, gates,
     slot seeds) depend ONLY on `router_feats` and spatial `coords`, never on `x_main`.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HiTNeuralGIConfig

RouterOutput = Tuple[
    torch.Tensor,            # G: [B, M_cap, D_s] aggregated group tokens
    torch.Tensor,            # A_raw: [B, M_cap, N] raw non-negative assignment
    torch.Tensor,            # A_ungroup: [B, M_cap, N] column-normalized from A_raw
    torch.Tensor,            # token_validity: [B, M_cap] float32 in [0, 1]
    torch.Tensor,            # rho: [B] float32 effective token retention ratio
    Dict[str, torch.Tensor], # router_aux: {"group_geom": [B, M_cap, 3], "group_area": [B, M_cap]}
]


def _compute_bipartite_indices(
    grid_h: int,
    grid_w: int,
    device: torch.device | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute closed-form 2-level checkerboard bipartite indices with zero boolean masking.

    Requires even grid_h and grid_w (standard for 256/p=8 -> 32x32, 256/p=16 -> 16x16,
    512/p=16 -> 32x32, 480x272/p=8 -> 60x34).
    """
    if grid_h % 2 != 0 or grid_w % 2 != 0:
        raise ValueError(
            f"BipartiteSoftRouter requires even patch grid dimensions, got ({grid_h}, {grid_w})"
        )

    n_tokens = grid_h * grid_w
    n1 = n_tokens // 2
    half_w = grid_w // 2
    half_h = grid_h // 2

    rows = torch.arange(grid_h, device=device, dtype=torch.long)  # [H]
    cols_half = torch.arange(half_w, device=device, dtype=torch.long)  # [W/2]

    # Level 1 checkerboard: (r + c) % 2 == 0 -> dst1, (r + c) % 2 == 1 -> src1
    r_grid = rows.unsqueeze(1)  # [H, 1]
    j_grid = cols_half.unsqueeze(0)  # [1, W/2]
    parity = r_grid % 2

    c_dst1 = 2 * j_grid + parity
    c_src1 = 2 * j_grid + (1 - parity)

    dst1_idx = (r_grid * grid_w + c_dst1).reshape(-1)  # [N/2]
    src1_idx = (r_grid * grid_w + c_src1).reshape(-1)  # [N/2]

    perm1 = torch.cat([dst1_idx, src1_idx], dim=0)  # [N]
    inv_perm1 = torch.zeros(n_tokens, device=device, dtype=torch.long).scatter(
        0, perm1, torch.arange(n_tokens, device=device, dtype=torch.long)
    )

    # Level 2 split on dst1: even rows -> dst2 (2x2 strided grid), odd rows -> src2 (diagonal centers)
    r2 = torch.arange(half_h, device=device, dtype=torch.long).unsqueeze(1)  # [H/2, 1]
    dst2_idx = ((2 * r2) * half_w + j_grid).reshape(-1)  # [N/4]
    src2_idx = ((2 * r2 + 1) * half_w + j_grid).reshape(-1)  # [N/4]

    perm2 = torch.cat([dst2_idx, src2_idx], dim=0)  # [N/2]
    inv_perm2 = torch.zeros(n1, device=device, dtype=torch.long).scatter(
        0, perm2, torch.arange(n1, device=device, dtype=torch.long)
    )

    return dst1_idx, src1_idx, inv_perm1, dst2_idx, src2_idx, inv_perm2


def _bipartite_match_ste(sim_scaled: torch.Tensor, topk: int) -> torch.Tensor:
    """Top-k softmax with Top-1 straight-through estimator for crisp yet differentiable matching.

    Args:
        sim_scaled: `[B, M_src, M_dst]` scaled similarity logits (float32).
        topk: number of top competing targets for soft backward gradient.

    Returns:
        P: `[B, M_src, M_dst]` forward one-hot at argmax, backward smooth Top-k softmax gradient.
    """
    m_dst = sim_scaled.shape[-1]
    k = min(topk, m_dst)
    top_vals, top_idx = torch.topk(sim_scaled, k=k, dim=-1, largest=True, sorted=True)
    soft_top = F.softmax(top_vals, dim=-1)

    # Because topk is sorted descending, index 0 is always the argmax
    hard_first = torch.ones_like(soft_top[..., :1])
    if k > 1:
        hard_top = torch.cat([hard_first, torch.zeros_like(soft_top[..., 1:])], dim=-1)
    else:
        hard_top = hard_first

    ste_top = hard_top - soft_top.detach() + soft_top
    return torch.zeros_like(sim_scaled).scatter(dim=-1, index=top_idx, src=ste_top)


class BipartiteSoftRouter(nn.Module):
    """Two-level GPU-parallel geometry-guided bipartite soft matching router."""

    def __init__(self, config: HiTNeuralGIConfig) -> None:
        super().__init__()
        if config.router_type not in ("bipartite_adaptive", "bipartite_strict"):
            raise ValueError(
                f"BipartiteSoftRouter expects router_type in "
                f"{{'bipartite_adaptive', 'bipartite_strict'}}, got {config.router_type!r}"
            )

        self.config = config
        self.adaptive = config.router_type == "bipartite_adaptive"
        self.d_shallow = config.d_shallow
        self.key_dim = config.router_key_dim
        self.topk = config.router_topk
        self.default_grid_hw = config.default_grid_size

        # Routing key MLP: maps [router_feats (D_s), coords (2)] -> key_dim
        self.key_mlp = nn.Sequential(
            nn.Linear(config.d_shallow + 2, config.d_shallow),
            nn.GELU(),
            nn.Linear(config.d_shallow, config.router_key_dim),
            nn.LayerNorm(config.router_key_dim),
        )
        self.log_tau = nn.Parameter(torch.tensor(math.log(config.router_tau), dtype=torch.float32))

        # Level-2 adaptive merge gate (instantiated only in Mode A so Mode B has 0 unused params)
        # Inputs: [sim, feat_diff, coord_dist, local_hf_energy] -> 4 features
        if self.adaptive:
            self.gate_mlp = nn.Sequential(
                nn.Linear(4, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            # Initialize theta_2 so initial sigmoid(-theta_2) ~= 0.40 -> initial rho ~= 0.40
            self.theta_2 = nn.Parameter(torch.tensor(0.405, dtype=torch.float32))
        else:
            self.gate_mlp = None
            self.theta_2 = None

        # Precompute static bipartite index buffers for default resolution
        gh, gw = self.default_grid_hw
        dst1, src1, inv1, dst2, src2, inv2 = _compute_bipartite_indices(gh, gw)
        self.register_buffer("dst1_idx", dst1, persistent=False)
        self.register_buffer("src1_idx", src1, persistent=False)
        self.register_buffer("inv_perm1", inv1, persistent=False)
        self.register_buffer("dst2_idx", dst2, persistent=False)
        self.register_buffer("src2_idx", src2, persistent=False)
        self.register_buffer("inv_perm2", inv2, persistent=False)

    def _get_indices(
        self,
        grid_hw: Tuple[int, int],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if grid_hw == self.default_grid_hw:
            return (
                self.dst1_idx,
                self.src1_idx,
                self.inv_perm1,
                self.dst2_idx,
                self.src2_idx,
                self.inv_perm2,
            )
        return _compute_bipartite_indices(grid_hw[0], grid_hw[1], device=device)

    def forward(
        self,
        x_main: torch.Tensor,
        router_feats: torch.Tensor,
        coords: torch.Tensor,
        grid_hw: Tuple[int, int],
    ) -> RouterOutput:
        bsz, n_tokens, _ = x_main.shape
        device = x_main.device
        n1 = n_tokens // 2
        n2 = n_tokens // 4

        dst1_idx, src1_idx, inv_perm1, dst2_idx, src2_idx, inv_perm2 = self._get_indices(
            grid_hw, device
        )

        coords_b = coords.to(device=device, dtype=router_feats.dtype).expand(bsz, -1, -1)
        tau = self.log_tau.float().exp().clamp(min=0.05, max=1.0)

        # ---- Level 1: Deterministic bipartite soft matching (N -> 0.5N) ----
        k1 = self.key_mlp(torch.cat([router_feats, coords_b], dim=-1)).float()
        k1 = F.normalize(k1, p=2, dim=-1, eps=1e-6)

        k_src1 = k1.index_select(1, src1_idx)  # [B, N/2, d_k]
        k_dst1 = k1.index_select(1, dst1_idx)  # [B, N/2, d_k]
        s1 = torch.bmm(k_src1, k_dst1.transpose(-1, -2)).float() / tau  # [B, N/2, N/2]
        p1 = _bipartite_match_ste(s1, self.topk).float()  # [B, N/2, N/2]

        eye_n1 = torch.eye(n1, device=device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)
        a1_perm = torch.cat([eye_n1, p1.transpose(-1, -2)], dim=-1)  # [B, N/2, N]
        a1 = a1_perm.index_select(-1, inv_perm1)  # [B, N/2, N], column-stochastic

        # Aggregate ONLY router_feats & coords to Level-1 groups (keeps Exp-3 strictly geometry-blind)
        a1_agg = a1 / (a1.sum(dim=-1, keepdim=True) + 1e-6)
        r1 = torch.bmm(a1_agg.to(router_feats.dtype), router_feats)  # [B, N/2, D_s]
        c1 = torch.bmm(a1_agg.to(coords_b.dtype), coords_b)  # [B, N/2, 2]

        # ---- Level 2: Bipartite matching on Level-1 groups (0.5N -> [0.25N, 0.5N] or 0.25N) ----
        k2 = self.key_mlp(torch.cat([r1, c1], dim=-1)).float()
        k2 = F.normalize(k2, p=2, dim=-1, eps=1e-6)

        k_src2 = k2.index_select(1, src2_idx)  # [B, N/4, d_k]
        k_dst2 = k2.index_select(1, dst2_idx)  # [B, N/4, d_k]
        s2_raw = torch.bmm(k_src2, k_dst2.transpose(-1, -2)).float()  # [B, N/4, N/4]
        p2 = _bipartite_match_ste(s2_raw / tau, self.topk).float()  # [B, N/4, N/4]

        eye_n2 = torch.eye(n2, device=device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)

        if self.adaptive:
            # Mode A: learned per-edge merge gate g_i in (0, 1) -> static M_cap = N/2
            sim_i = (p2 * s2_raw).sum(dim=-1, keepdim=True)  # [B, N/4, 1]

            r1_f = r1.float()
            r_src2 = r1_f.index_select(1, src2_idx)
            r_dst2 = r1_f.index_select(1, dst2_idx)
            r_match = torch.bmm(p2, r_dst2).float()
            feat_diff_i = (
                (r_src2 - r_match).pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            )  # [B, N/4, 1]

            c1_f = c1.float()
            c_src2 = c1_f.index_select(1, src2_idx)
            c_dst2 = c1_f.index_select(1, dst2_idx)
            c_match = torch.bmm(p2, c_dst2).float()
            dist_i = (
                (c_src2 - c_match).pow(2).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
            )  # [B, N/4, 1]

            # Local high-frequency edge energy from router_feats (Exp-3 safe: uses router_feats only)
            rf_2d = router_feats.float().transpose(1, 2).reshape(bsz, self.d_shallow, grid_hw[0], grid_hw[1])
            dx_r = (rf_2d[:, :, :, 1:] - rf_2d[:, :, :, :-1]).pow(2).mean(dim=1, keepdim=True).add(1e-6).sqrt()
            dy_r = (rf_2d[:, :, 1:, :] - rf_2d[:, :, :-1, :]).pow(2).mean(dim=1, keepdim=True).add(1e-6).sqrt()
            hf_tok = (F.pad(dx_r, (0, 1, 0, 0)) + F.pad(dy_r, (0, 0, 0, 1))).reshape(bsz, n_tokens, 1)
            hf_l1 = torch.bmm(a1_agg, hf_tok).float()  # [B, N/2, 1]
            hf_src2 = hf_l1.index_select(1, src2_idx)  # [B, N/4, 1]

            gate_in = torch.cat([sim_i, feat_diff_i, dist_i, hf_src2], dim=-1)  # [B, N/4, 4]
            gate_logits = (
                self.gate_mlp(gate_in.to(r1.dtype)).float().squeeze(-1)
                - 0.25 * hf_src2.squeeze(-1)
                - self.theta_2.float()
            )
            g = torch.sigmoid(gate_logits)  # [B, N/4] in (0, 1)

            # Build [B, N/2, N/2] column-stochastic A2_perm:
            #   top N/4 rows = dst2 slots (keep dst2=1, absorb g_i of matched src2)
            #   bot N/4 rows = src2 slots (keep (1 - g_i) of self)
            zeros_n2 = torch.zeros_like(eye_n2)
            a2_top = torch.cat([eye_n2, p2.transpose(-1, -2) * g.unsqueeze(-2)], dim=-1)
            a2_bot = torch.cat([zeros_n2, eye_n2 * (1.0 - g).unsqueeze(-2)], dim=-1)
            a2_perm = torch.cat([a2_top, a2_bot], dim=-2)  # [B, N/2, N/2]
            a2 = a2_perm.index_select(-1, inv_perm2)

            v_dst = torch.ones(bsz, n2, device=device, dtype=torch.float32)
            v_src = 1.0 - g
            token_validity = torch.cat([v_dst, v_src], dim=-1)  # [B, N/2]
            rho = 0.5 - g.sum(dim=-1) / float(n_tokens)  # [B] in [0.25, 0.50]
        else:
            # Mode B: strict deterministic N -> 0.5N -> 0.25N (zero padding, M_cap = N/4)
            a2_perm = torch.cat([eye_n2, p2.transpose(-1, -2)], dim=-1)  # [B, N/4, N/2]
            a2 = a2_perm.index_select(-1, inv_perm2)
            token_validity = torch.ones(bsz, n2, device=device, dtype=torch.float32)
            rho = torch.full((bsz,), 0.25, device=device, dtype=torch.float32)

        # ---- Global Raw Assignment, Row-Norm Aggregation, & Col-Norm Ungrouping ----
        a_raw = torch.bmm(a2, a1).float()  # [B, M_cap, N], non-negative, every column sums to 1.0
        row_sum = a_raw.sum(dim=-1, keepdim=True)  # [B, M_cap, 1] (patch area)
        a_agg = a_raw / (row_sum + 1e-6)

        # CRITICAL: compute A_ungroup directly from A_raw, NEVER from A_agg
        col_sum = a_raw.sum(dim=-2, keepdim=True)  # [B, 1, N]
        a_ungroup = a_raw / (col_sum + 1e-6)

        # Aggregate main encoder features into Neural Radiosity Patches
        g_tokens = torch.bmm(a_agg.to(x_main.dtype), x_main)  # [B, M_cap, D_s]

        # Area-weighted centroid and log-area geometry descriptors for Stage 3
        coords_f = coords.to(device=device, dtype=torch.float32).expand(bsz, -1, -1)
        centroid = torch.bmm(a_agg, coords_f).float()  # [B, M_cap, 2]
        log_area = torch.log(row_sum.clamp_min(1e-4))  # [B, M_cap, 1]
        group_geom = torch.cat([centroid, log_area], dim=-1)  # [B, M_cap, 3]

        router_aux = {
            "group_geom": group_geom,
            "group_area": row_sum.squeeze(-1),
        }
        return g_tokens, a_raw, a_ungroup, token_validity, rho, router_aux


class FixedCapacitySlotRouter(nn.Module):
    """Drop-in static-capacity Top-k_s Slot Router (100% dense GEMM, zero padding).

    Maintains M_cap = round((rho_target * N) / 8) * 8 Tensor-Core aligned slots
    (e.g. 408 for N=1024, 104 for N=256 at rho_target=0.40) initialized from
    spatial pooling of `router_feats` + learnable slot embeddings.
    """

    def __init__(self, config: HiTNeuralGIConfig) -> None:
        super().__init__()
        self.config = config
        self.d_shallow = config.d_shallow
        self.key_dim = config.router_key_dim
        self.rho_target = config.rho_target
        self.slot_topk = config.slot_topk
        self.default_m_cap = self._calc_m_cap(config.num_patches)

        self.key_mlp = nn.Sequential(
            nn.Linear(config.d_shallow + 2, config.d_shallow),
            nn.GELU(),
            nn.Linear(config.d_shallow, config.router_key_dim),
            nn.LayerNorm(config.router_key_dim),
        )
        self.slot_proj = nn.Linear(config.d_shallow, config.router_key_dim)
        self.slot_embed = nn.Parameter(
            torch.randn(1, self.default_m_cap, config.router_key_dim) * 0.02
        )
        self.log_tau = nn.Parameter(torch.tensor(math.log(config.router_tau), dtype=torch.float32))

    def _calc_m_cap(self, n_tokens: int) -> int:
        raw = int(round((self.rho_target * float(n_tokens)) / 8.0)) * 8
        return max(8, min(n_tokens, raw))

    def forward(
        self,
        x_main: torch.Tensor,
        router_feats: torch.Tensor,
        coords: torch.Tensor,
        grid_hw: Tuple[int, int],
    ) -> RouterOutput:
        bsz, n_tokens, _ = x_main.shape
        gh, gw = grid_hw
        device = x_main.device
        m_cap = self._calc_m_cap(n_tokens)

        coords_b = coords.to(device=device, dtype=router_feats.dtype).expand(bsz, -1, -1)
        tau = self.log_tau.float().exp().clamp(min=0.05, max=1.0)

        # Spatially pool router_feats onto a 2D grid with >= m_cap cells and slice to m_cap
        h_s = int(math.isqrt(m_cap))
        w_s = (m_cap + h_s - 1) // h_s
        r_2d = router_feats.transpose(1, 2).reshape(bsz, self.d_shallow, gh, gw)
        pooled = F.interpolate(r_2d, size=(h_s, w_s), mode="bilinear", align_corners=False)
        pooled = pooled.flatten(2).transpose(1, 2)[:, :m_cap, :]  # [B, M_cap, D_s]

        # Align learnable slot embeddings if runtime resolution changed M_cap
        if m_cap == self.default_m_cap:
            slot_emb = self.slot_embed
        else:
            slot_emb = F.interpolate(
                self.slot_embed.transpose(1, 2),
                size=m_cap,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)

        q_slot = (self.slot_proj(pooled) + slot_emb.to(pooled.dtype)).float()
        q_slot = F.normalize(q_slot, p=2, dim=-1, eps=1e-6)  # [B, M_cap, d_k]

        k_tok = self.key_mlp(torch.cat([router_feats, coords_b], dim=-1)).float()
        k_tok = F.normalize(k_tok, p=2, dim=-1, eps=1e-6)  # [B, N, d_k]

        # Dense similarity [B, M_cap, N] + per-patch Top-k_s soft assignment
        sim = torch.bmm(q_slot, k_tok.transpose(-1, -2)).float() / tau  # [B, M_cap, N]
        p_dense = F.softmax(sim, dim=-2)
        k = min(self.slot_topk, m_cap)
        top_vals, top_idx = torch.topk(sim, k=k, dim=-2, largest=True, sorted=True)  # [B, k, N]
        top_weights = F.softmax(top_vals, dim=-2)

        a_raw = torch.zeros_like(sim).scatter(dim=-2, index=top_idx, src=top_weights)

        # Batch-level slot entropy + Switch-style load balancing (prevents slot collapse)
        p_slot = p_dense.mean(dim=(0, 2))
        f_slot = a_raw.mean(dim=(0, 2)).detach()
        h_norm = -(p_slot * p_slot.clamp_min(1e-8).log()).sum() / math.log(float(m_cap))
        l_ent = (1.0 - h_norm).clamp_min(0.0)
        l_switch = (float(m_cap) * (f_slot * p_slot).sum() - 1.0).clamp_min(0.0)
        slot_balance_loss = l_ent + 0.05 * torch.log1p(l_switch)

        row_sum = a_raw.sum(dim=-1, keepdim=True)  # [B, M_cap, 1]
        a_agg = a_raw / (row_sum + 1e-6)

        # CRITICAL: compute A_ungroup directly from A_raw, NEVER from A_agg
        col_sum = a_raw.sum(dim=-2, keepdim=True)  # [B, 1, N]
        a_ungroup = a_raw / (col_sum + 1e-6)

        g_tokens = torch.bmm(a_agg.to(x_main.dtype), x_main)  # [B, M_cap, D_s]

        coords_f = coords.to(device=device, dtype=torch.float32).expand(bsz, -1, -1)
        centroid = torch.bmm(a_agg, coords_f).float()  # [B, M_cap, 2]
        log_area = torch.log(row_sum.clamp_min(1e-4))  # [B, M_cap, 1]
        group_geom = torch.cat([centroid, log_area], dim=-1)

        token_validity = torch.ones(bsz, m_cap, device=device, dtype=torch.float32)
        rho = torch.full((bsz,), float(m_cap) / float(n_tokens), device=device, dtype=torch.float32)

        router_aux = {
            "group_geom": group_geom,
            "group_area": row_sum.squeeze(-1),
            "slot_balance_loss": slot_balance_loss,
        }
        return g_tokens, a_raw, a_ungroup, token_validity, rho, router_aux


class LocalBipartiteFastRouter(nn.Module):
    """O(N) zero-dense-matrix local 2x2 neighborhood adaptive soft router (Exp-4 ablation).

    Eliminates all O(N^2) global similarity and [B, M_cap, N] dense matrix multiplies by
    grouping patches strictly within local 2x2 spatial tiles (T = N / 4 tiles -> 2 slots/tile,
    M_cap = 0.5N static capacity, adaptive Level-2 merge gate targeting rho_target = 0.40).
    Uses O(N) tile-local ungrouping weights `local_ungroup [B, T, 2, 4]` passed via `router_aux`.
    """

    def __init__(self, config: HiTNeuralGIConfig) -> None:
        super().__init__()
        self.config = config
        self.d_shallow = config.d_shallow
        self.key_dim = config.router_key_dim

        self.key_mlp = nn.Sequential(
            nn.Linear(config.d_shallow + 2, config.d_shallow // 2),
            nn.GELU(),
            nn.Linear(config.d_shallow // 2, config.router_key_dim),
            nn.LayerNorm(config.router_key_dim),
        )
        self.log_tau = nn.Parameter(torch.tensor(math.log(config.router_tau), dtype=torch.float32))
        self.gate_mlp = nn.Sequential(
            nn.Linear(3, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.theta_2 = nn.Parameter(torch.tensor(0.405, dtype=torch.float32))

    def forward(
        self,
        x_main: torch.Tensor,
        router_feats: torch.Tensor,
        coords: torch.Tensor,
        grid_hw: Tuple[int, int],
    ) -> RouterOutput:
        bsz, n_tokens, d_s = x_main.shape
        gh, gw = grid_hw
        if gh % 2 != 0 or gw % 2 != 0:
            raise ValueError(f"LocalBipartiteFastRouter requires even grid_hw, got {grid_hw}")

        th, tw = gh // 2, gw // 2
        n_tiles = th * tw  # N / 4
        device = x_main.device
        tau = self.log_tau.exp().clamp(0.05, 2.0).float()

        coords_b = coords.to(device=device, dtype=router_feats.dtype).expand(bsz, -1, -1)
        keys = self.key_mlp(torch.cat([router_feats, coords_b], dim=-1)).float()
        keys = F.normalize(keys, p=2, dim=-1, eps=1e-6)  # [B, N, d_k]

        def to_tiles(t: torch.Tensor) -> torch.Tensor:
            c = t.shape[-1]
            return (
                t.view(bsz, th, 2, tw, 2, c)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(bsz, n_tiles, 4, c)
            )

        k_t = to_tiles(keys)                  # [B, T, 4, d_k]
        r_t = to_tiles(router_feats.float())  # [B, T, 4, D_s]
        x_t = to_tiles(x_main)                # [B, T, 4, D_s]
        c_t = to_tiles(coords_b.float())      # [B, T, 4, 2]

        # Level 1 (local 2x2): patches 0 & 3 are the two diagonal anchors (dst);
        # patches 1 & 2 (src) soft-match to {anchor0, anchor3} via 2-way softmax
        k_dst = k_t[:, :, [0, 3], :]  # [B, T, 2, d_k]
        k_src = k_t[:, :, [1, 2], :]  # [B, T, 2, d_k]
        sim1 = torch.matmul(k_src, k_dst.transpose(-1, -2)) / tau  # [B, T, 2(src), 2(dst)]
        p1 = F.softmax(sim1, dim=-1)  # each src sums to 1 over {dst0, dst1}

        # Build local [B, T, 2, 4] column-stochastic assignment W1 (order: p0, p1, p2, p3)
        ones = torch.ones((bsz, n_tiles, 1, 1), device=device, dtype=torch.float32)
        zeros = torch.zeros((bsz, n_tiles, 1, 1), device=device, dtype=torch.float32)
        w1_row0 = torch.cat([ones, p1[:, :, 0:1, 0:1], p1[:, :, 1:2, 0:1], zeros], dim=-1)
        w1_row1 = torch.cat([zeros, p1[:, :, 0:1, 1:2], p1[:, :, 1:2, 1:2], ones], dim=-1)
        w1 = torch.cat([w1_row0, w1_row1], dim=-2)  # [B, T, 2, 4], every column sums to 1.0

        # Aggregate Level-1 router features inside each 2x2 tile (O(N))
        w1_agg = w1 / (w1.sum(dim=-1, keepdim=True) + 1e-6)
        r1 = torch.matmul(w1_agg, r_t)  # [B, T, 2, D_s]

        # Level 2 adaptive merge gate inside each 2x2 tile: merge slot 1 -> slot 0 when planar
        sim2 = (F.normalize(r1[:, :, 0, :], dim=-1) * F.normalize(r1[:, :, 1, :], dim=-1)).sum(dim=-1, keepdim=True)
        diff2 = (r1[:, :, 0, :] - r1[:, :, 1, :]).pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        # Intra-tile local HF variance across the 4 patches
        hf_tile = r_t.var(dim=-2, unbiased=False).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        gate_in = torch.cat([sim2, diff2, hf_tile], dim=-1)  # [B, T, 3]
        g = torch.sigmoid(
            self.gate_mlp(gate_in.to(x_main.dtype)).float().squeeze(-1)
            - 0.25 * hf_tile.squeeze(-1)
            - self.theta_2.float()
        )  # [B, T]

        # Local column-stochastic 2->2 merge matrix W_local = A2 @ W1: [B, T, 2, 4]
        g_u = g.unsqueeze(-1)  # [B, T, 1]
        w_loc_0 = w1[:, :, 0, :] + g_u * w1[:, :, 1, :]
        w_loc_1 = (1.0 - g_u) * w1[:, :, 1, :]
        w_local = torch.stack([w_loc_0, w_loc_1], dim=-2)  # [B, T, 2, 4], col-sum == 1.0

        row_sum = w_local.sum(dim=-1, keepdim=True)  # [B, T, 2, 1]
        w_agg = w_local / (row_sum + 1e-6)
        w_ungroup = w_local / (w_local.sum(dim=-2, keepdim=True) + 1e-6)  # from raw w_local

        g_tiles = torch.matmul(w_agg.to(x_main.dtype), x_t)  # [B, T, 2, D_s]
        g_tokens = g_tiles.reshape(bsz, n_tiles * 2, d_s)    # [B, 0.5N, D_s]

        centroid = torch.matmul(w_agg, c_t).reshape(bsz, n_tiles * 2, 2)
        log_area = torch.log(row_sum.clamp_min(1e-4)).reshape(bsz, n_tiles * 2, 1)
        group_geom = torch.cat([centroid, log_area], dim=-1)

        v_tiles = torch.stack([torch.ones_like(g), 1.0 - g], dim=-1)  # [B, T, 2]
        token_validity = v_tiles.reshape(bsz, n_tiles * 2)
        rho = 0.5 - 0.25 * g.mean(dim=-1)  # [B] in [0.25, 0.50]

        router_aux = {
            "group_geom": group_geom,
            "group_area": row_sum.reshape(bsz, n_tiles * 2),
            "local_ungroup": w_ungroup,  # [B, T, 2, 4] for O(N) ungrouping in SoftUngroupDecoder
        }
        # Zero dense [B, M_cap, N] allocation during fast forward!
        return g_tokens, None, None, token_validity, rho, router_aux
