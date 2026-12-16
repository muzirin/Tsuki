"""HiT-NeuralGI v2 Top-Level Assembly: Deep-Skip Temporal Cache + Soft Prompt."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .bottleneck_sparse import SparseDeltaBottleneck
from .config import HiTNeuralGIV2Config
from .decoder_v2 import SoftUngroupDecoderV2
from .router_3d import ShallowPatchEncoderV2, SlotRouter3D
from .style_prompt import SoftPromptStyleAdapter
from .temporal_cache import (
    TemporalCacheState,
    compute_physics_dirty_score,
    warp_packed_history,
)


class HiTNeuralGIV2(nn.Module):
    """Next-Gen HiT-NeuralGI v2 architecture (14-ch indirect_full + Deep-Skip Cache + Soft Prompt)."""

    def __init__(self, config: HiTNeuralGIV2Config) -> None:
        super().__init__()
        self.config = config
        self.encoder = ShallowPatchEncoderV2(config)
        self.router = SlotRouter3D(config)
        self.bottleneck = SparseDeltaBottleneck(config)
        self.decoder = SoftUngroupDecoderV2(config)
        self.style_adapter = SoftPromptStyleAdapter(config)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        self._reapply_zero_inits()

    def _reapply_zero_inits(self) -> None:
        """Restore exact Zero-Init heads & FiLM gates after generic module initialization."""
        nn.init.zeros_(self.bottleneck.exposure_mlp[-1].weight)
        nn.init.zeros_(self.bottleneck.exposure_mlp[-1].bias)
        nn.init.zeros_(self.style_adapter.cond_mlp[-1].weight)
        nn.init.zeros_(self.style_adapter.cond_mlp[-1].bias)
        nn.init.zeros_(self.decoder.style_film2.proj.weight)
        nn.init.zeros_(self.decoder.style_film2.proj.bias)
        nn.init.zeros_(self.decoder.style_film3.proj.weight)
        nn.init.zeros_(self.decoder.style_film3.proj.bias)
        nn.init.zeros_(self.decoder.hf_expert.pix_style_film.proj.weight)
        nn.init.zeros_(self.decoder.hf_expert.pix_style_film.proj.bias)
        nn.init.zeros_(self.decoder.temporal_gate.net[-1].weight)
        nn.init.constant_(self.decoder.temporal_gate.net[-1].bias, 1.0)
        nn.init.trunc_normal_(self.decoder.low_irradiance_head.weight, std=0.02)
        nn.init.zeros_(self.decoder.low_irradiance_head.bias)
        nn.init.normal_(self.decoder.hf_expert.hf_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.decoder.hf_expert.hf_out.bias)
        if self.decoder.low_gloss_head is not None:
            nn.init.normal_(self.decoder.low_gloss_head[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.decoder.low_gloss_head[-1].bias)
        if self.decoder.s2_style_film is not None:
            nn.init.zeros_(self.decoder.s2_style_film.proj.weight)
            nn.init.zeros_(self.decoder.s2_style_film.proj.bias)
        if self.decoder.s2_shading_head is not None:
            nn.init.zeros_(self.decoder.s2_shading_head.weight)
            nn.init.zeros_(self.decoder.s2_shading_head.bias)

    def stage_param_counts(self) -> Dict[str, int]:
        def _count(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters() if p.requires_grad)

        enc = _count(self.encoder)
        rtr = _count(self.router)
        btn = _count(self.bottleneck)
        dec = _count(self.decoder)
        sty = _count(self.style_adapter)
        return {
            "encoder": enc,
            "router": rtr,
            "bottleneck": btn,
            "decoder": dec,
            "style_adapter": sty,
            "total": enc + rtr + btn + dec + sty,
        }

    def freeze_backbone_for_style(self) -> int:
        """Freeze physics + temporal backbone so only Soft Prompt packs train."""
        for p in self.parameters():
            p.requires_grad_(False)
        return 0

    def _run_delta_core(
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
        log_exposure_k: Optional[torch.Tensor],
        style_prompt: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        torch.Tensor,
    ]:
        bsz = x.shape[0]
        x_enc, router_feats, coords, grid_hw = self.encoder(x)

        g_tokens, a_raw, a_agg, a_ungroup, group_geom, q_slot_curr, slot_balance_loss = (
            self.router(
                x_enc,
                router_feats,
                coords,
                grid_hw,
                normal_map=x[:, 3:6],
                disp_map=x[:, 6:7],
                prev_slot_keys=prev_slot_keys,
            )
        )
        g_curr = self.bottleneck.lift_features(
            g_tokens, group_geom=group_geom, log_exposure_k=log_exposure_k
        )
        prompt_kv, prompt_bias, style_cond = self.style_adapter(
            style_prompt,
            bsz,
            x.device,
            g_curr.dtype,
            start_layer=self.bottleneck.start_delta_layer,
        )

        # Fused 2-call screen-space history advection (10ch packed + low-res U grid)
        ind_prev_w, norm_prev_w, disp_prev_w, dir_prev_w, u_prev_w, oob_mask = (
            warp_packed_history(
                prev_indirect=prev_indirect_log,
                prev_normal=prev_normal,
                prev_disp=prev_disp,
                prev_direct=prev_direct,
                prev_u_grid=prev_u_grid,
                motion_uv=motion_uv,
            )
        )

        dirty_pix, prio_patch, phys_patch = compute_physics_dirty_score(
            curr_normal=x[:, 3:6],
            curr_disp=x[:, 6:7],
            curr_direct=x[:, 7:10],
            prev_normal_w=norm_prev_w,
            prev_disp_w=disp_prev_w,
            prev_direct_w=dir_prev_w,
            oob_mask=oob_mask,
            age_map=age_map,
            grid_hw=grid_hw,
            age_max_frames=self.config.age_max_frames,
            patch_size=self.config.patch_size,
        )

        # Physics dirty mix gate: fresh features where changed/exposed, cached radiosity where static
        dirty_slot = (
            torch.bmm(a_agg.float(), prio_patch.unsqueeze(-1))
            .clamp(0.0, 1.0)
            .to(dtype=g_curr.dtype)
        )  # [B, M_cap, 1]
        u_prev_flat = u_prev_w.flatten(2).transpose(1, 2)  # [B, N, D_b]
        g_prev = torch.bmm(a_agg.to(g_curr.dtype), u_prev_flat.to(g_curr.dtype))
        x_mixed = g_prev + dirty_slot * (g_curr - g_prev)

        # Deep-Skip Bottleneck: runs ONLY the final `delta_depth` (2) refinement layers (-75% weights)
        g_out = self.bottleneck(
            x_mixed, is_delta=True, prompt_kv=prompt_kv, prompt_bias=prompt_bias
        )

        # Track cache age per grid cell (reset where dirty, +1 otherwise)
        dirty_grid = (
            phys_patch.view(bsz, 1, grid_hw[0], grid_hw[1]) >= 0.25
        ) | (age_map >= float(max(self.config.age_max_frames - 1, 1)))
        next_age = torch.where(dirty_grid, torch.zeros_like(age_map), age_map + 1.0)

        pred_ind, next_u_grid, temporal_alpha, s2_res = self.decoder(
            g_out,
            x_enc,
            a_ungroup,
            grid_hw,
            x_input=x,
            style_cond=style_cond,
            prev_indirect_warped=ind_prev_w,
            prev_direct_warped=dir_prev_w,
            dirty_pix=dirty_pix,
            oob_mask=oob_mask,
        )
        dirty_ratio = phys_patch.mean(dim=-1)
        return (
            pred_ind,
            next_u_grid,
            next_age,
            q_slot_curr,
            slot_balance_loss,
            dirty_ratio,
            dirty_pix,
            a_raw,
            s2_res,
            temporal_alpha if temporal_alpha is not None else torch.ones_like(dirty_pix),
        )

    def forward(
        self,
        x: torch.Tensor,
        cache_state: Optional[TemporalCacheState] = None,
        motion_uv: Optional[torch.Tensor] = None,
        log_exposure_k: Optional[torch.Tensor] = None,
        style_prompt: Optional[torch.Tensor] = None,
        force_keyframe: bool = False,
    ) -> Dict[str, Any]:
        """Unified forward pass supporting Keyframe (8L) and Deep-Skip Delta (2L) execution."""
        bsz, _, height, width = x.shape

        if cache_state is None or force_keyframe:
            x_enc, router_feats, coords, grid_hw = self.encoder(x)
            gh, gw = grid_hw
            g_tokens, a_raw, a_agg, a_ungroup, group_geom, q_slot_curr, slot_balance_loss = (
                self.router(
                    x_enc,
                    router_feats,
                    coords,
                    grid_hw,
                    normal_map=x[:, 3:6],
                    disp_map=x[:, 6:7],
                    prev_slot_keys=None,
                )
            )
            g_curr = self.bottleneck.lift_features(
                g_tokens, group_geom=group_geom, log_exposure_k=log_exposure_k
            )
            prompt_kv, prompt_bias, style_cond = self.style_adapter(
                style_prompt, bsz, x.device, g_curr.dtype, start_layer=0
            )
            g_out = self.bottleneck(
                g_curr, is_delta=False, prompt_kv=prompt_kv, prompt_bias=prompt_bias
            )
            pred_ind, next_u_grid, _, s2_res = self.decoder(
                g_out, x_enc, a_ungroup, grid_hw, x_input=x, style_cond=style_cond
            )
            next_age = torch.zeros(bsz, 1, gh, gw, device=x.device, dtype=torch.float32)
            updated_slots = g_curr.shape[1]
            updated_layers = self.config.bottleneck_depth
            dirty_ratio = torch.ones(bsz, device=x.device, dtype=torch.float32)
        else:
            mv = (
                motion_uv
                if motion_uv is not None
                else torch.zeros(bsz, 2, height, width, device=x.device, dtype=torch.float32)
            )
            (
                pred_ind,
                next_u_grid,
                next_age,
                q_slot_curr,
                slot_balance_loss,
                dirty_ratio,
                _,
                a_raw,
                s2_res,
                _,
            ) = self._run_delta_core(
                x=x,
                prev_u_grid=cache_state.prev_u_grid,
                prev_indirect_log=cache_state.prev_indirect_log,
                prev_normal=cache_state.prev_normal,
                prev_disp=cache_state.prev_disp,
                prev_direct=cache_state.prev_direct,
                prev_slot_keys=cache_state.prev_slot_keys,
                age_map=cache_state.age_map,
                motion_uv=mv,
                log_exposure_k=log_exposure_k,
                style_prompt=style_prompt,
            )
            updated_slots = self.config.calc_k_upd(a_raw.shape[1])
            updated_layers = self.config.delta_depth

        next_cache = TemporalCacheState(
            prev_u_grid=next_u_grid,
            prev_indirect_log=pred_ind,
            prev_normal=x[:, 3:6],
            prev_disp=x[:, 6:7],
            prev_direct=x[:, 7:10],
            prev_slot_keys=q_slot_curr,
            age_map=next_age,
            prev_exposure_k=log_exposure_k,
        )
        out: Dict[str, Any] = {
            "pred_indirect_log": pred_ind,
            "next_cache_state": next_cache,
            "dirty_ratio": dirty_ratio,
            "updated_slots": updated_slots,
            "updated_layers": updated_layers,
            "slot_balance_loss": slot_balance_loss,
            "A_raw": a_raw,
        }
        if s2_res is not None:
            out["s2_shading_residual"] = s2_res
        return out

    def forward_trt_delta(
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
        log_exposure_k: Optional[torch.Tensor] = None,
        style_prompt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-tensor Delta forward pass for static ONNX / TensorRT 10.13 export.

        Pass `style_prompt=None` for production constant-baked builds (0.00 ms prompt overhead).
        Returns `(pred_indirect_log, next_u_grid, next_age_map, next_slot_keys)`.
        """
        pred_ind, next_u_grid, next_age, q_slot_curr, _, _, _, _, _, _ = self._run_delta_core(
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
            style_prompt=style_prompt,
        )
        return pred_ind, next_u_grid, next_age, q_slot_curr
