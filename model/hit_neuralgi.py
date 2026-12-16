"""HiT-NeuralGI Top-Level Architecture Assembly (Stages 1-4)."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn

from .bottleneck import BottleneckTransformer
from .config import HiTNeuralGIConfig
from .conv_unet import ConvUNetGI
from .decoder import SoftUngroupDecoder
from .encoder import ShallowPatchEncoder
from .router import BipartiteSoftRouter, FixedCapacitySlotRouter, LocalBipartiteFastRouter


class HiTNeuralGI(nn.Module):
    """End-to-end HiT-NeuralGI 4-stage hourglass model for forward neural GI.

    Stages:
      1. `ShallowPatchEncoder`: G-buffer + Direct `[B, 10/11, H, W]` -> `[B, N, D_s]`
      2. Router (`BipartiteSoftRouter`, `FixedCapacitySlotRouter`, or identity `"none"`):
         `[B, N, D_s]` -> Neural Radiosity Patches `[B, M_cap, D_s]` + `(A_raw, A_ungroup, v, rho)`
      3. `BottleneckTransformer`: `Linear(D_s -> D_b)` + 8x Global Transformer (`D_b=512`)
      4. `SoftUngroupDecoder`: Soft ungroup `A_ungroup^T @ G_out` + Projected Skip Fusion
         + 2x Local Refine Blocks + Unpatchify + anti-checkerboard conv + Softplus
         -> `[B, 3, H, W]` non-negative log-space indirect diffuse radiance residual.

    Also supports `router_type="conv_unet"` (`ConvUNetGI`) as a matched-capacity non-ViT baseline.
    """

    def __init__(self, config: HiTNeuralGIConfig) -> None:
        super().__init__()
        self.config = config

        if config.router_type == "conv_unet":
            self.conv_unet: Optional[ConvUNetGI] = ConvUNetGI(config)
            self.encoder = None
            self.router = None
            self.bottleneck = None
            self.decoder = None
            self._init_weights()
            return

        self.conv_unet = None
        self.encoder = ShallowPatchEncoder(config)

        if config.router_type in ("bipartite_adaptive", "bipartite_strict"):
            self.router: Optional[nn.Module] = BipartiteSoftRouter(config)
        elif config.router_type == "bipartite_local":
            self.router = LocalBipartiteFastRouter(config)
        elif config.router_type == "slot":
            self.router = FixedCapacitySlotRouter(config)
        elif config.router_type == "none":
            self.router = None
        else:
            raise ValueError(f"Unsupported router_type: {config.router_type!r}")

        self.bottleneck = BottleneckTransformer(config)
        self.decoder = SoftUngroupDecoder(config)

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
        # Keep final radiance heads gently scaled so initial predictions start near [0, 0.2]
        if self.decoder is not None:
            nn.init.trunc_normal_(self.decoder.low_irradiance_head.weight, std=0.02)
            nn.init.zeros_(self.decoder.low_irradiance_head.bias)
            nn.init.trunc_normal_(self.decoder.hf_expert.hf_out.weight, std=0.01)
            nn.init.zeros_(self.decoder.hf_expert.hf_out.bias)
        elif self.conv_unet is not None:
            nn.init.trunc_normal_(self.conv_unet.head_out.weight, std=0.02)
            nn.init.zeros_(self.conv_unet.head_out.bias)

    def load_10ch_prefix_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        strict: bool = True,
    ) -> Any:
        """Load a 10-channel checkpoint into an 11-channel (`use_roughness=True`) model.

        Copies channels `0..9` verbatim into `encoder.patch_embed.weight[:, :10]` and
        zero-initializes channel `10` so the initial 11-ch model output matches the
        10-ch model exactly when channel 10 is zero (or arbitrary).
        """
        updated = dict(state_dict)
        key = "encoder.patch_embed.weight"
        if key in updated and self.encoder is not None:
            src_w = updated[key]
            dst_w = self.encoder.patch_embed.weight
            if (
                src_w.ndim == 4
                and dst_w.ndim == 4
                and src_w.shape[1] == 10
                and dst_w.shape[1] == 11
                and src_w.shape[0] == dst_w.shape[0]
                and src_w.shape[2:] == dst_w.shape[2:]
            ):
                expanded = torch.zeros(
                    dst_w.shape, dtype=src_w.dtype, device=src_w.device
                )
                expanded[:, :10, :, :] = src_w
                updated[key] = expanded
        return self.load_state_dict(updated, strict=strict)

    @staticmethod
    def get_group_map(
        a_raw: torch.Tensor, grid_hw: Tuple[int, int]
    ) -> torch.Tensor:
        """Compute discrete Token Grouping Map `[B, H_p, W_p]` from `A_raw [B, M, N]`."""
        bsz = a_raw.shape[0]
        gh, gw = grid_hw
        return a_raw.argmax(dim=-2).view(bsz, gh, gw)

    def stage_param_counts(self) -> Dict[str, int]:
        """Return exact trainable parameter counts per stage and total."""

        def _count(mod: Optional[nn.Module]) -> int:
            if mod is None:
                return 0
            return sum(p.numel() for p in mod.parameters() if p.requires_grad)

        if self.conv_unet is not None:
            cu = _count(self.conv_unet)
            return {"conv_unet": cu, "total": cu}

        enc = _count(self.encoder)
        rtr = _count(self.router)
        btn = _count(self.bottleneck)
        dec = _count(self.decoder)
        return {
            "encoder": enc,
            "router": rtr,
            "bottleneck": btn,
            "decoder": dec,
            "total": enc + rtr + btn + dec,
        }

    def forward(
        self,
        x: torch.Tensor,
        return_intermediates: bool = False,
    ) -> Dict[str, Any]:
        """Forward pass from G-buffer + Direct `[B, C_in, H, W]` to log-space indirect `[B, 3, H, W]`.

        Note: Keep `return_intermediates=False` (default) for `torch.compile(fullgraph=True)`.
        """
        if self.conv_unet is not None:
            return self.conv_unet(x)

        bsz = x.shape[0]

        # Stage 1: Shallow Geometry-Aware Patch Encoder
        x_enc, router_feats, coords, grid_hw = self.encoder(x)
        n_tokens = x_enc.shape[1]

        # Stage 2: Parallel Dynamic Token Routing (or Uniform ViT bypass)
        local_ungroup = None
        slot_balance_loss = None
        if self.router is not None:
            g_low, a_raw, a_ungroup, token_validity, rho, router_aux = self.router(
                x_enc, router_feats, coords, grid_hw
            )
            group_geom = router_aux["group_geom"]
            local_ungroup = router_aux.get("local_ungroup")
            slot_balance_loss = router_aux.get("slot_balance_loss")
        else:
            g_low = x_enc
            a_raw = None
            a_ungroup = None
            token_validity = torch.ones(bsz, n_tokens, device=x.device, dtype=torch.float32)
            rho = torch.ones(bsz, device=x.device, dtype=torch.float32)
            coords_f = coords.to(device=x.device, dtype=torch.float32).expand(bsz, -1, -1)
            zeros_area = torch.zeros(bsz, n_tokens, 1, device=x.device, dtype=torch.float32)
            group_geom = torch.cat([coords_f, zeros_area], dim=-1)

        # Stage 3: Global Radiosity Bottleneck Transformer
        g_out, g_in = self.bottleneck(
            g_low,
            token_validity=token_validity if self.router is not None else None,
            group_geom=group_geom,
        )

        # Stage 4: Soft Ungrouping + Progressive Bilinear Decoder + High-Freq Sub-Tile Expert
        pred_indirect_log, u_ungroup, y_refine = self.decoder(
            g_out, x_enc, a_ungroup, grid_hw, x_input=x, local_ungroup=local_ungroup
        )

        out: Dict[str, Any] = {
            "pred_indirect_log": pred_indirect_log,
            "rho": rho,
            "token_validity": token_validity,
            "A_raw": a_raw,
            "A_ungroup": a_ungroup,
        }
        if local_ungroup is not None:
            out["local_ungroup"] = local_ungroup
        if slot_balance_loss is not None:
            out["slot_balance_loss"] = slot_balance_loss
        if return_intermediates:
            out["intermediates"] = {
                "x_enc": x_enc,
                "g_in": g_in,
                "g_out": g_out,
                "u_ungroup": u_ungroup,
                "y_refine": y_refine,
                "grid_hw": grid_hw,
                "m_cap": g_in.shape[1],
                "num_tokens": n_tokens,
            }
        return out
