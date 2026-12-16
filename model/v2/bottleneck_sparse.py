"""Stage 3 (v2): Deep-Skip Global Radiosity Bottleneck (8L Keyframe / 2L Delta, Fused QKV)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.encoder import HeadRMSNorm

from .config import HiTNeuralGIV2Config
from .layers import make_norm


class SparseDeltaTransformerBlock(nn.Module):
    """Global radiosity transformer block with fused QKV GEMM and Deep Prompt K/V injection."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qk_norm: bool = True,
        fp16_safe: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        hidden = int(round(dim * mlp_ratio))

        self.norm1 = make_norm(dim, fp16_safe=fp16_safe)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm = HeadRMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = HeadRMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim, bias=True)

        self.norm2 = make_norm(dim, fp16_safe=fp16_safe)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def _build_attn_mask(
        self,
        prompt_bias: Optional[torch.Tensor],
        m_scene: int,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if prompt_bias is None:
            return None
        zeros_scene = torch.zeros(
            prompt_bias.shape[0], 1, 1, m_scene, device=prompt_bias.device, dtype=dtype
        )
        return torch.cat([prompt_bias.to(dtype=dtype), zeros_scene], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        prompt_kv_layer: Optional[torch.Tensor] = None,
        prompt_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, channels = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, M, hd]
        k = self.k_norm(k).transpose(1, 2)  # [B, H, M, hd]
        v = v.transpose(1, 2)               # [B, H, M, hd]

        attn_mask = None
        if prompt_kv_layer is not None:
            n_p = prompt_kv_layer.shape[2]
            pk = prompt_kv_layer[:, 0].reshape(bsz, n_p, self.num_heads, self.head_dim)
            pk = self.k_norm(pk).transpose(1, 2).to(dtype=k.dtype)
            pv = (
                prompt_kv_layer[:, 1]
                .reshape(bsz, n_p, self.num_heads, self.head_dim)
                .transpose(1, 2)
                .to(dtype=v.dtype)
            )
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
            attn_mask = self._build_attn_mask(prompt_bias, seq_len, q.dtype)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, channels)
        x = x + self.proj(attn_out)
        x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
        return x


class SparseDeltaBottleneck(nn.Module):
    """Stage 3 v2: Shared-weight Deep-Skip Bottleneck (8L Keyframe -> tail 2L Delta).

    In Delta frames, advected deep radiosity features are mixed with fresh current features
    via the physics dirty gate and refined ONLY through the final `delta_depth` global
    blocks (`-75%` weight memory bandwidth, zero gather/scatter overhead).
    """

    def __init__(self, config: HiTNeuralGIV2Config) -> None:
        super().__init__()
        self.config = config
        self.bottleneck_depth = config.bottleneck_depth
        self.delta_depth = config.delta_depth
        self.start_delta_layer = config.bottleneck_depth - config.delta_depth

        self.in_proj = nn.Linear(config.d_shallow, config.d_bottleneck)
        self.group_geom_mlp = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, config.d_bottleneck),
        )
        # Zero-init exposure conditioning so log_exposure_k=0 is strictly neutral
        self.exposure_mlp = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, config.d_bottleneck),
        )
        nn.init.zeros_(self.exposure_mlp[-1].weight)
        nn.init.zeros_(self.exposure_mlp[-1].bias)

        self.blocks = nn.ModuleList(
            [
                SparseDeltaTransformerBlock(
                    dim=config.d_bottleneck,
                    num_heads=config.bottleneck_heads,
                    mlp_ratio=config.mlp_ratio,
                    qk_norm=config.qk_norm,
                    fp16_safe=config.fp16_safe,
                )
                for _ in range(config.bottleneck_depth)
            ]
        )
        self.norm = make_norm(config.d_bottleneck, fp16_safe=config.fp16_safe)

    def lift_features(
        self,
        g_tokens: torch.Tensor,
        group_geom: Optional[torch.Tensor] = None,
        log_exposure_k: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.in_proj(g_tokens)
        if group_geom is not None:
            x = x + self.group_geom_mlp(group_geom.to(dtype=x.dtype))
        if log_exposure_k is not None:
            exp_emb = self.exposure_mlp(log_exposure_k.to(dtype=x.dtype)).unsqueeze(1)
            x = x + exp_emb
        return x

    def forward(
        self,
        x_in: torch.Tensor,
        is_delta: bool = False,
        prompt_kv: Optional[torch.Tensor] = None,
        prompt_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x_in
        blocks = self.blocks[self.start_delta_layer :] if is_delta else self.blocks
        for idx_blk, blk in enumerate(blocks):
            p_layer = prompt_kv[:, idx_blk] if prompt_kv is not None else None
            x = blk(x, prompt_kv_layer=p_layer, prompt_bias=prompt_bias)
        return self.norm(x)
