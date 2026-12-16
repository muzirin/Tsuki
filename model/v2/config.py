"""Configuration dataclass for HiT-NeuralGI v2 (Temporal Cache + Soft Prompt + 14-ch PBR)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Optional, Union

VALID_TARGET_MODES = ("indirect_full", "indirect_diffuse")


@dataclass
class HiTNeuralGIV2Config:
    """Authoritative v2 model configuration matching docs/ARCHITECTURE_V2.md.

    Key upgrades over v1 (`exp5c_bal`):
      - `in_channels=14`: v1 10-ch + `roughness[10]` + `env_hint[11..13]`
      - `target_mode="indirect_full"`: `DiffInd*DiffCol + GlossInd*GlossCol + TransInd*TransCol`
      - 3D-Aware decoupled `SlotRouter3D` + temporal slot-key EMA stabilization
      - `TemporalRadiosityCache` + `SparseDeltaBottleneck` (`K_upd=128` @ 256^2, `K_upd=72` @ 256x144)
      - `SoftPromptStyleAdapter` (S1 default + reserved S2 head + offline text bridge + TRT baking)
      - FP16-safe `FP32LayerNorm` + `HeadRMSNorm` + bounded attention biases
    """

    # Input / Output
    img_size: int = 256
    img_width: Optional[int] = None
    patch_size: int = 8
    in_channels: int = 14
    out_channels: int = 3
    target_mode: str = "indirect_full"

    # Stage 1 & 4 (Shallow Patch Encoder / Soft Ungroup Refine Decoder)
    d_shallow: int = 256
    shallow_depth: int = 3
    shallow_heads: int = 4
    refine_depth: int = 2
    window_size: int = 8

    # Stage 3 (Sparse-Delta Bottleneck Global Transformer)
    d_bottleneck: int = 512
    bottleneck_depth: int = 8
    delta_depth: int = 2
    bottleneck_heads: int = 8
    mlp_ratio: float = 4.0
    qk_norm: bool = True

    # Stage 2 (3D-Aware Decoupled SlotRouter + Temporal Cache)
    rho_target: float = 0.40
    k_upd_ratio: float = 0.314  # 0.314 * 408 -> 128; 0.314 * 232 -> 72 (8-aligned)
    age_max_frames: int = 3
    router_key_dim: int = 64
    slot_topk: int = 2
    router_tau: float = 0.2
    slot_ema_beta: float = 0.35

    # Soft Prompt Stylization (S1 default + S2 reserved)
    prompt_tokens: int = 8
    prompt_dim: int = 512
    enable_s2_head: bool = False

    # Precision / Decoder / Output Head
    fp16_safe: bool = True
    skip_init: float = 0.1
    softplus_beta: float = 5.0

    # Identifier
    name: str = "hit_v2_delta128"

    def __post_init__(self) -> None:
        if self.img_width is None:
            self.img_width = self.img_size
        if self.in_channels not in (10, 11, 14):
            raise ValueError(
                f"in_channels must be 10, 11, or 14, got {self.in_channels}"
            )
        if self.target_mode not in VALID_TARGET_MODES:
            raise ValueError(
                f"target_mode must be one of {VALID_TARGET_MODES}, got {self.target_mode!r}"
            )
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        if self.img_size % self.patch_size != 0 or self.img_width % self.patch_size != 0:
            raise ValueError(
                f"img_size ({self.img_size}) and img_width ({self.img_width}) must be "
                f"divisible by patch_size ({self.patch_size})"
            )
        if self.d_shallow % self.shallow_heads != 0:
            raise ValueError(
                f"d_shallow ({self.d_shallow}) must be divisible by shallow_heads ({self.shallow_heads})"
            )
        if self.d_bottleneck % self.bottleneck_heads != 0:
            raise ValueError(
                f"d_bottleneck ({self.d_bottleneck}) must be divisible by bottleneck_heads ({self.bottleneck_heads})"
            )
        if not (0.0 < self.rho_target <= 1.0):
            raise ValueError(f"rho_target must be in (0, 1], got {self.rho_target}")
        if not (0.0 < self.k_upd_ratio <= 1.0):
            raise ValueError(f"k_upd_ratio must be in (0, 1], got {self.k_upd_ratio}")
        if self.age_max_frames < 1:
            raise ValueError(f"age_max_frames must be >= 1, got {self.age_max_frames}")
        if not (1 <= self.delta_depth <= self.bottleneck_depth):
            raise ValueError(
                f"delta_depth ({self.delta_depth}) must be in [1, bottleneck_depth={self.bottleneck_depth}]"
            )
        if self.router_key_dim <= 0 or self.slot_topk <= 0:
            raise ValueError("router_key_dim and slot_topk must be positive")
        if self.prompt_tokens <= 0 or self.prompt_dim <= 0:
            raise ValueError("prompt_tokens and prompt_dim must be positive")

    @property
    def default_grid_size(self) -> tuple[int, int]:
        return (self.img_size // self.patch_size, (self.img_width or self.img_size) // self.patch_size)

    @property
    def num_patches(self) -> int:
        gh, gw = self.default_grid_size
        return gh * gw

    def calc_m_cap(self, n_tokens: Optional[int] = None) -> int:
        n = self.num_patches if n_tokens is None else n_tokens
        raw = int(round((self.rho_target * float(n)) / 8.0)) * 8
        return max(8, min(n, raw))

    def calc_k_upd(self, m_cap: Optional[int] = None) -> int:
        m = self.calc_m_cap() if m_cap is None else m_cap
        raw = int(round((self.k_upd_ratio * float(m)) / 8.0)) * 8
        return max(8, min(m, raw))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
            f.write("\n")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HiTNeuralGIV2Config":
        source = data.get("model", data) if isinstance(data.get("model"), Mapping) else data
        valid_names = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in source.items() if k in valid_names}
        return cls(**kwargs)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "HiTNeuralGIV2Config":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(raw)
