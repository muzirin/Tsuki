"""Configuration dataclass for HiT-NeuralGI (Stage 1-4)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Union

VALID_ROUTER_TYPES = ("bipartite_adaptive", "bipartite_strict", "bipartite_local", "slot", "none", "conv_unet")
VALID_ROUTER_INPUTS = ("full", "direct_only", "full_decoupled")


@dataclass
class HiTNeuralGIConfig:
    """Authoritative model configuration matching docs/ARCHITECTURE.md.

    MVP `[Confirmed Default]` values:
      - img_size=256, patch_size=8 (N=1024; also supports p=16 or 512/p=16)
      - in_channels=10 (use_roughness=False; ch 10 roughness -> 11 ch)
      - out_channels=3 (log-space indirect diffuse radiance residual)
      - d_shallow=256 (3 local blocks, 4 heads), d_bottleneck=512 (8 blocks, 8 heads)
      - refine_depth=2 (local refine blocks at d_shallow=256)
      - router_type="bipartite_adaptive" (Mode A, rho_target=0.40, m_cap_ratio=0.50)
    """

    # Input / Output
    img_size: int = 256
    patch_size: int = 8
    in_channels: int = 10
    use_roughness: bool = False
    out_channels: int = 3

    # Stage 1 & 4 (Shallow Patch Encoder / Soft Ungroup Refine Decoder)
    d_shallow: int = 256
    shallow_depth: int = 3
    shallow_heads: int = 4
    refine_depth: int = 2
    window_size: int = 8

    # Stage 3 (Bottleneck Global Transformer - HiT-Small ~30.1M)
    d_bottleneck: int = 512
    bottleneck_depth: int = 8
    bottleneck_heads: int = 8
    mlp_ratio: float = 4.0
    qk_norm: bool = True

    # Stage 2 (Geometry-Guided Parallel Router)
    router_type: str = "bipartite_adaptive"
    router_input: str = "full"
    rho_target: float = 0.40
    m_cap_ratio: float = 0.50
    router_key_dim: int = 64
    router_topk: int = 4
    slot_topk: int = 2
    router_tau: float = 0.2

    # Decoder & output head
    skip_init: float = 0.1
    softplus_beta: float = 5.0

    # Optional identifier
    name: str = "hit_small_256"

    def __post_init__(self) -> None:
        # Synchronize use_roughness <-> in_channels (10-ch default vs 11-ch with roughness)
        if self.use_roughness and self.in_channels == 10:
            self.in_channels = 11
        elif not self.use_roughness and self.in_channels == 11:
            self.use_roughness = True

        if self.in_channels not in (10, 11):
            raise ValueError(
                f"in_channels must be 10 (default) or 11 (use_roughness=True), got {self.in_channels}"
            )
        if self.use_roughness and self.in_channels != 11:
            raise ValueError(
                f"use_roughness=True requires in_channels=11, got {self.in_channels}"
            )
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        if self.img_size % self.patch_size != 0:
            raise ValueError(
                f"img_size ({self.img_size}) must be divisible by patch_size ({self.patch_size})"
            )
        if self.d_shallow % self.shallow_heads != 0:
            raise ValueError(
                f"d_shallow ({self.d_shallow}) must be divisible by shallow_heads ({self.shallow_heads})"
            )
        if self.d_bottleneck % self.bottleneck_heads != 0:
            raise ValueError(
                f"d_bottleneck ({self.d_bottleneck}) must be divisible by bottleneck_heads ({self.bottleneck_heads})"
            )
        if self.router_type not in VALID_ROUTER_TYPES:
            raise ValueError(
                f"router_type must be one of {VALID_ROUTER_TYPES}, got {self.router_type!r}"
            )
        if self.router_input not in VALID_ROUTER_INPUTS:
            raise ValueError(
                f"router_input must be one of {VALID_ROUTER_INPUTS}, got {self.router_input!r}"
            )
        if not (0.0 < self.rho_target <= 1.0):
            raise ValueError(f"rho_target must be in (0, 1], got {self.rho_target}")
        if not (0.0 < self.m_cap_ratio <= 1.0):
            raise ValueError(f"m_cap_ratio must be in (0, 1], got {self.m_cap_ratio}")
        if self.router_key_dim <= 0:
            raise ValueError(f"router_key_dim must be positive, got {self.router_key_dim}")
        if self.slot_topk <= 0:
            raise ValueError(f"slot_topk must be positive, got {self.slot_topk}")

    @property
    def default_grid_size(self) -> tuple[int, int]:
        g = self.img_size // self.patch_size
        return (g, g)

    @property
    def num_patches(self) -> int:
        gh, gw = self.default_grid_size
        return gh * gw

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
            f.write("\n")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HiTNeuralGIConfig":
        # Allow either flat config dict or nested {"model": {...}} experiment config
        source = data.get("model", data) if isinstance(data.get("model"), Mapping) else data
        valid_names = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in source.items() if k in valid_names}
        return cls(**kwargs)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "HiTNeuralGIConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(raw)
