"""HiT-NeuralGI model package (Stage 1-4)."""

from .bottleneck import BottleneckTransformer, GlobalTransformerBlock
from .config import HiTNeuralGIConfig, VALID_ROUTER_INPUTS, VALID_ROUTER_TYPES
from .decoder import SoftUngroupDecoder
from .encoder import (
    DWConvFFN,
    HeadRMSNorm,
    LocalTransformerBlock,
    LocalWindowAttention,
    ShallowPatchEncoder,
    build_2d_sincos_pos_embed,
    build_normalized_grid_coords,
)
from .hit_neuralgi import HiTNeuralGI
from .jbu import JointBilateralUpsampler
from .router import BipartiteSoftRouter, FixedCapacitySlotRouter, LocalBipartiteFastRouter

__all__ = [
    "HiTNeuralGIConfig",
    "VALID_ROUTER_TYPES",
    "VALID_ROUTER_INPUTS",
    "HeadRMSNorm",
    "build_2d_sincos_pos_embed",
    "build_normalized_grid_coords",
    "LocalWindowAttention",
    "DWConvFFN",
    "LocalTransformerBlock",
    "ShallowPatchEncoder",
    "BipartiteSoftRouter",
    "FixedCapacitySlotRouter",
    "LocalBipartiteFastRouter",
    "GlobalTransformerBlock",
    "BottleneckTransformer",
    "SoftUngroupDecoder",
    "JointBilateralUpsampler",
    "HiTNeuralGI",
]
