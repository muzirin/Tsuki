"""HiT-NeuralGI v2 package: Temporal Cache + Sparse Delta + Soft Prompt Stylization."""

from .bottleneck_sparse import SparseDeltaBottleneck, SparseDeltaTransformerBlock
from .config import HiTNeuralGIV2Config
from .decoder_v2 import HighFreqDetailExpertV2, SoftUngroupDecoderV2
from .hierarchical_jbu import HierarchicalJBU
from .hit_neuralgi_v2 import HiTNeuralGIV2
from .layers import FP32LayerNorm, SafeLocalTransformerBlock, ZeroInitFiLM2d
from .router_3d import ShallowPatchEncoderV2, SlotRouter3D
from .style_prompt import OfflineTextPromptBridge, SoftPromptStyleAdapter, StylePromptBank
from .temporal_cache import (
    TemporalBlendGate,
    TemporalCacheState,
    compute_physics_dirty_score,
    compute_rigid_motion_uv,
    warp_feature_map,
    warp_packed_history,
)

__all__ = [
    "FP32LayerNorm",
    "HiTNeuralGIV2",
    "HiTNeuralGIV2Config",
    "HierarchicalJBU",
    "HighFreqDetailExpertV2",
    "OfflineTextPromptBridge",
    "SafeLocalTransformerBlock",
    "ShallowPatchEncoderV2",
    "SlotRouter3D",
    "SoftPromptStyleAdapter",
    "SoftUngroupDecoderV2",
    "SparseDeltaBottleneck",
    "SparseDeltaTransformerBlock",
    "StylePromptBank",
    "TemporalBlendGate",
    "TemporalCacheState",
    "ZeroInitFiLM2d",
    "compute_physics_dirty_score",
    "compute_rigid_motion_uv",
    "warp_feature_map",
    "warp_packed_history",
]
