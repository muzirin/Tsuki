"""Pure-CNN ConvNeXt U-Net model package (arch/conv-unet track)."""

from .config import HiTNeuralGIConfig, VALID_ROUTER_INPUTS, VALID_ROUTER_TYPES
from .conv_unet import ConvNeXtBlock2d, ConvUNetGI
from .jbu import JointBilateralUpsampler

# Drop-in alias so shared train/eval scripts run directly with ConvUNetGI on this branch.
HiTNeuralGI = ConvUNetGI

__all__ = [
    "HiTNeuralGIConfig",
    "VALID_ROUTER_TYPES",
    "VALID_ROUTER_INPUTS",
    "ConvNeXtBlock2d",
    "ConvUNetGI",
    "HiTNeuralGI",
    "JointBilateralUpsampler",
]
