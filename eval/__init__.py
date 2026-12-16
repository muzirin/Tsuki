"""Evaluation and region-stratified diagnostic tools for HiT-NeuralGI (Stage 3/4)."""

from .eval_regions import compute_region_masks, evaluate_checkpoint

__all__ = ["compute_region_masks", "evaluate_checkpoint"]
