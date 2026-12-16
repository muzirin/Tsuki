"""Differentiable HDR compression, exposure normalization, tone mapping, and
beauty composition utilities for HiT-NeuralGI.

Implements the exact physical formulas specified in:
- docs/ARCHITECTURE.md (§2.3, §5.1)
- docs/DATA_SPEC.md (§2.2, §3.1, §3.3)

All operations are pure PyTorch (zero third-party dependencies beyond ``torch``),
differentiable, and numerically safe under BF16/FP16 AMP (sensitive exponentials
and tone-mapping curves always execute in FP32).
"""

from __future__ import annotations

from typing import Optional, Union

import torch

ScalarOrTensor = Union[float, int, torch.Tensor]

__all__ = [
    "log1p_compress",
    "expm1_decompress",
    "rec709_luminance",
    "compute_exposure_k",
    "aces_tonemap",
    "linear_to_srgb",
    "tonemap_srgb",
    "composite_beauty",
]


def _prepare_exposure_k(
    exposure_k: ScalarOrTensor,
    ref: torch.Tensor,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Convert scalar / [B] / [B,1] / [B,1,1,1] exposure factor to a broadcastable tensor."""
    target_dtype = ref.dtype if dtype is None else dtype
    if not isinstance(exposure_k, torch.Tensor):
        return torch.tensor(float(exposure_k), device=ref.device, dtype=target_dtype)
    k = exposure_k.to(device=ref.device, dtype=target_dtype)
    if k.ndim == 1 and ref.ndim >= 2 and k.shape[0] == ref.shape[0]:
        k = k.view(ref.shape[0], *([1] * (ref.ndim - 1)))
    elif k.ndim == 2 and ref.ndim == 4 and k.shape[0] == ref.shape[0] and k.shape[1] == 1:
        k = k.view(ref.shape[0], 1, 1, 1)
    return k


def _prepare_mask(
    fg_mask: torch.Tensor,
    ref: torch.Tensor,
    binary: bool = False,
) -> torch.Tensor:
    """Align foreground mask to [B, 1, H, W] fp32 on ``ref.device``."""
    m = fg_mask.to(device=ref.device)
    if m.ndim == 3 and ref.ndim == 4:
        m = m.unsqueeze(1)
    if binary:
        return (m > 0.5).to(dtype=torch.float32)
    return m.to(dtype=torch.float32).clamp(0.0, 1.0)


def log1p_compress(
    x: torch.Tensor,
    exposure_k: ScalarOrTensor = 1.0,
    s_hdr: float = 4.0,
) -> torch.Tensor:
    """Compress linear HDR radiance to normalized log1p space.

    Formula (DATA_SPEC.md §3.3, ARCHITECTURE.md §2.3):
        ``y = log1p(k * max(x, 0)) / s_hdr``

    Computes internally in FP32 to avoid FP16 multiplication overflow on bright
    emitters, returning ``x.dtype`` when ``x`` is floating-point (or FP32).
    Supports scalar, ``[B]``, ``[B, 1]``, or ``[B, 1, 1, 1]`` ``exposure_k``.
    """
    out_dtype = x.dtype if x.is_floating_point() else torch.float32
    k = _prepare_exposure_k(exposure_k, x, dtype=torch.float32).clamp_min(1e-8)
    x_pos = x.float().clamp_min(0.0)
    y = torch.log1p(k * x_pos) / float(s_hdr)
    return y.to(dtype=out_dtype)


def expm1_decompress(
    y: torch.Tensor,
    exposure_k: ScalarOrTensor = 1.0,
    s_hdr: float = 4.0,
    clamp_max: float = 11.0,
) -> torch.Tensor:
    """Inverse of :func:`log1p_compress`, always executed and returned in FP32.

    Formula (DATA_SPEC.md §3.3, ARCHITECTURE.md §2.3 & §5.1):
        ``x = expm1(clamp(s_hdr * y_fp32, 0.0, clamp_max)) / k_fp32``

    Clamping the exponent to ``clamp_max = 11.0`` caps ``expm1(11.0) ≈ 59873``
    so intermediate activations and gradients never overflow under FP16/BF16 AMP.
    """
    k = _prepare_exposure_k(exposure_k, y, dtype=torch.float32).clamp_min(1e-8)
    scaled = (y.float() * float(s_hdr)).clamp(0.0, float(clamp_max))
    return torch.expm1(scaled) / k


def rec709_luminance(rgb: torch.Tensor) -> torch.Tensor:
    """Compute linear Rec.709 luminance ``0.2126*R + 0.7152*G + 0.0722*B``.

    Expects channel dimension of size 3 at ``dim=-3`` (e.g. ``[B, 3, H, W]`` or
    ``[3, H, W]``) and preserves that dimension with size 1.
    """
    if rgb.ndim < 3 or rgb.shape[-3] != 3:
        raise ValueError(
            f"Expected rgb tensor with 3 channels at dim -3, got shape {tuple(rgb.shape)}"
        )
    r = rgb.narrow(-3, 0, 1)
    g = rgb.narrow(-3, 1, 1)
    b = rgb.narrow(-3, 2, 1)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def compute_exposure_k(
    direct_linear: torch.Tensor,
    fg_mask: Optional[torch.Tensor] = None,
    target_gray: float = 0.18,
    k_min: float = 0.1,
    k_max: float = 10.0,
) -> torch.Tensor:
    """Compute per-sample auto-exposure scalar ``k`` from foreground direct lighting.

    Formula (DATA_SPEC.md §3.3, ARCHITECTURE.md §2.3):
        - ``L_ref = mean(clip(Lum(direct[fg]), 0, p99(Lum(direct[fg]))))``
        - ``k = clamp(target_gray / (L_ref + 1e-3), k_min, k_max)``

    Uses upper-clipped mean rather than median so indoor scenes with >50%
    shadowed foreground do not collapse ``L_ref`` to 0 while bright emitters
    above p99 do not dominate exposure.

    Args:
        direct_linear: Linear HDR direct lighting ``[B, 3, H, W]``.
        fg_mask: Foreground mask ``[B, 1, H, W]`` or ``[B, H, W]`` (foreground
            defined as ``fg_mask > 0.5``). If ``None``, all pixels are foreground.
        target_gray: Mid-gray target luminance (default ``0.18``).
        k_min: Minimum exposure multiplier (default ``0.1``).
        k_max: Maximum exposure multiplier (default ``10.0``).

    Returns:
        FP32 tensor of shape ``[B, 1, 1, 1]``. Samples with an empty foreground
        mask safely return ``1.0``.
    """
    if direct_linear.ndim != 4 or direct_linear.shape[1] != 3:
        raise ValueError(
            f"Expected direct_linear shape [B, 3, H, W], got {tuple(direct_linear.shape)}"
        )
    lum = rec709_luminance(direct_linear.float().clamp_min(0.0))  # [B, 1, H, W]
    batch_size = lum.shape[0]

    if fg_mask is None:
        mask_bool = torch.ones_like(lum, dtype=torch.bool)
    else:
        m = fg_mask.to(device=lum.device)
        if m.ndim == 3:
            m = m.unsqueeze(1)
        if m.shape[0] != batch_size or m.shape[-2:] != lum.shape[-2:]:
            raise ValueError(
                f"fg_mask shape {tuple(fg_mask.shape)} incompatible with "
                f"direct_linear shape {tuple(direct_linear.shape)}"
            )
        mask_bool = m > 0.5

    one = torch.tensor(1.0, device=lum.device, dtype=torch.float32)
    ks = []
    for b in range(batch_size):
        fg_lum = lum[b][mask_bool[b]]
        if fg_lum.numel() == 0:
            ks.append(one)
        else:
            p99 = torch.quantile(fg_lum, 0.99)
            l_ref = torch.minimum(fg_lum.clamp_min(0.0), p99).mean()
            k_b = (float(target_gray) / (l_ref + 1e-3)).clamp(float(k_min), float(k_max))
            ks.append(k_b)

    return torch.stack(ks, dim=0).view(batch_size, 1, 1, 1)


def aces_tonemap(x: torch.Tensor) -> torch.Tensor:
    """Differentiable Narkowicz (2015) ACES filmic tone mapping in FP32 -> ``[0, 1]``.

    Formula (ARCHITECTURE.md §5.1, DATA_SPEC.md §3.3):
        ``x = max(x, 0)``
        ``ACES(x) = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)``
    """
    x_f = x.float().clamp_min(0.0)
    num = x_f * (2.51 * x_f + 0.03)
    den = x_f * (2.43 * x_f + 0.59) + 0.14
    return (num / den).clamp(0.0, 1.0)


def linear_to_srgb(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable IEC 61966-2-1 linear-to-sRGB OETF in FP32 -> ``[0, 1]``.

    Clamps the power-branch base at ``eps`` before raising to ``1/2.4`` so
    ``torch.where`` backward never encounters ``0 * inf = NaN`` at ``x = 0``.
    """
    x_f = x.float().clamp(0.0, 1.0)
    linear_part = 12.92 * x_f
    gamma_part = 1.055 * torch.pow(x_f.clamp_min(float(eps)), 1.0 / 2.4) - 0.055
    return torch.where(x_f <= 0.0031308, linear_part, gamma_part).clamp(0.0, 1.0)


def tonemap_srgb(x: torch.Tensor) -> torch.Tensor:
    """Apply Narkowicz 2015 ACES tone mapping followed by IEC sRGB OETF in FP32."""
    return linear_to_srgb(aces_tonemap(x))


def composite_beauty(
    direct_linear: torch.Tensor,
    indirect_linear: torch.Tensor,
    fg_mask: torch.Tensor,
    environment: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compose linear HDR beauty frame in FP32.

    Formula (ARCHITECTURE.md §5.1 & §6.1, DATA_SPEC.md §2.2):
        ``F = direct_linear + fg_mask * indirect_linear (+ environment)``

    Explicitly gates ``indirect_linear`` with ``fg_mask`` so background/sky
    pixels receive zero indirect radiance.
    """
    mask_f = _prepare_mask(fg_mask, direct_linear, binary=False)
    beauty = direct_linear.float() + mask_f * indirect_linear.float()
    if environment is not None:
        beauty = beauty + environment.to(device=direct_linear.device, dtype=torch.float32)
    return beauty
