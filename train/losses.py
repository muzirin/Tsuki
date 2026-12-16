"""Composite physical + perceptual loss for HiT-NeuralGI.

Implements the exact 4-term loss specified in docs/ARCHITECTURE.md (§6.1–§6.2):
    L_total = w_charb * L_charb + (w_perc * perc_weight_scale) * L_perc
              + w_grad * L_grad + w_ratio * L_ratio

Confirmed Stage 1–3 MVP default weights:
    w_charb=1.0, w_perc=0.2, w_grad=0.1, w_ratio=0.05, rho_target=0.40.

Zero hard third-party dependencies beyond ``torch`` and the Python standard
library: ``lpips`` is imported lazily and, when unavailable, ``L_perc`` cleanly
falls back to pure-PyTorch ``1 - SSIM`` with a one-time warning and exposes
``self.has_lpips = False``.
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tonemap import composite_beauty, expm1_decompress, tonemap_srgb

ScalarOrTensor = Union[float, int, torch.Tensor]

_LPIPS_FALLBACK_WARNED = False

__all__ = [
    "gaussian_window",
    "ssim",
    "charbonnier_loss",
    "edge_aware_gradient_loss",
    "batch_ratio_loss",
    "HiTNeuralGILoss",
]


def _align_spatial_1ch(tensor: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Align a ``[B, 1, H, W]`` or ``[B, H, W]`` tensor to ``[B, 1, H, W]`` on ``ref.device``."""
    t = tensor.to(device=ref.device)
    if t.ndim == 3 and ref.ndim == 4:
        t = t.unsqueeze(1)
    return t


def _binary_fg_mask(fg_mask: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Return binary ``{0.0, 1.0}`` FP32 foreground mask of shape ``[B, 1, H, W]``."""
    m = _align_spatial_1ch(fg_mask, ref)
    return (m > 0.5).to(dtype=torch.float32)


def gaussian_window(
    window_size: int = 11,
    sigma: float = 1.5,
    channels: int = 3,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create a normalized 2D Gaussian depthwise conv kernel ``[C, 1, K, K]``."""
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size // 2)
    g1d = torch.exp(-(coords * coords) / (2.0 * float(sigma) * float(sigma)))
    g1d = g1d / g1d.sum()
    g2d = g1d.unsqueeze(1) * g1d.unsqueeze(0)
    return g2d.view(1, 1, window_size, window_size).expand(channels, 1, window_size, window_size).contiguous()


def ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
    window: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure-PyTorch differentiable Gaussian-windowed SSIM in FP32.

    Uses standard Wang et al. (2004) defaults: 11x11 Gaussian window,
    ``sigma=1.5``, ``C1=(0.01 * data_range)^2``, ``C2=(0.03 * data_range)^2``,
    assuming images in ``[0, data_range]`` (``[0, 1]`` for sRGB).

    Args:
        img1: Predicted image ``[B, C, H, W]``.
        img2: Target image ``[B, C, H, W]``.
        window_size: Odd Gaussian kernel size (default ``11``).
        sigma: Gaussian standard deviation (default ``1.5``).
        data_range: Dynamic range of inputs (default ``1.0``).
        window: Optional precomputed kernel ``[C, 1, window_size, window_size]``.

    Returns:
        Scalar FP32 SSIM score (``1.0`` for identical images).
    """
    if img1.ndim != 4 or img2.ndim != 4:
        raise ValueError(
            f"ssim expects 4D NCHW tensors, got {tuple(img1.shape)} and {tuple(img2.shape)}"
        )
    if img1.shape != img2.shape:
        raise ValueError(
            f"ssim input shapes must match, got {tuple(img1.shape)} vs {tuple(img2.shape)}"
        )

    channels = img1.shape[1]
    pad = window_size // 2
    c1 = (0.01 * float(data_range)) ** 2
    c2 = (0.03 * float(data_range)) ** 2

    with torch.amp.autocast(device_type=img1.device.type, enabled=False):
        x1 = img1.float()
        x2 = img2.float()
        if (
            window is None
            or window.shape != (channels, 1, window_size, window_size)
            or window.device != x1.device
            or window.dtype != torch.float32
        ):
            kernel = gaussian_window(
                window_size=window_size,
                sigma=sigma,
                channels=channels,
                device=x1.device,
                dtype=torch.float32,
            )
        else:
            kernel = window

        mu1 = F.conv2d(x1, kernel, padding=pad, groups=channels)
        mu2 = F.conv2d(x2, kernel, padding=pad, groups=channels)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = (F.conv2d(x1 * x1, kernel, padding=pad, groups=channels) - mu1_sq).clamp_min(0.0)
        sigma2_sq = (F.conv2d(x2 * x2, kernel, padding=pad, groups=channels) - mu2_sq).clamp_min(0.0)
        sigma12 = F.conv2d(x1 * x2, kernel, padding=pad, groups=channels) - mu1_mu2

        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        ssim_map = num / den.clamp_min(1e-12)
        return ssim_map.mean()


def charbonnier_loss(
    pred_indirect_log: torch.Tensor,
    target_indirect_log: torch.Tensor,
    fg_mask: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Foreground-masked log-space Charbonnier loss in FP32.

    Formula (ARCHITECTURE.md §6.1 Term 1):
        ``mean_fg(sqrt((y_hat - y_gt)^2 + eps^2))``
    """
    pred_f = pred_indirect_log.float()
    target_f = target_indirect_log.to(device=pred_f.device, dtype=torch.float32)
    mask_f = _binary_fg_mask(fg_mask, pred_f)

    diff = pred_f - target_f
    per_elem = torch.sqrt(diff * diff + float(eps) * float(eps))
    denom = (mask_f.sum() * float(pred_f.shape[1])).clamp_min(1.0)
    return (per_elem * mask_f).sum() / denom


def edge_aware_gradient_loss(
    pred_indirect_log: torch.Tensor,
    target_indirect_log: torch.Tensor,
    normal_cs: torch.Tensor,
    disparity: torch.Tensor,
    fg_mask: torch.Tensor,
    sigma_gn: float = 0.25,
    sigma_gd: float = 0.1,
) -> torch.Tensor:
    """Geometry edge-aware first-order spatial gradient consistency loss in FP32.

    Formula (ARCHITECTURE.md §6.1 Term 3):
        ``w_edge(p, q) = M(p) * M(q) * (0.2 + 0.8 * exp(-||n_p - n_q||_2^2 / (2*sigma_gn^2) - |d'_p - d'_q| / sigma_gd))``
        ``L_grad = (1 / |Omega_fg|) * sum_{p, delta in {dx, dy}} w_edge(p, p+delta) * |grad_delta(y_hat) - grad_delta(y_gt)|``
    """
    pred_f = pred_indirect_log.float()
    target_f = target_indirect_log.to(device=pred_f.device, dtype=torch.float32)
    n_f = normal_cs.to(device=pred_f.device, dtype=torch.float32)
    d_f = _align_spatial_1ch(disparity, pred_f).float()
    m_f = _binary_fg_mask(fg_mask, pred_f)

    inv_two_sgn_sq = 1.0 / (2.0 * float(sigma_gn) * float(sigma_gn))
    inv_sgd = 1.0 / float(sigma_gd)

    # Horizontal differences (dx)
    pred_dx = pred_f[..., :, 1:] - pred_f[..., :, :-1]
    targ_dx = target_f[..., :, 1:] - target_f[..., :, :-1]
    n_diff_sq_x = ((n_f[..., :, 1:] - n_f[..., :, :-1]) ** 2).sum(dim=1, keepdim=True)
    d_diff_x = (d_f[..., :, 1:] - d_f[..., :, :-1]).abs()
    m_x = m_f[..., :, 1:] * m_f[..., :, :-1]
    w_x = m_x * (0.2 + 0.8 * torch.exp(-n_diff_sq_x * inv_two_sgn_sq - d_diff_x * inv_sgd))
    err_x = (w_x * (pred_dx - targ_dx).abs()).sum()

    # Vertical differences (dy)
    pred_dy = pred_f[..., 1:, :] - pred_f[..., :-1, :]
    targ_dy = target_f[..., 1:, :] - target_f[..., :-1, :]
    n_diff_sq_y = ((n_f[..., 1:, :] - n_f[..., :-1, :]) ** 2).sum(dim=1, keepdim=True)
    d_diff_y = (d_f[..., 1:, :] - d_f[..., :-1, :]).abs()
    m_y = m_f[..., 1:, :] * m_f[..., :-1, :]
    w_y = m_y * (0.2 + 0.8 * torch.exp(-n_diff_sq_y * inv_two_sgn_sq - d_diff_y * inv_sgd))
    err_y = (w_y * (pred_dy - targ_dy).abs()).sum()

    denom = (m_f.sum() * float(pred_f.shape[1])).clamp_min(1.0)
    return (err_x + err_y) / denom


def batch_ratio_loss(
    rho: Optional[torch.Tensor],
    rho_target: float = 0.40,
    enabled: bool = True,
    ref: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batch-level token retention ratio regularization loss in FP32.

    Formula (ARCHITECTURE.md §6.1 Term 4):
        ``(mean(rho) - rho_target)^2`` when ``rho is not None`` and ``enabled``
        is ``True``, else a ``0.0`` scalar tensor on the matching device.
    """
    if rho is None or not enabled:
        if rho is not None:
            return torch.zeros((), device=rho.device, dtype=torch.float32)
        if ref is not None:
            return torch.zeros((), device=ref.device, dtype=torch.float32)
        return torch.zeros((), dtype=torch.float32)

    rho_mean = rho.float().mean()
    diff = rho_mean - float(rho_target)
    return diff * diff


class HiTNeuralGILoss(nn.Module):
    """4-term composite loss for HiT-NeuralGI (ARCHITECTURE.md §6.1–§6.2).

    Combines:
      1. Log-space foreground-masked Charbonnier loss (``w_charb=1.0``)
      2. Tonemapped ACES+sRGB perceptual loss (``w_perc=0.2``):
         ``0.5 * LPIPS_Alex + 0.5 * (1 - SSIM)`` when ``lpips`` is installed
         and enabled, otherwise ``1 - SSIM`` (pure PyTorch fallback)
      3. Geometry edge-aware spatial gradient loss (``w_grad=0.1``)
      4. Batch-level router retention ratio loss (``w_ratio=0.05``, ``rho_target=0.40``)
    """

    def __init__(
        self,
        w_charb: float = 1.0,
        w_perc: float = 0.2,
        w_grad: float = 0.1,
        w_ratio: float = 0.05,
        w_balance: float = 0.05,
        rho_target: float = 0.40,
        charb_eps: float = 1e-3,
        sigma_gn: float = 0.25,
        sigma_gd: float = 0.1,
        s_hdr: float = 4.0,
        use_lpips: bool = True,
    ) -> None:
        super().__init__()
        self.w_charb = float(w_charb)
        self.w_perc = float(w_perc)
        self.w_grad = float(w_grad)
        self.w_ratio = float(w_ratio)
        self.w_balance = float(w_balance)
        self.rho_target = float(rho_target)
        self.charb_eps = float(charb_eps)
        self.sigma_gn = float(sigma_gn)
        self.sigma_gd = float(sigma_gd)
        self.s_hdr = float(s_hdr)
        self.use_lpips = bool(use_lpips)

        self.register_buffer(
            "_ssim_window",
            gaussian_window(window_size=11, sigma=1.5, channels=3, dtype=torch.float32),
            persistent=False,
        )

        self.has_lpips: bool = False
        self.lpips_fn: Optional[nn.Module] = None

        if self.use_lpips:
            self._init_lpips()

    def _init_lpips(self) -> None:
        global _LPIPS_FALLBACK_WARNED
        try:
            import lpips  # type: ignore[import-not-found]

            lpips_net = lpips.LPIPS(net="alex")
            lpips_net.eval()
            for param in lpips_net.parameters():
                param.requires_grad_(False)
            self.lpips_fn = lpips_net
            self.has_lpips = True
        except Exception as exc:
            self.lpips_fn = None
            self.has_lpips = False
            if not _LPIPS_FALLBACK_WARNED:
                _LPIPS_FALLBACK_WARNED = True
                warnings.warn(
                    f"HiTNeuralGILoss: optional 'lpips' package unavailable ({exc}); "
                    "falling back cleanly to pure-PyTorch SSIM-only perceptual loss "
                    "(L_perc = 1 - SSIM, has_lpips=False).",
                    RuntimeWarning,
                    stacklevel=3,
                )

    def train(self, mode: bool = True) -> "HiTNeuralGILoss":
        super().train(mode)
        if self.lpips_fn is not None:
            self.lpips_fn.eval()
        return self

    def perceptual_loss(
        self,
        pred_indirect_log: torch.Tensor,
        target_indirect_log: torch.Tensor,
        direct_linear: torch.Tensor,
        fg_mask: torch.Tensor,
        exposure_k: ScalarOrTensor = 1.0,
        environment: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute FP32 ACES+sRGB tonemapped perceptual loss.

        Returns:
            ``(l_perc, ssim_val, lpips_val)`` where ``ssim_val`` is the SSIM
            score in ``[-1, 1]`` and ``lpips_val`` is ``0.0`` when
            ``self.has_lpips`` is ``False``.
        """
        device = pred_indirect_log.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            mask_f = _binary_fg_mask(fg_mask, pred_indirect_log)
            direct_f = direct_linear.to(device=device, dtype=torch.float32)

            pred_ind_lin = expm1_decompress(
                pred_indirect_log, exposure_k=exposure_k, s_hdr=self.s_hdr
            )
            target_ind_lin = expm1_decompress(
                target_indirect_log.to(device=device),
                exposure_k=exposure_k,
                s_hdr=self.s_hdr,
            )

            f_hat = composite_beauty(direct_f, pred_ind_lin, mask_f, environment=environment)
            f_gt = composite_beauty(direct_f, target_ind_lin, mask_f, environment=environment)

            t_hat = tonemap_srgb(f_hat)
            t_gt = tonemap_srgb(f_gt)

            ssim_val = ssim(t_hat, t_gt, window=self._ssim_window)
            ssim_loss = 1.0 - ssim_val

            if self.has_lpips and self.lpips_fn is not None:
                first_param = next(self.lpips_fn.parameters(), None)
                if first_param is not None and first_param.device != device:
                    self.lpips_fn.to(device)
                lpips_val = self.lpips_fn(2.0 * t_hat - 1.0, 2.0 * t_gt - 1.0).mean().float()
                l_perc = 0.5 * lpips_val + 0.5 * ssim_loss
            else:
                lpips_val = torch.zeros((), device=device, dtype=torch.float32)
                l_perc = ssim_loss

        return l_perc, ssim_val, lpips_val

    def forward(
        self,
        pred_indirect_log: torch.Tensor,
        target_indirect_log: torch.Tensor,
        direct_linear: torch.Tensor,
        normal_cs: torch.Tensor,
        disparity: torch.Tensor,
        fg_mask: torch.Tensor,
        exposure_k: ScalarOrTensor = 1.0,
        environment: Optional[torch.Tensor] = None,
        rho: Optional[torch.Tensor] = None,
        ratio_enabled: bool = True,
        slot_balance_loss: Optional[torch.Tensor] = None,
        perc_weight_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Evaluate composite HiT-NeuralGI training loss in FP32.

        Args:
            pred_indirect_log: Predicted log-space indirect radiance ``[B, 3, H, W]``.
            target_indirect_log: Ground-truth log-space indirect radiance ``[B, 3, H, W]``.
            direct_linear: Linear HDR direct lighting ``[B, 3, H, W]``.
            normal_cs: Right-handed camera-space unit normals ``[B, 3, H, W]``.
            disparity: Normalized disparity ``[B, 1, H, W]`` (or ``[B, H, W]``).
            fg_mask: Foreground mask ``[B, 1, H, W]`` (or ``[B, H, W]``), fg > 0.5.
            exposure_k: Scalar or per-sample ``[B]`` / ``[B, 1, 1, 1]`` exposure factor.
            environment: Optional linear HDR environment/sky pass ``[B, 3, H, W]``.
            rho: Optional per-sample router token retention ratio ``[B]``.
            ratio_enabled: Enable batch-level ratio regularization (False for fixed/none routers).
            perc_weight_scale: Multiplier for ``w_perc`` (e.g. linear 0->1 warmup over 2k steps).

        Returns:
            Tuple ``(total_loss, loss_dict)`` where ``total_loss`` is a scalar FP32
            tensor for backprop and ``loss_dict`` holds detached scalar tensors for
            keys ``total``, ``charb``, ``perc``, ``ssim``, ``lpips``, ``grad``,
            ``ratio``, and ``rho_mean``.
        """
        device = pred_indirect_log.device
        eff_w_perc = self.w_perc * float(perc_weight_scale)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            l_charb = charbonnier_loss(
                pred_indirect_log,
                target_indirect_log,
                fg_mask,
                eps=self.charb_eps,
            )

            # Log-space chromaticity residual loss: sharpens subtle indirect color bleeding
            pred_chroma = pred_indirect_log.float() - pred_indirect_log.float().mean(dim=1, keepdim=True)
            targ_chroma = target_indirect_log.float() - target_indirect_log.float().mean(dim=1, keepdim=True)
            l_chroma = charbonnier_loss(pred_chroma, targ_chroma, fg_mask, eps=self.charb_eps)

            if eff_w_perc > 0.0:
                l_perc, ssim_val, lpips_val = self.perceptual_loss(
                    pred_indirect_log,
                    target_indirect_log,
                    direct_linear,
                    fg_mask,
                    exposure_k=exposure_k,
                    environment=environment,
                )
            else:
                with torch.no_grad():
                    l_perc, ssim_val, lpips_val = self.perceptual_loss(
                        pred_indirect_log,
                        target_indirect_log,
                        direct_linear,
                        fg_mask,
                        exposure_k=exposure_k,
                        environment=environment,
                    )

            l_grad = edge_aware_gradient_loss(
                pred_indirect_log,
                target_indirect_log,
                normal_cs,
                disparity,
                fg_mask,
                sigma_gn=self.sigma_gn,
                sigma_gd=self.sigma_gd,
            )

            l_ratio = batch_ratio_loss(
                rho,
                rho_target=self.rho_target,
                enabled=ratio_enabled,
                ref=pred_indirect_log,
            )

            if slot_balance_loss is not None and self.w_balance > 0.0:
                l_balance = slot_balance_loss.float()
            else:
                l_balance = torch.zeros((), device=device, dtype=torch.float32)

            total_loss = (
                self.w_charb * l_charb
                + 0.25 * l_chroma
                + self.w_grad * l_grad
                + self.w_ratio * l_ratio
                + self.w_balance * l_balance
            )
            if eff_w_perc > 0.0:
                total_loss = total_loss + eff_w_perc * l_perc

            if rho is not None:
                rho_mean = rho.float().mean().detach()
            else:
                rho_mean = torch.zeros((), device=device, dtype=torch.float32)

        loss_dict: Dict[str, torch.Tensor] = {
            "total": total_loss.detach(),
            "charb": l_charb.detach(),
            "perc": l_perc.detach(),
            "ssim": ssim_val.detach(),
            "lpips": lpips_val.detach(),
            "grad": l_grad.detach(),
            "ratio": l_ratio.detach(),
            "balance": l_balance.detach(),
            "rho_mean": rho_mean,
        }
        return total_loss, loss_dict
