"""Evaluation metrics for image reconstruction and selection operators.

Provides:
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index Measure)
- NMSE (Normalised Mean Squared Error)
- Relative measurement residual ||K u - f||_2 / ||f||_2
- Total Variation norm TV(u)
- L2 norm ||u||_2
"""

from __future__ import annotations

import math
from typing import Union, Optional
import torch
import deepinv as dinv

from deep_nullspace.operators import TVOperator


def calculate_psnr(
    u: torch.Tensor,
    u_gt: torch.Tensor,
    max_val: float = 1.0,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR) in decibels (dB).

    Args:
        u: Reconstructed tensor of shape (B, C, H, W) or (C, H, W).
        u_gt: Ground truth tensor of same shape.
        max_val: Dynamic range of pixel values (default: 1.0).

    Returns:
        PSNR scalar in dB.
    """
    has_batch = (u.ndim == 4)
    if not has_batch:
        u = u.unsqueeze(0)
        u_gt = u_gt.unsqueeze(0)

    val = dinv.metric.cal_psnr(u, u_gt, max_pixel=max_val)
    return float(val.mean().item())


def calculate_ssim(
    u: torch.Tensor,
    u_gt: torch.Tensor,
) -> float:
    """Compute Structural Similarity Index (SSIM).

    Args:
        u: Reconstructed tensor of shape (B, C, H, W) or (C, H, W).
        u_gt: Ground truth tensor of same shape.

    Returns:
        SSIM scalar in [0, 1].
    """
    has_batch = (u.ndim == 4)
    if not has_batch:
        u = u.unsqueeze(0)
        u_gt = u_gt.unsqueeze(0)

    ssim_fn = dinv.metric.SSIM()
    val = ssim_fn(u, u_gt)
    return float(val.mean().item())


def calculate_nmse(
    u: torch.Tensor,
    u_gt: torch.Tensor,
) -> float:
    """Compute Normalised Mean Squared Error:

    NMSE = ||u - u_gt||_2^2 / ||u_gt||_2^2

    Args:
        u: Reconstructed tensor.
        u_gt: Ground truth reference tensor.

    Returns:
        NMSE scalar.
    """
    err_energy = torch.sum((u - u_gt) ** 2).item()
    gt_energy = torch.sum(u_gt ** 2).item() + 1e-12
    return err_energy / gt_energy


def calculate_relative_residual(
    Ku: torch.Tensor,
    f: torch.Tensor,
) -> float:
    """Compute relative measurement residual:

    r_meas = ||Ku - f||_2 / ||f||_2

    Args:
        Ku: Simulated measurement K(u).
        f: Target measurement.

    Returns:
        Relative residual scalar.
    """
    res = torch.norm(Ku - f).item()
    denom = torch.norm(f).item() + 1e-12
    return res / denom


def calculate_tv(
    u: torch.Tensor,
    tv_op: Optional[TVOperator] = None,
) -> float:
    """Compute isotropic total variation TV(u)."""
    if tv_op is None:
        tv_op = TVOperator()
    return float(tv_op.tv_norm(u))


def calculate_l2_norm(u: torch.Tensor) -> float:
    """Compute Euclidean L2 norm ||u||_2."""
    return float(torch.norm(u).item())
