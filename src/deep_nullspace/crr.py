r"""Pretrained Convex & Weakly-Convex Ridge Regularizers (CRR-NN / WCRR-NN).

Self-contained PyTorch implementation matching the official EPFL Biomedical Imaging Group
models from:
- Goujon et al., "A Neural-Network-Based Convex Regularizer for Inverse Problems",
  IEEE TCI 2023 (CRR-CNN, rho_wcvx = 0).
- Goujon et al., "Learning Weakly Convex Regularizers for Convergent Image-Reconstruction
  Algorithms", SIAM J. Imaging Sci. 2024 (WCRR-CNN, rho_wcvx = 1).

Official 174 KB pretrained checkpoints are auto-downloaded once and cached in
``~/.cache/deep_nullspace/crr/``.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

CRR_WEIGHT_URLS: Dict[str, str] = {
    "crr": "https://raw.githubusercontent.com/axgoujon/weakly_convex_ridge_regularizer/main/trained_models/CRR-CNN/checkpoints/checkpoint_6000.pth",
    "wcrr": "https://raw.githubusercontent.com/axgoujon/weakly_convex_ridge_regularizer/main/trained_models/WCRR-CNN/checkpoints/checkpoint_6000.pth",
}


class _LinearSpline(nn.Module):
    """Piecewise-linear 1D B-spline with optional slope bounds, clamping, and antisymmetry."""

    def __init__(
        self,
        num_activations: int,
        num_knots: int,
        x_min: float,
        x_max: float,
        slope_min: Optional[float] = None,
        slope_max: Optional[float] = None,
        antisymmetric: bool = False,
        clamp: bool = True,
    ) -> None:
        super().__init__()
        self.num_activations = int(num_activations)
        self.num_knots = int(num_knots)
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.step_size = (self.x_max - self.x_min) / (self.num_knots - 1)
        self.slope_min = slope_min
        self.slope_max = slope_max
        self.antisymmetric = antisymmetric
        self.clamp = clamp
        self.no_constraints = (
            slope_min is None and slope_max is None and (not antisymmetric) and (not clamp)
        )
        self.coefficients = nn.Parameter(torch.zeros(self.num_activations, self.num_knots))
        self.register_buffer(
            "zero_knot_indexes",
            torch.arange(0, self.num_activations, dtype=torch.long) * self.num_knots,
        )
        self._proj_cache: Optional[torch.Tensor] = None

    def projected_coefficients(self) -> torch.Tensor:
        if self._proj_cache is not None:
            return self._proj_cache
        cs = self.coefficients
        if self.no_constraints:
            return cs
        slopes = (cs[:, 1:] - cs[:, :-1]) / self.step_size
        if self.slope_min is not None or self.slope_max is not None:
            slopes = torch.clamp(slopes, self.slope_min, self.slope_max)
        if self.clamp:
            slopes = slopes.clone()
            slopes[:, 0] = 0.0
            slopes[:, -1] = 0.0
        new_cs = torch.zeros_like(cs)
        new_cs[:, 1:] = torch.cumsum(slopes, dim=1) * self.step_size
        if not self.antisymmetric:
            new_cs = new_cs + new_cs.mean(dim=1, keepdim=True)
        else:
            new_cs = 0.5 * (new_cs - torch.flip(new_cs, dims=(1,)))
        return new_cs

    def cache_projected(self) -> None:
        self._proj_cache = self.projected_coefficients().detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_shape = x.shape
        in_channels = in_shape[1]
        x = x.view(in_shape[0], self.num_activations, in_channels // self.num_activations, *in_shape[2:])
        x_clamped = x.clamp(min=self.x_min, max=self.x_max - self.step_size)
        floored = torch.floor((x_clamped - self.x_min) / self.step_size)
        fracs = (x - self.x_min) / self.step_size - floored
        idx = self.zero_knot_indexes.view(1, -1, 1, 1, 1) + floored.long()
        coeff_flat = self.projected_coefficients().reshape(-1)
        out = coeff_flat[idx + 1] * fracs + coeff_flat[idx] * (1.0 - fracs)
        return out.view(in_shape)


class _MultiConv2d(nn.Module):
    """Cascaded zero-mean 2D convolutions normalised to unit spectral norm."""

    def __init__(
        self,
        num_channels: Sequence[int] = (1, 4, 8, 60),
        size_kernels: Sequence[int] = (5, 5, 5),
    ) -> None:
        super().__init__()
        self.num_channels = list(num_channels)
        self.size_kernels = list(size_kernels)
        self.conv_layers = nn.ModuleList([
            nn.Conv2d(num_channels[i], num_channels[i + 1], size_kernels[i], padding=size_kernels[i] // 2, bias=False)
            for i in range(len(size_kernels))
        ])
        self.register_buffer("L", torch.tensor([1.0], dtype=torch.float32))

    def _effective_weight(self, idx: int) -> torch.Tensor:
        w = self.conv_layers[idx].weight
        if idx == 0:
            return w - w.mean(dim=(1, 2, 3), keepdim=True)
        return w

    def convolution(self, x: torch.Tensor) -> torch.Tensor:
        x = x / self.L.sqrt()
        for idx, conv in enumerate(self.conv_layers):
            x = F.conv2d(x, self._effective_weight(idx), bias=None, padding=conv.padding)
        return x

    def transpose(self, x: torch.Tensor) -> torch.Tensor:
        x = x / self.L.sqrt()
        for idx in range(len(self.conv_layers) - 1, -1, -1):
            conv = self.conv_layers[idx]
            x = F.conv_transpose2d(x, self._effective_weight(idx), bias=None, padding=conv.padding)
        return x

    @torch.no_grad()
    def update_spectral_norm(self, n_steps: int = 200, size: int = 40) -> float:
        dev = self.conv_layers[0].weight.device
        self.L.fill_(1.0)
        gen = torch.Generator(device="cpu").manual_seed(0)
        u = torch.randn((1, 1, size, size), generator=gen).to(dev)
        u = u / u.norm().clamp_min(1e-12)
        for _ in range(n_steps):
            v = self.transpose(self.convolution(u))
            u = v / v.norm().clamp_min(1e-12)
        sn = self.transpose(self.convolution(u)).norm().clamp_min(1e-12)
        self.L.fill_(sn.item())
        return float(sn.item())


class RidgeRegularizer(nn.Module):
    """Pretrained Convex (CRR-CNN, rho=0) or Weakly-Convex (WCRR-CNN, rho=1) Ridge Regularizer."""

    def __init__(self, rho_wcvx: float = 1.0, sigma: float = 5.0) -> None:
        super().__init__()
        self.rho_wcvx = float(rho_wcvx)
        self.sigma = float(sigma)
        self.num_channels = 60
        self.conv_layer = _MultiConv2d(num_channels=(1, 4, 8, 60), size_kernels=(5, 5, 5))
        self.activation_cvx = _LinearSpline(
            num_activations=1, num_knots=101, x_min=-0.1, x_max=0.1,
            slope_min=0.0, slope_max=1.0, antisymmetric=True, clamp=True,
        )
        self.activation_ccv = _LinearSpline(
            num_activations=1, num_knots=101, x_min=-0.1, x_max=0.1,
            slope_min=0.0, slope_max=1.0, antisymmetric=True, clamp=True,
        )
        self.spline_scaling = _LinearSpline(
            num_activations=60, num_knots=11, x_min=0.0, x_max=30.0,
            slope_min=None, slope_max=None, antisymmetric=False, clamp=False,
        )
        self.mu_ = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))
        self._cached_scaling: Optional[torch.Tensor] = None

    @property
    def mu(self) -> float:
        return float(self.mu_.exp().item())

    @property
    def lipschitz_grad(self) -> float:
        """Upper bound on the Lipschitz constant of grad R(x)."""
        return max(self.mu, self.rho_wcvx)

    def _get_scaling(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self._cached_scaling is not None and self._cached_scaling.device == device and self._cached_scaling.dtype == dtype:
            return self._cached_scaling
        sig = torch.full((1, self.num_channels, 1, 1), self.sigma, device=device, dtype=dtype)
        scaling = torch.exp(self.spline_scaling(sig)) / (self.sigma + 1e-5)
        self._cached_scaling = scaling.detach()
        return self._cached_scaling

    @torch.no_grad()
    def grad(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate grad R(x) on (B, C, H, W) images scaled to [0, 1]."""
        b, c, h, w = x.shape
        x_gray = x.reshape(b * c, 1, h, w)
        scaling = self._get_scaling(x.device, x.dtype)
        wx = self.conv_layer.convolution(x_gray)
        s_wx = wx * scaling
        mu = self.mu_.exp()
        act = (mu * self.activation_cvx(s_wx) - self.rho_wcvx * self.activation_ccv(s_wx)) / scaling
        g = self.conv_layer.transpose(act)
        return g.reshape(b, c, h, w)


_MODEL_CACHE: Dict[Tuple[str, float, str], RidgeRegularizer] = {}


def load_pretrained_ridge_regularizer(
    variant: str = "wcrr",
    sigma: float = 5.0,
    device: Union[str, torch.device] = "cpu",
    cache_dir: Optional[Union[str, Path]] = None,
) -> RidgeRegularizer:
    """Download (if needed) and load the official pretrained CRR-CNN or WCRR-CNN regularizer."""
    variant = variant.lower()
    if variant not in CRR_WEIGHT_URLS:
        raise ValueError(f"variant must be one of {tuple(CRR_WEIGHT_URLS)}, got {variant!r}.")
    dev = torch.device(device)
    key = (variant, float(sigma), str(dev))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    cdir = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache/deep_nullspace/crr"
    cdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cdir / f"{variant.upper()}-CNN_checkpoint_6000.pth"
    if not ckpt_path.is_file():
        tmp = ckpt_path.with_suffix(".part")
        urllib.request.urlretrieve(CRR_WEIGHT_URLS[variant], tmp)
        tmp.replace(ckpt_path)

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    # Map official ZeroMean parametrization key onto conv_layers.0.weight
    mapped = {
        k.replace("conv_layers.0.parametrizations.weight.original", "conv_layers.0.weight"): v
        for k, v in sd.items()
    }
    rho = 0.0 if variant == "crr" else 1.0
    reg = RidgeRegularizer(rho_wcvx=rho, sigma=sigma)
    reg.load_state_dict(mapped, strict=False)
    reg.eval().to(dev)
    for p in reg.parameters():
        p.requires_grad_(False)
    reg.activation_cvx.cache_projected()
    reg.activation_ccv.cache_projected()
    reg.spline_scaling.cache_projected()
    reg.conv_layer.update_spectral_norm()
    _MODEL_CACHE[key] = reg
    return reg
