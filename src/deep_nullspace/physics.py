r"""Downscaling linear forward physics wrapping deepinv.physics.Downsampling.

Provides:
- Forward operator K(u)
- Exact adjoint K^*(y)
- Moore-Penrose pseudoinverse K^\dagger(y)
- Exact orthogonal projection onto the affine feasible set F(f) = {u : K u = f}
- Spectral norm bound ||K||^2
- Adjoint and consistency verification
"""

from __future__ import annotations

from typing import Tuple, Union, Optional
import torch
import deepinv as dinv


class DownscalingPhysics:
    """Downscaling forward operator K wrapping deepinv.physics.Downsampling.

    Attributes:
        factor: Spatial downscaling factor s (e.g. 2, 4).
        img_size: High-resolution image size (C, H, W).
        filter: Downsampling filter ('none' / None for pure decimation,
                'bicubic', 'gaussian', 'bilinear', etc.).
        physics: Underlying deepinv.physics.Downsampling instance.
    """

    def __init__(
        self,
        img_size: Tuple[int, int, int] = (3, 128, 128),
        factor: int = 2,
        filter: Optional[str] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        """Initialise downscaling operator.

        Args:
            img_size: Image size as (C, H, W).
            factor: Integer downsampling factor (e.g. 2 or 4).
            filter: Downsampling filter type. Use None for exact grid decimation / subsampling.
            device: PyTorch device ('cpu', 'cuda', 'mps').
        """
        self.img_size = img_size
        self.factor = factor
        self.filter = filter
        self.device = torch.device(device) if isinstance(device, str) else device

        # Initialise deepinv physics operator
        self.physics = dinv.physics.Downsampling(
            img_size=img_size,
            factor=factor,
            filter=filter,
            device=self.device,
        )

        # Precompute or estimate ||K||^2
        if filter is None:
            # For pure subsampling with K K^* = I, ||K||^2 = 1.0 exactly
            self._norm_sq = 1.0
        else:
            dummy = torch.randn((1, *img_size), device=self.device)
            norm = self.physics.compute_norm(dummy, tol=1e-4).item()
            self._norm_sq = float(norm**2)

    @property
    def norm_sq(self) -> float:
        """Spectral norm ||K||^2."""
        return self._norm_sq

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        """Forward mapping f = K u."""
        return self.A(u)

    def A(self, u: torch.Tensor) -> torch.Tensor:
        """Forward linear downscaling operator K(u).

        Args:
            u: High-resolution image tensor of shape (B, C, H, W) or (C, H, W).

        Returns:
            f: Low-resolution measurement tensor of shape (B, C, H/s, W/s) or (C, H/s, W/s).
        """
        has_batch = (u.ndim == 4)
        if not has_batch:
            u = u.unsqueeze(0)

        f = self.physics.A(u)
        return f if has_batch else f.squeeze(0)

    def A_adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Hilbert-space adjoint operator K^*(y).

        Args:
            y: Measurement tensor of shape (B, C, H/s, W/s) or (C, H/s, W/s).

        Returns:
            u_adj: Adjoint back-projection of shape (B, C, H, W) or (C, H, W).
        """
        has_batch = (y.ndim == 4)
        if not has_batch:
            y = y.unsqueeze(0)

        u_adj = self.physics.A_adjoint(y)
        return u_adj if has_batch else u_adj.squeeze(0)

    def A_dagger(self, y: torch.Tensor) -> torch.Tensor:
        r"""Moore-Penrose pseudoinverse K^\dagger(y).

        Computes the minimal-norm feasible solution:
            u^\dagger = argmin_u { 1/2 ||u||_2^2  subject to  K u = y }

        For pure decimation (filter=None), K K^* = I, so K^\dagger = K^* (zero-filling).
        For filtered downsampling, solves (K K^*)^(-1) via conjugate gradient / least-squares.

        Args:
            y: Measurement tensor of shape (B, C, H/s, W/s) or (C, H/s, W/s).

        Returns:
            u_dag: Pseudoinverse reconstruction of shape (B, C, H, W) or (C, H, W).
        """
        has_batch = (y.ndim == 4)
        if not has_batch:
            y = y.unsqueeze(0)

        if self.filter is None:
            # Exact closed-form Moore-Penrose inverse for orthonormal rows
            u_dag = self.physics.A_adjoint(y)
        else:
            u_dag = self.physics.A_dagger(y)

        return u_dag if has_batch else u_dag.squeeze(0)

    def project_feasible(self, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        r"""Orthogonal projection onto the affine feasible set F(f) = {v : K v = f}:

        Pi_{F(f)}(u) = u - K^\dagger (K u - f)

        Args:
            u: Candidate image tensor of shape (B, C, H, W) or (C, H, W).
            f: Target measurement tensor of shape (B, C, H/s, W/s) or (C, H/s, W/s).

        Returns:
            u_proj: Feasible image strictly satisfying K u_proj = f.
        """
        has_batch = (u.ndim == 4)
        if not has_batch:
            u = u.unsqueeze(0)
            f = f.unsqueeze(0)

        residual = self.A(u) - f
        u_proj = u - self.A_dagger(residual)

        return u_proj if has_batch else u_proj.squeeze(0)

    def verify_adjointness(
        self,
        batch_size: int = 2,
        device: Optional[Union[str, torch.device]] = None,
    ) -> float:
        """Verify numerically that <K u, y> == <u, K^* y>.

        Returns:
            Relative duality discrepancy.
        """
        dev = self.device if device is None else torch.device(device)
        u = torch.randn((batch_size, *self.img_size), device=dev)
        Ku = self.A(u)
        y = torch.randn_like(Ku)

        Kstar_y = self.A_adjoint(y)

        inner1 = torch.sum(Ku.detach().cpu().double() * y.detach().cpu().double()).item()
        inner2 = torch.sum(u.detach().cpu().double() * Kstar_y.detach().cpu().double()).item()

        denom = max(abs(inner1), abs(inner2), 1e-12)
        return abs(inner1 - inner2) / denom
