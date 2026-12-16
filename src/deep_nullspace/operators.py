"""Discrete spatial operators for Total Variation (TV) regularisation.

Implements:
- Forward-difference discrete spatial gradient D with Neumann boundary conditions.
- Exact Hilbert-space adjoint divergence D^* satisfying <D u, z> = <u, D^* z>.
- Isotropic Total Variation norm computation ||D u||_{2,1}.
- Proximal mapping / Euclidean ball projection for TV dual fields.
"""

from __future__ import annotations

import math
from typing import Tuple, Union, Optional
import torch


class TVOperator:
    """Discrete 2D Total Variation operator with homogeneous Neumann boundary conditions.

    For an image tensor u of shape (B, C, H, W) or (C, H, W):
    - Forward gradient D: maps u to (B, C, 2, H, W) with:
        (D_1 u)_{b,c,i,j} = u_{b,c,i+1,j} - u_{b,c,i,j}  for i < H - 1, 0 at i = H - 1
        (D_2 u)_{b,c,i,j} = u_{b,c,i,j+1} - u_{b,c,i,j}  for j < W - 1, 0 at j = W - 1
    - Adjoint D^*: exact Hilbert-space adjoint satisfying:
        <D u, z>_Z = <u, D^* z>_X
    - Negative divergence: div(z) = -D^* z
    - Dual ball projection: radial pointwise projection onto B_alpha = {z : ||z_{b,c,i,j}||_2 <= alpha}
    - Operator norm: ||D||^2 <= 8 in 2D.
    """

    def __init__(self, eps: float = 1e-12) -> None:
        """Initialise TV operator.

        Args:
            eps: Small positive constant for numerical stability in norm divisions.
        """
        self.eps = eps

    def gradient(self, u: torch.Tensor) -> torch.Tensor:
        """Compute the forward-difference spatial gradient D(u).

        Args:
            u: Input tensor of shape (B, C, H, W) or (C, H, W).

        Returns:
            grad: Gradient tensor of shape (B, C, 2, H, W) or (C, 2, H, W).
                  Index 0 along gradient axis: vertical differences (height / y).
                  Index 1 along gradient axis: horizontal differences (width / x).
        """
        has_batch = (u.ndim == 4)
        if not has_batch:
            u = u.unsqueeze(0)

        B, C, H, W = u.shape
        grad = torch.zeros((B, C, 2, H, W), dtype=u.dtype, device=u.device)

        # Forward difference along height (y-direction)
        if H > 1:
            grad[:, :, 0, :-1, :] = u[:, :, 1:, :] - u[:, :, :-1, :]

        # Forward difference along width (x-direction)
        if W > 1:
            grad[:, :, 1, :, :-1] = u[:, :, :, 1:] - u[:, :, :, :-1]

        return grad if has_batch else grad.squeeze(0)

    def adjoint(self, z: torch.Tensor) -> torch.Tensor:
        """Compute exact Hilbert-space adjoint D^*(z).

        Satisfies <D u, z> = <u, D^* z> exactly for any u, z.

        Args:
            z: Dual vector field of shape (B, C, 2, H, W) or (C, 2, H, W).

        Returns:
            dstar: Tensor of shape (B, C, H, W) or (C, H, W).
        """
        has_batch = (z.ndim == 5)
        if not has_batch:
            z = z.unsqueeze(0)

        B, C, _, H, W = z.shape
        zy = z[:, :, 0, :, :]
        zx = z[:, :, 1, :, :]

        adj_y = torch.zeros((B, C, H, W), dtype=z.dtype, device=z.device)
        adj_x = torch.zeros((B, C, H, W), dtype=z.dtype, device=z.device)

        # Adjoint along height (y)
        if H == 1:
            pass
        elif H == 2:
            adj_y[:, :, 0, :] = -zy[:, :, 0, :]
            adj_y[:, :, 1, :] = zy[:, :, 0, :]
        else:
            adj_y[:, :, 0, :] = -zy[:, :, 0, :]
            adj_y[:, :, 1:-1, :] = zy[:, :, :-2, :] - zy[:, :, 1:-1, :]
            adj_y[:, :, -1, :] = zy[:, :, -2, :]

        # Adjoint along width (x)
        if W == 1:
            pass
        elif W == 2:
            adj_x[:, :, :, 0] = -zx[:, :, :, 0]
            adj_x[:, :, :, 1] = zx[:, :, :, 0]
        else:
            adj_x[:, :, :, 0] = -zx[:, :, :, 0]
            adj_x[:, :, :, 1:-1] = zx[:, :, :, :-2] - zx[:, :, :, 1:-1]
            adj_x[:, :, :, -1] = zx[:, :, :, -2]

        dstar = adj_y + adj_x
        return dstar if has_batch else dstar.squeeze(0)

    def divergence(self, z: torch.Tensor) -> torch.Tensor:
        """Compute discrete negative divergence div(z) = -D^* z.

        Args:
            z: Dual vector field of shape (B, C, 2, H, W) or (C, 2, H, W).

        Returns:
            div: Tensor of shape (B, C, H, W) or (C, H, W).
        """
        return -self.adjoint(z)

    def prox_dual(self, z: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """Pointwise projection onto the Euclidean ball of radius alpha:

        Pi_{B_alpha}(z)_{b,c,i,j} = alpha * z_{b,c,i,j} / max(alpha, ||z_{b,c,i,j}||_2)

        Args:
            z: Dual tensor of shape (B, C, 2, H, W) or (C, 2, H, W).
            alpha: Radius of the dual ball (default: 1.0).

        Returns:
            Projected dual tensor with pointwise Euclidean norm <= alpha.
        """
        grad_dim = 2 if z.ndim == 5 else 1
        norm = torch.sqrt(torch.sum(z**2, dim=grad_dim, keepdim=True) + self.eps)
        scale = torch.clamp(norm / alpha, min=1.0)
        return z / scale

    def tv_norm(self, u: torch.Tensor, reduction: str = "sum") -> Union[float, torch.Tensor]:
        """Compute the isotropic Total Variation norm:

        TV(u) = sum_{b, c, i, j} sqrt((D_1 u)_{b,c,i,j}^2 + (D_2 u)_{b,c,i,j}^2)

        Args:
            u: Image tensor of shape (B, C, H, W) or (C, H, W).
            reduction: 'sum', 'mean', or 'none'.

        Returns:
            Total variation scalar or per-sample tensor.
        """
        grad = self.gradient(u)
        grad_dim = 2 if grad.ndim == 5 else 1
        mag = torch.linalg.vector_norm(grad, ord=2, dim=grad_dim)

        if reduction == "sum":
            return torch.sum(mag).item()
        elif reduction == "mean":
            return torch.mean(mag).item()
        elif reduction == "none":
            # Sum over channels and spatial dimensions per batch sample
            if mag.ndim == 4:
                return torch.sum(mag, dim=(1, 2, 3))
            return torch.sum(mag)
        else:
            raise ValueError(f"Unknown reduction: {reduction}")

    @staticmethod
    def norm_bound() -> float:
        """Return operator norm bound ||D||^2 <= 8 in 2D."""
        return 8.0

    def verify_adjointness(
        self,
        shape: Tuple[int, ...] = (1, 3, 64, 64),
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> float:
        """Verify numerically that <D u, z> == <u, D^* z>.

        Returns:
            Relative duality discrepancy |<Du, z> - <u, D^*z>| / max(|<Du, z>|, |<u, D^*z>|).
        """
        u = torch.randn(shape, device=device, dtype=dtype)
        if len(shape) == 4:
            z_shape = (shape[0], shape[1], 2, shape[2], shape[3])
        else:
            z_shape = (shape[0], 2, shape[1], shape[2])
        z = torch.randn(z_shape, device=device, dtype=dtype)

        du = self.gradient(u)
        dstar_z = self.adjoint(z)

        inner_du_z = torch.sum(du.detach().cpu().double() * z.detach().cpu().double()).item()
        inner_u_dstar = torch.sum(u.detach().cpu().double() * dstar_z.detach().cpu().double()).item()

        denom = max(abs(inner_du_z), abs(inner_u_dstar), 1e-12)
        rel_err = abs(inner_du_z - inner_u_dstar) / denom
        return rel_err


class WaveletOperator:
    r"""Undecimated (shift-invariant) orthogonal wavelet frame for sparsity-based selection.

    Implements the same interface as :class:`TVOperator`, with ``gradient`` replaced
    by the analysis operator W, so that the PDHG solvers compute
        S_W(f) = argmin_u { ||detail(W u)||_1  subject to  K u = f }.

    For an image u of shape (B, C, H, W), W u has shape (B, C, 3L + 1, H, W): the
    vertical, horizontal and diagonal details of levels 1..L followed by the final
    approximation. Level l applies the orthogonal wavelet filters (h, g) of
    ``wavelet`` (any PyWavelets orthogonal wavelet, e.g. 'haar', 'db2', 'sym4'),
    scaled by 1/sqrt(2) and dilated by 2^(l-1) (a trous), with periodic boundary
    conditions. Since |H|^2 + |G|^2 = 2 for orthogonal filters, W is a Parseval frame
    (W^* W = I, ||W||^2 = 1). Unlike the decimated transform, the frame does not align
    with a point-sampling grid. The approximation coefficients are not penalised.
    """

    def __init__(self, levels: int = 3, wavelet: str = "db8", eps: float = 1e-12) -> None:
        if levels < 1:
            raise ValueError(f"levels must be >= 1, got {levels}")
        import pywt

        w = pywt.Wavelet(wavelet)
        if not w.orthogonal:
            raise ValueError(f"wavelet '{wavelet}' is not orthogonal")
        self.levels = levels
        self.wavelet = wavelet
        self.eps = eps
        self._lo = [c / math.sqrt(2.0) for c in w.dec_lo]
        self._hi = [c / math.sqrt(2.0) for c in w.dec_hi]

    @staticmethod
    def _filter(a: torch.Tensor, taps, d: int, dim: int, adjoint: bool = False) -> torch.Tensor:
        """Periodic correlation sum_k taps[k] a[. + k d] along ``dim`` (or its adjoint)."""
        sign = 1 if adjoint else -1
        return sum(c * torch.roll(a, sign * k * d, dims=dim) for k, c in enumerate(taps))

    def gradient(self, u: torch.Tensor) -> torch.Tensor:
        """Analysis operator W u of shape (B, C, 3L + 1, H, W) or (C, 3L + 1, H, W)."""
        has_batch = (u.ndim == 4)
        if not has_batch:
            u = u.unsqueeze(0)
        lo, hi, filt = self._lo, self._hi, self._filter
        coeffs, a = [], u
        for level in range(self.levels):
            d = 2**level
            low_y, high_y = filt(a, lo, d, -2), filt(a, hi, d, -2)
            coeffs += [filt(high_y, lo, d, -1),   # vertical detail
                       filt(low_y, hi, d, -1),    # horizontal detail
                       filt(high_y, hi, d, -1)]   # diagonal detail
            a = filt(low_y, lo, d, -1)
        coeffs.append(a)
        w = torch.stack(coeffs, dim=2)
        return w if has_batch else w.squeeze(0)

    def adjoint(self, z: torch.Tensor) -> torch.Tensor:
        """Synthesis operator W^* z (equal to the inverse on the range of W)."""
        has_batch = (z.ndim == 5)
        if not has_batch:
            z = z.unsqueeze(0)
        lo, hi, filt = self._lo, self._hi, self._filter
        a = z[:, :, -1]
        for level in reversed(range(self.levels)):
            d = 2**level
            zv, zh, zd = z[:, :, 3 * level], z[:, :, 3 * level + 1], z[:, :, 3 * level + 2]
            low_y = filt(a, lo, d, -1, True) + filt(zh, hi, d, -1, True)
            high_y = filt(zv, lo, d, -1, True) + filt(zd, hi, d, -1, True)
            a = filt(low_y, lo, d, -2, True) + filt(high_y, hi, d, -2, True)
        return a if has_batch else a.squeeze(0)

    def prox_dual(self, z: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """Projection onto the dual ball of alpha * ||detail(.)||_1.

        Detail coefficients are clipped to [-alpha, alpha]; the unpenalised
        approximation coefficients have dual set {0}.
        """
        coeff_dim = 2 if z.ndim == 5 else 1
        out = z.clamp(-alpha, alpha)
        out.select(coeff_dim, -1).zero_()
        return out

    def tv_norm(self, u: torch.Tensor, reduction: str = "sum") -> Union[float, torch.Tensor]:
        """Sparsity functional ||detail(W u)||_1 (named for interface compatibility)."""
        w = self.gradient(u)
        details = w[:, :, :-1] if w.ndim == 5 else w[:, :-1]
        if reduction == "sum":
            return torch.sum(details.abs()).item()
        elif reduction == "mean":
            return torch.mean(details.abs()).item()
        elif reduction == "none":
            if details.ndim == 5:
                return torch.sum(details.abs(), dim=(1, 2, 3, 4))
            return torch.sum(details.abs())
        else:
            raise ValueError(f"Unknown reduction: {reduction}")

    @staticmethod
    def norm_bound() -> float:
        """Parseval frame: ||W||^2 = 1."""
        return 1.0


class TGVOperator:
    r"""Discrete 2D Second-Order Total Generalised Variation (TGV^2) operator.

    TGV^2_{alpha1, alpha0}(u) = min_w  alpha1 * ||D u - w||_{2,1} + alpha0 * ||E w||_{F,1},
    where D is the forward-difference gradient (TVOperator) and E is the
    symmetrised backward-difference gradient stored in orthonormal Frobenius
    coordinates (E_yy, E_xx, sqrt(2) * E_yx) of shape (B, C, 3, H, W).
    """

    def __init__(self, alpha1: float = 1.0, alpha0: float = 2.0, eps: float = 1e-12) -> None:
        self.alpha1 = float(alpha1)
        self.alpha0 = float(alpha0)
        self.eps = eps
        self.tv_op = TVOperator(eps=eps)

    @staticmethod
    def _backward_y(a: torch.Tensor) -> torch.Tensor:
        """Backward difference with homogeneous Neumann boundary (zero on constant fields)."""
        out = torch.zeros_like(a)
        if a.shape[-2] > 1:
            out[..., 1:, :] = a[..., 1:, :] - a[..., :-1, :]
        return out

    @staticmethod
    def _backward_x(a: torch.Tensor) -> torch.Tensor:
        """Backward difference with homogeneous Neumann boundary (zero on constant fields)."""
        out = torch.zeros_like(a)
        if a.shape[-1] > 1:
            out[..., :, 1:] = a[..., :, 1:] - a[..., :, :-1]
        return out

    @staticmethod
    def _backward_y_adj(b: torch.Tensor) -> torch.Tensor:
        """Exact Hilbert-space adjoint of _backward_y."""
        out = torch.zeros_like(b)
        h = b.shape[-2]
        if h == 2:
            out[..., 0, :] = -b[..., 1, :]
            out[..., 1, :] = b[..., 1, :]
        elif h > 2:
            out[..., 0, :] = -b[..., 1, :]
            out[..., 1:-1, :] = b[..., 1:-1, :] - b[..., 2:, :]
            out[..., -1, :] = b[..., -1, :]
        return out

    @staticmethod
    def _backward_x_adj(b: torch.Tensor) -> torch.Tensor:
        """Exact Hilbert-space adjoint of _backward_x."""
        out = torch.zeros_like(b)
        w = b.shape[-1]
        if w == 2:
            out[..., :, 0] = -b[..., :, 1]
            out[..., :, 1] = b[..., :, 1]
        elif w > 2:
            out[..., :, 0] = -b[..., :, 1]
            out[..., :, 1:-1] = b[..., :, 1:-1] - b[..., :, 2:]
            out[..., :, -1] = b[..., :, -1]
        return out

    def sym_gradient(self, w: torch.Tensor) -> torch.Tensor:
        """Symmetrised backward gradient E(w) of shape (B, C, 3, H, W)."""
        wy, wx = w[:, :, 0], w[:, :, 1]
        eyy = self._backward_y(wy)
        exx = self._backward_x(wx)
        eyx = (self._backward_x(wy) + self._backward_y(wx)) * (0.5 ** 0.5)
        return torch.stack((eyy, exx, eyx), dim=2)

    def sym_adjoint(self, q: torch.Tensor) -> torch.Tensor:
        """Exact Hilbert-space adjoint E^*(q) satisfying <E w, q> = <w, E^* q>."""
        qyy, qxx, qyx = q[:, :, 0], q[:, :, 1], q[:, :, 2]
        s = 0.5 ** 0.5
        wy = self._backward_y_adj(qyy) + s * self._backward_x_adj(qyx)
        wx = self._backward_x_adj(qxx) + s * self._backward_y_adj(qyx)
        return torch.stack((wy, wx), dim=2)

    def prox_dual_p(self, p: torch.Tensor) -> torch.Tensor:
        return self.tv_op.prox_dual(p, alpha=self.alpha1)

    def prox_dual_q(self, q: torch.Tensor) -> torch.Tensor:
        norm = torch.sqrt(torch.sum(q ** 2, dim=2, keepdim=True) + self.eps)
        scale = torch.clamp(norm / self.alpha0, min=1.0)
        return q / scale

    def tgv_value(self, u: torch.Tensor, w: torch.Tensor) -> float:
        """Evaluate alpha1 * ||D u - w||_{2,1} + alpha0 * ||E w||_{F,1}."""
        r1 = torch.linalg.vector_norm(self.tv_op.gradient(u) - w, ord=2, dim=2)
        r2 = torch.linalg.vector_norm(self.sym_gradient(w), ord=2, dim=2)
        return float((self.alpha1 * r1.sum() + self.alpha0 * r2.sum()).item())

    @staticmethod
    def norm_bound() -> float:
        """Upper bound on ||A||^2 for A(u, w) = (D u - w, E w) (Bredies et al.: <= 11.37 < 12)."""
        return 12.0

    def verify_adjointness(
        self,
        shape: Tuple[int, ...] = (1, 1, 32, 32),
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> float:
        """Verify <E w, q> == <w, E^* q> numerically."""
        b, c, h, wid = shape
        w = torch.randn((b, c, 2, h, wid), device=device, dtype=dtype)
        q = torch.randn((b, c, 3, h, wid), device=device, dtype=dtype)
        lhs = (self.sym_gradient(w).double() * q.double()).sum().item()
        rhs = (w.double() * self.sym_adjoint(q).double()).sum().item()
        return abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12)
