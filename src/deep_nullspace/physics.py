r"""Downscaling and single-coil MRI physics wrapping DeepInv operators.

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
    def has_exact_projection(self) -> bool:
        return self.filter is None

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

    def project_discrepancy_ball(
        self,
        u: torch.Tensor,
        f: torch.Tensor,
        delta: Union[float, torch.Tensor] = 0.0,
    ) -> torch.Tensor:
        r"""Orthogonal projection onto the Morozov discrepancy set
        F_delta(f) = {v : ||K v - f||_2 <= delta}.

        When K K^* = I (filter=None), the exact projection is:
            Pi_{F_delta(f)}(u) = u - max(0, 1 - delta / ||K u - f||_2) * K^\dagger(K u - f).
        Reduces to ``project_feasible`` when delta == 0.
        """
        if not isinstance(delta, torch.Tensor) and delta <= 0.0:
            return self.project_feasible(u, f)
        has_batch = (u.ndim == 4)
        if not has_batch:
            u = u.unsqueeze(0)
            f = f.unsqueeze(0)

        residual = self.A(u) - f
        res_norm = residual.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        delta_t = torch.as_tensor(delta, device=u.device, dtype=u.dtype).reshape(-1, 1, 1, 1)
        scale = (1.0 - delta_t / res_norm.clamp_min(1e-12)).clamp_min(0.0)
        u_proj = u - scale * self.A_dagger(residual)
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


class MRIPhysics:
    r"""Single-coil Cartesian MRI K = MF using ``deepinv.physics.MRI``.

    Images and zero-padded k-space have shape (B, 2, H, W) or (2, H, W).
    Channel 0 is real and channel 1 imaginary; magnitude is for display only.
    With DeepInv's centred orthonormal FFT and a binary mask, K^dagger = K*.
    Feasible measurements must be zero outside the mask (lie in R(K)).
    A fixed mask is generated on CPU for reproducibility across devices,
    unless an explicit binary (H, W) mask is supplied.
    """

    has_exact_projection = True

    def __init__(self, img_size: Tuple[int, int, int] = (2, 128, 128),
                 acceleration: int = 4, center_fraction: float = 0.08,
                 seed: int = 0, mask: Optional[torch.Tensor] = None,
                 device: Union[str, torch.device] = "cpu") -> None:
        if len(img_size) != 3 or img_size[0] != 2 or min(img_size[1:]) < 1:
            raise ValueError("MRI img_size must be (2, H, W) with positive spatial sizes.")
        self.img_size = tuple(img_size)
        self.device = torch.device(device)
        self.acceleration, self.center_fraction, self.seed = acceleration, center_fraction, seed
        if mask is None:
            if acceleration < 1 or not 0 < center_fraction <= 1 / acceleration:
                raise ValueError("Require acceleration >= 1 and 0 < center_fraction <= 1/acceleration.")
            generator = dinv.physics.generator.RandomMaskGenerator(
                img_size=img_size, acceleration=acceleration,
                center_fraction=center_fraction,
                rng=torch.Generator(device="cpu").manual_seed(seed), device="cpu",
            )
            mask = generator.step(batch_size=1)["mask"][0, 0]
        mask = torch.as_tensor(mask).detach().clone()
        if mask.shape != self.img_size[1:]:
            raise ValueError("MRI mask must have shape (H, W).")
        if not torch.all((mask == 0) | (mask == 1)) or not mask.any():
            raise ValueError("MRI mask must be binary and contain at least one sampled point.")
        self.mask = mask.to(device=self.device, dtype=torch.float32)
        self.physics = dinv.physics.MRI(mask=self.mask, device=self.device)

    @property
    def norm_sq(self) -> float:
        return 1.0

    def _apply(self, tensor: torch.Tensor, adjoint: bool = False) -> torch.Tensor:
        if tensor.ndim not in (3, 4) or tuple(tensor.shape[-3:]) != self.img_size:
            raise ValueError(f"Expected (B, 2, H, W) or (2, H, W) with image size {self.img_size}.")
        if not tensor.is_floating_point():
            raise ValueError("MRI requires floating point real/imaginary channels.")
        batched = tensor.ndim == 4
        value = tensor if batched else tensor.unsqueeze(0)
        result = self.physics.A_adjoint(value) if adjoint else self.physics.A(value)
        return result if batched else result.squeeze(0)

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        return self.A(u)

    def A(self, u: torch.Tensor) -> torch.Tensor:
        return self._apply(u)

    def A_adjoint(self, y: torch.Tensor) -> torch.Tensor:
        return self._apply(y, adjoint=True)

    def A_dagger(self, y: torch.Tensor) -> torch.Tensor:
        return self.A_adjoint(y)

    def project_feasible(self, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        return u - self.A_dagger(self.A(u) - f)

    def project_discrepancy_ball(
        self,
        u: torch.Tensor,
        f: torch.Tensor,
        delta: Union[float, torch.Tensor] = 0.0,
    ) -> torch.Tensor:
        r"""Orthogonal projection onto F_delta(f) = {v : ||K v - f||_2 <= delta}.

        For Cartesian MRI (K = M F with K K^* = M), measurements live on the
        sampled k-space lines; any residual outside the mask is accounted for
        when shrinking the radius. Reduces to ``project_feasible`` for delta == 0.
        """
        if not isinstance(delta, torch.Tensor) and delta <= 0.0:
            return self.project_feasible(u, f)
        has_batch = (u.ndim == 4)
        if not has_batch:
            u = u.unsqueeze(0)
            f = f.unsqueeze(0)

        mask = self.mask.view(1, 1, *self.mask.shape)
        f_in = f * mask
        f_out_sq = ((f - f_in) ** 2).flatten(1).sum(dim=1)
        delta_t = torch.as_tensor(delta, device=u.device, dtype=u.dtype).reshape(-1)
        eff_delta = (delta_t.square() - f_out_sq).clamp_min(0.0).sqrt().view(-1, 1, 1, 1)

        residual = self.A(u) - f_in
        res_norm = residual.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        scale = (1.0 - eff_delta / res_norm.clamp_min(1e-12)).clamp_min(0.0)
        u_proj = u - scale * self.A_dagger(residual)
        return u_proj if has_batch else u_proj.squeeze(0)

    def verify_adjointness(self, batch_size: int = 2) -> float:
        u = torch.randn((batch_size, *self.img_size), device=self.device)
        y = torch.randn_like(u)
        lhs = (self.A(u).double() * y.double()).sum()
        rhs = (u.double() * self.A_adjoint(y).double()).sum()
        return ((lhs - rhs).abs() / torch.maximum(lhs.abs(), rhs.abs()).clamp_min(1e-12)).item()


class InpaintingPhysics:
    r"""Random-mask pixel inpainting forward operator K u = M \odot u.

    With a binary spatial mask M in {0, 1}^{H x W}, K is self-adjoint and
    idempotent (K^* = K^\dagger = K, ||K||^2 = 1). Exact projection onto
    F(f) = {v : M v = f} replaces observed pixels with f and leaves
    unobserved pixels untouched.
    """

    has_exact_projection = True

    def __init__(
        self,
        img_size: Tuple[int, int, int] = (1, 128, 128),
        missing_fraction: float = 0.9,
        seed: int = 0,
        mask: Optional[torch.Tensor] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        if len(img_size) != 3 or min(img_size) < 1:
            raise ValueError("img_size must be (C, H, W) with positive sizes.")
        self.img_size = tuple(img_size)
        self.missing_fraction = float(missing_fraction)
        self.seed = int(seed)
        self.device = torch.device(device) if isinstance(device, str) else device

        if mask is None:
            if not 0.0 <= self.missing_fraction < 1.0:
                raise ValueError("missing_fraction must lie in [0, 1).")
            gen = torch.Generator(device="cpu").manual_seed(self.seed)
            mask = (torch.rand(self.img_size[1:], generator=gen) >= self.missing_fraction).to(torch.float32)
            if not mask.any():
                mask[0, 0] = 1.0
        mask = torch.as_tensor(mask).detach().clone()
        if mask.shape != self.img_size[1:]:
            raise ValueError(f"Inpainting mask must have shape {self.img_size[1:]}.")
        if not torch.all((mask == 0) | (mask == 1)) or not mask.any():
            raise ValueError("Inpainting mask must be binary and observe at least one pixel.")
        self.mask = mask.to(device=self.device, dtype=torch.float32)

    @property
    def norm_sq(self) -> float:
        return 1.0

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        return self.A(u)

    def A(self, u: torch.Tensor) -> torch.Tensor:
        return u * self.mask

    def A_adjoint(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.mask

    def A_dagger(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.mask

    def project_feasible(self, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        return u - self.A_dagger(self.A(u) - f)

    def project_discrepancy_ball(
        self,
        u: torch.Tensor,
        f: torch.Tensor,
        delta: Union[float, torch.Tensor] = 0.0,
    ) -> torch.Tensor:
        if not isinstance(delta, torch.Tensor) and delta <= 0.0:
            return self.project_feasible(u, f)
        has_batch = (u.ndim == 4)
        if not has_batch:
            u = u.unsqueeze(0)
            f = f.unsqueeze(0)
        mask = self.mask.view(1, 1, *self.mask.shape)
        f_in = f * mask
        f_out_sq = ((f - f_in) ** 2).flatten(1).sum(dim=1)
        delta_t = torch.as_tensor(delta, device=u.device, dtype=u.dtype).reshape(-1)
        eff_delta = (delta_t.square() - f_out_sq).clamp_min(0.0).sqrt().view(-1, 1, 1, 1)
        residual = self.A(u) - f_in
        res_norm = residual.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        scale = (1.0 - eff_delta / res_norm.clamp_min(1e-12)).clamp_min(0.0)
        u_proj = u - scale * self.A_dagger(residual)
        return u_proj if has_batch else u_proj.squeeze(0)

    def verify_adjointness(self, batch_size: int = 2) -> float:
        u = torch.randn((batch_size, *self.img_size), device=self.device)
        y = torch.randn_like(u)
        lhs = (self.A(u).double() * y.double()).sum()
        rhs = (u.double() * self.A_adjoint(y).double()).sum()
        return ((lhs - rhs).abs() / torch.maximum(lhs.abs(), rhs.abs()).clamp_min(1e-12)).item()


def fwht_ortho(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal 1D Fast Walsh-Hadamard Transform along the last dimension (power of 2)."""
    n = x.shape[-1]
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT requires a power-of-2 length, got {n}.")
    out = x
    step = 1
    while step < n:
        out = out.reshape(*x.shape[:-1], -1, 2, step)
        a, b = out[..., 0, :], out[..., 1, :]
        out = torch.stack((a + b, a - b), dim=-2).reshape(x.shape)
        step *= 2
    return out * (n ** -0.5)


class SinglePixelPhysics:
    r"""Single-Pixel Imaging (SPI) forward operator K u = f.

    Supports three sensing matrices (``forward_matrix``):
    - ``"scrambled_hadamard"``: K u = S_M P_row H_N P_col vec(u) (orthonormal rows, K^\dagger = K^*).
    - ``"hadamard"``: K u = S_M H_N vec(u) (first M rows of Hadamard matrix, K^\dagger = K^*).
    - ``"gaussian"``: standard compressive sensing i.i.d. Gaussian matrix G ~ N(0, 1/M)^{M x N},
      with exact Moore-Penrose pseudoinverse G^\dagger = G^T (G G^T)^{-1} via Cholesky.

    Measurements have shape (B, C, 1, M) (or (C, 1, M) unbatched) for full
    compatibility with all 4D batched selectors and solvers.
    """

    has_exact_projection = True
    MATRICES = ("scrambled_hadamard", "hadamard", "gaussian")

    def __init__(
        self,
        img_size: Tuple[int, int, int] = (1, 128, 128),
        compression: float = 0.9,
        forward_matrix: Optional[str] = None,
        scrambled: bool = True,
        seed: int = 0,
        col_perm: Optional[torch.Tensor] = None,
        row_idx: Optional[torch.Tensor] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        if len(img_size) != 3 or min(img_size) < 1:
            raise ValueError("img_size must be (C, H, W) with positive sizes.")
        n = img_size[1] * img_size[2]
        if not 0.0 <= compression < 1.0:
            raise ValueError("compression must lie in [0, 1).")

        if forward_matrix is None:
            forward_matrix = "scrambled_hadamard" if scrambled else "hadamard"
        if forward_matrix not in self.MATRICES:
            raise ValueError(f"forward_matrix must be one of {self.MATRICES}, got {forward_matrix!r}.")

        self.img_size = tuple(img_size)
        self.num_pixels = n
        self.compression = float(compression)
        self.num_measurements = max(1, int(round((1.0 - self.compression) * n)))
        self.forward_matrix = forward_matrix
        self.scrambled = (forward_matrix == "scrambled_hadamard")
        self.seed = int(seed)
        self.device = torch.device(device) if isinstance(device, str) else device

        self.col_perm: Optional[torch.Tensor] = None
        self.inv_col_perm: Optional[torch.Tensor] = None
        self.row_idx: Optional[torch.Tensor] = None
        self.matrix: Optional[torch.Tensor] = None
        self._gram_chol: Optional[torch.Tensor] = None
        self._norm_sq: float = 1.0

        if forward_matrix == "gaussian":
            gen = torch.Generator(device="cpu").manual_seed(self.seed)
            m = self.num_measurements
            g = torch.randn((m, n), generator=gen, dtype=torch.float32) * (m ** -0.5)
            g = g.to(self.device)
            gram = g @ g.T
            # Tiny jitter only if nearly rank-deficient; standard M <= N Gaussian is well-conditioned.
            chol = torch.linalg.cholesky(gram + 1e-6 * torch.eye(m, device=self.device, dtype=g.dtype))
            self.matrix = g
            self._gram_chol = chol
            # Estimate ||G||^2 via largest singular value squared (fast on M x M Gram matrix)
            self._norm_sq = float(torch.linalg.eigvalsh(gram)[-1].item())
        else:
            if (n & (n - 1)) != 0:
                raise ValueError(f"H * W must be a power of 2 for Hadamard SPI, got {n}.")
            if col_perm is None or row_idx is None:
                if self.scrambled:
                    gen = torch.Generator(device="cpu").manual_seed(self.seed)
                    col_perm = torch.randperm(n, generator=gen)
                    # Always include row 0 (DC / mean intensity) so 1 is not in N(K),
                    # preserving the mean for MP and uniqueness for TV.
                    other_rows = torch.randperm(n - 1, generator=gen)[: self.num_measurements - 1] + 1
                    row_idx = torch.cat([torch.zeros(1, dtype=torch.long), other_rows])
                else:
                    col_perm = torch.arange(n, dtype=torch.long)
                    row_idx = torch.arange(self.num_measurements, dtype=torch.long)

            col_perm = torch.as_tensor(col_perm, dtype=torch.long).detach().clone()
            row_idx = torch.as_tensor(row_idx, dtype=torch.long).detach().clone()
            if col_perm.shape != (n,):
                raise ValueError(f"col_perm must have shape ({n},).")
            if row_idx.ndim != 1 or row_idx.numel() < 1 or row_idx.numel() > n:
                raise ValueError(f"row_idx must be 1D with 1..{n} unique indices.")

            self.num_measurements = int(row_idx.numel())
            inv_col_perm = torch.empty_like(col_perm)
            inv_col_perm[col_perm] = torch.arange(n, dtype=torch.long)

            self.col_perm = col_perm.to(self.device)
            self.inv_col_perm = inv_col_perm.to(self.device)
            self.row_idx = row_idx.to(self.device)

            # Materialise the M x N sensing matrix explicitly so A and A_adjoint
            # are simple matmuls across all forward_matrix modes.
            eye_rows = torch.zeros((self.num_measurements, n), dtype=torch.float32, device=self.device)
            eye_rows.scatter_(1, self.row_idx.unsqueeze(1), 1.0)
            mat = fwht_ortho(eye_rows)
            if self.scrambled:
                mat = mat.index_select(1, self.inv_col_perm)
            self.matrix = mat

    @property
    def norm_sq(self) -> float:
        return self._norm_sq

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        return self.A(u)

    def A(self, u: torch.Tensor) -> torch.Tensor:
        has_batch = (u.ndim == 4)
        if not has_batch:
            u = u.unsqueeze(0)
        b, c, _, _ = u.shape
        x = u.reshape(b, c, self.num_pixels)
        f = torch.matmul(x, self.matrix.T).unsqueeze(2)
        return f if has_batch else f.squeeze(0)

    def A_adjoint(self, y: torch.Tensor) -> torch.Tensor:
        has_batch = (y.ndim == 4)
        if not has_batch:
            y = y.unsqueeze(0)
        b, c = y.shape[0], y.shape[1]
        y_flat = y.reshape(b, c, self.num_measurements)
        u = torch.matmul(y_flat, self.matrix).reshape(b, c, self.img_size[1], self.img_size[2])
        return u if has_batch else u.squeeze(0)

    def A_dagger(self, y: torch.Tensor) -> torch.Tensor:
        if self._gram_chol is None:
            return self.A_adjoint(y)
        has_batch = (y.ndim == 4)
        if not has_batch:
            y = y.unsqueeze(0)
        b, c = y.shape[0], y.shape[1]
        y_mat = y.reshape(b * c, self.num_measurements).T  # (M, B*C)
        z = torch.cholesky_solve(y_mat, self._gram_chol).T  # (B*C, M)
        x = torch.matmul(z, self.matrix)
        u = x.reshape(b, c, self.img_size[1], self.img_size[2])
        return u if has_batch else u.squeeze(0)

    def project_feasible(self, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        return u - self.A_dagger(self.A(u) - f)

    def project_discrepancy_ball(
        self,
        u: torch.Tensor,
        f: torch.Tensor,
        delta: Union[float, torch.Tensor] = 0.0,
    ) -> torch.Tensor:
        if not isinstance(delta, torch.Tensor) and delta <= 0.0:
            return self.project_feasible(u, f)
        has_batch = (u.ndim == 4)
        if not has_batch:
            u = u.unsqueeze(0)
            f = f.unsqueeze(0)
        residual = self.A(u) - f
        res_norm = residual.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        delta_t = torch.as_tensor(delta, device=u.device, dtype=u.dtype).reshape(-1, 1, 1, 1)
        scale = (1.0 - delta_t / res_norm.clamp_min(1e-12)).clamp_min(0.0)
        u_proj = u - scale * self.A_dagger(residual)
        return u_proj if has_batch else u_proj.squeeze(0)

    def verify_adjointness(self, batch_size: int = 2) -> float:
        u = torch.randn((batch_size, *self.img_size), device=self.device)
        y = torch.randn((batch_size, self.img_size[0], 1, self.num_measurements), device=self.device)
        lhs = (self.A(u).double() * y.double()).sum()
        rhs = (u.double() * self.A_adjoint(y).double()).sum()
        return ((lhs - rhs).abs() / torch.maximum(lhs.abs(), rhs.abs()).clamp_min(1e-12)).item()
