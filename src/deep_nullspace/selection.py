r"""Selection Operators for linear inverse problems:

    S(f) in { u in X : K u = f }

A selection operator picks a representative from the affine feasible set:
    F(f) = { u in X : K u = f } = u_0 + N(K).

Implements:
1. MoorePenroseSelector:
   S_{MP}(f) = argmin_u { 1/2 ||u||_2^2 | K u = f } = K^\dagger f
2. TotalVariationSelector:
   S_{TV}(f) = argmin_u { TV(u) | K u = f }
   WaveletSelector:
   S_W(f) = argmin_u { ||detail(W u)||_1 | K u = f }  (undecimated wavelet frame W)
3. ProjectedInterpolationSelector:
   S_{interp}(f) = Pi_{F(f)}(u_{interp}) = u_{interp} - K^\dagger(K u_{interp} - f)
   producing an alternative feasible candidate with standard interpolation texture.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional, Union
import torch
import torch.nn.functional as F

from deep_nullspace.physics import DownscalingPhysics, MRIPhysics
from deep_nullspace.operators import TGVOperator, TVOperator, WaveletOperator
from deep_nullspace.solvers import solve_tgv_selection_projected, solve_tv_selection


class SelectionOperator(ABC):
    """Abstract base class for a selection operator S: Y -> X."""

    def __init__(self, physics: Union[DownscalingPhysics, MRIPhysics]) -> None:
        self.physics = physics

    @abstractmethod
    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        """Compute the selection S(f)."""
        pass


class MoorePenroseSelector(SelectionOperator):
    r"""Classical Moore-Penrose (minimum l2-norm) selection / Morozov operator:

    R_{delta, MP}(f) = argmin_u { 1/2 ||u||_2^2  subject to  ||K u - f||_2 <= delta }
                     = Pi_{F_delta(f)}(0).
    When delta = 0, this reduces to K^\dagger f.
    """

    def __init__(
        self,
        physics: Union[DownscalingPhysics, MRIPhysics],
        delta: float = 0.0,
    ) -> None:
        super().__init__(physics)
        self.delta = float(delta)

    def __call__(
        self,
        f: torch.Tensor,
        delta: Optional[Union[float, torch.Tensor]] = None,
    ) -> torch.Tensor:
        r"""Compute Moore-Penrose selection (delta=0) or Morozov regulariser (delta>0)."""
        d = self.delta if delta is None else delta
        if not isinstance(d, torch.Tensor) and d <= 0.0:
            return self.physics.A_dagger(f)
        zeros = torch.zeros_like(self.physics.A_dagger(f))
        return self.physics.project_discrepancy_ball(zeros, f, d)


class TotalVariationSelector(SelectionOperator):
    r"""Variational Total Variation selection / Morozov regularisation operator:

    R_{delta, TV}(f) = argmin_u { TV(u)  subject to  ||K u - f||_2 <= delta }
    Reduces to S_{TV}(f) = argmin_u { TV(u) | K u = f } when delta = 0.
    """

    def __init__(
        self,
        physics: Union[DownscalingPhysics, MRIPhysics],
        tv_op: Optional[TVOperator] = None,
        max_iters: int = 500,
        tol_primal: float = 1e-5,
        tol_dual: float = 1e-5,
        tol_step: Optional[float] = None,
        method: str = "auto",
        verbose: bool = False,
        delta: float = 0.0,
    ) -> None:
        super().__init__(physics)
        self.tv_op = tv_op if tv_op is not None else TVOperator()
        self.max_iters = max_iters
        if tol_step is not None:
            tol_primal = tol_step
            tol_dual = tol_step
        self.tol_primal = tol_primal
        self.tol_dual = tol_dual
        self.method = method
        self.verbose = verbose
        self.delta = float(delta)

    def __call__(
        self,
        f: torch.Tensor,
        return_history: bool = False,
        **kwargs: Any,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Compute minimum-TV feasible representative R_{delta, TV}(f).

        Args:
            f: Measurement tensor.
            return_history: If True, returns (u, history).

        Returns:
            u: Selected high-resolution image tensor.
            history: (optional) Solver convergence history.
        """
        solver_kwargs = {
            "tv_op": self.tv_op,
            "max_iters": self.max_iters,
            "tol_primal": self.tol_primal,
            "tol_dual": self.tol_dual,
            "method": self.method,
            "verbose": self.verbose,
            "delta": self.delta,
        }
        solver_kwargs.update(kwargs)

        u, history = solve_tv_selection(self.physics, f, **solver_kwargs)
        if return_history:
            return u, history
        return u


class WaveletSelector(TotalVariationSelector):
    r"""Wavelet-sparsity selection operator:

    S_W(f) = argmin_u { ||detail(W u)||_1  subject to  K u = f }

    with W the undecimated orthogonal wavelet frame of :class:`WaveletOperator`
    (e.g. wavelet='haar' or 'db2'), solved by the
    same PDHG schemes as the TV selector.
    """

    def __init__(self, physics: Union[DownscalingPhysics, MRIPhysics], levels: int = 3, wavelet: str = "db8",
                 **kwargs: Any) -> None:
        super().__init__(physics, tv_op=WaveletOperator(levels=levels, wavelet=wavelet),
                         **kwargs)


class ProjectedInterpolationSelector(SelectionOperator):
    r"""Interpolation completion projected onto the exact affine feasible set:

    S_{interp}(f) = Pi_{F(f)}(Interpolate(f)) = u_{interp} - K^\dagger(K u_{interp} - f)

    Guarantees exact feasibility K S_{interp}(f) = f while using standard interpolation
    (e.g., bicubic or bilinear) as the prior.
    """

    def __init__(
        self,
        physics: DownscalingPhysics,
        mode: str = "bicubic",
        align_corners: bool = False,
    ) -> None:
        super().__init__(physics)
        self.mode = mode
        self.align_corners = align_corners

    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        """Compute projected interpolation completion."""
        has_batch = (f.ndim == 4)
        if not has_batch:
            f = f.unsqueeze(0)

        target_size = (self.physics.img_size[1], self.physics.img_size[2])
        u_interp = F.interpolate(
            f,
            size=target_size,
            mode=self.mode,
            align_corners=self.align_corners if self.mode in ["bilinear", "bicubic"] else None,
        )

        u_proj = self.physics.project_feasible(u_interp, f)
        return u_proj if has_batch else u_proj.squeeze(0)


class TGVSelector(SelectionOperator):
    r"""Second-order Total Generalised Variation (TGV^2) selection / Morozov operator:

    R_{delta, TGV}(f) = argmin_u { TGV^2_{alpha1, alpha0}(u)  subject to  ||K u - f||_2 <= delta }
    Reduces to S_{TGV}(f) when delta = 0. Eliminates TV staircasing on smooth ramps
    while preserving sharp edges.
    """

    def __init__(
        self,
        physics: Union[DownscalingPhysics, MRIPhysics],
        tgv_op: Optional[TGVOperator] = None,
        alpha1: float = 1.0,
        alpha0: float = 2.0,
        max_iters: int = 500,
        tol_primal: float = 1e-5,
        tol_dual: float = 1e-5,
        tol_step: Optional[float] = None,
        method: str = "projected",
        verbose: bool = False,
        delta: float = 0.0,
    ) -> None:
        super().__init__(physics)
        self.tgv_op = tgv_op if tgv_op is not None else TGVOperator(alpha1=alpha1, alpha0=alpha0)
        self.max_iters = max_iters
        if tol_step is not None:
            tol_primal = tol_step
            tol_dual = tol_step
        self.tol_primal = tol_primal
        self.tol_dual = tol_dual
        self.method = method
        self.verbose = verbose
        self.delta = float(delta)

    def __call__(
        self,
        f: torch.Tensor,
        return_history: bool = False,
        **kwargs: Any,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        solver_kwargs = {
            "tgv_op": self.tgv_op,
            "max_iters": self.max_iters,
            "tol_primal": self.tol_primal,
            "tol_dual": self.tol_dual,
            "verbose": self.verbose,
            "delta": self.delta,
        }
        solver_kwargs.update(kwargs)
        u, history = solve_tgv_selection_projected(self.physics, f, **solver_kwargs)
        if return_history:
            return u, history
        return u


class CRRSelector(SelectionOperator):
    r"""Convex Ridge Regularizer (CRR-NN) selection operator:

    S_CRR(f) = argmin_u { R_CRR(u)  subject to  ||K u - f||_2 <= delta },

    where R_CRR is the pretrained EPFL Convex Ridge Regularizer (Goujon et al.,
    IEEE TCI 2023). Solved by accelerated projected gradient descent (FISTA with
    O'Donoghue–Candès adaptive gradient restart) onto the affine feasible set F(f).
    """

    def __init__(
        self,
        physics: Any,
        max_iters: int = 150,
        tol_step: float = 1e-4,
        sigma: float = 5.0,
        step_scale: float = 10.0,
        variant: str = "crr",
        delta: float = 0.0,
        **ignored_kwargs: Any,
    ) -> None:
        super().__init__(physics)
        del ignored_kwargs
        self.max_iters = int(max_iters)
        self.tol_step = float(tol_step)
        self.sigma = float(sigma)
        self.step_scale = float(step_scale)
        self.variant = variant.lower()
        self.delta = float(delta)
        self._reg = None

    def _get_regularizer(self, device: torch.device):
        from deep_nullspace.crr import load_pretrained_ridge_regularizer

        if self._reg is None or next(self._reg.parameters()).device != device:
            self._reg = load_pretrained_ridge_regularizer(
                variant=self.variant, sigma=self.sigma, device=device,
            )
        return self._reg

    @torch.no_grad()
    def __call__(
        self,
        f: torch.Tensor,
        return_history: bool = False,
        **kwargs: Any,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        max_iters = int(kwargs.get("max_iters", self.max_iters))
        tol_step = float(kwargs.get("tol_step", self.tol_step))
        delta = float(kwargs.get("delta", self.delta))

        has_batch = (f.ndim == 4)
        f_b = f if has_batch else f.unsqueeze(0)
        reg = self._get_regularizer(f_b.device)
        tau = self.step_scale / max(reg.lipschitz_grad, 1e-6)

        def _project(v: torch.Tensor) -> torch.Tensor:
            if delta > 0.0 and hasattr(self.physics, "project_discrepancy_ball"):
                return self.physics.project_discrepancy_ball(v, f_b, delta=delta)
            return self.physics.project_feasible(v, f_b)

        x = _project(self.physics.A_dagger(f_b))
        z = x.clone()
        t_k = torch.ones((f_b.shape[0], 1, 1, 1), device=f_b.device, dtype=f_b.dtype)
        steps = 0
        rel_step = 0.0
        check_every = 20
        for it in range(1, max_iters + 1):
            steps = it
            x_next = _project(z - tau * reg.grad(z))
            diff = x_next - x
            # Per-sample adaptive gradient restart purely on-device (no CPU-GPU sync).
            restart = ((z - x_next) * diff).flatten(1).sum(dim=1).view(-1, 1, 1, 1) > 0
            t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_k * t_k).sqrt())
            beta = torch.where(restart, torch.zeros_like(t_k), (t_k - 1.0) / t_next)
            z = x_next + beta * diff
            t_k = torch.where(restart, torch.ones_like(t_k), t_next)
            x = x_next
            if it % check_every == 0 or it == max_iters:
                rel_step = (diff.norm() / x_next.norm().clamp_min(1e-12)).item()
                if rel_step < tol_step:
                    break

        out = x if has_batch else x.squeeze(0)
        if return_history:
            return out, {"iterations": steps, "rel_step": rel_step, "converged": rel_step < tol_step}
        return out


SELECTORS = ("mp", "tv", "tgv", "wavelet", "crr")


def build_selector(
    physics: Union[DownscalingPhysics, MRIPhysics],
    kind: str = "tv",
    wavelet: str = "db8",
    wavelet_levels: int = 3,
    **solver_kwargs: Any,
) -> SelectionOperator:
    """Construct a selection operator by name.

    Args:
        physics: Forward operator K.
        kind: 'mp' (Moore-Penrose), 'tv', 'tgv', 'wavelet', or 'crr' (Convex Ridge Regularizer).
        wavelet: Orthogonal wavelet of the frame (kind='wavelet').
        wavelet_levels: Number of frame levels (kind='wavelet').
        **solver_kwargs: Solver settings (max_iters, tol_step, method, delta, ...); ignored for 'mp'.
    """
    if kind == "mp":
        return MoorePenroseSelector(physics, delta=solver_kwargs.get("delta", 0.0))
    if kind == "tv":
        return TotalVariationSelector(physics, **solver_kwargs)
    if kind == "tgv":
        return TGVSelector(physics, **solver_kwargs)
    if kind == "wavelet":
        return WaveletSelector(physics, levels=wavelet_levels, wavelet=wavelet, **solver_kwargs)
    if kind == "crr":
        crr_kwargs = {k: v for k, v in solver_kwargs.items() if k in ("max_iters", "tol_step", "sigma", "step_scale", "variant", "delta")}
        return CRRSelector(physics, **crr_kwargs)
    raise ValueError(f"Unknown selector '{kind}'. Choose from {SELECTORS}.")


def selector_tag(kind: str = "tv", wavelet: str = "db8", wavelet_levels: int = 3) -> str:
    """Short name of a selector configuration, used in cache and run names ('' for TV)."""
    if kind == "tv":
        return ""
    if kind == "wavelet":
        return f"_{wavelet}L{wavelet_levels}"
    return f"_{kind}"
