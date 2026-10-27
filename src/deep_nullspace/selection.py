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

from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.operators import TVOperator, WaveletOperator
from deep_nullspace.solvers import solve_tv_selection


class SelectionOperator(ABC):
    """Abstract base class for a selection operator S: Y -> X."""

    def __init__(self, physics: DownscalingPhysics) -> None:
        self.physics = physics

    @abstractmethod
    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        """Compute the selection S(f)."""
        pass


class MoorePenroseSelector(SelectionOperator):
    r"""Classical Moore-Penrose (minimum l2-norm) selection operator:

    S_{MP}(f) = argmin_u { 1/2 ||u||_2^2  subject to  K u = f } = K^\dagger f
    """

    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        r"""Compute Moore-Penrose pseudoinverse reconstruction K^\dagger(f)."""
        return self.physics.A_dagger(f)


class TotalVariationSelector(SelectionOperator):
    """Variational Total Variation selection operator:

    S_{TV}(f) = argmin_u { TV(u)  subject to  K u = f }
    """

    def __init__(
        self,
        physics: DownscalingPhysics,
        tv_op: Optional[TVOperator] = None,
        max_iters: int = 500,
        tol_primal: float = 1e-5,
        tol_dual: float = 1e-5,
        tol_step: Optional[float] = None,
        method: str = "auto",
        verbose: bool = False,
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

    def __call__(
        self,
        f: torch.Tensor,
        return_history: bool = False,
        **kwargs: Any,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Compute minimum-TV feasible representative S_{TV}(f).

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

    def __init__(self, physics: DownscalingPhysics, levels: int = 3, wavelet: str = "haar",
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


SELECTORS = ("mp", "tv", "wavelet")


def build_selector(
    physics: DownscalingPhysics,
    kind: str = "tv",
    wavelet: str = "db2",
    wavelet_levels: int = 1,
    **solver_kwargs: Any,
) -> SelectionOperator:
    """Construct a selection operator by name.

    Args:
        physics: Forward operator K.
        kind: 'mp' (Moore-Penrose), 'tv' or 'wavelet'.
        wavelet: Orthogonal wavelet of the frame (kind='wavelet').
        wavelet_levels: Number of frame levels (kind='wavelet').
        **solver_kwargs: PDHG settings (max_iters, tol_step, method, ...); ignored for 'mp'.
    """
    if kind == "mp":
        return MoorePenroseSelector(physics)
    if kind == "tv":
        return TotalVariationSelector(physics, **solver_kwargs)
    if kind == "wavelet":
        return WaveletSelector(physics, levels=wavelet_levels, wavelet=wavelet, **solver_kwargs)
    raise ValueError(f"Unknown selector '{kind}'. Choose from {SELECTORS}.")


def selector_tag(kind: str = "tv", wavelet: str = "db2", wavelet_levels: int = 1) -> str:
    """Short name of a selector configuration, used in cache and run names ('' for TV)."""
    if kind == "tv":
        return ""
    if kind == "wavelet":
        return f"_{wavelet}L{wavelet_levels}"
    return f"_{kind}"
