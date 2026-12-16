"""Primal-Dual Hybrid Gradient (PDHG) solvers for the Total Variation Selection Operator:

    S(f) = argmin_u { TV(u)  subject to  K u = f }

Implements two complementary algorithms:
1. Projected PDHG (Dual-Extrapolated):
   Uses exact affine projection onto {u : K u = f} at every primal update.
   Best suited when K K^* is easily invertible (e.g. pure subsampling / decimation).
   Guarantees exact data consistency K u^k = f at every single iterate.

2. Saddle-Point PDHG (Three-block Lagrangian multiplier):
   Dualises the hard equality constraint with multiplier p in measurement space
   and image gradient with dual field z in gradient space.
   Applies to any linear operator K without requiring matrix inversions.

Stopping Criterion:
   Both algorithms implement a stopping criterion based on simultaneous
   normalised norm differences of the primal and dual iterates:
       rel_primal_diff = ||u^{k+1} - u^k||_2 / ||u^k||_2 <= tol_primal
       rel_dual_diff   = ||z^{k+1} - z^k||_2 / ||z^k||_2 <= tol_dual
"""

from __future__ import annotations

import math
import time
from typing import Tuple, Dict, Any, Optional, Union
import torch

from deep_nullspace.operators import TGVOperator, TVOperator
from deep_nullspace.physics import DownscalingPhysics, MRIPhysics


def solve_tv_selection_projected(
    physics: Union[DownscalingPhysics, MRIPhysics],
    f: torch.Tensor,
    tv_op: Optional[TVOperator] = None,
    max_iters: int = 500,
    min_iters: int = 25,
    tol_primal: float = 1e-5,
    tol_dual: float = 1e-5,
    alpha: float = 1.0,
    step_factor: float = 0.99,
    init: Optional[torch.Tensor] = None,
    log_interval: int = 25,
    verbose: bool = False,
    delta: Union[float, torch.Tensor] = 0.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    r"""Solve R_delta(f) = argmin_u { TV(u) | ||K u - f||_2 <= delta } via Projected PDHG.

    When delta = 0, this reduces to the exact selection S_TV(f) = argmin_u { TV(u) | K u = f }.

    Dual-extrapolated update scheme:
        1. z^{k+1} = Pi_{B_alpha}(z^k + sigma * D(u_k))
        2. z_bar^{k+1} = 2 * z^{k+1} - z^k
        3. v^{k+1} = u^k - tau * D^*(z_bar^{k+1})
        4. u^{k+1} = Pi_{F_delta(f)}(v^{k+1})

    Stopping Criterion:
        Terminates when both normalised primal and dual step differences satisfy:
            ||u^{k+1} - u^k||_2 / ||u^k||_2 <= tol_primal
            ||z^{k+1} - z^k||_2 / ||z^k||_2 <= tol_dual
        after at least min_iters iterations.

    Args:
        physics: Forward operator K (DownscalingPhysics or MRIPhysics).
        f: Measurement tensor of shape (B, C, H/s, W/s) or (C, H/s, W/s).
        tv_op: TVOperator instance. If None, instantiates a default.
        max_iters: Maximum PDHG iterations.
        min_iters: Minimum iterations before evaluating early stopping.
        tol_primal: Relative tolerance for primal iterate change ||u^{k+1} - u^k|| / ||u^k||.
        tol_dual: Relative tolerance for dual iterate change ||z^{k+1} - z^k|| / ||z^k||.
        alpha: Dual-ball radius for TV (scales TV norm).
        step_factor: Safety factor in (0, 1) for step sizes.
        init: Initial high-res tensor. If None, uses Morozov-projected pseudoinverse.
        log_interval: Logging frequency.
        verbose: Print progress if True.
        delta: Morozov discrepancy radius >= 0 (0.0 for exact equality constraint).

    Returns:
        u: Final reconstructed high-resolution image tensor.
        history: Dictionary containing convergence diagnostics.
    """
    if tv_op is None:
        tv_op = TVOperator()

    has_batch = (f.ndim == 4)
    if not has_batch:
        f = f.unsqueeze(0)

    is_noisy = isinstance(delta, torch.Tensor) or delta > 0.0

    # Initialise primal variable on F_delta(f)
    if init is None:
        u_dag = physics.A_dagger(f)
        if is_noisy:
            u_k = physics.project_discrepancy_ball(torch.zeros_like(u_dag), f, delta)
        else:
            u_k = u_dag.clone()
    else:
        u_k = init.clone() if init.ndim == 4 else init.unsqueeze(0).clone()
        u_k = physics.project_discrepancy_ball(u_k, f, delta)

    # Initialise dual field z = 0
    B, C, H, W = u_k.shape
    z_k = torch.zeros_like(tv_op.gradient(u_k))

    # Step sizes: tau * sigma * ||D||^2 < 1 (||D||^2 <= 8 for TV)
    norm_D = tv_op.norm_bound()**0.5
    tau = step_factor / norm_D
    sigma = step_factor / norm_D

    f_norm = torch.norm(f).item() + 1e-12

    history = {
        "iteration": [],
        "tv": [],
        "rel_residual": [],
        "rel_primal_diff": [],
        "rel_dual_diff": [],
        "wall_time": [],
    }

    start_time = time.perf_counter()

    for k in range(1, max_iters + 1):
        # 1. Dual proximal step (forward gradient + ball projection)
        du = tv_op.gradient(u_k)
        z_next = tv_op.prox_dual(z_k + sigma * du, alpha=alpha)

        # 2. Dual extrapolation
        z_bar = 2.0 * z_next - z_k

        # 3. Primal unconstrained step
        v = u_k - tau * tv_op.adjoint(z_bar)

        # 4. Exact projection onto F_delta(f) = {u : ||K u - f||_2 <= delta}
        u_next = physics.project_discrepancy_ball(v, f, delta)

        # 5. Compute normalised primal and dual differences
        primal_diff = torch.norm(u_next - u_k).item()
        primal_norm = torch.norm(u_k).item() + 1e-12
        rel_primal_diff = primal_diff / primal_norm

        dual_diff = torch.norm(z_next - z_k).item()
        dual_norm = torch.norm(z_k).item() + 1e-12
        rel_dual_diff = dual_diff / dual_norm

        u_k = u_next
        z_k = z_next

        # Check stopping condition
        converged = (
            k >= min_iters
            and rel_primal_diff <= tol_primal
            and rel_dual_diff <= tol_dual
        )

        if k % log_interval == 0 or k == max_iters or converged:
            res = torch.norm(physics.A(u_k) - f).item() / f_norm
            tv_val = tv_op.tv_norm(u_k)
            elapsed = time.perf_counter() - start_time

            history["iteration"].append(k)
            history["tv"].append(tv_val)
            history["rel_residual"].append(res)
            history["rel_primal_diff"].append(rel_primal_diff)
            history["rel_dual_diff"].append(rel_dual_diff)
            history["wall_time"].append(elapsed)

            if verbose:
                print(
                    f"[Projected PDHG] Iter {k:4d}/{max_iters:4d} | "
                    f"TV: {tv_val:8.2f} | Rel Res: {res:.2e} | "
                    f"Primal Δ: {rel_primal_diff:.2e} | Dual Δ: {rel_dual_diff:.2e} | "
                    f"Time: {elapsed:.2f}s"
                )

        if converged:
            if verbose:
                print(
                    f"[Projected PDHG] Converged at iteration {k}! "
                    f"(rel_primal={rel_primal_diff:.2e} <= {tol_primal:.1e}, "
                    f"rel_dual={rel_dual_diff:.2e} <= {tol_dual:.1e})"
                )
            break

    return u_k if has_batch else u_k.squeeze(0), history


def solve_tv_selection_saddle(
    physics: Union[DownscalingPhysics, MRIPhysics],
    f: torch.Tensor,
    tv_op: Optional[TVOperator] = None,
    max_iters: int = 1000,
    min_iters: int = 50,
    tol_primal: float = 1e-5,
    tol_dual: float = 1e-5,
    tol_res: float = 1e-4,
    alpha: float = 1.0,
    step_factor: float = 0.99,
    init: Optional[torch.Tensor] = None,
    log_interval: int = 50,
    verbose: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Solve S(f) = argmin_u { TV(u) | K u = f } via Saddle-Point PDHG.

    Lagrangian saddle-point formulation:
        min_u max_{p, z} <K u - f, p> + <D u, z> - iota_{B_alpha}(z)

    Iterates:
        1. p^{k+1} = p^k + sigma * (K(u_bar^k) - f)
        2. z^{k+1} = Pi_{B_alpha}(z^k + sigma * D(u_bar^k))
        3. u^{k+1} = u^k - tau * (K^*(p^{k+1}) + D^*(z^{k+1}))
        4. u_bar^{k+1} = 2 * u^{k+1} - u^k

    Stopping Criterion:
        Terminates when normalised primal and combined dual differences satisfy:
            ||u^{k+1} - u^k||_2 / ||u^k||_2 <= tol_primal
            ||xi^{k+1} - xi^k||_2 / ||xi^k||_2 <= tol_dual  where xi = (p, z)
            and ||K u^{k+1} - f||_2 / ||f||_2 <= tol_res
        after at least min_iters iterations.

    Args:
        physics: Downscaling forward operator K.
        f: Measurement tensor of shape (B, C, H/s, W/s) or (C, H/s, W/s).
        tv_op: TVOperator instance. If None, instantiates a default.
        max_iters: Maximum PDHG iterations.
        min_iters: Minimum iterations before evaluating early stopping.
        tol_primal: Relative tolerance for primal iterate change.
        tol_dual: Relative tolerance for dual iterate change (combined p and z).
        tol_res: Relative measurement residual tolerance for feasibility.
        alpha: Dual-ball radius for TV.
        step_factor: Safety factor in (0, 1) for step sizes.
        init: Initial high-res tensor. If None, initialises to pseudoinverse.
        log_interval: Logging frequency.
        verbose: Print progress if True.

    Returns:
        u: Final reconstructed high-resolution image tensor.
        history: Dictionary containing convergence diagnostics.
    """
    if tv_op is None:
        tv_op = TVOperator()

    has_batch = (f.ndim == 4)
    if not has_batch:
        f = f.unsqueeze(0)

    # Initialise primal variable
    if init is None:
        u_k = physics.A_dagger(f).clone()
    else:
        u_k = init.clone() if init.ndim == 4 else init.unsqueeze(0).clone()

    u_bar = u_k.clone()
    B, C, H, W = u_k.shape

    # Dual variables: p (measurement) and z (spatial gradient)
    p_k = torch.zeros_like(f)
    z_k = torch.zeros_like(tv_op.gradient(u_k))

    # Step sizes: tau * sigma * (||K||^2 + ||D||^2) < 1
    L = (physics.norm_sq + tv_op.norm_bound())**0.5
    tau = step_factor / L
    sigma = step_factor / L

    f_norm = torch.norm(f).item() + 1e-12

    history = {
        "iteration": [],
        "tv": [],
        "rel_residual": [],
        "rel_primal_diff": [],
        "rel_dual_diff": [],
        "wall_time": [],
    }

    start_time = time.perf_counter()

    for k in range(1, max_iters + 1):
        # 1. Dual measurement step
        p_next = p_k + sigma * (physics.A(u_bar) - f)

        # 2. Dual TV gradient step
        z_cand = z_k + sigma * tv_op.gradient(u_bar)
        z_next = tv_op.prox_dual(z_cand, alpha=alpha)

        # 3. Primal step
        grad_primal = physics.A_adjoint(p_next) + tv_op.adjoint(z_next)
        u_next = u_k - tau * grad_primal

        # 4. Extrapolation
        u_bar = 2.0 * u_next - u_k

        # 5. Normalised primal difference
        primal_diff = torch.norm(u_next - u_k).item()
        primal_norm = torch.norm(u_k).item() + 1e-12
        rel_primal_diff = primal_diff / primal_norm

        # 6. Combined normalised dual difference: xi = (p, z)
        dp_sq = torch.sum((p_next - p_k) ** 2)
        dz_sq = torch.sum((z_next - z_k) ** 2)
        p_norm_sq = torch.sum(p_k ** 2)
        z_norm_sq = torch.sum(z_k ** 2)
        dual_norm = torch.sqrt(p_norm_sq + z_norm_sq).item() + 1e-12
        rel_dual_diff = torch.sqrt(dp_sq + dz_sq).item() / dual_norm

        # Relative measurement residual
        res = torch.norm(physics.A(u_next) - f).item() / f_norm

        u_k = u_next
        p_k = p_next
        z_k = z_next

        # Check stopping condition
        converged = (
            k >= min_iters
            and rel_primal_diff <= tol_primal
            and rel_dual_diff <= tol_dual
            and res <= tol_res
        )

        if k % log_interval == 0 or k == max_iters or converged:
            tv_val = tv_op.tv_norm(u_k)
            elapsed = time.perf_counter() - start_time

            history["iteration"].append(k)
            history["tv"].append(tv_val)
            history["rel_residual"].append(res)
            history["rel_primal_diff"].append(rel_primal_diff)
            history["rel_dual_diff"].append(rel_dual_diff)
            history["wall_time"].append(elapsed)

            if verbose:
                print(
                    f"[Saddle PDHG] Iter {k:4d}/{max_iters:4d} | "
                    f"TV: {tv_val:8.2f} | Rel Res: {res:.2e} | "
                    f"Primal Δ: {rel_primal_diff:.2e} | Dual Δ: {rel_dual_diff:.2e} | "
                    f"Time: {elapsed:.2f}s"
                )

        if converged:
            if verbose:
                print(
                    f"[Saddle PDHG] Converged at iteration {k}! "
                    f"(rel_primal={rel_primal_diff:.2e} <= {tol_primal:.1e}, "
                    f"rel_dual={rel_dual_diff:.2e} <= {tol_dual:.1e}, "
                    f"res={res:.2e} <= {tol_res:.1e})"
                )
            break

    return u_k if has_batch else u_k.squeeze(0), history


def solve_tv_selection(
    physics: Union[DownscalingPhysics, MRIPhysics],
    f: torch.Tensor,
    method: str = "auto",
    **kwargs: Any,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Unified entry point for computing the TV selection operator S(f).

    Args:
        physics: Union[DownscalingPhysics, MRIPhysics] operator K.
        f: Measurement tensor.
        method: 'projected', 'saddle', or 'auto'.
                If 'auto', uses 'projected' when an exact projection is available
                (decimation or MRI), and 'saddle' otherwise.
        **kwargs: Arguments forwarded to the chosen solver.

    Returns:
        u: Solution tensor.
        history: Convergence metrics dictionary.
    """
    if method == "auto":
        method = "projected" if physics.has_exact_projection else "saddle"

    if method == "projected":
        return solve_tv_selection_projected(physics, f, **kwargs)
    elif method == "saddle":
        return solve_tv_selection_saddle(physics, f, **kwargs)
    else:
        raise ValueError(f"Unknown solver method '{method}'. Choose 'projected' or 'saddle'.")


def solve_tgv_selection_projected(
    physics: Union[DownscalingPhysics, MRIPhysics],
    f: torch.Tensor,
    tgv_op: Optional[TGVOperator] = None,
    max_iters: int = 500,
    min_iters: int = 25,
    tol_primal: float = 1e-5,
    tol_dual: float = 1e-5,
    step_factor: float = 0.99,
    init: Optional[torch.Tensor] = None,
    log_interval: int = 25,
    verbose: bool = False,
    delta: Union[float, torch.Tensor] = 0.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    r"""Solve R_{delta, TGV}(f) = argmin_u { TGV^2(u) | ||K u - f||_2 <= delta } via Projected PDHG.

    Dual-extrapolated update scheme:
        1. p^{k+1} = Pi_{B_{alpha1}}(p^k + sigma * (D u^k - w^k))
        2. q^{k+1} = Pi_{B_{alpha0}}(q^k + sigma * E w^k)
        3. p_bar = 2 p^{k+1} - p^k,  q_bar = 2 q^{k+1} - q^k
        4. u^{k+1} = Pi_{F_delta(f)}(u^k - tau * D^* p_bar)
        5. w^{k+1} = w^k - tau * (-p_bar + E^* q_bar)
    """
    if tgv_op is None:
        tgv_op = TGVOperator()

    has_batch = (f.ndim == 4)
    if not has_batch:
        f = f.unsqueeze(0)

    is_noisy = isinstance(delta, torch.Tensor) or delta > 0.0
    if init is None:
        u_dag = physics.A_dagger(f)
        u_k = physics.project_discrepancy_ball(torch.zeros_like(u_dag), f, delta) if is_noisy else u_dag.clone()
    else:
        u_k = init.clone() if init.ndim == 4 else init.unsqueeze(0).clone()
        u_k = physics.project_discrepancy_ball(u_k, f, delta)

    b, c, h, wid = u_k.shape
    w_k = torch.zeros((b, c, 2, h, wid), dtype=u_k.dtype, device=u_k.device)
    p_k = torch.zeros_like(w_k)
    q_k = torch.zeros((b, c, 3, h, wid), dtype=u_k.dtype, device=u_k.device)

    L = tgv_op.norm_bound() ** 0.5
    tau = step_factor / L
    sigma = step_factor / L
    f_norm = torch.norm(f).item() + 1e-12

    history = {
        "iteration": [], "tgv": [], "rel_residual": [],
        "rel_primal_diff": [], "rel_dual_diff": [], "wall_time": [],
    }
    start_time = time.perf_counter()

    for k in range(1, max_iters + 1):
        # 1. Dual updates
        p_next = tgv_op.prox_dual_p(p_k + sigma * (tgv_op.tv_op.gradient(u_k) - w_k))
        q_next = tgv_op.prox_dual_q(q_k + sigma * tgv_op.sym_gradient(w_k))

        # 2. Dual extrapolation
        p_bar = 2.0 * p_next - p_k
        q_bar = 2.0 * q_next - q_k

        # 3. Primal updates + exact projection onto F_delta(f)
        u_next = physics.project_discrepancy_ball(
            u_k - tau * tgv_op.tv_op.adjoint(p_bar), f, delta
        )
        w_next = w_k - tau * (-p_bar + tgv_op.sym_adjoint(q_bar))

        # 4. Normalised primal/dual step differences
        du_sq = ((u_next - u_k) ** 2).sum() + ((w_next - w_k) ** 2).sum()
        u_sq = (u_k ** 2).sum() + (w_k ** 2).sum()
        rel_primal = (du_sq.sqrt() / (u_sq.sqrt() + 1e-12)).item()

        dp_sq = ((p_next - p_k) ** 2).sum() + ((q_next - q_k) ** 2).sum()
        p_sq = (p_k ** 2).sum() + (q_k ** 2).sum()
        rel_dual = (dp_sq.sqrt() / (p_sq.sqrt() + 1e-12)).item()

        u_k, w_k, p_k, q_k = u_next, w_next, p_next, q_next

        converged = k >= min_iters and rel_primal <= tol_primal and rel_dual <= tol_dual
        if k % log_interval == 0 or k == max_iters or converged:
            res = torch.norm(physics.A(u_k) - f).item() / f_norm
            tgv_val = tgv_op.tgv_value(u_k, w_k)
            elapsed = time.perf_counter() - start_time
            history["iteration"].append(k)
            history["tgv"].append(tgv_val)
            history["rel_residual"].append(res)
            history["rel_primal_diff"].append(rel_primal)
            history["rel_dual_diff"].append(rel_dual)
            history["wall_time"].append(elapsed)
            if verbose:
                print(
                    f"[TGV PDHG] Iter {k:4d}/{max_iters:4d} | TGV: {tgv_val:8.2f} | "
                    f"Rel Res: {res:.2e} | Primal Δ: {rel_primal:.2e} | Dual Δ: {rel_dual:.2e} | Time: {elapsed:.2f}s"
                )
        if converged:
            break

    return u_k if has_batch else u_k.squeeze(0), history
