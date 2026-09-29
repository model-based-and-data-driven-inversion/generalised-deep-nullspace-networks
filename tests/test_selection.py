"""Unit tests for selection operators and PDHG optimization."""

import torch
from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.operators import TVOperator
from deep_nullspace.selection import (
    MoorePenroseSelector,
    TotalVariationSelector,
    ProjectedInterpolationSelector,
)
from deep_nullspace.metrics import calculate_relative_residual, calculate_tv, calculate_l2_norm


def test_selection_operators_feasibility_and_optimality():
    img_size = (3, 32, 32)
    factor = 2
    physics = DownscalingPhysics(img_size=img_size, factor=factor, filter=None)
    tv_op = TVOperator()

    torch.manual_seed(42)
    u_true = torch.rand(1, *img_size)
    g = physics.A(u_true)

    # 1. Moore-Penrose selector
    mp_selector = MoorePenroseSelector(physics)
    u_mp = mp_selector(g)

    # 2. TV selector
    tv_selector = TotalVariationSelector(physics, tv_op=tv_op, max_iters=250, method="projected")
    u_tv = tv_selector(g)

    # 3. Projected interpolation selector
    interp_selector = ProjectedInterpolationSelector(physics, mode="bicubic")
    u_other = interp_selector(g)

    # All three must strictly reproduce measurements: K u = g
    res_mp = calculate_relative_residual(physics.A(u_mp), g)
    res_tv = calculate_relative_residual(physics.A(u_tv), g)
    res_other = calculate_relative_residual(physics.A(u_other), g)

    assert res_mp < 1e-6, f"Moore-Penrose not feasible: {res_mp}"
    assert res_tv < 1e-6, f"TV selector not feasible: {res_tv}"
    assert res_other < 1e-6, f"Interpolation selector not feasible: {res_other}"

    # Verify L2 minimality: Moore-Penrose must have smallest L2 norm
    l2_mp = calculate_l2_norm(u_mp)
    l2_tv = calculate_l2_norm(u_tv)
    l2_other = calculate_l2_norm(u_other)
    assert l2_mp <= l2_tv + 1e-5, f"Moore-Penrose L2 norm ({l2_mp}) not <= TV ({l2_tv})"
    assert l2_mp <= l2_other + 1e-5, f"Moore-Penrose L2 norm ({l2_mp}) not <= Other ({l2_other})"

    # Verify TV reduction: TV selector must have significantly lower TV than Moore-Penrose
    tv_mp = calculate_tv(u_mp, tv_op)
    tv_tv = calculate_tv(u_tv, tv_op)
    assert tv_tv < 0.6 * tv_mp, f"TV selector ({tv_tv}) did not reduce TV significantly below Moore-Penrose ({tv_mp})"
