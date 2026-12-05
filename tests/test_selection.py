"""Unit tests for selection operators and PDHG optimization."""

import torch
from deep_nullspace.physics import DownscalingPhysics, InpaintingPhysics, SinglePixelPhysics, fwht_ortho
from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.networks import UNet
from deep_nullspace.training import residual_loss
from deep_nullspace.operators import TGVOperator, TVOperator
from deep_nullspace.selection import (
    MoorePenroseSelector,
    TotalVariationSelector,
    TGVSelector,
    ProjectedInterpolationSelector,
    build_selector,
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


def test_tgv_operator_and_selector():
    tgv_op = TGVOperator(alpha1=1.0, alpha0=2.0)
    assert tgv_op.verify_adjointness((2, 1, 32, 32)) < 1e-6

    physics = DownscalingPhysics(img_size=(1, 32, 32), factor=4, filter=None)
    # Smooth linear ramp: TGV^2 should recover it much more accurately than piecewise-constant TV
    y = torch.linspace(0.0, 1.0, 32).view(1, 1, 32, 1).expand(1, 1, 32, 32)
    x = torch.linspace(0.0, 1.0, 32).view(1, 1, 1, 32).expand(1, 1, 32, 32)
    u_ramp = 0.5 * (x + y)
    f = physics.A(u_ramp)

    tgv_sel = build_selector(physics, "tgv", max_iters=500, tol_step=1e-5)
    tv_sel = build_selector(physics, "tv", max_iters=500, tol_step=1e-5)
    assert isinstance(tgv_sel, TGVSelector)

    u_tgv = tgv_sel(f)
    u_tv = tv_sel(f)
    assert calculate_relative_residual(physics.A(u_tgv), f) < 1e-6
    assert (u_tgv - u_ramp).pow(2).mean().item() < (u_tv - u_ramp).pow(2).mean().item()


def test_inpainting_physics_and_range_penalty():
    torch.manual_seed(0)
    physics = InpaintingPhysics((1, 32, 32), missing_fraction=0.9, seed=7)
    assert abs(physics.mask.mean().item() - 0.1) < 0.05
    assert physics.verify_adjointness() < 1e-6

    u = torch.rand(2, 1, 32, 32)
    f = physics.A(u)
    for kind in ("mp", "tv", "tgv"):
        sel = build_selector(physics, kind, max_iters=60, tol_step=1e-4)
        s = sel(f)
        assert calculate_relative_residual(physics.A(s), f) < 1e-5

    model = GeneralisedDNSN(
        physics, build_selector(physics, "mp"),
        UNet(1, 1, base_channels=2, use_fft=False), subtract_selection=False,
    )
    # Perturb output layer slightly so T_theta != 0 and range penalty is strictly positive
    with torch.no_grad():
        model.network.outc.weight.fill_(0.1)
    base = physics.A_dagger(f)
    l_base = residual_loss(model, u, base, loss="mse", range_penalty=0.0, f=f)
    l_pen = residual_loss(model, u, base, loss="mse", range_penalty=0.5, f=f)
    expected = l_base + 0.5 * physics.A(model.hallucinate(base)).square().mean()
    assert torch.allclose(l_pen, expected, atol=1e-6)
    l_pen.backward()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.network.parameters())


def test_single_pixel_hadamard_and_selectors():
    torch.manual_seed(0)
    v = torch.randn(2, 1, 64)
    assert torch.allclose(fwht_ortho(fwht_ortho(v)), v, atol=1e-5)

    for matrix in ("scrambled_hadamard", "hadamard", "gaussian"):
        phys = SinglePixelPhysics((1, 32, 32), compression=0.9, forward_matrix=matrix, seed=5)
        assert phys.num_measurements == round(0.1 * 32 * 32)
        assert phys.verify_adjointness() < 1e-5

        u = torch.rand(2, 1, 32, 32)
        f = phys.A(u)
        assert f.shape == (2, 1, 1, phys.num_measurements)
        # Exact pseudoinverse: K K^\dagger = I_M
        assert torch.allclose(phys.A(phys.A_dagger(f)), f, atol=1e-4)
        if matrix in ("scrambled_hadamard", "hadamard"):
            assert 0 in phys.row_idx.tolist(), f"{matrix} must include DC row 0"
            assert torch.allclose(phys.A_dagger(f).mean(dim=(-2, -1)), u.mean(dim=(-2, -1)), atol=1e-5)

        for kind in ("mp", "tv"):
            sel = build_selector(phys, kind, max_iters=60, tol_step=1e-4)
            s = sel(f)
            assert calculate_relative_residual(phys.A(s), f) < 1e-5
            model = GeneralisedDNSN(phys, sel, UNet(1, 1, base_channels=2, use_fft=False))
            with torch.no_grad():
                out = model(f, base=s)
            assert calculate_relative_residual(phys.A(out), f) < 1e-5
