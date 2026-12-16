"""Unit tests for DownscalingPhysics operator."""

import torch
from deep_nullspace.physics import DownscalingPhysics


def test_downscaling_shapes_and_adjoint():
    img_size = (3, 32, 32)
    factor = 2
    physics = DownscalingPhysics(img_size=img_size, factor=factor, filter=None)

    u = torch.randn(2, *img_size)
    f = physics.A(u)
    assert f.shape == (2, 3, 16, 16)

    u_adj = physics.A_adjoint(f)
    assert u_adj.shape == (2, 3, 32, 32)

    rel_err = physics.verify_adjointness(batch_size=2)
    assert rel_err < 1e-4, f"Adjoint check failed with rel_err={rel_err}"


def test_downscaling_dagger_exact_consistency():
    img_size = (3, 32, 32)
    factor = 2
    physics = DownscalingPhysics(img_size=img_size, factor=factor, filter=None)

    y = torch.randn(2, 3, 16, 16)
    u_dag = physics.A_dagger(y)
    y_rec = physics.A(u_dag)

    rel_err = torch.norm(y_rec - y) / torch.norm(y)
    assert rel_err < 1e-6, f"A A_dagger y != y: error {rel_err}"


def test_downscaling_projection():
    img_size = (3, 32, 32)
    factor = 2
    physics = DownscalingPhysics(img_size=img_size, factor=factor, filter=None)

    u_rand = torch.randn(1, *img_size)
    f_target = torch.randn(1, 3, 16, 16)

    u_proj = physics.project_feasible(u_rand, f_target)
    f_proj = physics.A(u_proj)

    rel_err = torch.norm(f_proj - f_target) / torch.norm(f_target)
    assert rel_err < 1e-6, f"Projected image does not satisfy K u = f: {rel_err}"
