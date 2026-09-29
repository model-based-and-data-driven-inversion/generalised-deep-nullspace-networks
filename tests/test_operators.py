"""Unit tests for discrete spatial TV operators."""

import torch
from deep_nullspace.operators import TVOperator


def test_tv_gradient_and_adjoint_shapes():
    tv_op = TVOperator()
    u = torch.randn(2, 3, 32, 32)
    grad = tv_op.gradient(u)
    assert grad.shape == (2, 3, 2, 32, 32)

    div = tv_op.adjoint(grad)
    assert div.shape == (2, 3, 32, 32)


def test_tv_adjointness():
    tv_op = TVOperator()
    for shape in [(1, 1, 16, 16), (2, 3, 32, 32), (1, 3, 48, 64)]:
        rel_err = tv_op.verify_adjointness(shape=shape)
        assert rel_err < 1e-5, f"Adjointness failed for shape {shape} with error {rel_err}"


def test_tv_prox_dual():
    tv_op = TVOperator()
    z = torch.randn(2, 3, 2, 32, 32) * 5.0
    alpha = 1.5
    z_proj = tv_op.prox_dual(z, alpha=alpha)

    # Norm along gradient dimension (dim 2) should be <= alpha + eps
    norms = torch.sqrt(torch.sum(z_proj**2, dim=2) + 1e-12)
    assert torch.all(norms <= alpha + 1e-5)


def test_tv_norm_nonnegativity():
    tv_op = TVOperator()
    u = torch.randn(2, 3, 32, 32)
    tv_val = tv_op.tv_norm(u)
    assert tv_val >= 0.0

    # TV of constant image must be 0
    u_const = torch.ones(1, 3, 32, 32) * 0.5
    tv_const = tv_op.tv_norm(u_const)
    assert tv_const < 1e-4
