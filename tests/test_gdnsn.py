"""Unit tests for the U-Net backbone and the generalised DNSN."""

import torch
from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.selection import MoorePenroseSelector, TotalVariationSelector
from deep_nullspace.networks import UNet
from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.metrics import calculate_relative_residual


def _random_head_unet(channels: int) -> UNet:
    """Small U-Net whose zero-initialised head is randomised, so T_theta != 0."""
    torch.manual_seed(0)
    net = UNet(in_channels=channels, out_channels=channels, base_channels=8)
    torch.nn.init.normal_(net.outc.weight, std=5.0)
    net.eval()
    return net


def test_unet_shape_and_zero_init():
    net = UNet(in_channels=3, out_channels=3, base_channels=8)
    x = torch.rand(2, 3, 32, 32)
    y = net(x)
    assert y.shape == x.shape, f"UNet output shape {tuple(y.shape)} != {tuple(x.shape)}"
    assert torch.count_nonzero(y) == 0, "Zero-initialised head must give T_theta = 0"


def test_gdnsn_with_moore_penrose_is_classical_dnsn():
    img_size = (3, 32, 32)
    physics = DownscalingPhysics(img_size=img_size, factor=2, filter=None)
    net = _random_head_unet(3)
    model = GeneralisedDNSN(physics, MoorePenroseSelector(physics), net)

    torch.manual_seed(1)
    f = physics.A(torch.rand(2, *img_size))
    with torch.no_grad():
        out = model(f)
        base = physics.A_dagger(f)
        t = net(base)
        dnsn = base + t - physics.A_dagger(physics.A(t))

    assert torch.allclose(out, dnsn, atol=1e-6), "S = K^dagger must recover the classical DNSN"


def test_gdnsn_tv_data_consistency():
    img_size = (3, 32, 32)
    physics = DownscalingPhysics(img_size=img_size, factor=2, filter=None)
    selector = TotalVariationSelector(physics, max_iters=100, method="projected")
    model = GeneralisedDNSN(physics, selector, _random_head_unet(3))

    torch.manual_seed(2)
    f = physics.A(torch.rand(2, *img_size))
    with torch.no_grad():
        base = model.select(f)
        out = model(f, base=base)
        t = model.hallucinate(base)

    # The hallucination changes the measurements, the generalised DNSN does not.
    res_t = calculate_relative_residual(physics.A(base + t), f)
    res_out = calculate_relative_residual(physics.A(out), f)
    assert res_t > 1e-2, f"Test network too weak to violate consistency: {res_t}"
    assert res_out < 1e-6, f"G-DNSN not data consistent: {res_out}"


def test_gdnsn_direct_residual_baseline_and_target():
    img_size = (1, 32, 32)
    physics = DownscalingPhysics(img_size=img_size, factor=4, filter=None)
    selector = TotalVariationSelector(physics, max_iters=100, method="projected")
    net = _random_head_unet(1)
    model = GeneralisedDNSN(physics, selector, net, subtract_selection=False)

    torch.manual_seed(3)
    u = torch.rand(2, *img_size)
    f = physics.A(u)
    with torch.no_grad():
        base = model.select(f)
        out = model(f, base=base)
    assert torch.allclose(out, base + net(base)), "Direct baseline must be S(f) + T_theta(f)"

    # The residual target u - S(K u) is invisible to the measurements.
    target = model.residual_target(u)
    leak = physics.A(target).abs().max().item()
    assert leak < 1e-6, f"Residual target not in N(K): max |K r| = {leak}"


def test_gdnsn_gradients_reach_network():
    img_size = (1, 32, 32)
    physics = DownscalingPhysics(img_size=img_size, factor=2, filter=None)
    selector = TotalVariationSelector(physics, max_iters=20, method="projected")
    net = _random_head_unet(1)
    net.train()
    model = GeneralisedDNSN(physics, selector, net)

    torch.manual_seed(4)
    u = torch.rand(2, *img_size)
    f = physics.A(u)
    loss = ((model(f) - u) ** 2).mean()
    loss.backward()
    grad = net.outc.weight.grad
    assert grad is not None and grad.abs().sum() > 0, "No gradient reached the network"
