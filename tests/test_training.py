"""Unit tests for residual training, validation and checkpointing."""

import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.selection import TotalVariationSelector
from deep_nullspace.networks import UNet
from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.data import load_centre_crops, compute_selection_pairs
from deep_nullspace.training import residual_loss, train_epoch, evaluate, fit, load_checkpoint

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGES = [ROOT / "data" / "bsds_106047.jpg", ROOT / "data" / "bsds_250087.jpg"]


def _toy_setup():
    torch.manual_seed(0)
    physics = DownscalingPhysics(img_size=(1, 32, 32), factor=2, filter=None)
    selector = TotalVariationSelector(physics, max_iters=100, method="projected")
    u = load_centre_crops(SAMPLE_IMAGES, size=32, grayscale=True)
    pairs = compute_selection_pairs(u, physics, selector, verbose=False)
    loader = DataLoader(TensorDataset(pairs["u"], pairs["f"], pairs["selection"]), batch_size=2)
    model = GeneralisedDNSN(physics, selector, UNet(1, 1, base_channels=8))
    return model, loader, pairs


def test_residual_loss_matches_definition():
    model, _, pairs = _toy_setup()
    torch.nn.init.normal_(model.network.outc.weight, std=0.1)
    u, base = pairs["u"], pairs["selection"]
    with torch.no_grad():
        expected = ((model.network(base) - (u - base)) ** 2).mean()
        value = residual_loss(model, u, base, "mse")
    assert torch.allclose(value, expected), f"MSE residual loss {value} != {expected}"
    # Zero-initialised head: the loss equals the energy of the residual target.
    model.network.outc.weight.data.zero_()
    with torch.no_grad():
        assert torch.allclose(residual_loss(model, u, base, "mse"), ((u - base) ** 2).mean())


def test_training_reduces_residual_loss():
    model, loader, pairs = _toy_setup()
    optimizer = torch.optim.Adam(model.network.parameters(), lr=1e-3)
    # Measure with batch statistics: two images are too few for BatchNorm's
    # running statistics to settle within a few steps.
    before = residual_loss(model, pairs["u"], pairs["selection"]).item()
    for _ in range(30):
        train_epoch(model, loader, optimizer)
    with torch.no_grad():
        model.network.train()
        after = residual_loss(model, pairs["u"], pairs["selection"]).item()
    assert after < 0.5 * before, f"Residual loss did not decrease enough: {before} -> {after}"


def test_evaluate_metrics_and_consistency():
    model, loader, _ = _toy_setup()
    torch.nn.init.normal_(model.network.outc.weight, std=1.0)
    metrics = evaluate(model, loader)
    expected = {"loss", "psnr_selection", "psnr_direct", "psnr_gdnsn", "max_rel_residual"}
    assert set(metrics) == expected, f"Unexpected metric keys {set(metrics)}"
    assert metrics["max_rel_residual"] < 1e-6, f"G-DNSN output not feasible: {metrics}"


def test_fit_writes_restorable_checkpoints():
    model, loader, _ = _toy_setup()
    with tempfile.TemporaryDirectory() as tmp:
        summary = fit(model, loader, loader, tmp, {"note": "toy"}, epochs=2, lr=1e-3,
                      patience=None, log=lambda _: None)
        assert (Path(tmp) / "best.pt").exists() and (Path(tmp) / "last.pt").exists()
        fresh = GeneralisedDNSN(model.physics, model.selector, UNet(1, 1, base_channels=8))
        checkpoint = load_checkpoint(Path(tmp) / "last.pt", fresh)

    assert summary["epochs_run"] == 2 and checkpoint["epoch"] == 2, "Wrong number of epochs"
    assert checkpoint["config"]["note"] == "toy", "Run config not stored in checkpoint"
    for a, b in zip(model.network.state_dict().values(), fresh.network.state_dict().values()):
        assert torch.equal(a.cpu(), b.cpu()), "Restored weights differ from trained weights"
