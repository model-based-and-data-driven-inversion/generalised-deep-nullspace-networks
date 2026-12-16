"""MRI algebra, cache reproducibility, and residual training without downloads."""

import tempfile
from pathlib import Path

import torch

from deep_nullspace.physics import DownscalingPhysics, MRIPhysics
from deep_nullspace.data import (
    prepare_mri_selection_data, prepare_noisy_mri_selection_data,
    add_mri_kspace_noise, SelectionPairDataset,
    mri_physics_from_metadata, selector_from_metadata,
)
from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.mri import evaluate_mri, restore_mri_model, train_mri_model
from deep_nullspace.networks import UNet
from deep_nullspace.operators import TVOperator
from deep_nullspace.selection import build_selector
from deep_nullspace.training import joint_residual_loss, residual_loss


def test_mri_algebra_and_selectors():
    torch.manual_seed(42)
    physics = MRIPhysics((2, 32, 32), seed=7)
    assert torch.equal(physics.mask, MRIPhysics((2, 32, 32), seed=7).mask)
    u = torch.randn(2, 2, 32, 32)
    f = physics.A(u)
    assert f.shape == u.shape
    assert physics.verify_adjointness() < 1e-5
    assert torch.allclose(physics.A(u[0]), f[0], atol=1e-6)
    # Compare against the defining centred orthonormal Fourier transform.
    z = torch.complex(u[:, 0], u[:, 1])
    k = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(z, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))
    expected = torch.stack((k.real, k.imag), dim=1) * physics.mask
    assert torch.allclose(f, expected, atol=1e-6)
    projected = physics.project_feasible(torch.randn_like(u), f)
    assert torch.allclose(physics.A(projected), f, atol=2e-6)
    assert torch.allclose(physics.project_feasible(projected, f), projected, atol=2e-6)
    for kind in ("mp", "tv"):
        selector = build_selector(physics, kind, max_iters=5)
        selected = selector(f)
        assert torch.allclose(physics.A(selected), f, atol=2e-6)
        model = GeneralisedDNSN(physics, selector, UNet(2, 2, base_channels=2))
        loss = residual_loss(model, u, selected)
        loss.backward()
        assert any(p.grad is not None and p.grad.norm() > 0 for p in model.network.parameters())
        with torch.no_grad():
            out = model(f, base=selected)
        assert torch.allclose(physics.A(out), f, atol=3e-6)
    # Invalid weighted or channel-dependent masks would invalidate K^dagger=K*.
    for mask in (torch.full((32, 32), 0.5), torch.ones(2, 32, 32), torch.zeros(32, 32)):
        try:
            MRIPhysics((2, 32, 32), mask=mask)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid mask accepted")


def test_mri_cache_roundtrip():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        torch.save(torch.rand(5, 32, 32), root / "local.pt")
        paths = prepare_mri_selection_data(
            root, root / "cache", size=32, file_name="local.pt", train_percent=0.6,
            batch_size=2, seed=31,
        )
        train, test = (SelectionPairDataset(paths[s]) for s in ("train", "test"))
        assert (len(train), len(test)) == (3, 2)
        assert set(train.metadata["names"]).isdisjoint(test.metadata["names"])
        assert len(train.metadata["source_sha256"]) == 64
        assert torch.equal(train.metadata["mask"], test.metadata["mask"])
        restored = mri_physics_from_metadata(train.metadata)
        selector = selector_from_metadata(restored, train.metadata)
        assert torch.allclose(restored.A(train.u), train.f)
        assert torch.allclose(selector(train.f), train.selection)
        assert torch.allclose(train.u[:, 1], torch.zeros_like(train.u[:, 1]))
        assert torch.allclose(train.u.square().sum(1).sqrt().flatten(1).amax(1), torch.ones(3))


def test_morozov_discrepancy_and_joint_training():
    torch.manual_seed(0)
    physics = MRIPhysics((2, 32, 32), seed=3)
    u = torch.randn(3, 2, 32, 32)
    f = physics.A(u)

    # 1. Bounded k-space noise respects mask and ||eta||_2 <= delta per sample
    f_noisy, delta = add_mri_kspace_noise(f, physics.mask, noise_std=0.05, seed=11)
    assert delta > 0.0
    eta = f_noisy - f
    assert torch.allclose(eta * (1.0 - physics.mask), torch.zeros_like(eta))
    assert (eta.flatten(1).norm(dim=1) <= delta + 1e-5).all()

    # 2. Discrepancy ball projection (MRI & Downscaling)
    cand = torch.randn_like(u)
    proj = physics.project_discrepancy_ball(cand, f_noisy, delta=delta)
    assert ((physics.A(proj) - f_noisy).flatten(1).norm(dim=1) <= delta + 1e-4).all()
    assert torch.allclose(physics.project_discrepancy_ball(proj, f_noisy, delta=delta), proj, atol=1e-5)
    assert torch.allclose(physics.project_discrepancy_ball(cand, f, delta=0.0), physics.project_feasible(cand, f), atol=1e-6)

    ds_phys = DownscalingPhysics((1, 16, 16), factor=2, filter=None)
    u_ds = torch.randn(2, 1, 16, 16)
    f_ds = ds_phys.A(u_ds)
    p_ds = ds_phys.project_discrepancy_ball(torch.randn_like(u_ds), f_ds, delta=0.5)
    assert ((ds_phys.A(p_ds) - f_ds).flatten(1).norm(dim=1) <= 0.5 + 1e-4).all()

    # 3. Morozov selectors R_delta (MP & TV): feasible and strictly smoother than exact S(f_noisy)
    tv_op = TVOperator()
    for kind in ("mp", "tv"):
        exact_sel = build_selector(physics, kind, max_iters=60, tol_step=1e-4, delta=0.0)
        morozov_sel = build_selector(physics, kind, max_iters=60, tol_step=1e-4, delta=delta)
        s_exact = exact_sel(f_noisy)
        r_delta = morozov_sel(f_noisy)
        assert ((physics.A(r_delta) - f_noisy).flatten(1).norm(dim=1) <= delta + 1e-3).all()
        if kind == "mp":
            assert r_delta.norm() < s_exact.norm()
        else:
            assert tv_op.tv_norm(r_delta) < tv_op.tv_norm(s_exact)

        # Eq. 7 regularised G-DNSN runs cleanly
        model = GeneralisedDNSN(physics, morozov_sel, UNet(2, 2, base_channels=2))
        l_clean = residual_loss(model, u, exact_sel(f))
        l_noisy = residual_loss(model, u, r_delta)
        l_joint = joint_residual_loss(model, (u, exact_sel(f)), (u, r_delta), lam=0.4)
        assert torch.allclose(l_joint, 0.6 * l_clean + 0.4 * l_noisy, atol=1e-6)
        with torch.no_grad():
            recon = model(f_noisy, base=r_delta)
        assert recon.shape == u.shape

    # 4. End-to-end noisy cache, 1-epoch joint training, and checkpoint restoration
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        torch.save(torch.rand(5, 32, 32), root / "local.pt")
        clean_paths = prepare_mri_selection_data(
            root, root / "cache", size=32, file_name="local.pt", train_percent=0.6,
            selector="mp", batch_size=2, seed=5,
        )
        noisy_paths = prepare_noisy_mri_selection_data(
            clean_paths, root / "cache", noise_std=0.05, noise_seed=5, batch_size=2, verbose=False,
        )
        clean_tr = SelectionPairDataset(clean_paths["train"])
        noisy_tr = SelectionPairDataset(noisy_paths["train"])
        noisy_te = SelectionPairDataset(noisy_paths["test"])
        assert noisy_tr.metadata["delta"] > 0.0

        phys = mri_physics_from_metadata(noisy_tr.metadata)
        sel = selector_from_metadata(phys, noisy_tr.metadata)
        assert sel.delta == noisy_tr.metadata["delta"]
        net = UNet(2, 2, base_channels=2)
        model = GeneralisedDNSN(phys, sel, net)
        tr_clean_loader = torch.utils.data.DataLoader(clean_tr, batch_size=2, shuffle=False)
        tr_noisy_loader = torch.utils.data.DataLoader(noisy_tr, batch_size=2, shuffle=False)
        te_noisy_loader = torch.utils.data.DataLoader(noisy_te, batch_size=2, shuffle=False)
        cfg = {
            "selector": "mp", "loss": "mse", "base_channels": 2, "epochs": 1,
            "lr": 1e-3, "seed": 5, "batch_size": 2, "lambda": 0.5,
            "cache_metadata": noisy_tr.metadata,
            "train_cache": str(noisy_paths["train"]), "test_cache": str(noisy_paths["test"]),
        }
        res = train_mri_model(
            model, tr_clean_loader, te_noisy_loader, root / "run", cfg,
            epochs=1, lr=1e-3, noisy_train_loader=tr_noisy_loader, lam=0.5, log_tensorboard=False,
        )
        assert (root / "run" / "best.pt").exists()
        assert len(res["history"]) == 2
        restored, _ = restore_mri_model(root / "run" / "best.pt")
        assert restored.selector.delta == noisy_tr.metadata["delta"]
        metrics, _ = evaluate_mri(restored, te_noisy_loader)
        assert metrics["psnr_gdnsn"] > 0.0
