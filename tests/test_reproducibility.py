"""Reproducibility, operator-shift, headless-plotting, and repository-hygiene tests."""

from __future__ import annotations

import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

import torch

from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.metrics import calculate_relative_residual
from deep_nullspace.mri import (
    make_mri_ood_mask,
    plot_mri_comparison,
    plot_mri_ood_mask_comparison,
)
from deep_nullspace.networks import UNet
from deep_nullspace.physics import MRIPhysics, SinglePixelPhysics
from deep_nullspace.selection import build_selector
from deep_nullspace.spi import plot_spi_comparison
from deep_nullspace.training import residual_loss


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_spi_gaussian_projection_and_consistency() -> None:
    """Gaussian SPI forward operator preserves adjointness and exact null-space projection."""
    torch.manual_seed(0)
    phys = SinglePixelPhysics(
        (1, 32, 32), compression=0.9, forward_matrix="gaussian", seed=1, device="cpu"
    )
    assert phys.verify_adjointness() < 1e-5

    u = torch.rand(2, 1, 32, 32)
    f = phys.A(u)
    dag = phys.A_dagger(f)
    assert calculate_relative_residual(phys.A(dag), f) < 1e-5

    sel = build_selector(phys, kind="mp")
    net = UNet(1, 1, base_channels=8, use_fft=False, use_haar=False)
    model = GeneralisedDNSN(phys, sel, net).eval()
    recon = model(f)
    assert calculate_relative_residual(phys.A(recon), f) < 1e-5


def test_mri_radial_shift_data_consistency() -> None:
    """Radial OOD MRI mask is binary/undersampled and preserves exact data consistency for TV & MP."""
    torch.manual_seed(0)
    mask = make_mri_ood_mask(
        shape=(32, 32), mask_type="radial", acceleration=4, center_fraction=0.08, seed=0
    )
    unique_vals = set(mask.unique().tolist())
    assert unique_vals.issubset({0.0, 1.0})
    assert 0.1 < mask.mean().item() < 0.5

    phys = MRIPhysics((2, 32, 32), mask=mask, device="cpu")
    u = torch.randn(1, 2, 32, 32)
    f = phys.A(u)
    net = UNet(2, 2, base_channels=8, use_fft=False, use_haar=False)

    for kind in ("tv", "mp"):
        sel = build_selector(phys, kind=kind, max_iters=60, tol_step=1e-4, method="projected")
        model = GeneralisedDNSN(phys, sel, net).eval()
        recon = model(f)
        assert calculate_relative_residual(phys.A(recon), f) < 1e-5


def test_l1_ssim_loss_1ch_and_2ch() -> None:
    """residual_loss(..., loss='l1_ssim') produces finite positive scalars and gradients for 1ch & 2ch."""
    torch.manual_seed(0)

    # 1-channel SPI
    spi_phys = SinglePixelPhysics((1, 32, 32), compression=0.9, forward_matrix="scrambled_hadamard", seed=0, device="cpu")
    spi_sel = build_selector(spi_phys, kind="mp")
    spi_net = UNet(1, 1, base_channels=8, use_fft=False, use_haar=False)
    spi_model = GeneralisedDNSN(spi_phys, spi_sel, spi_net).train()
    u1 = torch.rand(2, 1, 32, 32)
    base1 = spi_sel(spi_phys.A(u1))
    loss1 = residual_loss(spi_model, u1, base1, loss="l1_ssim")
    assert loss1.ndim == 0 and torch.isfinite(loss1) and loss1.item() > 0.0
    loss1.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in spi_net.parameters())

    # 2-channel MRI
    mri_phys = MRIPhysics((2, 32, 32), acceleration=4, center_fraction=0.08, seed=0, device="cpu")
    mri_sel = build_selector(mri_phys, kind="mp")
    mri_net = UNet(2, 2, base_channels=8, use_fft=False, use_haar=False)
    mri_model = GeneralisedDNSN(mri_phys, mri_sel, mri_net).train()
    u2 = torch.rand(2, 2, 32, 32)
    base2 = mri_sel(mri_phys.A(u2))
    loss2 = residual_loss(mri_model, u2, base2, loss="l1_ssim")
    assert loss2.ndim == 0 and torch.isfinite(loss2) and loss2.item() > 0.0
    loss2.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mri_net.parameters())


def test_headless_plotting_signatures_and_lazy_tensorboard() -> None:
    """Plotting helpers expose CRR/headless kwargs and modules import without tensorboard."""
    for fn in (plot_spi_comparison, plot_mri_comparison, plot_mri_ood_mask_comparison):
        params = inspect.signature(fn).parameters
        for name in ("crr_checkpoint", "sample_index", "save_path", "show"):
            assert name in params, f"{fn.__name__} missing parameter {name}"

    assert inspect.signature(plot_mri_ood_mask_comparison).parameters["mask_type"].default == "radial"

    code = (
        "import sys; "
        "sys.modules['torch.utils.tensorboard'] = None; "
        "import deep_nullspace.spi, deep_nullspace.mri, deep_nullspace.downscaling"
    )
    env = {**os.environ, "MPLCONFIGDIR": "/tmp/mpl_cache"}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy tensorboard import failed: {proc.stderr}"


def test_repository_hygiene() -> None:
    """Required publication artefacts exist and contain no local paths or stray tokens."""
    required = [
        REPO_ROOT / "LICENSE",
        REPO_ROOT / "CITATION.cff",
        REPO_ROOT / "docs" / "algorithms.md",
        REPO_ROOT / "README.md",
        REPO_ROOT / "scripts" / "reproduce_table1.py",
        REPO_ROOT / "scripts" / "reproduce_figures.py",
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        REPO_ROOT / "assets" / "fig1_spi_intro_overview.png",
        REPO_ROOT / "assets" / "fig2_spi90_scrambled_hadamard.png",
        REPO_ROOT / "assets" / "fig3_spi90_gaussian_shift.png",
        REPO_ROOT / "assets" / "fig4_mri_brain_x4_radial_shift.png",
    ]
    for path in required:
        assert path.is_file(), f"Missing publication artefact: {path}"

    lic_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "GNU GENERAL PUBLIC LICENSE" in lic_text and "Version 3" in lic_text

    forbidden_token = "uk" + "ip"
    local_patterns = (
        "/Us" + "ers/",
        "/ho" + "me/",
        "C:/Us" + "ers/",
        "ctu" + "dosie",
    )
    for rel in (
        "README.md",
        "CITATION.cff",
        "docs/algorithms.md",
        "scripts/reproduce_table1.py",
        "scripts/reproduce_figures.py",
        ".github/workflows/ci.yml",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert local_patterns[0] not in text, f"Hardcoded local user path in {rel}"
        assert not re.search(forbidden_token, text, flags=re.IGNORECASE), f"Unexpected token in {rel}"

    punct = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
    for rel in ("README.md", "docs/algorithms.md"):
        md_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for html_block in re.findall(r"<p\b[^>]*>.*?</p>", md_text, flags=re.DOTALL):
            assert "$" not in html_block, f"Unrendered LaTeX math inside HTML <p> block in {rel}"
        in_dd = False
        for idx, line in enumerate(md_text.splitlines(), 1):
            if line.strip() == "$$":
                in_dd = not in_dd
                continue
            spans = [line] if in_dd else re.findall(r"\$([^$]+)\$", re.sub(r"`[^`]+`", "", re.sub(r"\$`[^`]+`\$", "", line)))
            for span in spans:
                for m in re.finditer(r"\\(.)", span):
                    assert m.group(1) not in punct, (
                        f"CommonMark-stripped backslash escape '\\{m.group(1)}' in {rel}:{idx}: {line}"
                    )

    for rel in (
        "scripts/export_figures.py",
        "scripts/prepare_selection_data.py",
        "examples/evaluate_test_tables.ipynb",
        "examples/generate_intro_figure.ipynb",
        "examples/train_single_pixel.ipynb",
        "examples/train_mri.ipynb",
        "examples/train_inpainting.ipynb",
        "examples/train_upsampling.ipynb",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for pat in local_patterns:
            assert pat not in text, f"Personal path/token {pat!r} found in {rel}"


if __name__ == "__main__":
    test_spi_gaussian_projection_and_consistency()
    test_mri_radial_shift_data_consistency()
    test_l1_ssim_loss_1ch_and_2ch()
    test_headless_plotting_signatures_and_lazy_tensorboard()
    test_repository_hygiene()
    print("All reproducibility tests passed.")
