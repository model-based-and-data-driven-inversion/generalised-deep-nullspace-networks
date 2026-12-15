"""Reproduce Figures 1–4 of the Generalised Deep Null-Space Networks paper.

Generates headless PDF and PNG figures in ``--output-dir``:
- ``fig1`` -> ``spi_intro_overview.pdf`` (Single-pixel imaging decomposition overview)
- ``fig2`` -> ``spi90_scrambled_hadamard.pdf`` (90% SPI, scrambled Hadamard, CRR/TV/MP)
- ``fig3`` -> ``spi90_gaussian_seed1.pdf`` (90% SPI, zero-shot Gaussian shift, CRR/TV/MP)
- ``fig4`` -> ``mri_brain_x4_radial.pdf`` (4x IXI Brain MRI, zero-shot radial spokes shift)

For a fast CPU smoke run on bundled test imagery at 64x64 without trained checkpoints,
pass ``--smoke``.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deep_nullspace.data import find_images, load_centre_crops, selector_from_metadata
from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.metrics import calculate_psnr, calculate_relative_residual, calculate_ssim
from deep_nullspace.mri import (
    complex_magnitude,
    latest_mri_checkpoint,
    make_mri_ood_mask,
    plot_mri_ood_mask_comparison,
)
from deep_nullspace.networks import UNet
from deep_nullspace.physics import MRIPhysics, SinglePixelPhysics
from deep_nullspace.selection import build_selector
from deep_nullspace.spi import latest_spi_checkpoint, plot_spi_comparison, restore_spi_model
from deep_nullspace.utils import get_device


def _prefer_best(path: Optional[Path]) -> Optional[Path]:
    if path is None:
        return None
    best = path.with_name("best.pt")
    return best if best.is_file() else path


def _save_pdf_and_png(fig: plt.Figure, out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def _render_spi_intro_overview(
    root: Path,
    crr_checkpoint: Path,
    sample_index: int,
    device: torch.device,
    out_pdf: Path,
) -> None:
    model, ckpt = restore_spi_model(crr_checkpoint, device=device)
    meta = ckpt["config"]["cache_metadata"]
    cache_path = Path(ckpt["config"]["test_cache"])
    if not cache_path.is_absolute():
        cache_path = root / cache_path
    cache = torch.load(cache_path, map_location="cpu", weights_only=True, mmap=True)

    u = cache["u"][sample_index : sample_index + 1].to(device, copy=True)
    f = cache["f"][sample_index : sample_index + 1].to(device, copy=True)
    base = cache["selection"][sample_index : sample_index + 1].to(device, copy=True)

    raw_u = model.hallucinate(base)
    null_u = model.null_space_component(raw_u) if model.subtract_selection else raw_u
    recon = base + null_u
    pred = recon.clamp(0.0, 1.0)
    err = (pred - u).abs()

    rel_res = calculate_relative_residual(model.physics.A(recon), f)
    sel_psnr = calculate_psnr(base.clamp(0.0, 1.0), u)
    pred_psnr = calculate_psnr(pred, u)
    pred_ssim = calculate_ssim(pred, u)

    _plot_intro_strip(
        u[0, 0].cpu(),
        base[0, 0].cpu(),
        raw_u[0, 0].cpu(),
        null_u[0, 0].cpu(),
        pred[0, 0].cpu(),
        err[0, 0].cpu(),
        sel_psnr=sel_psnr,
        pred_psnr=pred_psnr,
        pred_ssim=pred_ssim,
        rel_res=rel_res,
        title=f"Generalised DNSN (90% SPI, {meta.get('selector', 'crr').upper()} selection operator)",
        out_pdf=out_pdf,
    )


def _plot_intro_strip(
    u: torch.Tensor,
    base: torch.Tensor,
    raw_u: torch.Tensor,
    null_u: torch.Tensor,
    pred: torch.Tensor,
    err: torch.Tensor,
    sel_psnr: float,
    pred_psnr: float,
    pred_ssim: float,
    rel_res: float,
    title: str,
    out_pdf: Path,
) -> None:
    fig, axes = plt.subplots(1, 6, figsize=(21, 3.8), layout="constrained")
    lim = max(raw_u.abs().max().item(), null_u.abs().max().item(), 1e-12)
    err_lim = max(err.max().item(), 1e-12)
    panels = [
        ("Ground truth $u$", u.numpy(), "gray", 0.0, 1.0),
        (f"Selection $S(f)$\nPSNR {sel_psnr:.2f} dB", base.clamp(0.0, 1.0).numpy(), "gray", 0.0, 1.0),
        ("Network output $U_\\theta(S(f))$", raw_u.numpy(), "RdBu_r", -lim, lim),
        ("Projected $(I - K^\\dagger K)U_\\theta$", null_u.numpy(), "RdBu_r", -lim, lim),
        (f"G-DNSN $\\hat{{u}}_\\theta(f)$\nPSNR {pred_psnr:.2f} dB | SSIM {pred_ssim:.3f}", pred.numpy(), "gray", 0.0, 1.0),
        (f"Absolute error\nrel. res {rel_res:.1e}", err.numpy(), "inferno", 0.0, err_lim),
    ]
    for ax, (heading, arr, cmap, vmin, vmax) in zip(axes, panels):
        ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(heading, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=13)
    _save_pdf_and_png(fig, out_pdf)


@torch.no_grad()
def _run_smoke(root: Path, output_dir: Path, figures: Sequence[str]) -> List[Path]:
    """Generate smoke versions of Figures 1-4 on data/bsds_250087.jpg at 64x64 on CPU."""
    device = torch.device("cpu")
    torch.manual_seed(0)
    bsds = find_images(root / "data")
    sample_path = next((p for p in bsds if "250087" in p.name), bsds[0])
    size = 64
    u_gray = load_centre_crops([sample_path], size=size, grayscale=True).to(device)
    u_mri = torch.cat([u_gray, torch.zeros_like(u_gray)], dim=1).to(device)

    spi_net = UNet(1, 1, base_channels=8, use_fft=False, use_haar=False).to(device).eval()
    mri_net = UNet(2, 2, base_channels=8, use_fft=False, use_haar=False).to(device).eval()

    written: List[Path] = []
    wanted = set(figures)
    if "all" in wanted:
        wanted = {"fig1", "fig2", "fig3", "fig4"}

    def _spi_smoke_grid(matrix_type: str, seed: int, out_pdf: Path, heading: str) -> None:
        physics = SinglePixelPhysics(
            (1, size, size), compression=0.9, forward_matrix=matrix_type, seed=seed, device=device
        )
        f = physics.A(u_gray)
        fig, axes = plt.subplots(2, 6, figsize=(18, 6.2), squeeze=False, layout="constrained")
        col_titles = ("Ground truth", "Selection S(f)", "G-DNSN", "Abs. error", "Raw U_theta", "Null-space")
        for r_idx, kind in enumerate(("tv", "mp")):
            selector = build_selector(
                physics, kind=kind, max_iters=80, tol_step=1e-4, method="projected"
            )
            model = GeneralisedDNSN(physics, selector, spi_net).eval()
            base = model.select(f)
            raw_u = model.hallucinate(base)
            null_u = model.null_space_component(raw_u)
            recon = base + null_u
            pred = recon.clamp(0.0, 1.0)
            err = (pred - u_gray).abs()
            assert calculate_relative_residual(physics.A(recon), f) < 1e-5
            lim = max(raw_u.abs().max().item(), null_u.abs().max().item(), 1e-12)
            imgs = (
                (u_gray[0, 0].numpy(), "gray", 0.0, 1.0),
                (base.clamp(0.0, 1.0)[0, 0].numpy(), "gray", 0.0, 1.0),
                (pred[0, 0].numpy(), "gray", 0.0, 1.0),
                (err[0, 0].numpy(), "inferno", 0.0, max(err.max().item(), 1e-12)),
                (raw_u[0, 0].numpy(), "RdBu_r", -lim, lim),
                (null_u[0, 0].numpy(), "RdBu_r", -lim, lim),
            )
            axes[r_idx, 0].set_ylabel(f"{kind.upper()} (smoke)", fontsize=11, fontweight="bold")
            for c_idx, (arr, cmap, vmin, vmax) in enumerate(imgs):
                ax = axes[r_idx, c_idx]
                ax.set_title(col_titles[c_idx], fontsize=10)
                ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(heading, fontsize=12)
        _save_pdf_and_png(fig, out_pdf)
        written.extend([out_pdf, out_pdf.with_suffix(".png")])

    if "fig1" in wanted:
        physics = SinglePixelPhysics(
            (1, size, size), compression=0.9, forward_matrix="scrambled_hadamard", seed=0, device=device
        )
        f = physics.A(u_gray)
        sel = build_selector(physics, kind="tv", max_iters=80, tol_step=1e-4, method="projected")
        model = GeneralisedDNSN(physics, sel, spi_net).eval()
        base = model.select(f)
        raw_u = model.hallucinate(base)
        null_u = model.null_space_component(raw_u)
        recon = base + null_u
        pred = recon.clamp(0.0, 1.0)
        rel_res = calculate_relative_residual(physics.A(recon), f)
        assert rel_res < 1e-5
        out_pdf = output_dir / "spi_intro_overview.pdf"
        _plot_intro_strip(
            u_gray[0, 0],
            base[0, 0],
            raw_u[0, 0],
            null_u[0, 0],
            pred[0, 0],
            (pred - u_gray).abs()[0, 0],
            sel_psnr=calculate_psnr(base.clamp(0.0, 1.0), u_gray),
            pred_psnr=calculate_psnr(pred, u_gray),
            pred_ssim=calculate_ssim(pred, u_gray),
            rel_res=rel_res,
            title="Smoke test: 90% SPI overview (64x64 BSDS sample)",
            out_pdf=out_pdf,
        )
        written.extend([out_pdf, out_pdf.with_suffix(".png")])

    if "fig2" in wanted:
        _spi_smoke_grid(
            "scrambled_hadamard",
            0,
            output_dir / "spi90_scrambled_hadamard.pdf",
            "Smoke test: 90% SPI — Scrambled Hadamard (64x64 BSDS sample)",
        )

    if "fig3" in wanted:
        _spi_smoke_grid(
            "gaussian",
            1,
            output_dir / "spi90_gaussian_seed1.pdf",
            "Smoke test: 90% SPI — Gaussian operator shift (64x64 BSDS sample)",
        )

    if "fig4" in wanted:
        radial_mask = make_mri_ood_mask(shape=(size, size), mask_type="radial", acceleration=4, seed=0)
        physics = MRIPhysics((2, size, size), mask=radial_mask, device=device)
        f = physics.A(u_mri)
        target = complex_magnitude(u_mri)
        fig, axes = plt.subplots(2, 6, figsize=(18, 6.2), squeeze=False, layout="constrained")
        col_titles = ("Ground truth |u|", "Radial mask", "Selection |S(f)|", "G-DNSN |recon|", "Abs. error", "Network |U_theta|")
        for r_idx, kind in enumerate(("tv", "mp")):
            sel = build_selector(physics, kind=kind, max_iters=80, tol_step=1e-4, method="projected")
            model = GeneralisedDNSN(physics, sel, mri_net).eval()
            base = model.select(f)
            halluc = model.hallucinate(base)
            recon = model(f, base=base)
            assert calculate_relative_residual(physics.A(recon), f) < 1e-5
            base_mag = complex_magnitude(base).clamp(0.0, 1.0)
            pred_mag = complex_magnitude(recon).clamp(0.0, 1.0)
            err = (pred_mag - target).abs()
            net_mag = complex_magnitude(halluc)
            imgs = (
                (target[0, 0].numpy(), "gray", 0.0, 1.0),
                (radial_mask.numpy(), "gray", 0.0, 1.0),
                (base_mag[0, 0].numpy(), "gray", 0.0, 1.0),
                (pred_mag[0, 0].numpy(), "gray", 0.0, 1.0),
                (err[0, 0].numpy(), "inferno", 0.0, max(err.max().item(), 1e-12)),
                (net_mag[0, 0].numpy(), "gray", 0.0, max(net_mag.max().item(), 1e-12)),
            )
            axes[r_idx, 0].set_ylabel(f"{kind.upper()} (smoke)", fontsize=11, fontweight="bold")
            for c_idx, (arr, cmap, vmin, vmax) in enumerate(imgs):
                ax = axes[r_idx, c_idx]
                ax.set_title(col_titles[c_idx], fontsize=10)
                ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
        out_pdf = output_dir / "mri_brain_x4_radial.pdf"
        fig.suptitle("Smoke test: 4x MRI — Zero-shot radial spokes shift (64x64 BSDS sample)", fontsize=12)
        _save_pdf_and_png(fig, out_pdf)
        written.extend([out_pdf, out_pdf.with_suffix(".png")])

    for p in written:
        print(f"Saved {p}")
    return written


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce Figures 1-4 of the G-DNSN paper.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "figures")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--figures",
        nargs="+",
        default=["all"],
        choices=("all", "fig1", "fig2", "fig3", "fig4"),
        help="Subset of figures to generate.",
    )
    parser.add_argument("--spi-dataset", type=str, default="afhq_cat", choices=("afhq_cat", "afhq"))
    parser.add_argument("--spi-sample-index", type=int, default=0)
    parser.add_argument("--mri-anatomy", type=str, default="brain")
    parser.add_argument("--mri-file-name", type=str, default="ixi_t2_s128_spv16.pt")
    parser.add_argument("--mri-sample-index", type=int, default=0)
    parser.add_argument("--spi-crr-ckpt", type=Path, default=None)
    parser.add_argument("--spi-tv-ckpt", type=Path, default=None)
    parser.add_argument("--spi-mp-ckpt", type=Path, default=None)
    parser.add_argument("--mri-crr-ckpt", type=Path, default=None)
    parser.add_argument("--mri-tv-ckpt", type=Path, default=None)
    parser.add_argument("--mri-mp-ckpt", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="Run a fast CPU smoke pass on bundled test data.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.smoke:
        _run_smoke(args.root, args.output_dir, args.figures)
        return 0

    device = torch.device(args.device) if args.device else get_device()
    wanted = set(args.figures)
    if "all" in wanted:
        wanted = {"fig1", "fig2", "fig3", "fig4"}

    spi_ckpts: Dict[str, Optional[Path]] = {
        k: Path(explicit) if explicit is not None else _prefer_best(
            latest_spi_checkpoint(args.root / "runs", k, compression=0.9, scrambled=True, seed=0, dataset=args.spi_dataset)
        )
        for k, explicit in (
            ("crr", args.spi_crr_ckpt),
            ("tv", args.spi_tv_ckpt),
            ("mp", args.spi_mp_ckpt),
        )
    }
    mri_ckpts: Dict[str, Optional[Path]] = {
        k: Path(explicit) if explicit is not None else _prefer_best(
            latest_mri_checkpoint(args.root / "runs", args.mri_anatomy, k, acceleration=4)
        )
        for k, explicit in (
            ("crr", args.mri_crr_ckpt),
            ("tv", args.mri_tv_ckpt),
            ("mp", args.mri_mp_ckpt),
        )
    }

    if not any((*spi_ckpts.values(), *mri_ckpts.values())):
        print(
            "No trained SPI or MRI checkpoints found under runs/.\n"
            "Train checkpoints via examples/train_single_pixel.ipynb and examples/train_mri.ipynb,\n"
            "or run with --smoke for a self-contained CPU smoke check.",
            file=sys.stderr,
        )
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if "fig1" in wanted:
        ref_ckpt = spi_ckpts["crr"] or spi_ckpts["tv"] or spi_ckpts["mp"]
        if ref_ckpt is not None:
            out_pdf = args.output_dir / "spi_intro_overview.pdf"
            _render_spi_intro_overview(args.root, ref_ckpt, args.spi_sample_index, device, out_pdf)
            print(f"Saved {out_pdf} and {out_pdf.with_suffix('.png')}")

    if "fig2" in wanted and any(spi_ckpts.values()):
        for ext in (".pdf", ".png"):
            plot_spi_comparison(
                args.root,
                compression=0.9,
                device=device,
                seed=0,
                crr_checkpoint=spi_ckpts["crr"],
                tv_checkpoint=spi_ckpts["tv"],
                mp_checkpoint=spi_ckpts["mp"],
                forward_matrix="scrambled_hadamard",
                eval_seed=0,
                dataset=args.spi_dataset,
                kinds=("crr", "tv", "mp"),
                sample_index=args.spi_sample_index,
                save_path=args.output_dir / f"spi90_scrambled_hadamard{ext}",
                show=False,
            )

    if "fig3" in wanted and any(spi_ckpts.values()):
        for ext in (".pdf", ".png"):
            plot_spi_comparison(
                args.root,
                compression=0.9,
                device=device,
                seed=0,
                crr_checkpoint=spi_ckpts["crr"],
                tv_checkpoint=spi_ckpts["tv"],
                mp_checkpoint=spi_ckpts["mp"],
                forward_matrix="gaussian",
                eval_seed=1,
                dataset=args.spi_dataset,
                kinds=("crr", "tv", "mp"),
                sample_index=args.spi_sample_index,
                save_path=args.output_dir / f"spi90_gaussian_seed1{ext}",
                show=False,
            )

    if "fig4" in wanted and any(mri_ckpts.values()):
        for ext in (".pdf", ".png"):
            plot_mri_ood_mask_comparison(
                args.root,
                anatomy=args.mri_anatomy,
                acceleration=4,
                size=128,
                file_name=args.mri_file_name,
                device=device,
                mask_type="radial",
                center_fraction=0.08,
                mask_seed=0,
                crr_checkpoint=mri_ckpts["crr"],
                tv_checkpoint=mri_ckpts["tv"],
                mp_checkpoint=mri_ckpts["mp"],
                kinds=("crr", "tv", "mp"),
                noisy=False,
                sample_index=args.mri_sample_index,
                save_path=args.output_dir / f"mri_brain_x4_radial{ext}",
                show=False,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
