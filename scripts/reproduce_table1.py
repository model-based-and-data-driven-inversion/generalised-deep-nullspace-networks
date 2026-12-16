"""Reproduce Table 1: selection-operator and G-DNSN metrics with and without operator shift.

Evaluates trained CRR, TV, and MP Generalised Deep Null-Space Networks (G-DNSN) across:
1. Single-Pixel Imaging (90% compression, 128x128 AFHQ test images, N_test = 100):
   - In-distribution: Scrambled Hadamard forward operator (seed 0)
   - Zero-shot operator shift: Gaussian sensing matrix (seed 1)
2. Single-coil MRI (4x acceleration, 128x128 IXI brain slices, N_test = 100):
   - In-distribution: 1D vertical Cartesian k-space mask (8% ACS)
   - Zero-shot operator shift: Radial spokes k-space mask (seed 0)

For a fast, self-contained CPU check on repository test data without pre-trained checkpoints,
pass ``--smoke``.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    restore_mri_model,
)
from deep_nullspace.networks import UNet
from deep_nullspace.physics import MRIPhysics, SinglePixelPhysics
from deep_nullspace.selection import build_selector
from deep_nullspace.spi import latest_spi_checkpoint, restore_spi_model
from deep_nullspace.utils import get_device


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return math.nan, math.nan
    mean = statistics.fmean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return mean, std


def _prefer_best_checkpoint(last_ckpt: Optional[Path]) -> Optional[Path]:
    if last_ckpt is None:
        return None
    best = last_ckpt.with_name("best.pt")
    return best if best.is_file() else last_ckpt


def _resolve_spi_checkpoints(
    root: Path,
    args: argparse.Namespace,
    kinds: Sequence[str] = ("crr", "tv", "mp"),
) -> Dict[str, Optional[Path]]:
    explicit = {"crr": args.spi_crr_ckpt, "tv": args.spi_tv_ckpt, "mp": args.spi_mp_ckpt}
    resolved: Dict[str, Optional[Path]] = {}
    for kind in kinds:
        if explicit[kind] is not None:
            resolved[kind] = Path(explicit[kind])
        else:
            ckpt = latest_spi_checkpoint(
                root / "runs", kind, compression=0.9, scrambled=True, seed=0, dataset=args.spi_dataset
            )
            resolved[kind] = _prefer_best_checkpoint(ckpt)
    return resolved


def _resolve_mri_checkpoints(
    root: Path,
    args: argparse.Namespace,
    kinds: Sequence[str] = ("crr", "tv", "mp"),
) -> Dict[str, Optional[Path]]:
    explicit = {"crr": args.mri_crr_ckpt, "tv": args.mri_tv_ckpt, "mp": args.mri_mp_ckpt}
    resolved: Dict[str, Optional[Path]] = {}
    for kind in kinds:
        if explicit[kind] is not None:
            resolved[kind] = Path(explicit[kind])
        else:
            ckpt = latest_mri_checkpoint(root / "runs", args.mri_anatomy, kind, acceleration=4)
            resolved[kind] = _prefer_best_checkpoint(ckpt)
    return resolved


@torch.no_grad()
def _evaluate_spi_row(
    root: Path,
    checkpoint_path: Path,
    kind: str,
    forward_matrix: str,
    eval_seed: int,
    test_limit: int,
    device: torch.device,
) -> Dict[str, Any]:
    model, ckpt = restore_spi_model(checkpoint_path, device=device)
    meta = ckpt["config"]["cache_metadata"]
    cache_path = Path(ckpt["config"]["test_cache"])
    if not cache_path.is_absolute():
        cache_path = root / cache_path
    cache = torch.load(cache_path, map_location="cpu", weights_only=True, mmap=True)

    u_all = cache["u"][:test_limit]
    n_test = u_all.shape[0]
    shift = (forward_matrix != "scrambled_hadamard") or (eval_seed != int(meta["spi_seed"]))

    if shift:
        eval_physics = SinglePixelPhysics(
            (meta["channels"], meta["size"], meta["size"]),
            compression=meta["compression"],
            forward_matrix=forward_matrix,
            seed=eval_seed,
            device=device,
        )
        eval_meta = {**meta, "selector": kind}
        eval_selector = selector_from_metadata(
            eval_physics, eval_meta, max_iters=meta["max_iters"], tol_step=meta["tol"], method="projected"
        )
        eval_model = GeneralisedDNSN(eval_physics, eval_selector, model.network).eval()
    else:
        eval_physics = model.physics
        eval_model = model

    psnr_sel, ssim_sel, psnr_gdnsn, ssim_gdnsn = [], [], [], []
    max_res = 0.0
    batch_size = 16
    for i in range(0, n_test, batch_size):
        u_b = u_all[i : i + batch_size].to(device, copy=True)
        if shift:
            f_b = eval_physics.A(u_b)
            base_b = eval_model.select(f_b)
        else:
            f_b = cache["f"][i : i + batch_size].to(device, copy=True)
            base_b = cache["selection"][i : i + batch_size].to(device, copy=True)
        recon_b = eval_model(f_b, base=base_b)
        sel_disp = base_b.clamp(0.0, 1.0)
        pred_disp = recon_b.clamp(0.0, 1.0)
        Ku_b = eval_physics.A(recon_b)
        for j in range(u_b.shape[0]):
            u_j = u_b[j : j + 1]
            psnr_sel.append(calculate_psnr(sel_disp[j : j + 1], u_j))
            ssim_sel.append(calculate_ssim(sel_disp[j : j + 1], u_j))
            psnr_gdnsn.append(calculate_psnr(pred_disp[j : j + 1], u_j))
            ssim_gdnsn.append(calculate_ssim(pred_disp[j : j + 1], u_j))
            max_res = max(max_res, calculate_relative_residual(Ku_b[j : j + 1], f_b[j : j + 1]))

    return _summarise_row(kind, n_test, psnr_sel, ssim_sel, psnr_gdnsn, ssim_gdnsn, max_res)


@torch.no_grad()
def _evaluate_mri_row(
    root: Path,
    checkpoint_path: Path,
    kind: str,
    mask_type: str,
    mask_seed: int,
    test_limit: int,
    device: torch.device,
) -> Dict[str, Any]:
    model, ckpt = restore_mri_model(checkpoint_path, device=device)
    meta = ckpt["config"]["cache_metadata"]
    cache_path = Path(ckpt["config"]["test_cache"])
    if not cache_path.is_absolute():
        cache_path = root / cache_path
    cache = torch.load(cache_path, map_location="cpu", weights_only=True, mmap=True)

    u_all = cache["u"][:test_limit]
    n_test = u_all.shape[0]
    shift = mask_type != "cartesian_1d"

    if shift:
        ood_mask = make_mri_ood_mask(
            shape=(meta["size"], meta["size"]),
            mask_type=mask_type,
            acceleration=meta["acceleration"],
            center_fraction=meta.get("center_fraction", 0.08),
            seed=mask_seed,
        )
        eval_physics = MRIPhysics(img_size=(2, meta["size"], meta["size"]), mask=ood_mask, device=device)
        eval_meta = {**meta, "selector": kind, "delta": 0.0}
        eval_selector = selector_from_metadata(
            eval_physics,
            eval_meta,
            max_iters=meta["max_iters"],
            tol_step=meta["tol"],
            method=meta.get("method", "projected"),
        )
        eval_model = GeneralisedDNSN(eval_physics, eval_selector, model.network).eval()
    else:
        eval_physics = model.physics
        eval_model = model

    psnr_sel, ssim_sel, psnr_gdnsn, ssim_gdnsn = [], [], [], []
    max_res = 0.0
    batch_size = 16
    for i in range(0, n_test, batch_size):
        u_b = u_all[i : i + batch_size].to(device, copy=True)
        if shift:
            f_b = eval_physics.A(u_b)
            base_b = eval_model.select(f_b)
        else:
            f_b = cache["f"][i : i + batch_size].to(device, copy=True)
            base_b = cache["selection"][i : i + batch_size].to(device, copy=True)
        recon_b = eval_model(f_b, base=base_b)
        target_b = complex_magnitude(u_b)
        sel_disp = complex_magnitude(base_b).clamp(0.0, 1.0)
        pred_disp = complex_magnitude(recon_b).clamp(0.0, 1.0)
        Ku_b = eval_physics.A(recon_b)
        for j in range(u_b.shape[0]):
            t_j = target_b[j : j + 1]
            psnr_sel.append(calculate_psnr(sel_disp[j : j + 1], t_j))
            ssim_sel.append(calculate_ssim(sel_disp[j : j + 1], t_j))
            psnr_gdnsn.append(calculate_psnr(pred_disp[j : j + 1], t_j))
            ssim_gdnsn.append(calculate_ssim(pred_disp[j : j + 1], t_j))
            max_res = max(max_res, calculate_relative_residual(Ku_b[j : j + 1], f_b[j : j + 1]))

    return _summarise_row(kind, n_test, psnr_sel, ssim_sel, psnr_gdnsn, ssim_gdnsn, max_res)


def _summarise_row(
    kind: str,
    n_test: int,
    psnr_sel: Sequence[float],
    ssim_sel: Sequence[float],
    psnr_gdnsn: Sequence[float],
    ssim_gdnsn: Sequence[float],
    max_res: float,
) -> Dict[str, Any]:
    ps_m, ps_s = _mean_std(psnr_sel)
    ss_m, ss_s = _mean_std(ssim_sel)
    pg_m, pg_s = _mean_std(psnr_gdnsn)
    sg_m, sg_s = _mean_std(ssim_gdnsn)
    return {
        "selection_operator": kind.upper(),
        "n_test": n_test,
        "selection_psnr_mean": ps_m,
        "selection_psnr_std": ps_s,
        "selection_ssim_mean": ss_m,
        "selection_ssim_std": ss_s,
        "gdnsn_psnr_mean": pg_m,
        "gdnsn_psnr_std": pg_s,
        "gdnsn_ssim_mean": sg_m,
        "gdnsn_ssim_std": sg_s,
        "max_rel_residual": float(max_res),
    }


@torch.no_grad()
def _run_smoke(root: Path, output_dir: Path) -> Dict[str, Any]:
    """Run a fast, self-contained CPU verification pass on data/bsds_250087.jpg."""
    device = torch.device("cpu")
    torch.manual_seed(0)
    bsds = find_images(root / "data")
    sample_path = next((p for p in bsds if "250087" in p.name), bsds[0])
    size = 32
    u_gray = load_centre_crops([sample_path], size=size, grayscale=True).to(device)
    u_mri = torch.cat([u_gray, torch.zeros_like(u_gray)], dim=1).to(device)

    spi_net = UNet(1, 1, base_channels=8, use_fft=False, use_haar=False).to(device).eval()
    mri_net = UNet(2, 2, base_channels=8, use_fft=False, use_haar=False).to(device).eval()

    results: Dict[str, List[Dict[str, Any]]] = {
        "SPI (90%) | Scrambled Hadamard (smoke)": [],
        "SPI (90%) | Gaussian (smoke shift)": [],
        "MRI (4x) | 1D Cartesian (smoke)": [],
        "MRI (4x) | Radial spokes (smoke shift)": [],
    }

    spi_cases = [
        ("SPI (90%) | Scrambled Hadamard (smoke)", "scrambled_hadamard", 0),
        ("SPI (90%) | Gaussian (smoke shift)", "gaussian", 1),
    ]
    for label, matrix_type, seed in spi_cases:
        physics = SinglePixelPhysics(
            (1, size, size), compression=0.9, forward_matrix=matrix_type, seed=seed, device=device
        )
        f = physics.A(u_gray)
        for kind in ("tv", "mp"):
            selector = build_selector(
                physics, kind=kind, max_iters=120, tol_step=1e-4, method="projected"
            )
            model = GeneralisedDNSN(physics, selector, spi_net).eval()
            base = model.select(f)
            recon = model(f, base=base)
            res = calculate_relative_residual(physics.A(recon), f)
            assert res < 1e-5, f"Smoke data-consistency check failed for {label} ({kind}): {res:.2e}"
            sel_d = base.clamp(0.0, 1.0)
            pred_d = recon.clamp(0.0, 1.0)
            results[label].append(
                _summarise_row(
                    kind,
                    1,
                    [calculate_psnr(sel_d, u_gray)],
                    [calculate_ssim(sel_d, u_gray)],
                    [calculate_psnr(pred_d, u_gray)],
                    [calculate_ssim(pred_d, u_gray)],
                    res,
                )
            )

    radial_mask = make_mri_ood_mask(shape=(size, size), mask_type="radial", acceleration=4, seed=0)
    mri_cases = [
        ("MRI (4x) | 1D Cartesian (smoke)", MRIPhysics((2, size, size), acceleration=4, center_fraction=0.08, seed=0, device=device)),
        ("MRI (4x) | Radial spokes (smoke shift)", MRIPhysics((2, size, size), mask=radial_mask, device=device)),
    ]
    target_mri = complex_magnitude(u_mri)
    for label, physics in mri_cases:
        f = physics.A(u_mri)
        for kind in ("tv", "mp"):
            selector = build_selector(
                physics, kind=kind, max_iters=120, tol_step=1e-4, method="projected"
            )
            model = GeneralisedDNSN(physics, selector, mri_net).eval()
            base = model.select(f)
            recon = model(f, base=base)
            res = calculate_relative_residual(physics.A(recon), f)
            assert res < 1e-5, f"Smoke data-consistency check failed for {label} ({kind}): {res:.2e}"
            sel_d = complex_magnitude(base).clamp(0.0, 1.0)
            pred_d = complex_magnitude(recon).clamp(0.0, 1.0)
            results[label].append(
                _summarise_row(
                    kind,
                    1,
                    [calculate_psnr(sel_d, target_mri)],
                    [calculate_ssim(sel_d, target_mri)],
                    [calculate_psnr(pred_d, target_mri)],
                    [calculate_ssim(pred_d, target_mri)],
                    res,
                )
            )

    _write_outputs(results, output_dir)
    return results


def _format_markdown(results: Dict[str, List[Dict[str, Any]]]) -> str:
    lines = [
        "| Experiment | Operator | Selection Operator | $N_{\\text{test}}$ | Selection PSNR / SSIM | G-DNSN PSNR / SSIM | Max Rel. Residual |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for section, rows in results.items():
        exp, op = [part.strip() for part in section.split("|", 1)]
        for row in rows:
            if row.get("status") == "missing":
                lines.append(
                    f"| {exp} | {op} | {row['selection_operator']} | — | missing | missing | — |"
                )
                continue
            sel_str = (
                f"{row['selection_psnr_mean']:.2f} ± {row['selection_psnr_std']:.2f} / "
                f"{row['selection_ssim_mean']:.3f} ± {row['selection_ssim_std']:.3f}"
            )
            gdnsn_str = (
                f"{row['gdnsn_psnr_mean']:.2f} ± {row['gdnsn_psnr_std']:.2f} / "
                f"{row['gdnsn_ssim_mean']:.3f} ± {row['gdnsn_ssim_std']:.3f}"
            )
            lines.append(
                f"| {exp} | {op} | {row['selection_operator']} | {row['n_test']} | "
                f"{sel_str} | {gdnsn_str} | {row['max_rel_residual']:.2e} |"
            )
    return "\n".join(lines) + "\n"


def _write_outputs(results: Dict[str, List[Dict[str, Any]]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    md = _format_markdown(results)
    (output_dir / "table1_results.md").write_text(md, encoding="utf-8")
    (output_dir / "table1_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(md)
    print(f"Wrote {output_dir / 'table1_results.md'} and {output_dir / 'table1_results.json'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce Table 1 metrics for SPI and MRI G-DNSN models.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root containing runs/ and data_cache/.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "table1")
    parser.add_argument("--device", type=str, default=None, help="Torch device (default: auto-detect).")
    parser.add_argument("--spi-dataset", type=str, default="afhq_cat", choices=("afhq_cat", "afhq"))
    parser.add_argument("--spi-test-limit", type=int, default=100)
    parser.add_argument("--mri-anatomy", type=str, default="brain")
    parser.add_argument("--mri-test-limit", type=int, default=100)
    parser.add_argument("--spi-crr-ckpt", type=Path, default=None)
    parser.add_argument("--spi-tv-ckpt", type=Path, default=None)
    parser.add_argument("--spi-mp-ckpt", type=Path, default=None)
    parser.add_argument("--mri-crr-ckpt", type=Path, default=None)
    parser.add_argument("--mri-tv-ckpt", type=Path, default=None)
    parser.add_argument("--mri-mp-ckpt", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="Run a fast CPU smoke check on bundled BSDS test data.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.smoke:
        _run_smoke(args.root, args.output_dir)
        return 0

    device = torch.device(args.device) if args.device else get_device()
    spi_ckpts = _resolve_spi_checkpoints(args.root, args)
    mri_ckpts = _resolve_mri_checkpoints(args.root, args)

    available_count = sum(p is not None for p in (*spi_ckpts.values(), *mri_ckpts.values()))
    if available_count == 0:
        print(
            "No trained SPI or MRI checkpoints found under runs/.\n"
            "Train checkpoints first using examples/train_single_pixel.ipynb and examples/train_mri.ipynb,\n"
            "or pass explicit paths via --spi-{crr,tv,mp}-ckpt / --mri-{crr,tv,mp}-ckpt.\n"
            "For a fast self-contained CPU verification without checkpoints, run with --smoke.",
            file=sys.stderr,
        )
        return 1

    results: Dict[str, List[Dict[str, Any]]] = {
        "SPI (90%) | Scrambled Hadamard (no shift)": [],
        "SPI (90%) | Gaussian (shift)": [],
        "MRI (4x) | 1D Cartesian (no shift)": [],
        "MRI (4x) | Radial spokes (shift)": [],
    }

    for section, fwd, eval_seed in (
        ("SPI (90%) | Scrambled Hadamard (no shift)", "scrambled_hadamard", 0),
        ("SPI (90%) | Gaussian (shift)", "gaussian", 1),
    ):
        for kind in ("crr", "tv", "mp"):
            ckpt = spi_ckpts[kind]
            if ckpt is None:
                results[section].append({"selection_operator": kind.upper(), "status": "missing"})
                continue
            results[section].append(
                _evaluate_spi_row(args.root, ckpt, kind, fwd, eval_seed, args.spi_test_limit, device)
            )

    for section, mask_type, mask_seed in (
        ("MRI (4x) | 1D Cartesian (no shift)", "cartesian_1d", 0),
        ("MRI (4x) | Radial spokes (shift)", "radial", 0),
    ):
        for kind in ("crr", "tv", "mp"):
            ckpt = mri_ckpts[kind]
            if ckpt is None:
                results[section].append({"selection_operator": kind.upper(), "status": "missing"})
                continue
            results[section].append(
                _evaluate_mri_row(args.root, ckpt, kind, mask_type, mask_seed, args.mri_test_limit, device)
            )

    _write_outputs(results, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
