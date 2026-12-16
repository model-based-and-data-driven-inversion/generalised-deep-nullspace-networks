r"""Reusable MRI workflow helpers for notebooks and experiments.

Supports both the noise-free formulation (Section 3.1):
    Lambda_theta(f) = S(f) + T_theta(f) - S(K T_theta(f))
and the Morozov-regularised noisy / joint formulation (Sections 3.2-3.3):
    u_delta(f^delta) = R_delta(f^delta) + T_theta(f^delta) - R_delta(K T_theta(f^delta))
    min_theta (1 - lambda) L_clean(theta) + lambda L_noisy(theta).
"""

from __future__ import annotations

import gzip
import json
import math
import struct
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

from deep_nullspace.data import (
    SelectionPairDataset,
    add_mri_kspace_noise,
    mri_physics_from_metadata,
    prepare_mri_selection_data,
    prepare_noisy_mri_selection_data,
    selector_from_metadata,
)
from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.metrics import calculate_psnr, calculate_ssim
from deep_nullspace.networks import UNet
from deep_nullspace.physics import MRIPhysics
from deep_nullspace.training import joint_residual_loss, residual_loss, save_checkpoint


def complex_magnitude(x: torch.Tensor) -> torch.Tensor:
    """Magnitude of a 2-channel real/imaginary tensor (B, 2, H, W) -> (B, 1, H, W)."""
    return x.square().sum(dim=1, keepdim=True).sqrt()


def find_repo_root(start: Optional[Path] = None) -> Path:
    """Locate the repository root containing pyproject.toml."""
    root = Path.cwd() if start is None else Path(start)
    for candidate in (root, root.parent):
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise RuntimeError("Start the notebook from the repository root or examples directory.")


def load_mri_datasets(
    data_root: Union[str, Path],
    cache_dir: Union[str, Path],
    anatomy: str = "knee",
    file_name: Optional[str] = "fastmri_knee_singlecoil.pt",
    size: int = 128,
    acceleration: int = 4,
    center_fraction: float = 0.08,
    seed: int = 0,
    train_percent: float = 0.8,
    selector: str = "tv",
    max_iters: int = 500,
    tol: float = 1e-4,
    batch_size: int = 8,
    device: Union[str, torch.device] = "cpu",
    rebuild: bool = False,
    augment_train: bool = False,
    train_limit: Optional[int] = None,
    test_limit: Optional[int] = None,
) -> Tuple[SelectionPairDataset, SelectionPairDataset, Dict[str, Path]]:
    """Load (or build) and validate cached clean MRI (u, f, S(f)) train/test datasets."""
    cache_dir = Path(cache_dir)
    if selector == "crr":
        max_iters = min(max_iters, 150)
        batch_size = max(batch_size, 64)
    if train_limit is not None and test_limit is not None:
        lim_tag = f"_tr{int(train_limit)}_te{int(test_limit)}"
        paths = {
            split: cache_dir / f"fastmri_{anatomy}_{split}_s{size}_x{acceleration}_{selector}{lim_tag}.pt"
            for split in ("train", "test")
        }
    elif train_limit is not None:
        tr_matches = sorted(cache_dir.glob(f"fastmri_{anatomy}_train_s{size}_x{acceleration}_{selector}_tr{int(train_limit)}_te*.pt"))
        if tr_matches:
            tr_path = tr_matches[-1]
            te_path = tr_path.with_name(tr_path.name.replace("_train_", "_test_", 1))
            paths = {"train": tr_path, "test": te_path}
        else:
            paths = {"train": cache_dir / "__missing__", "test": cache_dir / "__missing__"}
    else:
        lim_tag = ""
        paths = {
            split: cache_dir / f"fastmri_{anatomy}_{split}_s{size}_x{acceleration}_{selector}{lim_tag}.pt"
            for split in ("train", "test")
        }
    if rebuild or not all(p.exists() for p in paths.values()):
        paths = prepare_mri_selection_data(
            data_root, cache_dir, anatomy=anatomy, size=size,
            acceleration=acceleration, center_fraction=center_fraction, seed=seed,
            train_percent=train_percent, selector=selector, max_iters=max_iters,
            tol=tol, batch_size=batch_size, device=device, file_name=file_name,
            download=False, train_limit=train_limit, test_limit=test_limit,
        )

    train_set = SelectionPairDataset(paths["train"], augment=augment_train)
    test_set = SelectionPairDataset(paths["test"], augment=False)
    expected = {
        "physics": "mri", "representation": "real_imag", "anatomy": anatomy,
        "size": size, "acceleration": acceleration, "selector": selector,
        "center_fraction": center_fraction, "seed": seed, "train_percent": train_percent,
        "max_iters": max_iters, "tol": tol,
        "source_file": file_name or f"demo_mini_subset_fastmri_{anatomy}.pt",
    }
    if train_limit is not None:
        expected["train_limit"] = int(train_limit)
    if test_limit is not None:
        expected["test_limit"] = int(test_limit)
    for key, value in expected.items():
        if train_set.metadata.get(key) != value or test_set.metadata.get(key) != value:
            raise ValueError(f"Cache mismatch for {key}; use a separate cache_dir or rebuild=True.")
    if not torch.equal(train_set.metadata["mask"], test_set.metadata["mask"]):
        raise ValueError("Training and test masks differ.")
    if train_set.metadata["source_sha256"] != test_set.metadata["source_sha256"]:
        raise ValueError("Training and test sources differ.")
    if set(train_set.metadata["source_indices"]) & set(test_set.metadata["source_indices"]):
        raise ValueError("Training and test indices overlap.")
    return train_set, test_set, paths


def load_noisy_mri_datasets(
    clean_paths: Dict[str, Path],
    cache_dir: Union[str, Path],
    noise_std: float = 0.02,
    noise_seed: int = 0,
    delta: Optional[float] = None,
    batch_size: int = 8,
    device: Union[str, torch.device] = "cpu",
    rebuild: bool = False,
    verbose: bool = True,
    augment_train: bool = False,
) -> Tuple[SelectionPairDataset, SelectionPairDataset, Dict[str, Path]]:
    """Load (or build) cached noisy MRI (u, f^delta, R_delta(f^delta)) train/test datasets."""
    cache_dir = Path(cache_dir)
    clean_meta = torch.load(Path(clean_paths["train"]), map_location="cpu", weights_only=True)["metadata"]
    noise_tag = f"n{noise_std:.4g}".replace(".", "p")
    paths = {
        split: cache_dir / (
            f"fastmri_{clean_meta['anatomy']}_{split}_s{clean_meta['size']}"
            f"_x{clean_meta['acceleration']}_{clean_meta['selector']}_{noise_tag}.pt"
        )
        for split in ("train", "test")
    }
    if rebuild or not all(p.exists() for p in paths.values()):
        paths = prepare_noisy_mri_selection_data(
            clean_paths, cache_dir, noise_std=noise_std, noise_seed=noise_seed,
            delta=delta, batch_size=batch_size, device=device, verbose=verbose,
        )
    train_set = SelectionPairDataset(paths["train"], augment=augment_train)
    test_set = SelectionPairDataset(paths["test"], augment=False)
    if not torch.equal(train_set.metadata["mask"], clean_meta["mask"]):
        raise ValueError("Noisy cache mask differs from clean cache mask; set rebuild=True.")
    if abs(train_set.metadata.get("noise_std", -1.0) - noise_std) > 1e-12:
        raise ValueError("Noisy cache noise_std mismatch; set rebuild=True.")
    return train_set, test_set, paths


def restore_mri_model(
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> Tuple[GeneralisedDNSN, Dict[str, Any]]:
    """Restore a trained MRI GeneralisedDNSN (physics, selector/R_delta, UNet) from a checkpoint."""
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    saved = checkpoint["config"]
    meta = saved["cache_metadata"]
    physics = mri_physics_from_metadata(meta, device)
    selector = selector_from_metadata(
        physics, meta,
        max_iters=meta["max_iters"], tol_step=meta["tol"],
        method=meta.get("method", "projected"),
    )
    has_fft = any(k.startswith("fft_") for k in checkpoint["network"])
    fft_all = "fft_down1.fuse.weight" in checkpoint["network"]
    has_haar = "up1.up.0.weight" in checkpoint["network"]
    network = UNet(
        2, 2, base_channels=saved["base_channels"],
        use_fft=has_fft, use_haar=has_haar, fft_all_levels=fft_all,
    ).to(device)
    network.load_state_dict(checkpoint["network"])
    model = GeneralisedDNSN(physics, selector, network).eval()
    return model, checkpoint


@torch.no_grad()
def evaluate_mri(
    model: GeneralisedDNSN,
    loader: DataLoader,
    loss: str = "mse",
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[Dict[str, float], Tuple[torch.Tensor, ...]]:
    """Evaluate an MRI G-DNSN on a DataLoader of (u, f, base) triples."""
    dev = next(model.network.parameters()).device if device is None else torch.device(device)
    model.eval()
    totals = dict(loss=0.0, psnr_gdnsn=0.0, ssim_gdnsn=0.0, psnr_selection=0.0, ssim_selection=0.0)
    count, max_rel_res, max_disc, preview = 0, 0.0, 0.0, None
    for u, f, base in loader:
        u, f, base = u.to(dev), f.to(dev), base.to(dev)
        recon = model(f, base=base)
        n = len(u)
        totals["loss"] += n * residual_loss(model, u, base, loss, f=f).item()
        target = complex_magnitude(u)
        for label, x in (("gdnsn", recon), ("selection", base)):
            disp = complex_magnitude(x).clamp(0, 1)
            totals[f"psnr_{label}"] += n * calculate_psnr(disp, target)
            totals[f"ssim_{label}"] += n * calculate_ssim(disp, target)
        diff_norm = (model.physics.A(recon) - f).flatten(1).norm(dim=1)
        rel_res = diff_norm / f.flatten(1).norm(dim=1).clamp_min(1e-12)
        max_rel_res = max(max_rel_res, rel_res.max().item())
        max_disc = max(max_disc, diff_norm.max().item())
        count += n
        if preview is None:
            preview = tuple(x[:3].detach().cpu() for x in (u, f, base, recon))
    metrics = {k: v / max(count, 1) for k, v in totals.items()}
    metrics["max_rel_residual"] = max_rel_res
    metrics["max_discrepancy"] = max_disc
    return metrics, preview


def _log_mri_tensorboard(
    writer: SummaryWriter,
    epoch: int,
    metrics: Dict[str, float],
    preview: Tuple[torch.Tensor, ...],
    loss: str,
    selector_label: str,
    prefix: str = "test",
) -> None:
    writer.add_scalars(f"loss/{loss}", {prefix: metrics["loss"]}, epoch)
    for name, value in metrics.items():
        if name != "loss":
            writer.add_scalar(f"{prefix}/{name}", value, epoch)
    panels = [complex_magnitude(x) for x in preview]
    panels[1] = torch.log1p(panels[1])
    panels[1] /= panels[1].amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    titles = ("Ground truth |u|", "log(1 + |k-space|)", f"{selector_label} |base|", "G-DNSN |recon|")
    fig, axes = plt.subplots(len(panels[0]), 4, figsize=(12, 3 * len(panels[0])), squeeze=False)
    for row in range(len(panels[0])):
        for col, (panel, title) in enumerate(zip(panels, titles)):
            axes[row, col].imshow(panel[row, 0].clamp(0, 1), cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_title(title)
            axes[row, col].axis("off")
    fig.tight_layout()
    writer.add_figure(f"{prefix}/first_three", fig, epoch, close=True)
    writer.flush()


def train_mri_model(
    model: GeneralisedDNSN,
    train_loader: Optional[DataLoader],
    test_loader: DataLoader,
    run_dir: Union[str, Path],
    config: Dict[str, Any],
    epochs: int = 50,
    lr: float = 3e-4,
    loss: str = "mse",
    grad_clip: Optional[float] = 1.0,
    noisy_train_loader: Optional[DataLoader] = None,
    lam: float = 0.0,
    log_tensorboard: bool = True,
    cosine_lr: bool = True,
    min_lr: float = 1e-5,
    weight_decay: float = 1e-4,
    range_penalty: float = 0.0,
) -> Dict[str, Any]:
    r"""Train an MRI GeneralisedDNSN for clean (lam=0), noisy (lam=1), or joint (0<lam<1) regimes.

    Minimises (1 - lam) * L_clean(theta) + lam * L_noisy(theta) (Section 3.3, Eq. 10),
    saves config.json, history.json, best.pt, and last.pt into ``run_dir``.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        config, indent=2,
        default=lambda v: v.tolist() if isinstance(v, torch.Tensor) else str(v),
    ))

    device = next(model.network.parameters()).device
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=min_lr)
        if cosine_lr else None
    )
    if log_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise ImportError(
                "TensorBoard logging requires the 'tensorboard' package. "
                "Install notebook extras via `pip install -e \".[notebooks]\"` "
                "or pass `log_tensorboard=False`."
            ) from exc
        writer = SummaryWriter(str(run_dir), flush_secs=5)
    else:
        writer = None
    selector_label = str(config.get("selector", "S")).upper()
    delta = float(config.get("cache_metadata", {}).get("delta", 0.0))

    history, global_step, best_psnr = [], 0, float("-inf")
    start = time.perf_counter()

    def _print_epoch(epoch: int, m: Dict[str, float], train_loss: Optional[float] = None) -> None:
        tr = f"{train_loss:.4f}" if train_loss is not None else "   —  "
        extra = f" | ||Ku-f|| {m['max_discrepancy']:.2f} (delta={delta:.2f})" if delta > 0 else f" | res {m['max_rel_residual']:.2e}"
        print(f"epoch {epoch:3d} | train {tr} | val {m['loss']:.4f} | PSNR {m['psnr_gdnsn']:.2f} (base {m['psnr_selection']:.2f}) | SSIM {m['ssim_gdnsn']:.4f}{extra}")

    try:
        metrics, preview = evaluate_mri(model, test_loader, loss=loss, device=device)
        if writer is not None:
            _log_mri_tensorboard(writer, 0, metrics, preview, loss, selector_label)
        _print_epoch(0, metrics)
        history.append({"epoch": 0, **metrics})

        for epoch in range(1, epochs + 1):
            model.train()
            total, count = 0.0, 0
            if lam == 0.0:
                iterator = ((clean_b, None) for clean_b in train_loader)
            elif lam == 1.0:
                iterator = ((None, noisy_b) for noisy_b in noisy_train_loader)
            else:
                iterator = zip(train_loader, noisy_train_loader)

            for clean_b, noisy_b in iterator:
                c_pair = (clean_b[0].to(device), clean_b[1].to(device), clean_b[2].to(device)) if clean_b is not None else None
                n_pair = (noisy_b[0].to(device), noisy_b[1].to(device), noisy_b[2].to(device)) if noisy_b is not None else None
                n = len(c_pair[0]) if c_pair is not None else len(n_pair[0])
                optimizer.zero_grad(set_to_none=True)
                batch_loss = joint_residual_loss(model, c_pair, n_pair, lam=lam, loss=loss, range_penalty=range_penalty)
                batch_loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.network.parameters(), grad_clip)
                optimizer.step()
                global_step += 1
                total += batch_loss.item() * n
                count += n
                if writer is not None:
                    writer.add_scalar(f"train/{loss}_step", batch_loss.item(), global_step)

            train_loss = total / max(count, 1)
            current_lr = optimizer.param_groups[0]["lr"]
            if scheduler is not None:
                scheduler.step()
            if writer is not None:
                writer.add_scalars(f"loss/{loss}", {"train": train_loss}, epoch)
                writer.add_scalar("train/lr", current_lr, epoch)
            metrics, preview = evaluate_mri(model, test_loader, loss=loss, device=device)
            if writer is not None:
                _log_mri_tensorboard(writer, epoch, metrics, preview, loss, selector_label)
            _print_epoch(epoch, metrics, train_loss=train_loss)
            history.append({"epoch": epoch, "train_loss": train_loss, "lr": current_lr, **metrics})
            save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, metrics, config)
            if metrics["psnr_gdnsn"] > best_psnr:
                best_psnr = metrics["psnr_gdnsn"]
                save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, metrics, config)
            (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    finally:
        if writer is not None:
            writer.close()

    elapsed_min = (time.perf_counter() - start) / 60.0
    print(f"Finished in {elapsed_min:.1f} minutes: {run_dir}")
    return {"run_dir": run_dir, "best_psnr": best_psnr, "history": history}


def latest_mri_checkpoint(
    runs_dir: Union[str, Path],
    anatomy: str,
    selector: str,
    acceleration: int,
    pattern_suffix: str = "",
) -> Optional[Path]:
    """Return the most recently modified last.pt for the given MRI run prefix."""
    prefix = f"fastmri_{anatomy}_{selector}_x{acceleration}{pattern_suffix}_*"
    paths = list(Path(runs_dir).glob(f"{prefix}/last.pt"))
    if not pattern_suffix:
        paths = [p for p in paths if "_noisy_" not in p.parent.name]
    return max(paths, key=lambda p: p.stat().st_mtime_ns) if paths else None


@torch.no_grad()
def plot_mri_reconstruction(
    model: GeneralisedDNSN,
    dataset: SelectionPairDataset,
    device: Union[str, torch.device],
    index: int = 0,
    title: Optional[str] = None,
) -> plt.Figure:
    """Plot Ground Truth, Selection R_delta(f), G-DNSN reconstruction, and absolute error for one test slice."""
    u = dataset.u[index:index + 1].to(device)
    f = dataset.f[index:index + 1].to(device)
    base = dataset.selection[index:index + 1].to(device)
    recon = model(f, base=base)

    target = complex_magnitude(u)
    base_mag = complex_magnitude(base).clamp(0, 1)
    recon_mag = complex_magnitude(recon).clamp(0, 1)
    err = (recon_mag - target).abs()

    diff_norm = (model.physics.A(recon) - f).norm().item()
    rel_res = diff_norm / f.norm().clamp_min(1e-12).item()
    psnr_base, ssim_base = calculate_psnr(base_mag, target), calculate_ssim(base_mag, target)
    psnr_rec, ssim_rec = calculate_psnr(recon_mag, target), calculate_ssim(recon_mag, target)

    delta = float(dataset.metadata.get("delta", 0.0))
    sel_name = str(dataset.metadata.get("selector", "S")).upper()
    sel_label = f"R_delta ({sel_name})" if delta > 0 else f"S ({sel_name})"

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), layout="constrained")
    panels = (
        (target[0, 0].cpu(), "Ground truth |u|", "gray", 0, 1),
        (base_mag[0, 0].cpu(), f"{sel_label}\nPSNR {psnr_base:.2f} | SSIM {ssim_base:.3f}", "gray", 0, 1),
        (recon_mag[0, 0].cpu(), f"G-DNSN\nPSNR {psnr_rec:.2f} | SSIM {ssim_rec:.3f}", "gray", 0, 1),
        (err[0, 0].cpu(), "|G-DNSN - u|", "inferno", 0, max(err.max().item(), 1e-12)),
    )
    for ax, (img, panel_title, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(panel_title, fontsize=10)
        ax.axis("off")
    fig.colorbar(im, ax=axes[3], shrink=0.8)
    status = f"||Ku - f^delta|| = {diff_norm:.2f} (delta={delta:.2f})" if delta > 0 else f"rel residual = {rel_res:.2e}"
    fig.suptitle(f"{title or 'MRI G-DNSN reconstruction'} — {status}", fontsize=12)
    plt.show()
    return fig


def _render_mri_comparison_grid(
    rows: Dict[str, Dict[str, Any]],
    kinds: Sequence[str],
    titles: Sequence[str],
    suptitle: str,
    root: Path,
    default_pdf_name: str,
    save_pdf: bool = False,
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
    show: bool = True,
    grayscale: bool = True,
    show_title: bool = False,
) -> None:
    """Render a publication-ready 6-column MRI comparison grid with shared bottom colorbars."""
    err_max = max(max((r["error"].max().item() for r in rows.values()), default=0.0), 1e-12)
    net_lim = max(
        max((r["hallucination"][0].abs().max().item() for r in rows.values()), default=0.0),
        1e-12,
    )
    if grayscale:
        err_cmap = "gray"
        net_cmap = LinearSegmentedColormap.from_list(
            "sym_gray", [(0.0, "#ffffff"), (0.5, "#000000"), (1.0, "#ffffff")],
        )
    else:
        err_cmap = "inferno"
        net_cmap = LinearSegmentedColormap.from_list(
            "dark_div",
            [
                (0.00, "#d8f3ff"),
                (0.22, "#2b8cbe"),
                (0.40, "#08306b"),
                (0.50, "#000000"),
                (0.60, "#7f0000"),
                (0.78, "#e34a33"),
                (1.00, "#fff0cc"),
            ],
        )
    linthresh = max(min(0.15, 0.1 * net_lim), 1e-6)
    net_norm = SymLogNorm(linthresh=linthresh, linscale=0.5, vmin=-net_lim, vmax=net_lim)

    rc = {
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
    }
    badge_kw = {
        "ha": "left",
        "va": "bottom",
        "fontsize": 11.4,
        "fontweight": "bold",
        "color": "white",
        "linespacing": 1.22,
        "bbox": {
            "boxstyle": "round,pad=0.28",
            "facecolor": (0.0, 0.0, 0.0, 0.78),
            "edgecolor": "none",
        },
    }

    with plt.rc_context(rc):
        n_rows, n_cols = len(kinds), 6
        cell = 2.45
        gap = 0.055
        margin_l, margin_r = 0.56, 0.12
        margin_t = 0.72 if show_title else 0.42
        margin_b = 0.70
        fig_w = margin_l + n_cols * cell + (n_cols - 1) * gap + margin_r
        fig_h = margin_b + n_rows * cell + (n_rows - 1) * gap + margin_t
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(fig_w, fig_h),
            squeeze=False,
            facecolor="white",
        )
        fig.subplots_adjust(
            left=margin_l / fig_w,
            right=1.0 - margin_r / fig_w,
            top=1.0 - margin_t / fig_h,
            bottom=margin_b / fig_h,
            wspace=gap / cell,
            hspace=gap / cell,
        )

        col_ims: Dict[int, Any] = {}
        for r_idx, kind in enumerate(kinds):
            res = rows.get(kind)
            halluc_real = res["hallucination"][0] if res is not None else None
            for c_idx, title in enumerate(titles):
                ax = axes[r_idx, c_idx]
                if r_idx == 0:
                    ax.set_title(title, fontsize=13.5, pad=9)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_aspect("equal")
                if res is None:
                    ax.set_frame_on(False)
                    continue
                if c_idx == 4:
                    col_ims[c_idx] = ax.imshow(
                        res["error"].numpy(),
                        cmap=err_cmap, vmin=0, vmax=err_max, interpolation="nearest",
                    )
                elif c_idx == 5:
                    col_ims[c_idx] = ax.imshow(
                        halluc_real.numpy(),
                        cmap=net_cmap, norm=net_norm, interpolation="nearest",
                    )
                else:
                    col_ims[c_idx] = ax.imshow(
                        res["panels"][c_idx].numpy(),
                        cmap="gray", vmin=0, vmax=1, interpolation="nearest",
                    )

            axes[r_idx, 0].set_ylabel(
                kind.upper() if res is not None else f"{kind.upper()}\n(N/A)",
                fontsize=14.5, fontweight="bold", labelpad=10,
            )

            if res is not None:
                axes[r_idx, 2].text(
                    0.04, 0.04,
                    f"PSNR {res['psnr_base']:.2f}\nSSIM {res['ssim_base']:.3f}",
                    transform=axes[r_idx, 2].transAxes,
                    **badge_kw,
                )
                axes[r_idx, 3].text(
                    0.04, 0.04,
                    f"PSNR {res['psnr']:.2f}\nSSIM {res['ssim']:.3f}",
                    transform=axes[r_idx, 3].transAxes,
                    **badge_kw,
                )

        # Shared horizontal colorbars below all 6 columns (slightly inset so edge ticks never touch)
        fig.canvas.draw()
        cbar_h = 0.16 / fig_h
        cbar_gap = 0.12 / fig_h
        for c_idx in range(n_cols):
            im = col_ims.get(c_idx)
            if im is None:
                continue
            pos = axes[-1, c_idx].get_position()
            pad_x = 0.06 * pos.width
            cax = fig.add_axes([pos.x0 + pad_x, pos.y0 - cbar_gap - cbar_h, pos.width - 2 * pad_x, cbar_h])
            cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
            if c_idx < 4:
                cbar.set_ticks([0.0, 0.5, 1.0])
                cbar.ax.set_xticklabels(["0", "0.5", "1"])
            elif c_idx == 4:
                cbar.locator = MaxNLocator(nbins=3)
                cbar.update_ticks()
            else:
                if net_lim >= 1.0:
                    outer = float(int(net_lim)) if net_lim >= 2.0 else round(net_lim, 1)
                    mid = round(linthresh * 2, 1) if outer >= 1.0 else round(net_lim / 4, 2)
                    ticks = [-outer, -mid, 0.0, mid, outer] if mid < 0.6 * outer else [-outer, 0.0, outer]
                else:
                    outer = round(net_lim, 2)
                    mid = round(linthresh * 1.5, 2)
                    ticks = [-outer, -mid, 0.0, mid, outer] if 0 < mid < 0.55 * outer else [-outer, 0.0, outer]
                cbar.set_ticks(ticks)
                cbar.ax.set_xticklabels([f"{t:g}" for t in ticks])
            cbar.ax.tick_params(labelsize=10.5, length=3.0, width=0.75, pad=3)
            cbar.outline.set_linewidth(0.7)
            cbar.outline.set_edgecolor("#444444")

        if show_title:
            fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.0 - 0.18 / fig_h)

        out_path: Optional[Path] = None
        if save_path is not None:
            out_path = Path(save_path)
            if not out_path.is_absolute():
                out_path = root / out_path
        elif save_pdf:
            out_path = root / "figures" / default_pdf_name

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
            print(f"Saved figure: {out_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)


@torch.no_grad()
def plot_mri_comparison(
    root: Union[str, Path],
    anatomy: str,
    acceleration: int,
    size: int,
    file_name: Optional[str],
    device: Union[str, torch.device],
    crr_checkpoint: Optional[Union[str, Path]] = None,
    tv_checkpoint: Optional[Union[str, Path]] = None,
    mp_checkpoint: Optional[Union[str, Path]] = None,
    kinds: Sequence[str] = ("crr", "tv", "mp"),
    noisy: bool = False,
    sample_index: int = 0,
    save_pdf: bool = False,
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
    show: bool = True,
    grayscale: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Optional[Path]]]:
    """Compare trained CRR, TV, and MP G-DNSN checkpoints on a test image (``sample_index``)."""
    root = Path(root)
    suffix = "_noisy" if noisy else ""
    explicit = {"crr": crr_checkpoint, "tv": tv_checkpoint, "mp": mp_checkpoint}
    paths: Dict[str, Optional[Path]] = {
        k: Path(explicit[k]) if explicit.get(k) is not None
        else latest_mri_checkpoint(root / "runs", anatomy, k, acceleration, suffix)
        for k in kinds
    }
    expected_source = file_name or f"demo_mini_subset_fastmri_{anatomy}.pt"
    rows: Dict[str, Dict[str, Any]] = {}

    for kind, path in paths.items():
        if path is None:
            print(f"{kind.upper()}: no {'noisy ' if noisy else ''}checkpoint yet; leaving this row blank")
            continue
        try:
            model, ckpt = restore_mri_model(path, device=device)
            saved = ckpt["config"]
            meta = saved["cache_metadata"]
            if (meta.get("physics"), meta.get("selector"), meta.get("anatomy"), meta.get("acceleration")) != ("mri", kind, anatomy, acceleration):
                raise ValueError(f"{path}: expected {anatomy} MRI {kind} at acceleration {acceleration}")
            cache_path = Path(saved["test_cache"])
            if not cache_path.is_absolute():
                cache_path = root / cache_path
            cache = torch.load(cache_path, map_location="cpu", weights_only=True, mmap=True)
            cmeta = cache["metadata"]
            if cmeta.get("split") != "test" or not torch.equal(meta["mask"], cmeta["mask"]):
                raise ValueError("Expected a test cache with the checkpoint's exact mask.")
            if cmeta["source_file"] != expected_source or cmeta["size"] != size:
                raise ValueError("Checkpoint differs from the configured dataset/size.")

            u, f, base = (cache[k][sample_index:sample_index + 1].to(device, copy=True) for k in ("u", "f", "selection"))
            recon = model(f, base=base)
            halluc = model.hallucinate(base)[0].detach().cpu()
            target = complex_magnitude(u)
            base_mag = complex_magnitude(base).clamp(0, 1)
            pred = complex_magnitude(recon).clamp(0, 1)
            diff_norm = (model.physics.A(recon) - f).norm()
            rel = diff_norm / f.norm().clamp_min(1e-12)
            kspace = torch.log1p(complex_magnitude(f))
            kspace /= kspace.amax().clamp_min(1e-12)
            names = cmeta.get("names", [])
            sample_name = str(names[sample_index]) if sample_index < len(names) else f"test[{sample_index}]"
            rows[kind] = {
                "panels": tuple(x[0, 0].detach().cpu() for x in (target, kspace, base_mag, pred)),
                "error": (pred - target).abs()[0, 0].cpu(),
                "hallucination": halluc,
                "ground_truth": u.cpu(), "measurement": f.cpu(),
                "mask": cmeta["mask"], "source_sha256": cmeta["source_sha256"],
                "name": sample_name, "epoch": ckpt["epoch"],
                "delta": float(cmeta.get("delta", 0.0)),
                "psnr_base": calculate_psnr(base_mag, target), "ssim_base": calculate_ssim(base_mag, target),
                "psnr": calculate_psnr(pred, target), "ssim": calculate_ssim(pred, target),
                "residual": rel.item(), "discrepancy": diff_norm.item(),
            }
        except FileNotFoundError as err:
            print(f"{kind.upper()}: missing checkpoint or cache ({err.filename}); leaving this row blank")

    ref = next(iter(rows.values()), None)
    for row in rows.values():
        if row["name"] != ref["name"] or row["source_sha256"] != ref["source_sha256"]:
            raise ValueError("Available models must refer to the same test image.")
        for key in ("ground_truth", "measurement", "mask"):
            if not torch.equal(row[key], ref[key]):
                raise ValueError(f"Available models must share the same {key}.")

    for kind in kinds:
        res = rows.get(kind)
        if res is None:
            continue
        if res["delta"] > 0:
            print(
                f"{kind.upper()}: base {res['psnr_base']:.2f} / {res['ssim_base']:.3f} -> "
                f"G-DNSN {res['psnr']:.2f} / {res['ssim']:.3f} | ||Ku-f^delta|| {res['discrepancy']:.2f} (delta={res['delta']:.2f})"
            )
        else:
            print(
                f"{kind.upper()}: base {res['psnr_base']:.2f} / {res['ssim_base']:.3f} -> "
                f"G-DNSN {res['psnr']:.2f} / {res['ssim']:.3f} | rel res {res['residual']:.2e}"
            )

    sel_title = r"Morozov $|R_\delta(f^\delta)|$" if noisy else r"Selection $|S(f)|$"
    titles = (
        r"Ground truth $|u^\dagger|$",
        r"$\log(1 + |k\mathrm{-space}|)$",
        sel_title,
        r"G-DNSN $|\Lambda_\theta(f)|$",
        r"Absolute error",
        r"Network output $U_\theta(S(f))$",
    )
    regime_suffix = ", noisy" if noisy else ""
    suptitle = f"MRI {anatomy} ({acceleration}×{regime_suffix}) — 1D Cartesian"
    _render_mri_comparison_grid(
        rows=rows,
        kinds=kinds,
        titles=titles,
        suptitle=suptitle,
        root=root,
        default_pdf_name=f"mri_{anatomy}_x{acceleration}_cartesian{suffix}.pdf",
        save_pdf=save_pdf,
        save_path=save_path,
        dpi=dpi,
        show=show,
        grayscale=grayscale,
    )
    return rows, paths


def plot_mri_hallucinations(
    comparison_rows: Dict[str, Dict[str, Any]],
    anatomy: str,
    acceleration: int,
) -> plt.Figure:
    """Plot raw hallucination outputs U_theta(S(f)) (real, imaginary, magnitude) for TV and MP."""
    hallucinations = {k: v["hallucination"] for k, v in comparison_rows.items() if "hallucination" in v}
    signed_lim = max(max((x.abs().max().item() for x in hallucinations.values()), default=0.0), 1e-12)
    mag_lim = max(max((x.square().sum(0).sqrt().max().item() for x in hallucinations.values()), default=0.0), 1e-12)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), squeeze=False, layout="constrained")
    signed_im = mag_im = None
    for r_idx, kind in enumerate(("tv", "mp")):
        out = hallucinations.get(kind)
        for c_idx, title in enumerate(("Real hallucination", "Imaginary hallucination", "Hallucination magnitude")):
            ax = axes[r_idx, c_idx]
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            if out is None:
                ax.set_frame_on(False)
                continue
            if c_idx < 2:
                signed_im = ax.imshow(out[c_idx].numpy(), cmap="RdBu_r", vmin=-signed_lim, vmax=signed_lim, interpolation="nearest")
            else:
                mag_im = ax.imshow(out.square().sum(0).sqrt().numpy(), cmap="gray", vmin=0, vmax=mag_lim, interpolation="nearest")
        axes[r_idx, 0].set_ylabel(
            f"{kind.upper()} (epoch {comparison_rows[kind]['epoch']})" if out is not None else f"{kind.upper()} (not available)",
            fontsize=12, fontweight="bold",
        )
    if signed_im is not None:
        fig.colorbar(signed_im, ax=axes[:, :2].ravel().tolist(), label="Signed network output", shrink=0.8)
        fig.colorbar(mag_im, ax=axes[:, 2].tolist(), label="Network output magnitude", shrink=0.8)
    ref = next(iter(comparison_rows.values()), None)
    sample = f"test image {ref['name']}" if ref is not None else "no trained checkpoints available"
    fig.suptitle(f"T_theta(f) = U_theta(S(f)) — {anatomy}, {acceleration}× — {sample}")
    plt.show()
    return fig


def make_mri_ood_mask(
    shape: Tuple[int, int] = (128, 128),
    mask_type: str = "spiral",
    acceleration: int = 4,
    center_fraction: float = 0.08,
    seed: int = 0,
) -> torch.Tensor:
    """Create a binary (H, W) out-of-distribution MRI k-space sampling mask.

    Supported ``mask_type`` values:
    - ``"spiral"``: interleaved Archimedean spiral trajectory with a low-frequency centre disk.
    - ``"random_2d"``: 2D uniform random point sampling with a fully-sampled centre disk.
    - ``"radial"``: equiangular radial spokes through the k-space centre.
    - ``"horizontal"``: 1D horizontal Cartesian lines (90-degree rotation of vertical training mask).
    """
    h, w = int(shape[0]), int(shape[1])
    target_rate = 1.0 / max(int(acceleration), 1)
    cy, cx = h // 2, w // 2
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32) - cy,
        torch.arange(w, dtype=torch.float32) - cx,
        indexing="ij",
    )
    radius = (yy.square() + xx.square()).sqrt()
    r_center = max(2.0, 0.5 * center_fraction * min(h, w))
    center_mask = radius <= r_center

    if mask_type == "random_2d":
        mask = center_mask.clone()
        target_total = max(int(round(target_rate * h * w)), int(mask.sum().item()))
        outside = (~mask).nonzero(as_tuple=False)
        need = min(target_total - int(mask.sum().item()), len(outside))
        if need > 0:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            perm = torch.randperm(len(outside), generator=gen)[:need]
            chosen = outside[perm]
            mask[chosen[:, 0], chosen[:, 1]] = True
        return mask.to(torch.float32)

    if mask_type == "spiral":
        n_arms = 8
        r_max = math.hypot(h / 2.0, w / 2.0)

        def _raster_spiral(n_turns: float) -> torch.Tensor:
            m = center_mask.clone()
            n_pts = max(4000, int(4 * max(h, w) * max(n_turns, 1.0)))
            t = torch.linspace(0.0, 1.0, n_pts)
            r = r_max * t
            for arm in range(n_arms):
                theta = 2.0 * math.pi * n_turns * t + 2.0 * math.pi * arm / n_arms
                ys = (cy + r * torch.sin(theta)).round().long()
                xs = (cx + r * torch.cos(theta)).round().long()
                valid = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
                m[ys[valid], xs[valid]] = True
            return m

        lo, hi = 0.5, float(max(h, w)) / 2.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if _raster_spiral(mid).float().mean().item() < target_rate:
                lo = mid
            else:
                hi = mid
        return _raster_spiral(0.5 * (lo + hi)).to(torch.float32)

    if mask_type == "radial":
        r_max = math.hypot(h / 2.0, w / 2.0)
        t = torch.linspace(-r_max, r_max, 4 * max(h, w))

        def _raster_radial(n_spokes: int) -> torch.Tensor:
            m = center_mask.clone()
            for k in range(max(n_spokes, 1)):
                theta = math.pi * k / max(n_spokes, 1)
                ys = (cy + t * math.sin(theta)).round().long()
                xs = (cx + t * math.cos(theta)).round().long()
                valid = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
                m[ys[valid], xs[valid]] = True
            return m

        lo, hi = 1, max(h, w) * 2
        while lo < hi:
            mid = (lo + hi) // 2
            if _raster_radial(mid).float().mean().item() < target_rate:
                lo = mid + 1
            else:
                hi = mid
        return _raster_radial(lo).to(torch.float32)

    if mask_type == "horizontal":
        gen = torch.Generator(device="cpu").manual_seed(seed)
        num_low = max(1, int(round(h * center_fraction)))
        pad = (h - num_low + 1) // 2
        rows = torch.zeros(h, dtype=torch.bool)
        rows[pad:pad + num_low] = True
        target_rows = max(int(round(target_rate * h)), int(rows.sum().item()))
        outside = (~rows).nonzero(as_tuple=False).squeeze(1)
        need = min(target_rows - int(rows.sum().item()), len(outside))
        if need > 0:
            rows[outside[torch.randperm(len(outside), generator=gen)[:need]]] = True
        return rows[:, None].expand(h, w).to(torch.float32).clone()

    raise ValueError(f"Unsupported mask_type {mask_type!r}; choose 'spiral', 'random_2d', 'radial', or 'horizontal'.")


@torch.no_grad()
def plot_mri_ood_mask_comparison(
    root: Union[str, Path],
    anatomy: str,
    acceleration: int,
    size: int,
    file_name: Optional[str],
    device: Union[str, torch.device],
    mask_type: str = "radial",
    center_fraction: float = 0.08,
    mask_seed: int = 0,
    crr_checkpoint: Optional[Union[str, Path]] = None,
    tv_checkpoint: Optional[Union[str, Path]] = None,
    mp_checkpoint: Optional[Union[str, Path]] = None,
    kinds: Sequence[str] = ("crr", "tv", "mp"),
    noisy: bool = False,
    sample_index: int = 0,
    save_pdf: bool = False,
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
    show: bool = True,
    grayscale: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Zero-shot operator-shift evaluation of trained CRR, TV, and MP MRI G-DNSN models under an OOD k-space mask."""
    root = Path(root)
    suffix = "_noisy" if noisy else ""
    explicit = {"crr": crr_checkpoint, "tv": tv_checkpoint, "mp": mp_checkpoint}
    paths: Dict[str, Optional[Path]] = {
        k: Path(explicit[k]) if explicit.get(k) is not None
        else latest_mri_checkpoint(root / "runs", anatomy, k, acceleration, suffix)
        for k in kinds
    }

    ood_mask = make_mri_ood_mask(
        shape=(size, size), mask_type=mask_type, acceleration=acceleration,
        center_fraction=center_fraction, seed=mask_seed,
    )
    ood_physics = MRIPhysics(img_size=(2, size, size), mask=ood_mask, device=device)

    rows: Dict[str, Dict[str, Any]] = {}

    for kind, path in paths.items():
        if path is None:
            print(f"{kind.upper()}: no {'noisy ' if noisy else ''}checkpoint found; skipping")
            continue
        model, ckpt = restore_mri_model(path, device=device)
        saved = ckpt["config"]
        meta = saved["cache_metadata"]
        cache_path = Path(saved["test_cache"])
        if not cache_path.is_absolute():
            cache_path = root / cache_path
        cache = torch.load(cache_path, map_location="cpu", weights_only=True, mmap=True)
        u = cache["u"][sample_index:sample_index + 1].to(device, copy=True)

        f_clean = ood_physics.A(u)
        noise_std = float(saved.get("noise_std", 0.0)) if noisy else 0.0
        if noise_std > 0.0:
            f_meas, delta = add_mri_kspace_noise(f_clean.cpu(), ood_mask, noise_std=noise_std, seed=mask_seed)
            f_meas = f_meas.to(device)
        else:
            f_meas, delta = f_clean, 0.0

        ood_meta = {**meta, "selector": kind, "delta": delta}
        ood_selector = selector_from_metadata(
            ood_physics, ood_meta,
            max_iters=meta["max_iters"], tol_step=meta["tol"],
            method=meta.get("method", "projected"),
        )
        ood_model = GeneralisedDNSN(ood_physics, ood_selector, model.network).eval()

        base = ood_selector(f_meas)
        halluc = ood_model.hallucinate(base)[0].detach().cpu()
        recon = ood_model(f_meas, base=base)
        halluc = ood_model.hallucinate(base)[0].detach().cpu()

        target = complex_magnitude(u)
        base_mag = complex_magnitude(base).clamp(0, 1)
        pred_mag = complex_magnitude(recon).clamp(0, 1)
        diff_norm = (ood_physics.A(recon) - f_meas).norm().item()
        rel = diff_norm / f_meas.norm().clamp_min(1e-12).item()

        rows[kind] = {
            "panels": (
                target[0, 0].detach().cpu(),
                ood_mask.cpu(),
                base_mag[0, 0].detach().cpu(),
                pred_mag[0, 0].detach().cpu(),
            ),
            "error": (pred_mag - target).abs()[0, 0].detach().cpu(),
            "hallucination": halluc,
            "epoch": ckpt["epoch"],
            "delta": delta,
            "psnr_base": calculate_psnr(base_mag, target),
            "ssim_base": calculate_ssim(base_mag, target),
            "psnr": calculate_psnr(pred_mag, target),
            "ssim": calculate_ssim(pred_mag, target),
            "residual": rel,
            "discrepancy": diff_norm,
        }

    for kind in kinds:
        res = rows.get(kind)
        if res is None:
            continue
        if res["delta"] > 0:
            print(
                f"[{mask_type}] {kind.upper()}: base {res['psnr_base']:.2f} / {res['ssim_base']:.3f} -> "
                f"G-DNSN {res['psnr']:.2f} / {res['ssim']:.3f} | ||Ku-f^delta|| {res['discrepancy']:.2f} (delta={res['delta']:.2f})"
            )
        else:
            print(
                f"[{mask_type}] {kind.upper()}: base {res['psnr_base']:.2f} / {res['ssim_base']:.3f} -> "
                f"G-DNSN {res['psnr']:.2f} / {res['ssim']:.3f} | rel res {res['residual']:.2e}"
            )

    mask_labels = {
        "spiral": "Spiral",
        "random_2d": "2D Random",
        "radial": "Radial",
        "horizontal": "Horizontal Cartesian",
    }
    mask_label = mask_labels.get(mask_type, mask_type)
    mask_pct = 100.0 * ood_mask.mean().item()
    sel_title = r"Morozov $|R_\delta(f^\delta)|$" if noisy else r"Selection $|S(f)|$"
    titles = (
        r"Ground truth $|u^\dagger|$",
        f"Mask ({mask_pct:.0f}%)",
        sel_title,
        r"G-DNSN $|\Lambda_\theta(f)|$",
        r"Absolute error",
        r"Network output $U_\theta(S(f))$",
    )
    regime_suffix = ", noisy" if noisy else ""
    suptitle = f"MRI {anatomy} ({acceleration}×{regime_suffix}) — {mask_label} mask"
    _render_mri_comparison_grid(
        rows=rows,
        kinds=kinds,
        titles=titles,
        suptitle=suptitle,
        root=root,
        default_pdf_name=f"mri_{anatomy}_x{acceleration}_{mask_type}{suffix}.pdf",
        save_pdf=save_pdf,
        save_path=save_path,
        dpi=dpi,
        show=show,
        grayscale=grayscale,
    )
    return rows


IXI_URLS: Dict[str, str] = {
    "T2": "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T2.tar",
    "T1": "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar",
    "PD": "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-PD.tar",
}

_NIFTI_DTYPES: Dict[int, str] = {
    2: "u1",
    4: "i2",
    8: "i4",
    16: "f4",
    64: "f8",
    256: "i1",
    512: "u2",
    768: "u4",
}


def read_nifti_gz_bytes(raw_gz: bytes) -> np.ndarray:
    """Decode a NIfTI-1 (.nii.gz) 3D volume from raw gzipped bytes without external deps."""
    buf = gzip.decompress(raw_gz)
    if len(buf) < 348:
        raise ValueError("Truncated NIfTI-1 header.")
    sizeof_le = struct.unpack_from("<i", buf, 0)[0]
    sizeof_be = struct.unpack_from(">i", buf, 0)[0]
    if sizeof_le == 348:
        endian = "<"
    elif sizeof_be == 348:
        endian = ">"
    else:
        raise ValueError(f"Unsupported NIfTI header size ({sizeof_le} / {sizeof_be}).")

    dims = struct.unpack_from(f"{endian}8h", buf, 40)
    ndim = dims[0]
    shape = tuple(int(d) for d in dims[1:1 + ndim])
    datatype = struct.unpack_from(f"{endian}h", buf, 70)[0]
    if datatype not in _NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype code {datatype}.")
    vox_offset = max(352, int(struct.unpack_from(f"{endian}f", buf, 108)[0]))
    scl_slope, scl_inter = struct.unpack_from(f"{endian}2f", buf, 112)

    dtype = np.dtype(f"{endian}{_NIFTI_DTYPES[datatype]}")
    count = int(np.prod(shape))
    arr = np.frombuffer(buf, dtype=dtype, count=count, offset=vox_offset).reshape(shape, order="F")
    arr = arr.astype(np.float32, copy=False)
    if scl_slope != 0.0 and math.isfinite(scl_slope):
        arr = arr * float(scl_slope) + (float(scl_inter) if math.isfinite(scl_inter) else 0.0)
    return arr


def _download_with_progress(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "deep_nullspace/1.0"})
    with urllib.request.urlopen(req) as resp:
        total = int(resp.headers.get("Content-Length", 0)) or None
        with tmp.open("wb") as fh, tqdm(
            total=total, unit="B", unit_scale=True, desc=f"Downloading {dst.name}",
        ) as bar:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dst)
    return dst


def prepare_ixi_mri_dataset(
    data_root: Union[str, Path],
    contrast: str = "T2",
    size: int = 128,
    slices_per_volume: int = 16,
    max_volumes: Optional[int] = None,
    slice_range: Tuple[float, float] = (0.25, 0.75),
    rebuild: bool = False,
) -> Path:
    """Download (if needed) and pack IXI Brain MRI volumes into a SimpleFastMRI-compatible .pt tensor.

    Extracts ``slices_per_volume`` evenly spaced central axial slices per 3D subject volume,
    resizes to ``(size, size)``, normalises each slice to ``[0, 1]``, and saves a single
    ``(N, size, size)`` float32 tensor. Volumes are processed in sorted subject order so
    index-based train/test splitting in ``load_mri_datasets`` is strictly subject-disjoint.

    License: IXI dataset is released under CC BY-SA 3.0 (https://brain-development.org/ixi-dataset/).
    """
    contrast = contrast.upper()
    if contrast not in IXI_URLS:
        raise ValueError(f"Unsupported IXI contrast {contrast!r}; choose from {tuple(IXI_URLS)}.")
    if size < 16 or slices_per_volume < 1:
        raise ValueError("Require size >= 16 and slices_per_volume >= 1.")

    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    vol_tag = f"_v{max_volumes}" if max_volumes is not None else ""
    out_path = data_root / f"ixi_{contrast.lower()}_s{size}_spv{slices_per_volume}{vol_tag}.pt"
    if out_path.exists() and not rebuild:
        return out_path

    tar_path = data_root / f"IXI-{contrast}.tar"
    if not tar_path.exists():
        _download_with_progress(IXI_URLS[contrast], tar_path)

    slices: list[torch.Tensor] = []
    with tarfile.open(tar_path, "r") as tf:
        members = sorted(
            (m for m in tf.getmembers() if m.isfile() and m.name.endswith(".nii.gz")),
            key=lambda m: m.name,
        )
        if max_volumes is not None:
            members = members[:max_volumes]
        if not members:
            raise RuntimeError(f"No .nii.gz volumes found inside {tar_path}.")

        for member in tqdm(members, desc=f"Extracting IXI-{contrast} ({slices_per_volume} slices/vol)"):
            fh = tf.extractfile(member)
            if fh is None:
                continue
            vol = read_nifti_gz_bytes(fh.read())
            if vol.ndim > 3:
                vol = vol[..., 0]
            if vol.ndim != 3:
                continue
            # Select slice axis (typically Z = 2 where X == Y == 256, or smallest axis).
            slice_axis = int(np.argmin(vol.shape))
            vol = np.moveaxis(vol, slice_axis, -1)  # (H, W, Z)
            z = vol.shape[-1]
            lo = max(0, int(round(slice_range[0] * z)))
            hi = min(z - 1, int(round(slice_range[1] * z)))
            idxs = np.unique(np.linspace(lo, hi, num=min(slices_per_volume, max(1, hi - lo + 1))).round().astype(int))

            vol_t = torch.from_numpy(np.rot90(vol[:, :, idxs], k=1, axes=(0, 1)).copy())  # (H, W, K)
            vol_t = vol_t.permute(2, 0, 1).unsqueeze(1).clamp_min(0.0)  # (K, 1, H, W)
            if vol_t.shape[-2:] != (size, size):
                mode = "area" if (vol_t.shape[-2] >= size and vol_t.shape[-1] >= size) else "bilinear"
                kwargs = {"align_corners": False} if mode == "bilinear" else {}
                vol_t = F.interpolate(vol_t, size=(size, size), mode=mode, **kwargs)
            vol_t = vol_t.squeeze(1)  # (K, size, size)

            for s in vol_t:
                vmax = float(s.amax().item())
                if not math.isfinite(vmax) or vmax <= 1e-8:
                    continue
                slices.append((s / vmax).to(torch.float32))

    if len(slices) < 2:
        raise RuntimeError(f"Extracted too few valid slices ({len(slices)}) from {tar_path}.")
    tensor = torch.stack(slices, dim=0)
    tmp_out = out_path.with_suffix(".tmp")
    torch.save(tensor, tmp_out)
    tmp_out.replace(out_path)
    print(f"Saved {len(tensor)} IXI-{contrast} slices ({tuple(tensor.shape)}) to {out_path}")
    return out_path
