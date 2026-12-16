r"""Single-Pixel Imaging (SPI) workflow helpers for scrambled & unscrambled Hadamard operators.

Trains Generalised Deep Null-Space Networks:
    Lambda_theta(f) = S(f) + (I - K^\dagger K) T_theta(f),   K Lambda_theta(f) = f,
with K = S_M P_row H_N P_col (scrambled Hadamard, underdetermined with M = (1 - compression) * N),
and evaluates operator-shift robustness when K is replaced by the unscrambled Hadamard
matrix itself (P_col = P_row = I).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.ticker import MaxNLocator
import torch
from torch.utils.data import DataLoader

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

from deep_nullspace.data import (
    SelectionPairDataset,
    compute_selection_pairs,
    download_afhq,
    load_centre_crops,
    save_selection_cache,
    selector_from_metadata,
    split_afhq_cat_images,
    split_afhq_images,
)
from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.metrics import calculate_psnr, calculate_ssim
from deep_nullspace.networks import UNet
from deep_nullspace.physics import SinglePixelPhysics
from deep_nullspace.selection import build_selector
from deep_nullspace.training import residual_loss, save_checkpoint


def spi_tag(compression: float = 0.9, scrambled: bool = True, seed: int = 0) -> str:
    pct = int(round(100 * compression))
    return f"spi{pct}_scr{seed}" if scrambled else f"spi{pct}_had"


def spi_physics_from_metadata(
    meta: Dict[str, Any], device: Union[str, torch.device] = "cpu"
) -> SinglePixelPhysics:
    """Rebuild SinglePixelPhysics with the exact saved permutations/rows."""
    return SinglePixelPhysics(
        img_size=(meta["channels"], meta["size"], meta["size"]),
        compression=meta["compression"],
        scrambled=meta["scrambled"],
        seed=meta["spi_seed"],
        col_perm=meta["col_perm"],
        row_idx=meta["row_idx"],
        device=device,
    )


def _resolve_afhq_splits(root: Path, dataset: str) -> Dict[str, list[Path]]:
    if dataset == "afhq_cat":
        return split_afhq_cat_images(root / "data/AFHQ-Cat-128x128")
    if dataset == "afhq":
        afhq_dir = root / "data/AFHQ-128x128"
        if not (afhq_dir / "metadata.json").is_file():
            download_afhq(root / "data", size=128)
        return split_afhq_images(afhq_dir)
    raise ValueError(f"Unsupported dataset {dataset!r}; choose 'afhq' (cat+dog+wild) or 'afhq_cat'.")


def prepare_spi_selection_data(
    root: Union[str, Path],
    cache_dir: Union[str, Path],
    selector: str = "tv",
    compression: float = 0.9,
    scrambled: bool = True,
    seed: int = 0,
    max_iters: int = 500,
    tol: float = 1e-4,
    batch_size: int = 100,
    device: Union[str, torch.device] = "cpu",
    dataset: str = "afhq_cat",
) -> Dict[str, Path]:
    """Precompute and cache grayscale AFHQ SPI triples (u, K u, S(K u))."""
    root, cache_dir = Path(root), Path(cache_dir)
    splits = _resolve_afhq_splits(root, dataset)
    physics = SinglePixelPhysics(
        (1, 128, 128), compression=compression, scrambled=scrambled, seed=seed, device=device,
    )
    sel_op = build_selector(physics, selector, max_iters=max_iters, tol_step=tol, method="projected")
    tag = spi_tag(compression=compression, scrambled=scrambled, seed=seed)
    paths: Dict[str, Path] = {}
    for split in ("train", "test"):
        img_paths = splits[split]
        u = load_centre_crops(img_paths, size=128, grayscale=True)
        print(f"[{dataset} {split} {tag} {selector}] {len(img_paths)} images -> M={physics.num_measurements}/{physics.num_pixels}")
        pairs = compute_selection_pairs(u, physics, sel_op, batch_size=batch_size)
        meta = {
            "dataset": dataset, "problem": "spi", "split": split,
            "names": [p.stem for p in img_paths], "size": 128, "channels": 1,
            "compression": float(compression), "num_measurements": physics.num_measurements,
            "scrambled": bool(scrambled), "spi_seed": int(seed),
            "col_perm": physics.col_perm.cpu(), "row_idx": physics.row_idx.cpu(),
            "selector": selector, "max_iters": max_iters, "tol": tol,
            "torch_version": str(torch.__version__),
        }
        out_path = cache_dir / f"{dataset}_{split}_s128_{tag}_{selector}.pt"
        save_selection_cache(out_path, pairs, meta)
        paths[split] = out_path
    return paths


def load_spi_datasets(
    root: Union[str, Path],
    cache_dir: Union[str, Path],
    selector: str = "tv",
    compression: float = 0.9,
    scrambled: bool = True,
    seed: int = 0,
    max_iters: int = 500,
    tol: float = 1e-4,
    batch_size: int = 100,
    device: Union[str, torch.device] = "cpu",
    train_limit: Optional[int] = None,
    test_limit: Optional[int] = None,
    dataset: str = "afhq_cat",
    rebuild: bool = False,
) -> Tuple[SelectionPairDataset, SelectionPairDataset, Dict[str, Path]]:
    """Load (or build) cached grayscale AFHQ SPI (u, f, S(f)) train/test datasets."""
    root, cache_dir = Path(root), Path(cache_dir)
    if selector not in ("crr", "tv", "mp"):
        raise ValueError("SPI supports selector='crr', 'tv', or 'mp'.")
    if selector == "crr":
        max_iters = min(max_iters, 150)
        batch_size = max(batch_size, 128)
    tag = spi_tag(compression=compression, scrambled=scrambled, seed=seed)
    paths = {
        split: cache_dir / f"{dataset}_{split}_s128_{tag}_{selector}.pt"
        for split in ("train", "test")
    }
    if rebuild or not all(p.is_file() for p in paths.values()):
        paths = prepare_spi_selection_data(
            root, cache_dir, selector=selector, compression=compression,
            scrambled=scrambled, seed=seed, max_iters=max_iters, tol=tol,
            batch_size=batch_size, device=device, dataset=dataset,
        )
    train_set = SelectionPairDataset(paths["train"], augment=False)
    test_set = SelectionPairDataset(paths["test"], augment=False)
    if not torch.equal(train_set.metadata["col_perm"], test_set.metadata["col_perm"]) or not torch.equal(
        train_set.metadata["row_idx"], test_set.metadata["row_idx"]
    ):
        raise ValueError("Train and test SPI operators differ.")
    for ds, limit in ((train_set, train_limit), (test_set, test_limit)):
        if limit is not None:
            ds.indices = list(range(limit))
    return train_set, test_set, paths


def restore_spi_model(
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> Tuple[GeneralisedDNSN, Dict[str, Any]]:
    """Restore a trained SPI GeneralisedDNSN from a checkpoint."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    saved = ckpt["config"]
    meta = saved["cache_metadata"]
    physics = spi_physics_from_metadata(meta, device=device)
    selector = selector_from_metadata(
        physics, meta, max_iters=meta["max_iters"], tol_step=meta["tol"], method="projected",
    )
    has_fft = any(k.startswith("fft_") for k in ckpt["network"])
    fft_all = "fft_down1.fuse.weight" in ckpt["network"]
    has_haar = "up1.up.0.weight" in ckpt["network"]
    network = UNet(
        meta["channels"], meta["channels"],
        base_channels=saved["base_channels"], use_fft=has_fft, use_haar=has_haar, fft_all_levels=fft_all,
    ).to(device)
    network.load_state_dict(ckpt["network"])
    return GeneralisedDNSN(physics, selector, network).eval(), ckpt


@torch.no_grad()
def evaluate_spi(
    model: GeneralisedDNSN,
    loader: DataLoader,
    loss: str = "mse",
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[Dict[str, float], Tuple[torch.Tensor, ...]]:
    """Evaluate an SPI G-DNSN on (u, f, S(f)) triples."""
    dev = next(model.network.parameters()).device if device is None else torch.device(device)
    model.eval()
    totals = dict(loss=0.0, psnr_gdnsn=0.0, ssim_gdnsn=0.0, psnr_selection=0.0, ssim_selection=0.0)
    count, max_res, preview = 0, 0.0, None
    for u, f, base in loader:
        u, f, base = (t.to(dev, non_blocking=True) for t in (u, f, base))
        recon = model(f, base=base)
        pred, sel = recon.clamp(0, 1), base.clamp(0, 1)
        n = len(u)
        totals["loss"] += n * residual_loss(model, u, base, loss=loss, f=f).item()
        totals["psnr_gdnsn"] += n * calculate_psnr(pred, u)
        totals["ssim_gdnsn"] += n * calculate_ssim(pred, u)
        totals["psnr_selection"] += n * calculate_psnr(sel, u)
        totals["ssim_selection"] += n * calculate_ssim(sel, u)
        rel = (model.physics.A(recon) - f).flatten(1).norm(dim=1) / f.flatten(1).norm(dim=1).clamp_min(1e-12)
        max_res = max(max_res, rel.max().item())
        count += n
        if preview is None:
            preview = tuple(t[:3].detach().cpu() for t in (u, base, recon))
    metrics = {k: v / max(count, 1) for k, v in totals.items()}
    metrics["max_rel_residual"] = max_res
    return metrics, preview


def train_spi_model(
    model: GeneralisedDNSN,
    train_loader: DataLoader,
    test_loader: DataLoader,
    run_dir: Union[str, Path],
    config: Dict[str, Any],
    epochs: int = 50,
    lr: float = 1e-4,
    loss: str = "l1_perceptual",
    grad_clip: Optional[float] = 1.0,
    cosine_lr: bool = True,
    min_lr: float = 1e-5,
    weight_decay: float = 1e-4,
    log_tensorboard: bool = True,
) -> Dict[str, Any]:
    """Train an SPI G-DNSN with AdamW + cosine LR, logging train/val losses and checkpoints."""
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
    sel_label = str(config["selector"]).upper()
    history, global_step, best_psnr = [], 0, float("-inf")
    start = time.perf_counter()

    def _print_epoch(epoch: int, m: Dict[str, float], train_loss: Optional[float] = None) -> None:
        tr = f"{train_loss:.4f}" if train_loss is not None else "   —  "
        print(
            f"epoch {epoch:3d} | train {tr} | val {m['loss']:.4f} | "
            f"PSNR {m['psnr_gdnsn']:.2f} (base {m['psnr_selection']:.2f}) | "
            f"SSIM {m['ssim_gdnsn']:.4f} | res {m['max_rel_residual']:.2e}"
        )

    def _log_tb(epoch: int, m: Dict[str, float], prev: Tuple[torch.Tensor, ...]) -> None:
        if writer is None:
            return
        writer.add_scalars(f"loss/{loss}", {"test": m["loss"]}, epoch)
        for name, val in m.items():
            if name != "loss":
                writer.add_scalar(f"test/{name}", val, epoch)
        n = prev[0].shape[0]
        fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
        for r in range(n):
            for c_i, (t, title) in enumerate(zip(prev, ("Ground truth u", f"{sel_label} S(f)", "G-DNSN"))):
                axes[r, c_i].imshow(t[r].clamp(0, 1).squeeze(0).numpy(), cmap="gray", vmin=0, vmax=1)
                axes[r, c_i].set_title(title, fontsize=10)
                axes[r, c_i].axis("off")
        fig.tight_layout()
        writer.add_figure("test/first_three", fig, global_step=epoch, close=True)
        writer.flush()

    try:
        metrics, preview = evaluate_spi(model, test_loader, loss=loss, device=device)
        _log_tb(0, metrics, preview)
        _print_epoch(0, metrics)
        history.append({"epoch": 0, **{f"test_{k}": v for k, v in metrics.items()}})

        for epoch in range(1, epochs + 1):
            model.train()
            total, count = 0.0, 0
            for u, f, base in train_loader:
                u, f, base = (t.to(device, non_blocking=True) for t in (u, f, base))
                optimizer.zero_grad(set_to_none=True)
                batch_loss = residual_loss(model, u, base, loss=loss, f=f)
                batch_loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.network.parameters(), grad_clip)
                optimizer.step()
                global_step += 1
                total += batch_loss.item() * len(u)
                count += len(u)
                if writer is not None:
                    writer.add_scalar(f"train/{loss}_step", batch_loss.item(), global_step)

            train_loss = total / max(count, 1)
            current_lr = optimizer.param_groups[0]["lr"]
            if scheduler is not None:
                scheduler.step()
            if writer is not None:
                writer.add_scalars(f"loss/{loss}", {"train": train_loss}, epoch)
                writer.add_scalar("train/lr", current_lr, epoch)
            metrics, preview = evaluate_spi(model, test_loader, loss=loss, device=device)
            _log_tb(epoch, metrics, preview)
            _print_epoch(epoch, metrics, train_loss=train_loss)
            record = {"epoch": epoch, "train_loss": train_loss, "lr": current_lr,
                      **{f"test_{k}": v for k, v in metrics.items()}}
            history.append(record)
            save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, record, config)
            if metrics["psnr_gdnsn"] > best_psnr:
                best_psnr = metrics["psnr_gdnsn"]
                save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, record, config)
            (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    finally:
        if writer is not None:
            writer.close()

    print(f"Finished in {(time.perf_counter() - start) / 60:.1f} minutes: {run_dir}")
    return {"run_dir": run_dir, "best_psnr": best_psnr, "history": history}


def latest_spi_checkpoint(
    runs_dir: Union[str, Path],
    selector: str,
    compression: float = 0.9,
    scrambled: bool = True,
    seed: int = 0,
    dataset: str = "afhq_cat",
) -> Optional[Path]:
    tag = spi_tag(compression=compression, scrambled=scrambled, seed=seed)
    paths = list(Path(runs_dir).glob(f"{dataset}_{selector}_gray_{tag}_*/last.pt"))
    return max(paths, key=lambda p: p.stat().st_mtime_ns) if paths else None


@torch.no_grad()
def plot_spi_comparison(
    root: Union[str, Path],
    compression: float,
    device: Union[str, torch.device],
    seed: int = 0,
    crr_checkpoint: Optional[Union[str, Path]] = None,
    tv_checkpoint: Optional[Union[str, Path]] = None,
    mp_checkpoint: Optional[Union[str, Path]] = None,
    forward_matrix: str = "scrambled_hadamard",
    eval_seed: Optional[int] = None,
    image_path: Optional[Union[str, Path]] = None,
    dataset: str = "afhq_cat",
    kinds: Sequence[str] = ("crr", "tv", "mp"),
    sample_index: int = 0,
    save_pdf: bool = False,
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
    show: bool = True,
    grayscale: bool = True,
    show_title: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Compare trained CRR, TV, and MP SPI models under ``forward_matrix``.

    Args:
        seed: Training operator seed (used to locate checkpoints when paths are omitted).
        forward_matrix: ``"scrambled_hadamard"``, ``"hadamard"``, or ``"gaussian"``.
        eval_seed: Seed used to build the evaluation sensing matrix (defaults to ``seed``).
            Passing ``eval_seed != seed`` with ``"scrambled_hadamard"`` or ``"gaussian"``
            evaluates zero-shot on a freshly drawn CS matrix.
        save_pdf: If ``True`` (and ``save_path`` is ``None``), save a vector PDF into
            ``<root>/figures/`` using a descriptive filename.
        save_path: Optional explicit output path (e.g. ``.pdf`` or ``.png``) to save the figure.
        dpi: Resolution used when saving raster figures.
        show: Whether to display the figure with ``plt.show()``.
    """
    if forward_matrix not in SinglePixelPhysics.MATRICES:
        raise ValueError(f"forward_matrix must be one of {SinglePixelPhysics.MATRICES}.")
    resolved_eval_seed = seed if eval_seed is None else int(eval_seed)
    root = Path(root)
    explicit = {"crr": crr_checkpoint, "tv": tv_checkpoint, "mp": mp_checkpoint}
    paths = {
        k: Path(explicit[k]) if explicit.get(k) is not None
        else latest_spi_checkpoint(root / "runs", k, compression=compression, scrambled=True, seed=seed, dataset=dataset)
        for k in kinds
    }
    is_operator_shift = (forward_matrix != "scrambled_hadamard") or (resolved_eval_seed != seed)
    override_phys = (
        SinglePixelPhysics(
            (1, 128, 128), compression=compression, forward_matrix=forward_matrix,
            seed=resolved_eval_seed, device=device,
        )
        if is_operator_shift else None
    )
    custom_u = None
    if image_path is not None:
        p = Path(image_path)
        if not p.is_absolute():
            p = root / p
        custom_u = load_centre_crops([p], size=128, grayscale=True)

    rows: Dict[str, Dict[str, Any]] = {}
    sample_name: Optional[str] = None
    for kind, path in paths.items():
        if path is None:
            print(f"{kind.upper()}: no checkpoint yet; leaving this row blank")
            continue
        model, ckpt = restore_spi_model(path, device=device)
        if override_phys is not None:
            model.physics = override_phys
            model.selector.physics = override_phys

        if custom_u is not None:
            u = custom_u.to(device)
            f = model.physics.A(u)
            base = model.select(f)
        else:
            cache_path = Path(ckpt["config"]["test_cache"])
            if not cache_path.is_absolute():
                cache_path = root / cache_path
            cache = torch.load(cache_path, map_location="cpu", weights_only=True, mmap=True)
            u = cache["u"][sample_index:sample_index + 1].to(device, copy=True)
            names = cache.get("metadata", {}).get("names")
            if names and sample_index < len(names):
                sample_name = str(names[sample_index])
            if override_phys is not None:
                f = model.physics.A(u)
                base = model.select(f)
            else:
                f = cache["f"][sample_index:sample_index + 1].to(device, copy=True)
                base = cache["selection"][sample_index:sample_index + 1].to(device, copy=True)

        raw_u = model.hallucinate(base)
        null_u = model.null_space_component(raw_u) if model.subtract_selection else raw_u
        recon = base + null_u
        pred = recon.clamp(0, 1)
        sel_clamped = base.clamp(0, 1)
        rel = (model.physics.A(recon) - f).norm() / f.norm().clamp_min(1e-12)
        rows[kind] = {
            "panels": tuple(t[0].detach().cpu() for t in (u, base, pred)),
            "error": (pred - u).abs()[0].detach().cpu(),
            "hallucination": raw_u[0].detach().cpu(),
            "null_component": null_u[0].detach().cpu(),
            "psnr": calculate_psnr(pred, u),
            "ssim": calculate_ssim(pred, u),
            "base_psnr": calculate_psnr(sel_clamped, u),
            "base_ssim": calculate_ssim(sel_clamped, u),
            "residual": rel.item(),
            "epoch": ckpt["epoch"],
        }

    err_max = max(max((r["error"].max().item() for r in rows.values()), default=0.0), 1e-12)
    net_lim = max(max((r["hallucination"].abs().max().item() for r in rows.values()), default=0.0), 1e-12)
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
    titles = (
        r"Selection $S(f)$",
        r"G-DNSN $\Lambda_\theta(f)$",
        r"Ground truth $u^\dagger$",
        r"Absolute error $|\Lambda_\theta(f) - u^\dagger|$",
        r"Network output $U_\theta(S(f))$",
    )
    # res["panels"] stores (u, base, pred); map display columns 0, 1, 2 -> (base, pred, u)
    panel_idx = (1, 2, 0)
    rc = {
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
    }
    badge_kw = {
        "ha": "left",
        "va": "bottom",
        "fontsize": 11.2,
        "fontweight": "bold",
        "color": "white",
        "linespacing": 1.22,
        "bbox": {
            "boxstyle": "round,pad=0.30",
            "facecolor": (0.0, 0.0, 0.0, 0.78),
            "edgecolor": "none",
        },
    }

    with plt.rc_context(rc):
        n_rows, n_cols = len(kinds), 5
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
                if c_idx == 3:
                    col_ims[c_idx] = ax.imshow(
                        res["error"].squeeze(0).numpy(),
                        cmap=err_cmap, vmin=0, vmax=err_max, interpolation="nearest",
                    )
                elif c_idx == 4:
                    col_ims[c_idx] = ax.imshow(
                        res["hallucination"].squeeze(0).numpy(),
                        cmap=net_cmap, norm=net_norm, interpolation="nearest",
                    )
                else:
                    col_ims[c_idx] = ax.imshow(
                        res["panels"][panel_idx[c_idx]].clamp(0, 1).squeeze(0).numpy(),
                        cmap="gray", vmin=0, vmax=1, interpolation="nearest",
                    )

            axes[r_idx, 0].set_ylabel(
                kind.upper() if res is not None else f"{kind.upper()}\n(N/A)",
                fontsize=14.5, fontweight="bold", labelpad=10,
            )

            if res is not None:
                axes[r_idx, 0].text(
                    0.04, 0.04,
                    f"PSNR {res['base_psnr']:.2f}\nSSIM {res['base_ssim']:.3f}",
                    transform=axes[r_idx, 0].transAxes,
                    **badge_kw,
                )
                axes[r_idx, 1].text(
                    0.04, 0.04,
                    f"PSNR {res['psnr']:.2f}\nSSIM {res['ssim']:.3f}",
                    transform=axes[r_idx, 1].transAxes,
                    **badge_kw,
                )
                print(
                    f"{kind.upper()}: base {res['base_psnr']:.2f} dB / {res['base_ssim']:.3f} -> "
                    f"G-DNSN {res['psnr']:.2f} dB / {res['ssim']:.3f} | res {res['residual']:.2e}"
                )

        # Shared horizontal colorbars below all 5 columns (slightly inset so edge ticks never touch)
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
            if c_idx < 3:
                cbar.set_ticks([0.0, 0.5, 1.0])
                cbar.ax.set_xticklabels(["0", "0.5", "1"])
            elif c_idx == 3:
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

        op_labels = {
            "scrambled_hadamard": (
                "Scrambled Hadamard (shift)" if resolved_eval_seed != seed else "Scrambled Hadamard"
            ),
            "hadamard": "Unscrambled Hadamard",
            "gaussian": "Gaussian CS",
        }
        pct = int(round(100 * compression))
        img_suffix = f" · {Path(image_path).stem}" if image_path is not None else ""
        if show_title:
            fig.suptitle(
                f"SPI ({pct}%) — {op_labels[forward_matrix]}{img_suffix}",
                fontsize=14,
                fontweight="bold",
                y=1.0 - 0.18 / fig_h,
            )

        out_path: Optional[Path] = None
        if save_path is not None:
            out_path = Path(save_path)
            if not out_path.is_absolute():
                out_path = root / out_path
        elif save_pdf:
            parts = [f"spi{pct}", forward_matrix]
            if is_operator_shift and forward_matrix != "hadamard":
                parts.append(f"seed{resolved_eval_seed}")
            if image_path is not None:
                parts.append(Path(image_path).stem)
            out_path = root / "figures" / ("_".join(parts) + ".pdf")

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
            print(f"Saved figure: {out_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)
    return rows


@torch.no_grad()
def plot_spi_feasible_selections(
    root: Union[str, Path],
    compression: float,
    device: Union[str, torch.device],
    seed: int = 0,
    dataset: str = "afhq_cat",
    sample_index: int = 0,
    image_path: Optional[Union[str, Path]] = None,
    forward_matrix: str = "scrambled_hadamard",
    save_pdf: bool = False,
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
    show: bool = True,
    show_title: bool = True,
) -> Dict[str, Any]:
    """Plot a single-row publication figure of S_MP(f), S_TV(f), and their null-space residuals in N(K).

    Shows 5 panels in one row:
        [u | S_MP(f) | u - S_MP(f) in N(K) | S_TV(f) | u - S_TV(f) in N(K)]
    with both null-space residuals displayed on a shared symmetric diverging scale.
    """
    root = Path(root)
    tag = spi_tag(compression=compression, scrambled=(forward_matrix == "scrambled_hadamard"), seed=seed)
    cache_dir = root / f"data_cache/{dataset}_spi"
    mp_cache_path = cache_dir / f"{dataset}_test_s128_{tag}_mp.pt"
    tv_cache_path = cache_dir / f"{dataset}_test_s128_{tag}_tv.pt"

    use_cache = (
        image_path is None
        and forward_matrix == "scrambled_hadamard"
        and mp_cache_path.is_file()
        and tv_cache_path.is_file()
    )
    if use_cache:
        c_mp = torch.load(mp_cache_path, map_location="cpu", weights_only=True, mmap=True)
        c_tv = torch.load(tv_cache_path, map_location="cpu", weights_only=True, mmap=True)
        u = c_mp["u"][sample_index:sample_index + 1].to(device, copy=True)
        f = c_mp["f"][sample_index:sample_index + 1].to(device, copy=True)
        s_mp = c_mp["selection"][sample_index:sample_index + 1].to(device, copy=True)
        s_tv = c_tv["selection"][sample_index:sample_index + 1].to(device, copy=True)
        physics = spi_physics_from_metadata(c_mp["metadata"], device=device)
    else:
        physics = SinglePixelPhysics(
            (1, 128, 128), compression=compression, forward_matrix=forward_matrix,
            seed=seed, device=device,
        )
        if image_path is not None:
            p = Path(image_path)
            if not p.is_absolute():
                p = root / p
            u = load_centre_crops([p], size=128, grayscale=True).to(device)
        else:
            splits = _resolve_afhq_splits(root, dataset)
            u = load_centre_crops([splits["test"][sample_index]], size=128, grayscale=True).to(device)
        f = physics.A(u)
        s_mp = build_selector(physics, "mp")(f)
        s_tv = build_selector(physics, "tv", max_iters=500, tol_step=1e-4, method="projected")(f)

    r_mp = u - s_mp
    r_tv = u - s_tv
    f_norm = f.norm().clamp_min(1e-12)
    stats = {}
    for key, sel, res in (("mp", s_mp, r_mp), ("tv", s_tv, r_tv)):
        sel_c = sel.clamp(0, 1)
        stats[key] = {
            "psnr": calculate_psnr(sel_c, u),
            "ssim": calculate_ssim(sel_c, u),
            "res_l2": res.norm().item(),
            "dc_rel": ((physics.A(sel) - f).norm() / f_norm).item(),
            "null_rel": (physics.A(res).norm() / f_norm).item(),
        }
        print(
            f"{key.upper()}: PSNR {stats[key]['psnr']:.2f} | SSIM {stats[key]['ssim']:.3f} | "
            f"||u - S(f)||_2 = {stats[key]['res_l2']:.2f} | ||K(u - S(f))||/||f|| = {stats[key]['null_rel']:.2e}"
        )

    u_np = u[0, 0].clamp(0, 1).detach().cpu().numpy()
    s_mp_np = s_mp[0, 0].clamp(0, 1).detach().cpu().numpy()
    s_tv_np = s_tv[0, 0].clamp(0, 1).detach().cpu().numpy()
    r_mp_t = r_mp[0, 0].detach().cpu()
    r_tv_t = r_tv[0, 0].detach().cpu()
    v_lim = max(
        r_mp_t.abs().quantile(0.995).item(),
        r_tv_t.abs().quantile(0.995).item(),
        1e-12,
    )

    titles = (
        r"Ground truth $u$",
        r"MP selection $S_{\mathrm{MP}}(f)$",
        r"Residual $u - S_{\mathrm{MP}}(f) \in \mathcal{N}(K)$",
        r"TV selection $S_{\mathrm{TV}}(f)$",
        r"Residual $u - S_{\mathrm{TV}}(f) \in \mathcal{N}(K)$",
    )
    rc = {
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
    }
    badge_kw = {
        "ha": "left",
        "va": "bottom",
        "fontsize": 8.6,
        "fontweight": "bold",
        "color": "white",
        "linespacing": 1.25,
        "bbox": {
            "boxstyle": "round,pad=0.28",
            "facecolor": (0.0, 0.0, 0.0, 0.72),
            "edgecolor": "none",
        },
    }

    pct = int(round(100 * compression))
    with plt.rc_context(rc):
        fig, axes = plt.subplots(
            1, 5,
            figsize=(14.0, 3.05 if show_title else 2.75),
            squeeze=True,
            facecolor="white",
        )
        fig.subplots_adjust(
            left=0.015,
            right=0.925,
            top=0.79 if show_title else 0.87,
            bottom=0.03,
            wspace=0.055,
        )

        axes[0].imshow(u_np, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[1].imshow(s_mp_np, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[2].imshow(r_mp_t.numpy(), cmap="RdBu_r", vmin=-v_lim, vmax=v_lim, interpolation="nearest")
        axes[3].imshow(s_tv_np, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        res_im = axes[4].imshow(r_tv_t.numpy(), cmap="RdBu_r", vmin=-v_lim, vmax=v_lim, interpolation="nearest")

        for ax, title in zip(axes, titles):
            ax.set_title(title, fontsize=10.5, pad=7)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")

        axes[1].text(
            0.04, 0.04,
            f"PSNR {stats['mp']['psnr']:.2f}\nSSIM {stats['mp']['ssim']:.3f}",
            transform=axes[1].transAxes, **badge_kw,
        )
        axes[2].text(
            0.04, 0.04,
            rf"$\|r\|_2 = {stats['mp']['res_l2']:.2f}$",
            transform=axes[2].transAxes, **badge_kw,
        )
        axes[3].text(
            0.04, 0.04,
            f"PSNR {stats['tv']['psnr']:.2f}\nSSIM {stats['tv']['ssim']:.3f}",
            transform=axes[3].transAxes, **badge_kw,
        )
        axes[4].text(
            0.04, 0.04,
            rf"$\|r\|_2 = {stats['tv']['res_l2']:.2f}$",
            transform=axes[4].transAxes, **badge_kw,
        )

        # Shared height-matched colorbar for both null-space residual panels
        fig.canvas.draw()
        pos = axes[4].get_position()
        cax = fig.add_axes([pos.x1 + 0.008, pos.y0, 0.011, pos.height])
        cbar = fig.colorbar(res_im, cax=cax)
        cbar.locator = MaxNLocator(nbins=3, symmetric=True)
        cbar.update_ticks()
        cbar.ax.tick_params(labelsize=8.2, length=2.5, width=0.6, pad=2)
        cbar.outline.set_linewidth(0.6)
        cbar.outline.set_edgecolor("#444444")

        if show_title:
            fig.suptitle(
                rf"SPI ({pct}%) — Feasible Selections and Null-Space Residuals in $\mathcal{{N}}(K)$",
                fontsize=12.5, fontweight="bold", y=0.955,
            )

        out_path: Optional[Path] = None
        if save_path is not None:
            out_path = Path(save_path)
            if not out_path.is_absolute():
                out_path = root / out_path
        elif save_pdf:
            img_part = f"_{Path(image_path).stem}" if image_path is not None else ""
            out_path = root / "figures" / f"spi{pct}_feasible_selections_residuals{img_part}.pdf"

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
            print(f"Saved figure: {out_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    return stats
