r"""Reusable grayscale AFHQ-Cat downscaling & inpainting workflow helpers for notebooks.

Implements the noise-free Generalised Deep Null-Space Network (Section 3.1):
    Lambda_theta(f) = S(f) + T_theta(f) - S(K T_theta(f)),   K Lambda_theta(f) = f,
for S in {S_TV, S_MP, S_TGV, S_W}, supporting both regular-grid downscaling and
random-mask pixel inpainting (e.g. 90% missing pixels), plus zero-shot OOD
evaluation on 128x128 BSDS500 crops.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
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
from deep_nullspace.physics import DownscalingPhysics, InpaintingPhysics
from deep_nullspace.selection import SELECTORS, build_selector, selector_tag
from deep_nullspace.training import residual_loss, save_checkpoint


def scale_cached_triplet(
    u: torch.Tensor, f: torch.Tensor, base: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale uint8 caches to float32 in [0, 1] using one physical scale (never clamping base)."""
    scale = 255.0 if u.dtype == torch.uint8 else 1.0
    u_f = u.to(torch.float32) / scale
    if not torch.isfinite(u_f).all() or u_f.min() < 0 or u_f.max() > 1:
        raise ValueError("Expected uint8 images or floating-point images already in [0, 1].")
    return u_f, f.to(torch.float32) / scale, base.to(torch.float32) / scale


def selector_display_label(selector: str, wavelet: str = "db8", wavelet_levels: int = 3) -> str:
    if selector == "mp":
        return "Pseudoinverse"
    if selector == "tv":
        return "TV"
    if selector == "tgv":
        return "TGV"
    if selector == "wavelet":
        return f"Wavelet ({wavelet}, {wavelet_levels} levels)"
    raise ValueError(f"Unknown selector {selector!r}. Choose from {SELECTORS}.")


def problem_tag(problem: str = "downscaling", factor: int = 4, missing_fraction: float = 0.9) -> str:
    if problem == "downscaling":
        return f"x{factor}"
    if problem == "inpainting":
        return f"inpaint{int(round(100 * missing_fraction))}"
    raise ValueError("problem must be 'downscaling' or 'inpainting'.")


def physics_from_afhq_metadata(
    meta: Dict[str, Any], device: Union[str, torch.device] = "cpu"
) -> Union[DownscalingPhysics, InpaintingPhysics]:
    """Rebuild either DownscalingPhysics or InpaintingPhysics from cache/checkpoint metadata."""
    img_size = (meta["channels"], meta["size"], meta["size"])
    if meta.get("problem") == "inpainting":
        return InpaintingPhysics(
            img_size=img_size,
            missing_fraction=meta["missing_fraction"],
            seed=meta.get("mask_seed", 0),
            mask=meta["mask"],
            device=device,
        )
    return DownscalingPhysics(
        img_size=img_size, factor=meta["factor"], filter=meta["filter"], device=device,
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


def prepare_afhq_inpainting_data(
    root: Union[str, Path],
    cache_dir: Union[str, Path],
    selector: str = "tv",
    missing_fraction: float = 0.9,
    mask_seed: int = 0,
    wavelet: str = "db8",
    wavelet_levels: int = 3,
    max_iters: int = 500,
    tol: float = 1e-4,
    batch_size: int = 100,
    device: Union[str, torch.device] = "cpu",
    dataset: str = "afhq_cat",
) -> Dict[str, Path]:
    """Precompute and cache grayscale AFHQ (u, M u, S(M u)) triples for inpainting."""
    root, cache_dir = Path(root), Path(cache_dir)
    splits = _resolve_afhq_splits(root, dataset)
    physics = InpaintingPhysics((1, 128, 128), missing_fraction=missing_fraction, seed=mask_seed, device=device)
    sel_op = build_selector(
        physics, selector, wavelet=wavelet, wavelet_levels=wavelet_levels,
        max_iters=max_iters, tol_step=tol, method="auto",
    )
    ptag = problem_tag("inpainting", missing_fraction=missing_fraction)
    stag = "_tv" if selector == "tv" else selector_tag(selector, wavelet, wavelet_levels)
    paths: Dict[str, Path] = {}
    for split in ("train", "test"):
        img_paths = splits[split]
        u = load_centre_crops(img_paths, size=128, grayscale=True)
        print(f"[{dataset} {split} {ptag} {selector}] {len(img_paths)} images -> {tuple(u.shape)}")
        pairs = compute_selection_pairs(u, physics, sel_op, batch_size=batch_size)
        meta = {
            "dataset": dataset, "problem": "inpainting", "split": split,
            "names": [p.stem for p in img_paths], "size": 128, "channels": 1,
            "missing_fraction": float(missing_fraction), "mask_seed": int(mask_seed),
            "mask": physics.mask.cpu(), "selector": selector,
            "wavelet": wavelet, "wavelet_levels": wavelet_levels,
            "max_iters": max_iters, "tol": tol,
            "torch_version": str(torch.__version__),
        }
        out_path = cache_dir / f"{dataset}_{split}_s128_{ptag}{stag}.pt"
        save_selection_cache(out_path, pairs, meta)
        paths[split] = out_path
    return paths


def prepare_afhq_downscaling_data(
    root: Union[str, Path],
    cache_dir: Union[str, Path],
    factor: int = 4,
    selector: str = "tv",
    wavelet: str = "db8",
    wavelet_levels: int = 3,
    max_iters: int = 500,
    tol: float = 1e-4,
    batch_size: int = 100,
    device: Union[str, torch.device] = "cpu",
    dataset: str = "afhq",
) -> Dict[str, Path]:
    """Precompute and cache grayscale AFHQ (u, K u, S(K u)) triples for regular-grid downscaling."""
    root, cache_dir = Path(root), Path(cache_dir)
    splits = _resolve_afhq_splits(root, dataset)
    physics = DownscalingPhysics((1, 128, 128), factor=factor, filter=None, device=device)
    sel_op = build_selector(
        physics, selector, wavelet=wavelet, wavelet_levels=wavelet_levels,
        max_iters=max_iters, tol_step=tol, method="auto",
    )
    ptag = problem_tag("downscaling", factor=factor)
    stag = "_tv" if selector == "tv" else selector_tag(selector, wavelet, wavelet_levels)
    paths: Dict[str, Path] = {}
    for split in ("train", "test"):
        img_paths = splits[split]
        u = load_centre_crops(img_paths, size=128, grayscale=True)
        print(f"[{dataset} {split} {ptag} {selector}] {len(img_paths)} images -> {tuple(u.shape)}")
        pairs = compute_selection_pairs(u, physics, sel_op, batch_size=batch_size)
        meta = {
            "dataset": dataset, "problem": "downscaling", "split": split,
            "names": [p.stem for p in img_paths], "size": 128, "channels": 1,
            "factor": int(factor), "filter": None, "selector": selector,
            "wavelet": wavelet, "wavelet_levels": wavelet_levels,
            "max_iters": max_iters, "tol": tol,
            "torch_version": str(torch.__version__),
        }
        out_path = cache_dir / f"{dataset}_{split}_s128_{ptag}{stag}.pt"
        save_selection_cache(out_path, pairs, meta)
        paths[split] = out_path
    return paths


def load_afhq_datasets(
    root: Union[str, Path],
    cache_dir: Union[str, Path],
    factor: int = 4,
    selector: str = "tv",
    wavelet: str = "db8",
    wavelet_levels: int = 3,
    device: Union[str, torch.device] = "cpu",
    augment_train: bool = True,
    train_limit: Optional[int] = None,
    test_limit: Optional[int] = None,
    problem: str = "downscaling",
    missing_fraction: float = 0.9,
    mask_seed: int = 0,
    dataset: str = "afhq_cat",
) -> Tuple[SelectionPairDataset, SelectionPairDataset, Dict[str, Path]]:
    """Load (or build) and validate grayscale AFHQ caches for downscaling or inpainting."""
    root, cache_dir = Path(root), Path(cache_dir)
    if selector not in SELECTORS:
        raise ValueError(f"Choose selector from {SELECTORS}.")

    ptag = problem_tag(problem, factor=factor, missing_fraction=missing_fraction)
    stag = "_tv" if selector == "tv" else selector_tag(selector, wavelet, wavelet_levels)
    paths = {
        split: cache_dir / f"{dataset}_{split}_s128_{ptag}{stag}.pt"
        for split in ("train", "test")
    }
    if not all(p.is_file() for p in paths.values()):
        if problem == "inpainting":
            paths = prepare_afhq_inpainting_data(
                root, cache_dir, selector=selector, missing_fraction=missing_fraction,
                mask_seed=mask_seed, wavelet=wavelet, wavelet_levels=wavelet_levels,
                device=device, dataset=dataset,
            )
        elif dataset == "afhq":
            if factor not in (2, 4):
                raise ValueError("Choose factor=2 or factor=4.")
            paths = prepare_afhq_downscaling_data(
                root, cache_dir, factor=factor, selector=selector,
                wavelet=wavelet, wavelet_levels=wavelet_levels, device=device, dataset=dataset,
            )
        else:
            if factor not in (2, 4):
                raise ValueError("Choose factor=2 or factor=4.")
            subprocess.run(
                [
                    sys.executable, str(root / "scripts/prepare_selection_data.py"),
                    "--dataset", "afhq_cat", "--root", str(root / "data/AFHQ-Cat-128x128"),
                    "--factors", str(factor), "--selector", selector, "--grayscale",
                    "--wavelet", wavelet, "--wavelet-levels", str(wavelet_levels),
                    "--max-iters", "500", "--tol", "1e-4", "--device", str(device),
                    "--out", str(cache_dir),
                ],
                cwd=root, check=True,
            )

    train_set = SelectionPairDataset(paths["train"], augment=augment_train)
    test_set = SelectionPairDataset(paths["test"], augment=False)
    meta = train_set.metadata
    keys = ["size", "channels", "selector", "max_iters", "tol"]
    keys += ["missing_fraction", "mask_seed"] if problem == "inpainting" else ["factor", "filter"]
    if selector == "wavelet":
        keys += ["wavelet", "wavelet_levels", "wavelet_backend", "wavelet_mode"]
    for key in keys:
        if meta.get(key) != test_set.metadata.get(key):
            raise ValueError(f"Train/test caches disagree on {key}.")
    if problem == "inpainting" and not torch.equal(meta["mask"], test_set.metadata["mask"]):
        raise ValueError("Train/test inpainting masks differ.")

    for ds, limit in ((train_set, train_limit), (test_set, test_limit)):
        if limit is not None:
            if not 0 < limit <= len(ds):
                raise ValueError("Dataset limits must be positive and no larger than the split.")
            ds.indices = list(range(limit))
        ds.u, ds.f, ds.selection = scale_cached_triplet(ds.u, ds.f, ds.selection)

    return train_set, test_set, paths


def restore_downscaling_model(
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> Tuple[GeneralisedDNSN, Dict[str, Any]]:
    """Restore a trained downscaling or inpainting GeneralisedDNSN from a checkpoint."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    saved = ckpt["config"]
    meta = saved["cache_metadata"]
    physics = physics_from_afhq_metadata(meta, device=device)
    selector = selector_from_metadata(
        physics, meta,
        max_iters=saved.get("val_selector_iters", meta["max_iters"]),
        tol_step=saved.get("val_selector_tol", meta["tol"]),
        method="auto",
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
def evaluate_downscaling(
    model: GeneralisedDNSN,
    loader: DataLoader,
    loss: str = "mse",
    device: Optional[Union[str, torch.device]] = None,
    range_penalty: float = 0.0,
) -> Tuple[Dict[str, float], Tuple[torch.Tensor, ...]]:
    """Evaluate a downscaling/inpainting G-DNSN on a DataLoader of (u, f, S(f)) triples."""
    dev = next(model.network.parameters()).device if device is None else torch.device(device)
    model.eval()
    totals = dict(loss=0.0, psnr_gdnsn=0.0, ssim_gdnsn=0.0, psnr_selection=0.0, ssim_selection=0.0)
    count, max_res, preview = 0, 0.0, None
    for u, f, base in loader:
        u, f, base = (t.to(dev, non_blocking=True) for t in (u, f, base))
        recon = model(f, base=base)
        pred, sel = recon.clamp(0, 1), base.clamp(0, 1)
        n = len(u)
        totals["loss"] += n * residual_loss(model, u, base, loss=loss, range_penalty=range_penalty, f=f).item()
        totals["psnr_gdnsn"] += n * calculate_psnr(pred, u)
        totals["ssim_gdnsn"] += n * calculate_ssim(pred, u)
        totals["psnr_selection"] += n * calculate_psnr(sel, u)
        totals["ssim_selection"] += n * calculate_ssim(sel, u)
        rel = (model.physics.A(recon) - f).flatten(1).norm(dim=1) / f.flatten(1).norm(dim=1).clamp_min(1e-12)
        max_res = max(max_res, rel.max().item())
        count += n
        if preview is None:
            preview = tuple(t[:3].detach().cpu() for t in (u, f, base, recon))
    metrics = {k: v / max(count, 1) for k, v in totals.items()}
    metrics["max_rel_residual"] = max_res
    return metrics, preview


def _log_downscaling_tensorboard(
    writer: SummaryWriter,
    epoch: int,
    metrics: Dict[str, float],
    preview: Tuple[torch.Tensor, ...],
    loss: str,
    selector_label: str,
    tag_label: str,
) -> None:
    writer.add_scalars(f"loss/{loss}", {"test": metrics["loss"]}, epoch)
    for name, value in metrics.items():
        if name != "loss":
            writer.add_scalar(f"test/{name}", value, epoch)
    n = preview[0].shape[0]
    fig, axes = plt.subplots(n, 4, figsize=(12, 3 * n), squeeze=False)
    titles = (
        "Ground truth u",
        f"Measurement f ({preview[1].shape[-2]}×{preview[1].shape[-1]})",
        f"Selection {selector_label} S(f)",
        "G-DNSN reconstruction",
    )
    for row in range(n):
        for col, (tensor, title) in enumerate(zip(preview, titles)):
            axes[row, col].imshow(tensor[row].clamp(0, 1).squeeze(0).numpy(),
                                  cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].axis("off")
    fig.suptitle(f"AFHQ cats (grayscale) — {tag_label} — {selector_label} — epoch {epoch}")
    fig.tight_layout()
    writer.add_figure("test/first_three", fig, global_step=epoch, close=True)
    writer.flush()


def train_downscaling_model(
    model: GeneralisedDNSN,
    train_loader: DataLoader,
    test_loader: DataLoader,
    run_dir: Union[str, Path],
    config: Dict[str, Any],
    epochs: int = 50,
    lr: float = 3e-4,
    loss: str = "mse",
    grad_clip: Optional[float] = 1.0,
    cosine_lr: bool = True,
    min_lr: float = 1e-5,
    weight_decay: float = 1e-4,
    range_penalty: float = 0.0,
    log_tensorboard: bool = True,
) -> Dict[str, Any]:
    """Train a noise-free downscaling/inpainting G-DNSN, logging train/val losses, PSNR, SSIM, and checkpoints."""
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
    sel_label = selector_display_label(
        config["selector"],
        config.get("cache_metadata", {}).get("wavelet", "db8"),
        config.get("cache_metadata", {}).get("wavelet_levels", 3),
    )
    tag_label = problem_tag(
        config.get("problem", "downscaling"),
        factor=int(config.get("factor", 4)),
        missing_fraction=float(config.get("missing_fraction", 0.9)),
    )

    history, global_step, best_psnr = [], 0, float("-inf")
    start = time.perf_counter()

    def _print_epoch(epoch: int, m: Dict[str, float], train_loss: Optional[float] = None) -> None:
        tr = f"{train_loss:.4f}" if train_loss is not None else "   —  "
        print(
            f"epoch {epoch:3d} | train {tr} | val {m['loss']:.4f} | "
            f"PSNR {m['psnr_gdnsn']:.2f} (base {m['psnr_selection']:.2f}) | "
            f"SSIM {m['ssim_gdnsn']:.4f} | res {m['max_rel_residual']:.2e}"
        )

    try:
        metrics, preview = evaluate_downscaling(model, test_loader, loss=loss, device=device, range_penalty=range_penalty)
        if writer is not None:
            _log_downscaling_tensorboard(writer, 0, metrics, preview, loss, sel_label, tag_label)
        _print_epoch(0, metrics)
        history.append({"epoch": 0, **{f"test_{k}": v for k, v in metrics.items()}})

        for epoch in range(1, epochs + 1):
            model.train()
            total, count = 0.0, 0
            for u, f, base in train_loader:
                u, f, base = (t.to(device, non_blocking=True) for t in (u, f, base))
                optimizer.zero_grad(set_to_none=True)
                batch_loss = residual_loss(model, u, base, loss=loss, range_penalty=range_penalty, f=f)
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
            metrics, preview = evaluate_downscaling(model, test_loader, loss=loss, device=device, range_penalty=range_penalty)
            if writer is not None:
                _log_downscaling_tensorboard(writer, epoch, metrics, preview, loss, sel_label, tag_label)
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


def latest_afhq_checkpoint(
    runs_dir: Union[str, Path],
    selector: str,
    factor: int = 4,
    problem: str = "downscaling",
    missing_fraction: float = 0.9,
    dataset: str = "afhq_cat",
) -> Optional[Path]:
    ptag = problem_tag(problem, factor=factor, missing_fraction=missing_fraction)
    paths = list(Path(runs_dir).glob(f"{dataset}_{selector}_gray_{ptag}_*/best.pt"))
    return max(paths, key=lambda p: p.stat().st_mtime_ns) if paths else None


def _render_selector_grid(
    rows: Dict[str, Dict[str, Any]],
    paths: Dict[str, Optional[Path]],
    kinds: Sequence[str],
    meas_title: str,
    suptitle: str,
) -> plt.Figure:
    err_max = max(max((r["error"].max().item() for r in rows.values()), default=0.0), 1e-12)
    fig, axes = plt.subplots(len(kinds), 5, figsize=(18, 3.5 * len(kinds)), squeeze=False, layout="constrained")
    titles = ("Ground truth u", meas_title, "Selection S(f)", "G-DNSN reconstruction", "Absolute error |recon - u|")
    err_im = None
    for r_idx, kind in enumerate(kinds):
        res = rows.get(kind)
        for c_idx, title in enumerate(titles):
            ax = axes[r_idx, c_idx]
            ax.set_title(title, fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
            if res is None:
                ax.set_frame_on(False)
                continue
            if c_idx == 4:
                err_im = ax.imshow(res["error"].squeeze(0).numpy(), cmap="inferno", vmin=0, vmax=err_max, interpolation="nearest")
            else:
                ax.imshow(res["panels"][c_idx].clamp(0, 1).squeeze(0).numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[r_idx, 0].set_ylabel(
            f"{res['label']} (epoch {res['epoch']})" if res is not None else f"{kind.upper()} (not available)",
            fontsize=12, fontweight="bold",
        )
        if res is not None:
            axes[r_idx, 3].text(
                0.04, 0.04, f"PSNR {res['psnr']:.1f} dB\nSSIM {res['ssim']:.2f}",
                transform=axes[r_idx, 3].transAxes, ha="left", va="bottom",
                fontsize=11, fontweight="bold", color="white",
                bbox={"facecolor": "black", "alpha": 0.75, "edgecolor": "none", "pad": 5},
            )
            print(f"{kind.upper()}: {paths[kind]} | residual {res['residual']:.2e}")
    fig.suptitle(suptitle, fontsize=14)
    if err_im is not None:
        fig.colorbar(err_im, ax=axes[:, 4].tolist(), label="Absolute error (intensity)", shrink=0.8)
    plt.show()
    return fig


@torch.no_grad()
def plot_afhq_comparison(
    root: Union[str, Path],
    factor: int,
    device: Union[str, torch.device],
    tv_checkpoint: Optional[Union[str, Path]] = None,
    mp_checkpoint: Optional[Union[str, Path]] = None,
    tgv_checkpoint: Optional[Union[str, Path]] = None,
    problem: str = "downscaling",
    missing_fraction: float = 0.9,
    kinds: Sequence[str] = ("tv", "mp"),
    dataset: str = "afhq_cat",
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Optional[Path]]]:
    """Compare trained grayscale models (default: TV and MP) on the first AFHQ test image."""
    root = Path(root)
    explicit = {"tv": tv_checkpoint, "mp": mp_checkpoint, "tgv": tgv_checkpoint}
    paths = {
        k: Path(explicit[k]) if explicit.get(k) is not None
        else latest_afhq_checkpoint(root / "runs", k, factor=factor, problem=problem, missing_fraction=missing_fraction, dataset=dataset)
        for k in kinds
    }
    rows: Dict[str, Dict[str, Any]] = {}
    for kind, path in paths.items():
        if path is None:
            print(f"{kind.upper()}: no checkpoint yet; leaving this row blank")
            continue
        try:
            model, ckpt = restore_downscaling_model(path, device=device)
            saved = ckpt["config"]
            cache_path = Path(saved["test_cache"])
            if not cache_path.is_absolute():
                cache_path = root / cache_path
            cache = torch.load(cache_path, map_location="cpu", weights_only=True, mmap=True)
            cmeta = cache["metadata"]
            scaled = scale_cached_triplet(*(cache[k][:1] for k in ("u", "f", "selection")))
            u, f, base = (t.to(device, copy=True) for t in scaled)
            recon = model(f, base=base)
            pred = recon.clamp(0, 1)
            rel = (model.physics.A(recon) - f).norm() / f.norm().clamp_min(1e-12)
            rows[kind] = {
                "panels": tuple(t[0].detach().cpu() for t in (u, f, base, pred)),
                "error": (pred - u).abs()[0].detach().cpu(),
                "psnr": calculate_psnr(pred, u), "ssim": calculate_ssim(pred, u),
                "residual": rel.item(), "epoch": ckpt["epoch"],
                "label": selector_display_label(kind, cmeta.get("wavelet", "db8"), cmeta.get("wavelet_levels", 3)),
            }
        except FileNotFoundError as err:
            print(f"{kind.upper()}: missing checkpoint or cache ({err.filename}); leaving this row blank")

    ref = next(iter(rows.values()), None)
    for row in rows.values():
        for col in (0, 1):
            if not torch.equal(ref["panels"][col], row["panels"][col]):
                raise ValueError("Available caches must share the same ground truth and measurement.")

    ptag = problem_tag(problem, factor=factor, missing_fraction=missing_fraction)
    meas_title = (
        f"Measurement f ({int(round(100 * missing_fraction))}% missing)"
        if problem == "inpainting" else f"Measurement f ({128 // factor}×{128 // factor})"
    )
    _render_selector_grid(
        rows, paths, kinds, meas_title,
        f"In-distribution AFHQ test image (005000), {ptag}: {', '.join(k.upper() for k in kinds)}",
    )
    return rows, paths


@torch.no_grad()
def plot_afhq_ood_comparison(
    root: Union[str, Path],
    image_path: Union[str, Path],
    device: Union[str, torch.device],
    factor: int = 4,
    problem: str = "inpainting",
    missing_fraction: float = 0.9,
    mask_seed: Optional[int] = None,
    tv_checkpoint: Optional[Union[str, Path]] = None,
    mp_checkpoint: Optional[Union[str, Path]] = None,
    tgv_checkpoint: Optional[Union[str, Path]] = None,
    kinds: Sequence[str] = ("tv", "mp"),
    dataset: str = "afhq_cat",
) -> Dict[str, Dict[str, Any]]:
    """Zero-shot OOD comparison of AFHQ-trained models (default: TV and MP) on a 128x128 BSDS500 crop.

    If ``mask_seed`` is given for ``problem='inpainting'``, evaluates all models on a fresh
    random mask generated with that seed (unseen-mask OOD).
    """
    root = Path(root)
    image_path = Path(image_path)
    if not image_path.is_absolute():
        image_path = root / image_path
    u_cpu = load_centre_crops([image_path], size=128, grayscale=True)
    override_physics = (
        InpaintingPhysics((1, 128, 128), missing_fraction=missing_fraction, seed=mask_seed, device=device)
        if problem == "inpainting" and mask_seed is not None else None
    )

    explicit = {"tv": tv_checkpoint, "mp": mp_checkpoint, "tgv": tgv_checkpoint}
    paths = {
        k: Path(explicit[k]) if explicit.get(k) is not None
        else latest_afhq_checkpoint(root / "runs", k, factor=factor, problem=problem, missing_fraction=missing_fraction, dataset=dataset)
        for k in kinds
    }
    rows: Dict[str, Dict[str, Any]] = {}
    for kind, path in paths.items():
        if path is None:
            print(f"{kind.upper()}: no checkpoint yet; leaving this row blank")
            continue
        model, ckpt = restore_downscaling_model(path, device=device)
        if override_physics is not None:
            model.physics = override_physics
            model.selector.physics = override_physics
        u = u_cpu.to(device)
        f = model.physics.A(u)
        base = model.select(f)
        recon = model(f, base=base)
        pred = recon.clamp(0, 1)
        rel = (model.physics.A(recon) - f).norm() / f.norm().clamp_min(1e-12)
        rows[kind] = {
            "panels": tuple(t[0].detach().cpu() for t in (u, f, base, pred)),
            "error": (pred - u).abs()[0].detach().cpu(),
            "psnr": calculate_psnr(pred, u), "ssim": calculate_ssim(pred, u),
            "residual": rel.item(), "epoch": ckpt["epoch"],
            "label": selector_display_label(kind),
        }

    ptag = problem_tag(problem, factor=factor, missing_fraction=missing_fraction)
    seed_note = f", mask seed={mask_seed}" if override_physics is not None else ""
    meas_title = (
        f"Measurement f ({int(round(100 * missing_fraction))}% missing)"
        if problem == "inpainting" else f"Measurement f ({128 // factor}×{128 // factor})"
    )
    _render_selector_grid(
        rows, paths, kinds, meas_title,
        f"Out-of-distribution BSDS500 ({image_path.name}, 128×128 crop), {ptag}{seed_note}: {', '.join(k.upper() for k in kinds)}",
    )
    return rows
