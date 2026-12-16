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
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Compare trained CRR, TV, and MP SPI models under ``forward_matrix``.

    Args:
        seed: Training operator seed (used to locate checkpoints when paths are omitted).
        forward_matrix: ``"scrambled_hadamard"``, ``"hadamard"``, or ``"gaussian"``.
        eval_seed: Seed used to build the evaluation sensing matrix (defaults to ``seed``).
            Passing ``eval_seed != seed`` with ``"scrambled_hadamard"`` or ``"gaussian"``
            evaluates zero-shot on a freshly drawn CS matrix.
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
        rel = (model.physics.A(recon) - f).norm() / f.norm().clamp_min(1e-12)
        rows[kind] = {
            "panels": tuple(t[0].detach().cpu() for t in (u, base, pred)),
            "error": (pred - u).abs()[0].detach().cpu(),
            "hallucination": raw_u[0].detach().cpu(),
            "null_component": null_u[0].detach().cpu(),
            "psnr": calculate_psnr(pred, u),
            "ssim": calculate_ssim(pred, u),
            "base_psnr": calculate_psnr(base.clamp(0, 1), u),
            "residual": rel.item(),
            "epoch": ckpt["epoch"],
        }

    err_max = max(max((r["error"].max().item() for r in rows.values()), default=0.0), 1e-12)
    fig, axes = plt.subplots(len(kinds), 6, figsize=(21, 3.6 * len(kinds)), squeeze=False, layout="constrained")
    titles = (
        "Ground truth u",
        "Selection S(f)",
        "G-DNSN reconstruction",
        "Absolute error |recon - u|",
        "Raw U_theta(S(f))",
        "Null-space (I - K†K) U_theta",
    )
    err_im = None
    for r_idx, kind in enumerate(kinds):
        res = rows.get(kind)
        row_net_lim = (
            max(
                res["hallucination"].abs().max().item(),
                res["null_component"].abs().max().item(),
                1e-12,
            )
            if res is not None else 1.0
        )
        row_net_im = None
        for c_idx, title in enumerate(titles):
            ax = axes[r_idx, c_idx]
            ax.set_title(title, fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
            if res is None:
                ax.set_frame_on(False)
                continue
            if c_idx == 3:
                err_im = ax.imshow(res["error"].squeeze(0).numpy(), cmap="inferno", vmin=0, vmax=err_max, interpolation="nearest")
            elif c_idx == 4:
                row_net_im = ax.imshow(res["hallucination"].squeeze(0).numpy(), cmap="RdBu_r", vmin=-row_net_lim, vmax=row_net_lim, interpolation="nearest")
            elif c_idx == 5:
                row_net_im = ax.imshow(res["null_component"].squeeze(0).numpy(), cmap="RdBu_r", vmin=-row_net_lim, vmax=row_net_lim, interpolation="nearest")
            else:
                ax.imshow(res["panels"][c_idx].clamp(0, 1).squeeze(0).numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[r_idx, 0].set_ylabel(
            f"{kind.upper()} (epoch {res['epoch']})" if res is not None else f"{kind.upper()} (not available)",
            fontsize=12, fontweight="bold",
        )
        if res is not None:
            axes[r_idx, 1].text(
                0.04, 0.04, f"PSNR {res['base_psnr']:.1f} dB",
                transform=axes[r_idx, 1].transAxes, ha="left", va="bottom",
                fontsize=10, fontweight="bold", color="white",
                bbox={"facecolor": "black", "alpha": 0.75, "edgecolor": "none", "pad": 4},
            )
            axes[r_idx, 2].text(
                0.04, 0.04, f"PSNR {res['psnr']:.1f} dB\nSSIM {res['ssim']:.2f}",
                transform=axes[r_idx, 2].transAxes, ha="left", va="bottom",
                fontsize=11, fontweight="bold", color="white",
                bbox={"facecolor": "black", "alpha": 0.75, "edgecolor": "none", "pad": 5},
            )
            if row_net_im is not None:
                fig.colorbar(row_net_im, ax=axes[r_idx, 5], label=f"{kind.upper()} U_theta", shrink=0.85)
            print(f"{kind.upper()}: base {res['base_psnr']:.2f} dB -> G-DNSN {res['psnr']:.2f} dB | SSIM {res['ssim']:.3f} | res {res['residual']:.2e}")

    op_labels = {
        "scrambled_hadamard": (
            f"Scrambled Hadamard (operator shift, seed={resolved_eval_seed})"
            if resolved_eval_seed != seed
            else f"Scrambled Hadamard (seed={seed})"
        ),
        "hadamard": "Unscrambled Hadamard (operator shift)",
        "gaussian": f"Gaussian CS matrix (operator shift, seed={resolved_eval_seed})",
    }
    img_name = (
        Path(image_path).name
        if image_path is not None
        else f"AFHQ test {sample_name or f'[{sample_index}]'}"
    )
    fig.suptitle(f"Single-Pixel Imaging ({int(round(100 * compression))}% compression) — {op_labels[forward_matrix]} — {img_name}", fontsize=13)
    if err_im is not None:
        fig.colorbar(err_im, ax=axes[:, 3].tolist(), label="Absolute error (intensity)", shrink=0.8)
    if save_path is not None:
        out_file = Path(save_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return rows
