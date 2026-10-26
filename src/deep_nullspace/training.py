r"""Residual training and validation of the generalised DNSN.

The hallucination network is trained on the residual target (residual
learning strategy):

    min_theta 1/N sum_i || T_theta(f_i) - (u_i - S(K u_i)) ||^2,

with T_theta(f) = U_theta(S(f)) and S(f) taken from the cache. The second
selection S(K T_theta(f)) is not part of the training objective; it is only
evaluated for validation and inference.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Union
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.metrics import calculate_psnr, calculate_relative_residual

LOSSES = ("mse", "l1")


def residual_loss(
    model: GeneralisedDNSN,
    u: torch.Tensor,
    base: torch.Tensor,
    loss: str = "mse",
) -> torch.Tensor:
    """Residual loss || T_theta(f) - (u - S(f)) || for a batch with cached S(f)."""
    prediction = model.hallucinate(base)
    target = u - base
    if loss == "mse":
        return F.mse_loss(prediction, target)
    if loss == "l1":
        return F.l1_loss(prediction, target)
    raise ValueError(f"Unknown loss '{loss}'. Choose from {LOSSES}.")


def train_epoch(
    model: GeneralisedDNSN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss: str = "mse",
    grad_clip: Optional[float] = 1.0,
) -> float:
    """One pass over ``loader``; returns the mean training loss."""
    device = next(model.network.parameters()).device
    model.network.train()
    total, count = 0.0, 0
    for u, _, base in loader:
        u, base = u.to(device), base.to(device)
        value = residual_loss(model, u, base, loss)
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.network.parameters(), grad_clip)
        optimizer.step()
        total += value.item() * u.shape[0]
        count += u.shape[0]
    return total / max(count, 1)


@torch.no_grad()
def evaluate(
    model: GeneralisedDNSN,
    loader: DataLoader,
    loss: str = "mse",
) -> Dict[str, float]:
    """Validation metrics, averaged per image.

    Returns:
        Dict with the residual loss, PSNR of the selection S(f), of the direct
        residual reconstruction S(f) + T(f), of the G-DNSN output Lambda(f),
        and the maximal relative residual ||K Lambda(f) - f|| / ||f||.
    """
    device = next(model.network.parameters()).device
    model.network.eval()
    sums = {"loss": 0.0, "psnr_selection": 0.0, "psnr_direct": 0.0, "psnr_gdnsn": 0.0}
    max_residual, count = 0.0, 0
    for u, f, base in loader:
        u, f, base = u.to(device), f.to(device), base.to(device)
        t = model.hallucinate(base)
        out = base + model.null_space_component(t)
        sums["loss"] += residual_loss(model, u, base, loss).item() * u.shape[0]
        for i in range(u.shape[0]):
            ui = u[i:i + 1]
            sums["psnr_selection"] += calculate_psnr(base[i:i + 1].clamp(0, 1), ui)
            sums["psnr_direct"] += calculate_psnr((base[i:i + 1] + t[i:i + 1]).clamp(0, 1), ui)
            sums["psnr_gdnsn"] += calculate_psnr(out[i:i + 1].clamp(0, 1), ui)
            max_residual = max(max_residual, calculate_relative_residual(
                model.physics.A(out[i:i + 1]), f[i:i + 1]))
        count += u.shape[0]
    metrics = {k: v / max(count, 1) for k, v in sums.items()}
    metrics["max_rel_residual"] = max_residual
    return metrics


def save_checkpoint(
    path: Union[str, Path],
    model: GeneralisedDNSN,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    config: Dict[str, Any],
) -> None:
    """Atomically write network weights, optimiser state, metrics and run config."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "network": model.network.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "config": config,
    }, tmp)
    tmp.replace(path)


def load_checkpoint(path: Union[str, Path], model: GeneralisedDNSN,
                    map_location: Union[str, torch.device] = "cpu") -> Dict[str, Any]:
    """Load network weights into ``model``; returns the full checkpoint dict."""
    checkpoint = torch.load(Path(path), map_location=map_location)
    model.network.load_state_dict(checkpoint["network"])
    return checkpoint


def fit(
    model: GeneralisedDNSN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    run_dir: Union[str, Path],
    config: Dict[str, Any],
    epochs: int = 100,
    lr: float = 1e-4,
    loss: str = "mse",
    grad_clip: Optional[float] = 1.0,
    val_every: int = 1,
    patience: Optional[int] = 15,
    log=print,
) -> Dict[str, Any]:
    """Train with Adam + cosine schedule, keep the best G-DNSN validation PSNR.

    Writes ``best.pt`` and ``last.pt`` to ``run_dir`` and returns a summary.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.network.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    history = []
    best_psnr, best_epoch = float("-inf"), 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, loss, grad_clip)
        scheduler.step()
        record = {"epoch": epoch, "train_loss": train_loss, "lr": scheduler.get_last_lr()[0]}

        if epoch % val_every == 0 or epoch == epochs:
            metrics = evaluate(model, val_loader, loss)
            record.update({f"val_{k}": v for k, v in metrics.items()})
            improved = metrics["psnr_gdnsn"] > best_psnr
            if improved:
                best_psnr, best_epoch = metrics["psnr_gdnsn"], epoch
                save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, metrics, config)
            log(f"epoch {epoch:3d} | train {train_loss:.3e} | val {metrics['loss']:.3e} "
                f"| PSNR S {metrics['psnr_selection']:.2f} direct {metrics['psnr_direct']:.2f} "
                f"G-DNSN {metrics['psnr_gdnsn']:.2f}{' *' if improved else ''} "
                f"| res {metrics['max_rel_residual']:.1e} | {time.perf_counter() - start:6.0f}s")
        history.append(record)
        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, history[-1], config)

        if patience is not None and epoch - best_epoch >= patience:
            log(f"Early stopping: no G-DNSN PSNR improvement for {patience} epochs.")
            break

    return {"best_epoch": best_epoch, "best_val_psnr_gdnsn": best_psnr,
            "epochs_run": len(history), "history": history,
            "wall_time": time.perf_counter() - start}
