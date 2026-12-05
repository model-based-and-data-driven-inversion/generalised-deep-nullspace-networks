r"""Residual training and validation of the generalised DNSN.

The hallucination network is trained on the residual target (residual
learning strategy):

    min_theta 1/N sum_i || T_theta(f_i) - (u_i - S(K u_i)) ||^2,

with T_theta(f) = U_theta(S(f)) and S(f) taken from the cache. The second
selection S(K T_theta(f)) is not part of the training objective; it is only
evaluated for validation and inference.

MSE (the default), L1 and Huber compare residuals. SSIM compares the direct
reconstruction S(f) + T_theta(f) with u, assuming images scaled to [0, 1].
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import deepinv as dinv

from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.metrics import calculate_psnr, calculate_relative_residual

LOSSES = ("mse", "l1", "huber", "ssim", "l1_ssim", "hf_l1_ssim", "l1_perceptual")

_VGG_CACHE: Dict[Tuple[str, torch.dtype], torch.nn.Module] = {}


class _VGGPerceptualLoss(torch.nn.Module):
    """Frozen multi-scale VGG16 (relu1_2, relu2_2, relu3_3) L1 perceptual loss."""

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        feats = vgg16(weights=VGG16_Weights.DEFAULT).features.eval()
        self.slices = torch.nn.ModuleList([feats[:4], feats[4:9], feats[9:16]])
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def _to_rgb(x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        if c == 1:
            return x.repeat(1, 3, 1, 1)
        if c == 2:
            mag = (x.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
            return mag.repeat(1, 3, 1, 1)
        return x[:, :3]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = (self._to_rgb(pred) - self.mean) / self.std
        y = (self._to_rgb(target) - self.mean) / self.std
        total = pred.new_tensor(0.0)
        for s in self.slices:
            x, y = s(x), s(y)
            total = total + F.l1_loss(x, y)
        return total / len(self.slices)


def _get_vgg_perceptual(device: torch.device, dtype: torch.dtype) -> _VGGPerceptualLoss:
    key = (str(device), dtype)
    module = _VGG_CACHE.get(key)
    if module is None:
        module = _VGGPerceptualLoss().to(device=device, dtype=dtype)
        _VGG_CACHE[key] = module
    return module


def _high_freq_l1_ssim_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    base: torch.Tensor,
    u: torch.Tensor,
) -> torch.Tensor:
    """L1 + 0.5 * spatial-gradient L1 + 0.5 * frequency-weighted FFT L1 + 0.2 * (1 - SSIM)."""
    recon = base + prediction
    l1 = F.l1_loss(prediction, target)

    # Spatial finite-difference gradient L1 (penalises blurred edges)
    dx = (recon[..., :, 1:] - recon[..., :, :-1]) - (u[..., :, 1:] - u[..., :, :-1])
    dy = (recon[..., 1:, :] - recon[..., :-1, :]) - (u[..., 1:, :] - u[..., :-1, :])
    grad_l1 = 0.5 * (dx.abs().mean() + dy.abs().mean())

    # Radially frequency-weighted 2D FFT L1 (counteracts spectral bias)
    diff = recon - u
    h, w = diff.shape[-2:]
    fy = torch.fft.fftfreq(h, device=diff.device, dtype=diff.dtype)
    fx = torch.fft.rfftfreq(w, device=diff.device, dtype=diff.dtype)
    radius = (fy[:, None].square() + fx[None, :].square()).sqrt() / (0.5 ** 0.5)
    weight = 1.0 + 3.0 * radius
    spec = torch.fft.rfft2(diff, norm="ortho")
    spec_mag = (spec.real.square() + spec.imag.square() + 1e-8).sqrt()
    freq_l1 = (weight * spec_mag).mean()

    ssim = dinv.metric.SSIM(max_pixel=1.0, train_loss=True, reduction="mean")(recon, u)
    return l1 + 0.5 * grad_l1 + 0.5 * freq_l1 + 0.2 * ssim


def residual_loss(
    model: GeneralisedDNSN,
    u: torch.Tensor,
    base: torch.Tensor,
    loss: str = "mse",
    range_penalty: float = 0.0,
    f: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Train T_theta(f) = U_theta(S(f)) on cached S(f) with a residual or image similarity loss.

    Huber uses delta=1.0. SSIM is mean(1 - SSIM(base + prediction, u))
    with a fixed data range of 1.0. Predictions are not clamped, preserving
    gradients outside [0, 1]. If ``range_penalty > 0``, adds
    ``range_penalty * mean((K T_theta(f))^2)`` to encourage T_theta(f) in N(K).
    """
    del f  # kept for optional call-site compatibility
    prediction = model.hallucinate(base)
    if model.subtract_selection:
        prediction = model.null_space_component(prediction)
    target = u - base
    if loss == "mse":
        value = F.mse_loss(prediction, target)
    elif loss == "l1":
        value = F.l1_loss(prediction, target)
    elif loss == "huber":
        value = F.huber_loss(prediction, target, delta=1.0)
    elif loss == "ssim":
        value = dinv.metric.SSIM(max_pixel=1.0, train_loss=True, reduction="mean")(base + prediction, u)
    elif loss == "l1_ssim":
        l1 = F.l1_loss(prediction, target)
        ssim = dinv.metric.SSIM(max_pixel=1.0, train_loss=True, reduction="mean")(base + prediction, u)
        value = 0.8 * l1 + 0.2 * ssim
    elif loss == "hf_l1_ssim":
        value = _high_freq_l1_ssim_loss(prediction, target, base, u)
    elif loss == "l1_perceptual":
        l1 = F.l1_loss(prediction, target)
        perc = _get_vgg_perceptual(u.device, u.dtype)(base + prediction, u)
        value = l1 + 0.1 * perc
    else:
        raise ValueError(f"Unknown loss '{loss}'. Choose from {LOSSES}.")
    if range_penalty > 0.0:
        value = value + range_penalty * model.physics.A(prediction).square().mean()
    return value


def _unpack_batch(batch: tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    if len(batch) == 3:
        return batch[0], batch[1], batch[2]
    if len(batch) == 2:
        return batch[0], None, batch[1]
    raise ValueError(f"Expected (u, base) or (u, f, base) tuple, got length {len(batch)}.")


def joint_residual_loss(
    model: GeneralisedDNSN,
    clean_batch: Optional[tuple[torch.Tensor, ...]],
    noisy_batch: Optional[tuple[torch.Tensor, ...]],
    lam: float = 0.5,
    loss: str = "mse",
    range_penalty: float = 0.0,
) -> torch.Tensor:
    r"""Joint clean and noisy residual loss (Section 3.3, Eq. 10):

        (1 - lam) * L_clean(theta) + lam * L_noisy(theta),

    where each batch is (u, f, base) or (u, base).
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must lie in [0, 1].")
    if lam == 0.0:
        if clean_batch is None:
            raise ValueError("clean_batch is required when lam == 0.")
        u_c, f_c, b_c = _unpack_batch(clean_batch)
        return residual_loss(model, u_c, b_c, loss, range_penalty=range_penalty, f=f_c)
    if lam == 1.0:
        if noisy_batch is None:
            raise ValueError("noisy_batch is required when lam == 1.")
        u_n, f_n, b_n = _unpack_batch(noisy_batch)
        return residual_loss(model, u_n, b_n, loss, range_penalty=range_penalty, f=f_n)
    if clean_batch is None or noisy_batch is None:
        raise ValueError("Both clean_batch and noisy_batch are required when 0 < lam < 1.")
    u_c, f_c, b_c = _unpack_batch(clean_batch)
    u_n, f_n, b_n = _unpack_batch(noisy_batch)
    l_clean = residual_loss(model, u_c, b_c, loss, range_penalty=range_penalty, f=f_c)
    l_noisy = residual_loss(model, u_n, b_n, loss, range_penalty=range_penalty, f=f_n)
    return (1.0 - lam) * l_clean + lam * l_noisy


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
    for u, f, base in loader:
        u, f, base = u.to(device), f.to(device), base.to(device)
        value = residual_loss(model, u, base, loss, f=f)
        optimizer.zero_grad()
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
        out = base + model.null_space_component(t) if model.subtract_selection else base + t
        sums["loss"] += residual_loss(model, u, base, loss, f=f).item() * u.shape[0]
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
    """Train with Adam, keep the best G-DNSN validation PSNR.

    Writes ``best.pt`` and ``last.pt`` to ``run_dir`` and returns a summary.
    """

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.network.parameters(), lr=lr)

    history = []
    best_psnr, best_epoch = float("-inf"), 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, loss, grad_clip)
        record = {"epoch": epoch, "train_loss": train_loss, "lr": optimizer.param_groups[0]["lr"]}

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
