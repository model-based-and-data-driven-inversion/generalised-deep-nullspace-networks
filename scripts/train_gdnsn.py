"""Train the hallucination network of the generalised DNSN on cached selections.

By default, minimises the clean residual loss (eq. 8 of the paper)
    1/N sum_i || T_theta(f_i) - (u_i - S(f_i)) ||^2
on a training cache and keeps the checkpoint with the best validation PSNR
of the full estimator Lambda_theta(f) = S(f) + T_theta(f) - S(K T_theta(f)).
Use --loss l1 or huber for other residual losses, or --loss ssim for
1 - SSIM(S(f) + T_theta(f), u) on images scaled to [0, 1].

Outputs in --run-dir: best.pt, last.pt, config.json, history.json, log.txt.

Example:
    python scripts/train_gdnsn.py \
        --train-cache data_cache/bsds500_train_s128_x4.pt \
        --val-cache data_cache/bsds500_val_s128_x4.pt \
        --run-dir runs/bsds500_s128_x4_tv
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.networks import UNet
from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.data import SelectionPairDataset, selector_from_metadata
from deep_nullspace.training import fit, LOSSES
from deep_nullspace.utils import get_device

# FIXME:
# - Why default batch size so small? 
# - Pay attention to formatting
# - Try transposed convolutions in the UNet and smaller network
# - Batch norms are not nice for scale homogeneity (double check)
# - The default UNet starts from the selection itself, is this actually good?

def main():
    parser = argparse.ArgumentParser(description="Residual training of the generalised DNSN.")
    parser.add_argument("--train-cache", type=str, required=True)
    parser.add_argument("--val-cache", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss", type=str, default="mse", choices=LOSSES,
                        help="Residual MSE/L1/Huber (delta=1), or SSIM on the direct reconstruction (range=1).")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--patience", type=int, default=15,
                        help="Early-stopping patience in epochs (<= 0 disables).")
    parser.add_argument("--val-selector-iters", type=int, default=500,
                        help="Max PDHG iterations of the second selection S(K T) during validation.")
    parser.add_argument("--val-selector-tol", type=float, default=1e-4)
    parser.add_argument("--limit", type=int, default=None,
                        help="Use only the first N training/validation samples (smoke tests).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    indices = None if args.limit is None else range(args.limit)
    train_set = SelectionPairDataset(args.train_cache, indices=indices)
    val_set = SelectionPairDataset(args.val_cache, indices=indices)
    meta = train_set.metadata
    for key in ("size", "channels", "factor", "filter", "selector", "wavelet", "wavelet_levels"):
        if meta.get(key) != val_set.metadata.get(key):
            raise ValueError(f"Train/val caches disagree on '{key}': "
                             f"{meta.get(key)} vs {val_set.metadata.get(key)}")

    img_size = (meta["channels"], meta["size"], meta["size"])
    physics = DownscalingPhysics(img_size=img_size, factor=meta["factor"],
                                 filter=meta["filter"], device=device)
    selector = selector_from_metadata(physics, meta, max_iters=args.val_selector_iters,
                                      tol_step=args.val_selector_tol, method="auto")
    # TODO: Consider exploring transposed convolution version, that's the biggest gain for the upscaling task. 
    # TODO: Pay attention, try to fix artefacts if using transposed
    # TODO: Consider decreasing the network size
    # TODO: The formatting is a bit sloppy and unreadable, consider using "black" or "ruff" for formatting
    network = UNet(in_channels=meta["channels"], out_channels=meta["channels"],
                   base_channels=args.base_channels).to(device)
    model = GeneralisedDNSN(physics, selector, network)

    config = {**vars(args), "cache_metadata": {k: v for k, v in meta.items() if k != "names"},
              "device": str(device), "n_train": len(train_set), "n_val": len(val_set),
              "n_parameters": sum(p.numel() for p in network.parameters())}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    log_file = open(run_dir / "log.txt", "w", encoding="utf-8")

    def log(message: str) -> None:
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    log(f"Device {device} | {img_size} x{meta['factor']} | selector {meta.get('selector', 'tv')} "
        f"| train {len(train_set)} "
        f"val {len(val_set)} | U-Net {config['n_parameters'] / 1e6:.1f}M params")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=50, shuffle=False)
    summary = fit(model, train_loader, val_loader, run_dir, config,
                  epochs=args.epochs, lr=args.lr, loss=args.loss, grad_clip=args.grad_clip,
                  val_every=args.val_every,
                  patience=args.patience if args.patience > 0 else None, log=log)

    (run_dir / "history.json").write_text(json.dumps(summary, indent=2))
    log(f"Best epoch {summary['best_epoch']} | val G-DNSN PSNR "
        f"{summary['best_val_psnr_gdnsn']:.2f} dB | {summary['wall_time'] / 60:.1f} min")
    log_file.close()


if __name__ == "__main__":
    main()
