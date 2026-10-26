"""Build cached (u, f, S_TV(f)) training data for the generalised DNSN.

For every requested split and downscaling factor this writes

    <out>/<dataset>_<split>_s<size>_x<factor>.pt

containing centre crops u, measurements f = K u (pure decimation by default)
and TV selections S_TV(f), plus the settings used to compute them.

Example:
    python scripts/prepare_selection_data.py \
        --root C:/Users/16257/Desktop/MScPjkt/generalized_dnsn/_data_cache/raw/BSR \
        --splits train val test --size 128 --factors 2 4
"""

import argparse
from pathlib import Path

import torch

from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.selection import TotalVariationSelector
from deep_nullspace.data import (
    find_bsds500_images,
    find_images,
    load_centre_crops,
    compute_selection_pairs,
    save_selection_cache,
)
from deep_nullspace.utils import get_device


def main():
    parser = argparse.ArgumentParser(
        description="Precompute TV selections for downscaling training data."
    )
    parser.add_argument("--dataset", type=str, default="bsds500",
                        help="'bsds500' (official splits) or 'folder' (one directory per split).")
    parser.add_argument("--root", type=str, required=True,
                        help="BSDS500 root, or a directory with one subfolder per split.")
    parser.add_argument("--splits", type=str, nargs="+", default=["train", "val", "test"])
    parser.add_argument("--size", type=int, default=128, help="Centre-crop size (H=W).")
    parser.add_argument("--factors", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--grayscale", action="store_true", help="Convert crops to grayscale.")
    parser.add_argument("--filter", type=str, default=None,
                        help="deepinv downsampling filter; default None (pure decimation).")
    parser.add_argument("--max-iters", type=int, default=10000)
    parser.add_argument("--tol", type=float, default=1e-5,
                        help="Relative primal/dual step tolerance of the TV solver.")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--limit", type=int, default=None,
                        help="Use only the first N images of each split (smoke tests).")
    parser.add_argument("--out", type=str, default="data_cache")
    args = parser.parse_args()

    device = get_device()
    channels = 1 if args.grayscale else 3
    img_size = (channels, args.size, args.size)
    print(f"Device: {device} | image size {img_size} | factors {args.factors}")

    for split in args.splits:
        if args.dataset == "bsds500":
            paths = find_bsds500_images(args.root, split)
        else:
            paths = find_images(Path(args.root) / split)
        if args.limit is not None:
            paths = paths[:args.limit]
        u = load_centre_crops(paths, size=args.size, grayscale=args.grayscale)
        print(f"[{split}] {len(paths)} images -> {tuple(u.shape)}")

        for factor in args.factors:
            physics = DownscalingPhysics(img_size=img_size, factor=factor,
                                         filter=args.filter, device=device)
            selector = TotalVariationSelector(physics, max_iters=args.max_iters,
                                              tol_step=args.tol, method="auto")
            pairs = compute_selection_pairs(u, physics, selector, batch_size=args.batch_size)
            metadata = {
                "dataset": args.dataset,
                "split": split,
                "names": [p.stem for p in paths],
                "size": args.size,
                "channels": channels,
                "factor": factor,
                "filter": args.filter,
                "selector": "tv",
                "max_iters": args.max_iters,
                "tol": args.tol,
            }
            out = Path(args.out) / f"{args.dataset}_{split}_s{args.size}_x{factor}.pt"
            save_selection_cache(out, pairs, metadata)
            print(f"[{split} x{factor}] max rel residual "
                  f"{pairs['rel_residual'].max().item():.1e} -> {out}")


if __name__ == "__main__":
    main()
