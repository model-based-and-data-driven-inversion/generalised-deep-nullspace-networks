"""Build cached (u, f, S(f)) training data for the generalised DNSN.

For every requested split and downscaling factor this writes

    <out>/<dataset>_<split>_s<size>_x<factor><tag>.pt

containing centre crops u, measurements f = K u (pure decimation by default)
and selections S(f) (TV by default; tag '_tv' for TV, '_db8L3' for
the existing wavelet frame (db8, three levels), '_mp' for Moore-Penrose), plus reproduction settings.

Example:
    python scripts/prepare_selection_data.py \
        --root C:/Users/16257/Desktop/MScPjkt/generalized_dnsn/_data_cache/raw/BSR \
        --splits train val test --size 128 --factors 2 4

AFHQ cats (first 5000 train, remaining 653 test):
    python scripts/prepare_selection_data.py --dataset afhq_cat \
        --root data/AFHQ-Cat-128x128 --factors 4
"""

import argparse
import json
from pathlib import Path

import torch

from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.selection import SELECTORS, build_selector, selector_tag
from deep_nullspace.data import (
    find_bsds500_images,
    find_images,
    split_afhq_cat_images,
    load_centre_crops,
    compute_selection_pairs,
    save_selection_cache,
)
from deep_nullspace.utils import get_device


def main():
    parser = argparse.ArgumentParser(
        description="Precompute selections for downscaling training data."
    )
    parser.add_argument("--dataset", type=str, default="bsds500",
                        choices=["bsds500", "folder", "afhq_cat"],
                        help="BSDS500, split folders, or AFHQ cats (first 5000 train, remainder test).")
    parser.add_argument("--root", type=str, required=True,
                        help="BSDS500 root, split-folder root, or data/AFHQ-Cat-128x128.")
    parser.add_argument("--splits", type=str, nargs="+", default=None,
                        help="Default: train/test for AFHQ; train/val/test otherwise.")
    parser.add_argument("--device", default=None, help="Override automatic device selection (e.g. cpu).")
    parser.add_argument("--size", type=int, default=128, help="Centre-crop size (H=W).")
    parser.add_argument("--factors", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--grayscale", action="store_true", help="Convert crops to grayscale.")
    parser.add_argument("--filter", type=str, default=None,
                        help="deepinv downsampling filter; default None (pure decimation).")
    parser.add_argument("--selector", type=str, default="tv", choices=SELECTORS)
    parser.add_argument("--wavelet", type=str, default="db8",
                        help="Wavelet family (default: db8, matching DeepInv).")
    parser.add_argument("--wavelet-levels", type=int, default=3,
                        help="Undecimated frame levels (default: 3, matching DeepInv).")
    parser.add_argument("--max-iters", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-4,
                        help="Relative primal/dual step tolerance of the PDHG solver.")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None,
                        help="Use only the first N images of each split (smoke tests).")
    parser.add_argument("--out", type=str, default="data_cache")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else get_device()
    splits = args.splits or (["train", "test"] if args.dataset == "afhq_cat"
                            else ["train", "val", "test"])
    afhq_splits = None
    if args.dataset == "afhq_cat":
        if any(split not in ("train", "test") for split in splits):
            parser.error("AFHQ cats support only train and test splits.")
        afhq_splits = split_afhq_cat_images(args.root)
        manifest = {
            "root": str(Path(args.root).resolve()),
            "strategy": "source order: first 5000 train, remainder test",
            "splits": {split: [str(p.relative_to(args.root)) for p in paths]
                       for split, paths in afhq_splits.items()},
        }
        manifest_path = Path(args.out) / "afhq_cat_splits.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"AFHQ split: {len(afhq_splits['train'])} train / "
              f"{len(afhq_splits['test'])} test -> {manifest_path}")
    channels = 1 if args.grayscale else 3
    img_size = (channels, args.size, args.size)
    print(f"Device: {device} | image size {img_size} | factors {args.factors}")

    for split in splits:
        if afhq_splits is not None:
            paths = afhq_splits[split]
        elif args.dataset == "bsds500":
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
            selector = build_selector(physics, args.selector, wavelet=args.wavelet,
                                      wavelet_levels=args.wavelet_levels,
                                      max_iters=args.max_iters, tol_step=args.tol,
                                      method="auto")
            pairs = compute_selection_pairs(u, physics, selector, batch_size=args.batch_size)
            metadata = {
                "dataset": args.dataset,
                "split": split,
                "names": [p.stem for p in paths],
                "size": args.size,
                "channels": channels,
                "factor": factor,
                "filter": args.filter,
                "selector": args.selector,
                "wavelet": args.wavelet,
                "wavelet_levels": args.wavelet_levels,
                "max_iters": args.max_iters,
                "tol": args.tol,
                "torch_version": str(torch.__version__),
            }
            if args.selector == "wavelet":
                metadata.update(wavelet_backend="undecimated", wavelet_mode="periodic")
            if afhq_splits is not None:
                metadata["split_strategy"] = "source order: first 5000 train, remainder test"
                source_metadata = Path(args.root) / "metadata.json"
                if source_metadata.is_file():
                    metadata["source"] = json.loads(source_metadata.read_text(encoding="utf-8"))
            tag = ("_tv" if args.selector == "tv" else
                   selector_tag(args.selector, args.wavelet, args.wavelet_levels))
            out = Path(args.out) / f"{args.dataset}_{split}_s{args.size}_x{factor}{tag}.pt"
            save_selection_cache(out, pairs, metadata)
            print(f"[{split} x{factor}] max rel residual "
                  f"{pairs['rel_residual'].max().item():.1e} -> {out}")


if __name__ == "__main__":
    main()
