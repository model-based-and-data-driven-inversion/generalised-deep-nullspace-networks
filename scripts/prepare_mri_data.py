"""Download/load DeepInv's simple FastMRI data and cache MRI selections."""

import argparse
from pathlib import Path

from deep_nullspace.data import prepare_mri_selection_data, prepare_noisy_mri_selection_data
from deep_nullspace.utils import get_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / ".cache/deep_nullspace/fastmri")
    parser.add_argument("--out", type=Path, default=Path("data_cache/fastmri"))
    parser.add_argument("--anatomy", choices=("knee", "brain"), default="knee")
    parser.add_argument("--file-name", help="Larger local simple subset; disables automatic download.")
    parser.add_argument("--download", action="store_true", help="Download mini subset (requires FastMRI agreement).")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--acceleration", type=int, default=4)
    parser.add_argument("--center-fraction", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-percent", type=float, default=0.8)
    parser.add_argument("--selector", choices=("mp", "tv"), default="mp")
    parser.add_argument("--max-iters", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--noise-std", type=float, default=0.0,
                        help="If > 0, also cache Morozov-regularised noisy triples with this k-space noise std.")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--skip-clean-if-exists", action="store_true",
                        help="Reuse existing clean caches when generating noisy caches.")
    args = vars(parser.parse_args())
    noise_std = args.pop("noise_std")
    noise_seed = args.pop("noise_seed")
    skip_clean = args.pop("skip_clean_if_exists")
    args["device"] = args["device"] or get_device()

    clean_paths = {
        split: args["out"] / f"fastmri_{args['anatomy']}_{split}_s{args['size']}_x{args['acceleration']}_{args['selector']}.pt"
        for split in ("train", "test")
    }
    if not (skip_clean and all(p.exists() for p in clean_paths.values())):
        clean_paths = prepare_mri_selection_data(**args)
    for split, path in clean_paths.items():
        print(f"clean {split}: {path}")

    if noise_std > 0.0:
        noisy_paths = prepare_noisy_mri_selection_data(
            clean_paths, args["out"], noise_std=noise_std, noise_seed=noise_seed,
            batch_size=args["batch_size"], device=args["device"],
        )
        for split, path in noisy_paths.items():
            print(f"noisy {split}: {path}")


if __name__ == "__main__":
    main()
