"""Download the pinned 973-image FastMRI knee subset for DeepInv experiments."""

import argparse
from pathlib import Path

from deep_nullspace.data import download_fastmri_knee


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / ".cache/deep_nullspace/fastmri")
    args = parser.parse_args()
    print(download_fastmri_knee(args.root))


if __name__ == "__main__":
    main()
