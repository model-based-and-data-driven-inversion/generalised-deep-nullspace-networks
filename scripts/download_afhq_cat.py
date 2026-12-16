"""Export Hugging Face AFHQ cat images to data/AFHQ-Cat-128x128/train/."""

import argparse

from deep_nullspace.data import download_afhq_cat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data", help="Parent data directory (default: data).")
    args = parser.parse_args()
    paths = download_afhq_cat(args.root)
    print(f"Saved {len(paths)} images to {paths[0].parent}")


if __name__ == "__main__":
    main()
