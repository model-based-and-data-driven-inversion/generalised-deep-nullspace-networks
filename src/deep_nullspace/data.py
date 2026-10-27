r"""Training data for the generalised DNSN: ground truth, measurements and selections.

Each sample is a triple (u, f, S(f)) with
    u     - centre-cropped high-resolution image,
    f     - its measurement K u,
    S(f)  - the selection, precomputed once because it is the network input
            and defines the residual target u - S(f).

Selections are cached to a single ``.pt`` file per (dataset, split, size,
factor) together with the settings needed to reproduce them.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import torch
from torch.utils.data import Dataset

from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.selection import (SelectionOperator, TotalVariationSelector,
                                      build_selector)
from deep_nullspace.metrics import calculate_relative_residual
from deep_nullspace.utils import load_and_preprocess_image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
BSDS500_SPLITS = ("train", "val", "test")


def find_bsds500_images(root: Union[str, Path], split: str) -> List[Path]:
    """List the images of one official BSDS500 split.

    Args:
        root: Either the ``images`` directory containing ``train/val/test`` or any
            ancestor of ``BSDS500/data/images`` (e.g. the extracted ``BSR`` folder).
        split: One of 'train', 'val', 'test'.

    Returns:
        Sorted list of image paths.
    """
    if split not in BSDS500_SPLITS:
        raise ValueError(f"Unknown BSDS500 split '{split}'. Choose from {BSDS500_SPLITS}.")
    root = Path(root)
    candidates = [root, root / "images", root / "data" / "images",
                  root / "BSDS500" / "data" / "images"]
    for images_root in candidates:
        if (images_root / split).is_dir():
            return find_images(images_root / split)
    raise FileNotFoundError(f"No BSDS500 '{split}' split found under {root}")


def find_images(directory: Union[str, Path]) -> List[Path]:
    """Sorted list of image files directly inside ``directory``."""
    files = sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"No images found in {directory}")
    return files


def load_centre_crops(
    paths: Sequence[Union[str, Path]],
    size: int = 128,
    grayscale: bool = False,
) -> torch.Tensor:
    """Load images, resize the shorter edge to ``size`` and centre-crop to size x size.

    Returns:
        Tensor of shape (N, C, size, size) in [0, 1], with C = 1 if grayscale else 3.
    """
    crops = [load_and_preprocess_image(str(p), size=(size, size)) for p in paths]
    # Antialiased resizing can overshoot [0, 1] by float rounding.
    u = torch.cat(crops, dim=0).clamp_(0.0, 1.0)
    if grayscale:
        weights = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        u = (u * weights).sum(dim=1, keepdim=True)
    return u


@torch.no_grad()
def compute_selection_pairs(
    u: torch.Tensor,
    physics: DownscalingPhysics,
    selector: SelectionOperator,
    batch_size: int = 32,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Compute measurements f = K u and selections S(f) in batches.

    Args:
        u: Ground-truth images of shape (N, C, H, W) on any device.
        physics: Forward operator K (defines the device used for computation).
        selector: Selection operator S.
        batch_size: Number of images per selection call.
        verbose: Print one line per batch.

    Returns:
        Dict with CPU tensors 'u', 'f', 'selection', the per-image relative
        residual ||K S(f) - f|| / ||f|| under 'rel_residual', and the solver
        iterations used per batch under 'iterations' (TV selector only).
    """
    device = physics.device
    fs, selections, residuals, iterations = [], [], [], []
    start = time.perf_counter()
    for i in range(0, u.shape[0], batch_size):
        u_b = u[i:i + batch_size].to(device)
        f_b = physics.A(u_b)
        if isinstance(selector, TotalVariationSelector):
            s_b, history = selector(f_b, return_history=True)
            iterations.append(history["iteration"][-1])
        else:
            s_b = selector(f_b)
        fs.append(f_b.cpu())
        selections.append(s_b.cpu())
        residuals += [calculate_relative_residual(physics.A(s_b[j:j + 1]), f_b[j:j + 1])
                      for j in range(u_b.shape[0])]
        if verbose:
            iters = f"| {iterations[-1]:5d} iters " if iterations else ""
            print(f"  selection {min(i + batch_size, u.shape[0]):4d}/{u.shape[0]} {iters}"
                  f"| max rel residual {max(residuals[-u_b.shape[0]:]):.1e} "
                  f"| {time.perf_counter() - start:6.1f}s")
    return {
        "u": u.cpu(),
        "f": torch.cat(fs),
        "selection": torch.cat(selections),
        "rel_residual": torch.tensor(residuals),
        "iterations": iterations,
    }


def save_selection_cache(path: Union[str, Path], pairs: Dict[str, Any],
                         metadata: Dict[str, Any]) -> None:
    """Save computed pairs plus reproduction metadata to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**pairs, "metadata": metadata}, path)


def selector_from_metadata(physics: DownscalingPhysics, metadata: Dict[str, Any],
                           **solver_kwargs: Any) -> SelectionOperator:
    """Rebuild the selection operator a cache was computed with (TV for old caches)."""
    return build_selector(physics, metadata.get("selector", "tv"),
                          wavelet=metadata.get("wavelet", "db2"),
                          wavelet_levels=metadata.get("wavelet_levels", 1), **solver_kwargs)


class SelectionPairDataset(Dataset):
    """Dataset of cached (u, f, S(f)) triples.

    Attributes:
        metadata: Settings the cache was built with (factor, size, selector, ...).
    """

    def __init__(self, path: Union[str, Path], indices: Optional[Sequence[int]] = None) -> None:
        cache = torch.load(Path(path), map_location="cpu")
        self.metadata: Dict[str, Any] = cache.get("metadata", {})
        self.u = cache["u"]
        self.f = cache["f"]
        self.selection = cache["selection"]
        self.indices = list(range(self.u.shape[0])) if indices is None else list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i = self.indices[idx]
        return self.u[i], self.f[i], self.selection[i]
