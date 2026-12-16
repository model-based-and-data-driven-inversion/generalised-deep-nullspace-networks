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

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import torch
from torch.utils.data import Dataset

from deep_nullspace.physics import DownscalingPhysics, MRIPhysics
from deep_nullspace.selection import (SelectionOperator, TGVSelector,
                                      TotalVariationSelector, build_selector)
from deep_nullspace.metrics import calculate_relative_residual
from deep_nullspace.utils import load_and_preprocess_image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
BSDS500_SPLITS = ("train", "val", "test")
AFHQ_CAT_REPO = "luethan2025/AFHQ-Cat-128x128"
AFHQ_CAT_REVISION = "ce63742f225f3ce106029600bb4334623170c807"
AFHQ_ALL_REPO = "huggan/AFHQ"
FASTMRI_KNEE_FILE = "fastmri_knee_singlecoil.pt"
FASTMRI_KNEE_REVISION = "f629d3e2d4a5d63f5e081835bd1d6338fee8077f"
FASTMRI_KNEE_SHA256 = "abc528b7748c69e3093bff1e097d9b4196379d57eadbf4d3211369d4d639b4a0"


def download_fastmri_knee(root: Union[str, Path]) -> Path:
    """Download the 973-image knee subset linked by DeepInv's MRI benchmark.

    Requires the FastMRI data use agreement, as described by the source:
    https://andrewwango.github.io/deepinv-selfsup-fastmri/demo .
    Pin the source revision and verify its published SHA256. Keep raw data
    outside the repository. The result loads with SimpleFastMRISliceDataset.
    """
    import hashlib
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(
        repo_id="deepinv/images", repo_type="dataset", filename=FASTMRI_KNEE_FILE,
        revision=FASTMRI_KNEE_REVISION, local_dir=str(Path(root).expanduser()),
    ))
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != FASTMRI_KNEE_SHA256:
        raise ValueError(f"SHA256 mismatch for {path}; do not use this download.")
    provenance = {
        "repo_id": "deepinv/images", "revision": FASTMRI_KNEE_REVISION,
        "file_name": FASTMRI_KNEE_FILE, "sha256": FASTMRI_KNEE_SHA256,
        "source": "https://andrewwango.github.io/deepinv-selfsup-fastmri/demo",
        "url": f"https://huggingface.co/datasets/deepinv/images/resolve/{FASTMRI_KNEE_REVISION}/{FASTMRI_KNEE_FILE}",
    }
    path.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    return path


def download_afhq_cat(root: Union[str, Path] = "data", verbose: bool = True) -> List[Path]:
    """Download AFHQ-Cat-128x128 from Hugging Face and export RGB PNGs.

    Saves ``<root>/AFHQ-Cat-128x128/train/000000.png``, etc., preserving
    the upstream row order and its single train split (no invented test split).
    Returns the ordered image paths, usable with :func:`load_centre_crops`.
    Run from the repository root to use the default ``data/`` destination.

    The source commit is pinned by ``AFHQ_CAT_REVISION``. Downloaded Arrow
    files are cached inside the dataset directory; ``metadata.json`` records
    provenance and image count. Reruns reuse valid exports and repair missing
    or unreadable images. Errors propagate; rerunning resumes the export.

    Example::

        paths = download_afhq_cat()
        u = load_centre_crops(paths[:32], size=128)
    """
    from datasets import Dataset as HFDataset
    from huggingface_hub import hf_hub_download
    from PIL import Image

    destination = Path(root) / "AFHQ-Cat-128x128"
    split_dir = destination / "train"
    split_dir.mkdir(parents=True, exist_ok=True)
    arrow_path = hf_hub_download(
        repo_id=AFHQ_CAT_REPO,
        repo_type="dataset",
        filename="train/data-00000-of-00001.arrow",
        revision=AFHQ_CAT_REVISION,
        cache_dir=str(destination / ".cache" / "huggingface"),
    )
    dataset = HFDataset.from_file(arrow_path)
    paths = []
    for index in range(len(dataset)):
        path = split_dir / f"{index:06d}.png"
        valid = False
        if path.is_file():
            try:
                with Image.open(path) as existing:
                    existing.load()
                    valid = existing.size == (128, 128) and existing.mode == "RGB"
            except (OSError, ValueError):
                pass
        if not valid:
            image = dataset[index]["image"].convert("RGB")
            if image.size != (128, 128):
                raise ValueError(f"Unexpected AFHQ image size at row {index}: {image.size}")
            temporary = path.with_suffix(".png.tmp")
            try:
                image.save(temporary, format="PNG")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        paths.append(path)
        if verbose and ((index + 1) % 500 == 0 or index + 1 == len(dataset)):
            print(f"AFHQ cats: {index + 1}/{len(dataset)} -> {split_dir}")

    metadata = {
        "repo_id": AFHQ_CAT_REPO,
        "revision": AFHQ_CAT_REVISION,
        "url": f"https://huggingface.co/datasets/{AFHQ_CAT_REPO}",
        "split": "train",
        "num_images": len(paths),
        "image_size": [128, 128],
        "mode": "RGB",
        "format": "PNG",
    }
    temporary_metadata = destination / "metadata.json.tmp"
    temporary_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary_metadata.replace(destination / "metadata.json")
    return paths


def split_afhq_cat_images(root: Union[str, Path], train_size: int = 5000) -> Dict[str, List[Path]]:
    """Split the downloaded AFHQ cats in source order, without moving originals.

    ``root`` is the ``AFHQ-Cat-128x128`` directory returned by the downloader.
    The first ``train_size`` images form train; all remaining images form test.
    The pinned dataset has 5,653 images, giving a 5,000/653 split by default.
    """
    paths = find_images(Path(root) / "train")
    if not 0 < train_size < len(paths):
        raise ValueError(f"train_size must be between 1 and {len(paths) - 1}.")
    # Export names encode the source row index; check that none are missing.
    if [p.name for p in paths] != [f"{i:06d}.png" for i in range(len(paths))]:
        raise ValueError("AFHQ export must contain consecutive numbered PNGs starting at 000000.")
    metadata_path = Path(root) / "metadata.json"
    if metadata_path.is_file():
        expected = json.loads(metadata_path.read_text(encoding="utf-8"))["num_images"]
        if len(paths) != expected:
            raise ValueError(f"Incomplete AFHQ export: found {len(paths)} of {expected} images.")
    return {"train": paths[:train_size], "test": paths[train_size:]}


def download_afhq(root: Union[str, Path] = "data", size: int = 128, verbose: bool = True) -> List[Path]:
    """Download full AFHQ (cat + dog + wild, ~16.1k images) from Hugging Face and export resized PNGs.

    Saves ``<root>/AFHQ-{size}x{size}/train/000000.png`` etc. using Lanczos downsampling.
    Reruns reuse already-exported PNGs and resume if interrupted.
    """
    from datasets import load_dataset
    from PIL import Image

    destination = Path(root) / f"AFHQ-{size}x{size}"
    split_dir = destination / "train"
    meta_path = destination / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        existing = find_images(split_dir) if split_dir.is_dir() else []
        if len(existing) == meta.get("num_images") and existing:
            return existing

    split_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        AFHQ_ALL_REPO, split="train",
        cache_dir=str(destination / ".cache" / "huggingface"),
    )
    paths: List[Path] = []
    resample = getattr(Image, "Resampling", Image).LANCZOS
    for index in range(len(dataset)):
        path = split_dir / f"{index:06d}.png"
        if not path.is_file() or path.stat().st_size == 0:
            image = dataset[index]["image"].convert("RGB")
            if image.size != (size, size):
                image = image.resize((size, size), resample=resample)
            tmp = path.with_suffix(".png.tmp")
            try:
                image.save(tmp, format="PNG")
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        paths.append(path)
        if verbose and ((index + 1) % 1000 == 0 or index + 1 == len(dataset)):
            print(f"AFHQ (cat+dog+wild): {index + 1}/{len(dataset)} -> {split_dir}")

    metadata = {
        "repo_id": AFHQ_ALL_REPO,
        "url": f"https://huggingface.co/datasets/{AFHQ_ALL_REPO}",
        "classes": ["cat", "dog", "wild"],
        "split": "train",
        "num_images": len(paths),
        "image_size": [size, size],
        "mode": "RGB",
        "format": "PNG",
    }
    tmp_meta = destination / "metadata.json.tmp"
    tmp_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_path)
    return paths


def split_afhq_images(
    root: Union[str, Path],
    train_size: int = 14500,
    seed: int = 0,
) -> Dict[str, List[Path]]:
    """Deterministically shuffle and split full AFHQ (cat+dog+wild) into balanced train/test sets."""
    paths = find_images(Path(root) / "train")
    if not 0 < train_size < len(paths):
        raise ValueError(f"train_size must be between 1 and {len(paths) - 1}.")
    meta_path = Path(root) / "metadata.json"
    if meta_path.is_file():
        expected = json.loads(meta_path.read_text(encoding="utf-8"))["num_images"]
        if len(paths) != expected:
            raise ValueError(f"Incomplete AFHQ export: found {len(paths)} of {expected} images.")
    perm = torch.randperm(len(paths), generator=torch.Generator(device="cpu").manual_seed(seed)).tolist()
    shuffled = [paths[i] for i in perm]
    return {"train": shuffled[:train_size], "test": shuffled[train_size:]}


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
    physics: Union[DownscalingPhysics, MRIPhysics],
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
        if isinstance(selector, (TotalVariationSelector, TGVSelector)):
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


def selector_from_metadata(physics: Union[DownscalingPhysics, MRIPhysics], metadata: Dict[str, Any],
                           **solver_kwargs: Any) -> SelectionOperator:
    """Rebuild the selection operator a cache was computed with (TV for old caches)."""
    kwargs = {"delta": float(metadata.get("delta", 0.0)), **solver_kwargs}
    return build_selector(physics, metadata.get("selector", "tv"),
                          wavelet=metadata.get("wavelet", "db2"),
                          wavelet_levels=metadata.get("wavelet_levels", 1), **kwargs)


class SelectionPairDataset(Dataset):
    """Dataset of cached (u, f, S(f)) triples.

    Attributes:
        metadata: Settings the cache was built with (factor, size, selector, ...).
        augment: If True, applies random 90-degree rotations and horizontal/vertical
            flips identically to (u, S(f)) during training.
    """

    def __init__(
        self,
        path: Union[str, Path],
        indices: Optional[Sequence[int]] = None,
        augment: bool = False,
    ) -> None:
        cache = torch.load(Path(path), map_location="cpu")
        self.metadata: Dict[str, Any] = cache.get("metadata", {})
        self.u = cache["u"]
        self.f = cache["f"]
        self.selection = cache["selection"]
        self.indices = list(range(self.u.shape[0])) if indices is None else list(indices)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i = self.indices[idx]
        u, f, sel = self.u[i], self.f[i], self.selection[i]
        if self.augment:
            k = int(torch.randint(0, 4, (1,)).item())
            if k:
                u = torch.rot90(u, k, dims=(-2, -1))
                sel = torch.rot90(sel, k, dims=(-2, -1))
            if torch.rand(1).item() < 0.5:
                u = torch.flip(u, dims=(-1,))
                sel = torch.flip(sel, dims=(-1,))
            if torch.rand(1).item() < 0.5:
                u = torch.flip(u, dims=(-2,))
                sel = torch.flip(sel, dims=(-2,))
        return u, f, sel


def load_fastmri_images(root: Union[str, Path], anatomy: str = "knee",
                       size: int = 128, file_name: Optional[str] = None,
                       download: bool = False) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Load DeepInv's simple FastMRI subset as float32 real/imaginary images.

    Uses the explicitly named mini subset (two images) across DeepInv versions.
    Pass ``file_name`` to load a larger local subset created with DeepInv's
    ``FastMRISliceDataset.save_simple_dataset``. Downloading that custom file
    is deliberately disabled. Using FastMRI requires its data use agreement:
    https://fastmri.med.nyu.edu/ . No PNG export or phase-destroying conversion.
    """
    import deepinv as dinv
    from torchvision.transforms import Resize

    if anatomy not in ("knee", "brain") or size < 16:
        raise ValueError("Choose anatomy knee/brain and size >= 16.")
    source_file = file_name or f"demo_mini_subset_fastmri_{anatomy}.pt"
    dataset = dinv.datasets.SimpleFastMRISliceDataset(
        root_dir=Path(root), anatomy=anatomy, file_name=source_file,
        train=True, train_percent=1.0, download=download and file_name is None,
        transform=Resize((size, size), antialias=True),
    )
    if len(dataset) < 2:
        raise ValueError("Need at least two images to form nonempty train/test splits.")
    images = []
    for sample in dataset:
        x = sample["x"] if isinstance(sample, dict) else sample
        x = x.to(dtype=torch.float32)
        if x.shape != (2, size, size) or not torch.isfinite(x).all():
            raise ValueError("Expected finite (2, H, W) real/imaginary MRI images.")
        # One positive scale for both channels preserves phase and linearity.
        x = x / x.square().sum(dim=0).sqrt().amax().clamp_min(1e-12)
        images.append(x)
    source_path = Path(root) / source_file
    import hashlib
    digest = hashlib.sha256()
    with source_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return torch.stack(images), {
        "dataset": "fastmri", "anatomy": anatomy, "source_file": source_file,
        "source_sha256": digest.hexdigest(), "deepinv_version": str(dinv.__version__),
        "representation": "real_imag", "normalization": "per-image maximum magnitude",
        "num_images": len(images), "size": size, "channels": 2,
    }


def prepare_mri_selection_data(
    root: Union[str, Path], out: Union[str, Path] = "data_cache/fastmri",
    anatomy: str = "knee", size: int = 128, acceleration: int = 4,
    center_fraction: float = 0.08, seed: int = 0, train_percent: float = 0.8,
    selector: str = "mp", max_iters: int = 500, tol: float = 1e-4,
    batch_size: int = 8, device: Union[str, torch.device] = "cpu",
    file_name: Optional[str] = None, download: bool = False,
    train_limit: Optional[int] = None, test_limit: Optional[int] = None,
) -> Dict[str, Path]:
    """Cache MRI (u, Ku, S(Ku)) triples using the existing selectors/solvers.

    Splits preserve source order (subject-disjoint for IXI). When ``train_limit``
    is given, uses the first ``train_limit`` images for train and the last
    ``test_limit`` (or all remaining) images for test so the test set stays fixed
    when varying ``train_limit``. Both splits share one saved binary mask.
    """
    if not 0 < train_percent < 1 or batch_size < 1:
        raise ValueError("Require 0 < train_percent < 1 and batch_size >= 1.")
    if selector not in ("crr", "mp", "tv"):
        raise ValueError("MRI cache preparation supports selector='crr', 'mp', or 'tv'.")
    u, source = load_fastmri_images(root, anatomy, size, file_name, download)
    n_total = len(u)
    if train_limit is not None:
        if train_limit < 1 or train_limit >= n_total:
            raise ValueError(f"train_limit must be in [1, {n_total - 1}], got {train_limit}.")
        train_indices = list(range(train_limit))
        remaining = n_total - train_limit
        if test_limit is not None:
            if test_limit < 1 or test_limit > remaining:
                raise ValueError(f"test_limit must be in [1, {remaining}], got {test_limit}.")
            test_indices = list(range(n_total - test_limit, n_total))
        else:
            test_indices = list(range(train_limit, n_total))
    else:
        cut = int(n_total * train_percent)
        if not 0 < cut < n_total:
            raise ValueError("train_percent must produce nonempty train and test splits.")
        train_indices = list(range(cut))
        test_indices = list(range(cut, n_total))
        if test_limit is not None:
            if test_limit < 1 or test_limit > len(test_indices):
                raise ValueError(f"test_limit must be in [1, {len(test_indices)}], got {test_limit}.")
            test_indices = test_indices[-test_limit:]

    physics = MRIPhysics((2, size, size), acceleration, center_fraction, seed, device=device)
    selection = build_selector(physics, selector, max_iters=max_iters, tol_step=tol, method="projected")
    out = Path(out)
    paths = {}
    lim_tag = ""
    if train_limit is not None or test_limit is not None:
        lim_tag = f"_tr{len(train_indices)}_te{len(test_indices)}"
    manifest = {**source, "train_indices": train_indices, "test_indices": test_indices}
    for split, indices in (("train", train_indices), ("test", test_indices)):
        pairs = compute_selection_pairs(u[indices], physics, selection, batch_size=batch_size)
        metadata = {
            **source, "physics": "mri", "split": split, "selector": selector,
            "acceleration": acceleration, "center_fraction": center_fraction,
            "seed": seed, "mask": physics.mask.cpu(), "train_percent": train_percent,
            "train_limit": train_limit, "test_limit": test_limit,
            "max_iters": max_iters, "tol": tol, "method": "projected",
            "names": [f"{i:06d}" for i in indices], "source_indices": indices,
        }
        path = out / f"fastmri_{anatomy}_{split}_s{size}_x{acceleration}_{selector}{lim_tag}.pt"
        save_selection_cache(path, pairs, metadata)
        paths[split] = path
    (out / f"fastmri_{anatomy}_splits{lim_tag}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return paths


def mri_physics_from_metadata(metadata: Dict[str, Any], device="cpu") -> MRIPhysics:
    """Restore the exact saved mask rather than drawing a new one."""
    if metadata.get("physics") != "mri" or metadata.get("representation") != "real_imag":
        raise ValueError("Expected MRI real/imaginary cache metadata.")
    return MRIPhysics(
        (2, metadata["size"], metadata["size"]),
        acceleration=metadata["acceleration"], center_fraction=metadata["center_fraction"],
        seed=metadata["seed"], mask=metadata["mask"], device=device,
    )


def add_mri_kspace_noise(
    f: torch.Tensor,
    mask: torch.Tensor,
    noise_std: float,
    seed: int = 0,
    delta: Optional[float] = None,
) -> Tuple[torch.Tensor, float]:
    r"""Add bounded Gaussian noise on sampled k-space points: f^delta = f + eta, ||eta||_2 <= delta.

    Noise is drawn on CPU for reproducibility across devices, restricted to the
    sampled k-space mask M, and scaled per sample whenever ||eta||_2 > delta so
    that Morozov's noise bound ||eta||_2 <= delta holds strictly for every image.
    If ``delta`` is omitted, uses the expected L2 norm ``noise_std * sqrt(2 * sum(mask))``.
    """
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative.")
    mask_cpu = mask.detach().to(device="cpu", dtype=f.dtype).view(1, 1, *mask.shape)
    num_dof = 2.0 * float(mask_cpu.sum().item())
    bound = float(noise_std * (num_dof ** 0.5)) if delta is None else float(delta)
    if noise_std == 0.0 or bound == 0.0:
        return f.clone(), 0.0
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    eta = torch.randn(f.shape, generator=gen, dtype=f.dtype) * float(noise_std) * mask_cpu
    norms = eta.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
    eta = eta * (bound / norms.clamp_min(1e-12)).clamp_max(1.0)
    return f + eta.to(device=f.device), bound


@torch.no_grad()
def compute_noisy_selection_pairs(
    u: torch.Tensor,
    f_noisy: torch.Tensor,
    physics: Union[DownscalingPhysics, MRIPhysics],
    selector: SelectionOperator,
    batch_size: int = 32,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Compute Morozov regularised selections R_delta(f^delta) in batches."""
    device = physics.device
    selections, residuals, iterations = [], [], []
    start = time.perf_counter()
    for i in range(0, u.shape[0], batch_size):
        f_b = f_noisy[i:i + batch_size].to(device)
        if isinstance(selector, (TotalVariationSelector, TGVSelector)):
            s_b, history = selector(f_b, return_history=True)
            iterations.append(history["iteration"][-1])
        else:
            s_b = selector(f_b)
        selections.append(s_b.cpu())
        residuals += [calculate_relative_residual(physics.A(s_b[j:j + 1]), f_b[j:j + 1])
                      for j in range(f_b.shape[0])]
        if verbose:
            iters = f"| {iterations[-1]:5d} iters " if iterations else ""
            print(f"  Morozov R_delta {min(i + batch_size, u.shape[0]):4d}/{u.shape[0]} {iters}"
                  f"| max rel residual {max(residuals[-f_b.shape[0]:]):.2e} "
                  f"| {time.perf_counter() - start:6.1f}s")
    return {
        "u": u.cpu(),
        "f": f_noisy.cpu(),
        "selection": torch.cat(selections),
        "rel_residual": torch.tensor(residuals),
        "iterations": iterations,
    }


def prepare_noisy_mri_selection_data(
    clean_paths: Dict[str, Path],
    out: Union[str, Path],
    noise_std: float = 0.02,
    noise_seed: int = 0,
    delta: Optional[float] = None,
    batch_size: int = 8,
    device: Union[str, torch.device] = "cpu",
    verbose: bool = True,
) -> Dict[str, Path]:
    """Precompute and cache noisy MRI triples (u, f^delta, R_delta(f^delta)) from clean caches.

    Reuses the exact ground truth, clean measurements, mask, and solver settings
    stored in ``clean_paths`` (a dict with 'train' and 'test' cache paths).
    """
    out = Path(out)
    noise_tag = f"n{noise_std:.4g}".replace(".", "p")
    paths: Dict[str, Path] = {}
    for split_idx, split in enumerate(("train", "test")):
        clean = torch.load(Path(clean_paths[split]), map_location="cpu", weights_only=True)
        meta = dict(clean["metadata"])
        physics = mri_physics_from_metadata(meta, device=device)
        f_noisy, bound = add_mri_kspace_noise(
            clean["f"], meta["mask"], noise_std=noise_std,
            seed=noise_seed + split_idx, delta=delta,
        )
        selector = build_selector(
            physics, meta["selector"],
            max_iters=meta["max_iters"], tol_step=meta["tol"],
            method=meta.get("method", "projected"), delta=bound,
        )
        pairs = compute_noisy_selection_pairs(
            clean["u"], f_noisy, physics, selector, batch_size=batch_size, verbose=verbose,
        )
        noisy_meta = {
            **meta,
            "noise_std": float(noise_std),
            "noise_seed": int(noise_seed + split_idx),
            "delta": float(bound),
        }
        path = out / (
            f"fastmri_{meta['anatomy']}_{split}_s{meta['size']}_x{meta['acceleration']}"
            f"_{meta['selector']}_{noise_tag}.pt"
        )
        save_selection_cache(path, pairs, noisy_meta)
        paths[split] = path
    return paths
