"""Utilities for image loading, preprocessing, tensor conversion, and device selection."""

from __future__ import annotations

import os
from typing import Tuple, Union, Optional
from PIL import Image
import torch
import torchvision.transforms.functional as TF
import numpy as np


def get_device() -> torch.device:
    """Select best available computing device: CUDA, MPS (Apple Silicon), or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def load_and_preprocess_image(
    image_path: str,
    size: Optional[Tuple[int, int]] = (128, 128),
    device: Union[str, torch.device] = "cpu",
    grayscale: bool = False,
) -> torch.Tensor:
    """Load an image (RGB or grayscale), optionally resize and centre-crop, and return normalised tensor.

    Args:
        image_path: Path to the input image (.jpg, .png, etc.).
        size: Target (height, width) for center crop or resize. If None, keeps original size.
        device: Target torch device.
        grayscale: If True, converts image to single-channel grayscale ('L').

    Returns:
        Tensor of shape (1, C, H, W) with pixel values in [0, 1], where C=1 if grayscale else C=3.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    mode = "L" if grayscale else "RGB"
    pil_img = Image.open(image_path).convert(mode)
    tensor = TF.to_tensor(pil_img)  # Shape (C, H, W) in [0, 1]

    if size is not None:
        target_h, target_w = size
        _, h, w = tensor.shape
        # Preserve aspect ratio before cropping: resize smaller edge to match target
        scale = max(target_h / h, target_w / w)
        new_h, new_w = int(round(h * scale)), int(round(w * scale))
        tensor = TF.resize(tensor, [new_h, new_w], antialias=True)
        tensor = TF.center_crop(tensor, [target_h, target_w])

    tensor = tensor.unsqueeze(0).to(device)
    return tensor


def tensor_to_numpy(
    u: torch.Tensor,
    clamp: bool = True,
) -> np.ndarray:
    """Convert an image tensor of shape (1, C, H, W) or (C, H, W) to a NumPy array (H, W, C).

    Args:
        u: Image tensor.
        clamp: If True, clamps values to [0, 1] for visual display.

    Returns:
        NumPy array of shape (H, W, C) with float values in [0, 1].
    """
    if u.ndim == 4:
        u = u.squeeze(0)
    u_np = u.detach().cpu().permute(1, 2, 0).numpy()

    if clamp:
        u_np = np.clip(u_np, 0.0, 1.0)

    # If single-channel, squeeze to (H, W)
    if u_np.shape[2] == 1:
        u_np = u_np.squeeze(2)

    return u_np
