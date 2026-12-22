"""Shared image loading and normalization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

import numpy as np
from PIL import Image

ImageLike: TypeAlias = str | Path | Image.Image | np.ndarray


def load_image_array(image: ImageLike) -> np.ndarray:
    """Load an image path, PIL image, or ndarray into a NumPy array.

    Raises:
        FileNotFoundError: If ``image`` is a path that does not exist.
        TypeError: If ``image`` is not a supported image representation.
        ValueError: If the resulting array is empty or has invalid rank.
    """
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            arr = np.asarray(img)
    elif isinstance(image, Image.Image):
        arr = np.asarray(image)
    elif isinstance(image, np.ndarray):
        arr = image
    else:
        raise TypeError(
            f"Expected path, PIL.Image.Image, or numpy.ndarray; got {type(image).__name__}."
        )

    if arr.size == 0:
        raise ValueError("Input image is empty.")
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}.")
    return arr


def _scale_to_unit_float(arr: np.ndarray) -> np.ndarray:
    """Convert integer or floating image data to float64 in [0.0, 1.0]."""
    if np.issubdtype(arr.dtype, np.uint8):
        return arr.astype(np.float64) / 255.0
    if np.issubdtype(arr.dtype, np.uint16):
        return arr.astype(np.float64) / 65535.0
    if np.issubdtype(arr.dtype, np.bool_):
        return arr.astype(np.float64)
    arr_f = arr.astype(np.float64)
    if not np.isfinite(arr_f).all():
        raise ValueError("Input image contains NaN or Inf values.")
    if arr_f.max() > 1.0:
        max_val = 65535.0 if arr_f.max() > 255.0 else 255.0
        arr_f = arr_f / max_val
    return np.clip(arr_f, 0.0, 1.0)


def to_grayscale_float(image: ImageLike) -> np.ndarray:
    """Convert an image (L, LA, RGB, RGBA) to a 2D float64 array in [0.0, 1.0]."""
    arr = load_image_array(image)
    arr_f = _scale_to_unit_float(arr)

    if arr_f.ndim == 2:
        return arr_f

    channels = arr_f.shape[2]
    if channels == 1:
        return arr_f[:, :, 0]
    if channels == 2:
        # Grayscale + alpha: composite over white background.
        gray, alpha = arr_f[:, :, 0], arr_f[:, :, 1]
        return gray * alpha + (1.0 - alpha)
    if channels == 4:
        alpha = arr_f[:, :, 3:4]
        rgb = arr_f[:, :, :3] * alpha + (1.0 - alpha)
    elif channels == 3:
        rgb = arr_f
    else:
        raise ValueError(f"Unsupported channel count for grayscale conversion: {channels}.")

    # ITU-R BT.601 luminance weights (matches scikit-image rgb2gray).
    return 0.2125 * rgb[:, :, 0] + 0.7154 * rgb[:, :, 1] + 0.0721 * rgb[:, :, 2]


def to_rgb_uint8(image: ImageLike) -> np.ndarray:
    """Convert an image to contiguous RGB ``uint8`` array of shape ``(H, W, 3)``."""
    arr = load_image_array(image)
    if arr.ndim == 2:
        gray = (_scale_to_unit_float(arr) * 255.0).round().astype(np.uint8)
        return np.stack([gray, gray, gray], axis=-1)

    channels = arr.shape[2]
    if channels == 1:
        gray = (_scale_to_unit_float(arr[:, :, 0]) * 255.0).round().astype(np.uint8)
        return np.stack([gray, gray, gray], axis=-1)
    if channels == 2:
        arr_f = _scale_to_unit_float(arr)
        gray = arr_f[:, :, 0] * arr_f[:, :, 1] + (1.0 - arr_f[:, :, 1])
        gray_u8 = (gray * 255.0).round().astype(np.uint8)
        return np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
    if channels == 3:
        if arr.dtype == np.uint8:
            return np.ascontiguousarray(arr)
        return np.ascontiguousarray((_scale_to_unit_float(arr) * 255.0).round().astype(np.uint8))
    if channels == 4:
        arr_f = _scale_to_unit_float(arr)
        alpha = arr_f[:, :, 3:4]
        rgb = arr_f[:, :, :3] * alpha + (1.0 - alpha)
        return np.ascontiguousarray((rgb * 255.0).round().astype(np.uint8))

    raise ValueError(f"Unsupported channel count for RGB conversion: {channels}.")


def to_rgb_float32(image: ImageLike) -> np.ndarray:
    """Convert an image to contiguous RGB ``float32`` array in [0.0, 255.0]."""
    return np.ascontiguousarray(to_rgb_uint8(image), dtype=np.float32)
