"""Inference and mask conversion utilities for QDL-CMFD."""

from __future__ import annotations

import numpy as np

from qdl_cmfd.image_io import ImageLike, to_rgb_float32

# Default BusterNet / Method.jpg 3-class RGB convention:
#   0 = Red   -> Target / forged region
#   1 = Green -> Source / copied region
#   2 = Blue  -> Background / pristine region
DEFAULT_CHANNEL_COLORS: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]] = (
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
)


def prepare_rgb_image(image: ImageLike) -> np.ndarray:
    """Convert any supported image input to contiguous ``(H, W, 3)`` ``float32`` in ``[0, 255]``."""
    return to_rgb_float32(image)


def predict_mask(model: object, image: ImageLike) -> np.ndarray:
    """Run single-image inference and return a ``(H, W, 3)`` probability mask.

    Uses direct ``model(batch, training=False)`` invocation instead of
    ``model.predict`` to avoid single-sample tracing overhead and memory leaks.
    """
    rgb = prepare_rgb_image(image)
    batch = np.expand_dims(rgb, axis=0)
    output = model(batch, training=False)  # type: ignore[operator]
    pred = output.numpy() if hasattr(output, "numpy") else np.asarray(output)
    return np.asarray(pred[0], dtype=np.float32)


def QDLCMFD_decoder(model: object, rgb: ImageLike) -> np.ndarray:  # noqa: N802
    """Backward-compatible alias matching the original notebook API."""
    return predict_mask(model, rgb)


def mask_to_label_map(pred_mask: np.ndarray) -> np.ndarray:
    """Convert a ``(H, W, C)`` softmax mask into a 2D integer label map via argmax."""
    arr = np.asarray(pred_mask)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D mask (H, W, C), got shape {arr.shape}.")
    return np.argmax(arr, axis=-1).astype(np.uint8)


def mask_to_rgb(
    pred_mask: np.ndarray,
    *,
    hard: bool = True,
    colors: tuple[tuple[int, int, int], ...] = DEFAULT_CHANNEL_COLORS,
) -> np.ndarray:
    """Render a 3-class prediction mask as a ``uint8`` RGB image.

    If ``hard=True``, applies argmax and maps each class index to ``colors``.
    If ``hard=False``, clips soft probabilities directly to ``[0, 255]``.
    """
    arr = np.asarray(pred_mask, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel mask (H, W, 3), got shape {arr.shape}.")
    if not hard:
        return np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)

    labels = mask_to_label_map(arr)
    rgb = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for class_idx, color in enumerate(colors):
        rgb[labels == class_idx] = color
    return rgb
