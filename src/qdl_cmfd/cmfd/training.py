"""Reproducible training and evaluation scaffold for QDL-CMFD.

Supports the three-stage BusterNet / QDL-CMFD training protocol:
1. ``similarity``: Trains the similarity subnetwork on binary similarity masks
   (``1`` where either source or target is present, ``0`` for background).
2. ``manipulation``: Trains the manipulation subnetwork on binary target masks
   (``1`` for forged/pasted target pixels, ``0`` otherwise).
3. ``fusion``: Trains the full dual-branch fusion model on 3-channel masks
   ordered as ``[target (R), source (G), background (B)]``.

Pair discovery matches images and masks by filename stem (e.g., ``images/img1.png``
and ``masks/img1.png``). Custom pair manifests can also be passed via CSV.
"""

from __future__ import annotations

import csv
import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import tensorflow as tf
from PIL import Image

from qdl_cmfd.cmfd.model import (
    create_manipulation_subnetwork,
    create_qdlcmfd_model,
    create_similarity_subnetwork,
)
from qdl_cmfd.config import TrainingConfig

logger = logging.getLogger(__name__)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class SamplePair:
    """A single paired (forged image, ground-truth mask) training sample."""

    image_path: Path
    mask_path: Path


@dataclass(frozen=True)
class EvaluationMetrics:
    """Pixel-level copy-move forgery detection metrics."""

    pixel_precision: float
    pixel_recall: float
    pixel_f1: float
    pixel_iou: float
    per_class_f1: dict[str, float]
    per_class_iou: dict[str, float]


def discover_paired_samples(images_dir: str | Path, masks_dir: str | Path) -> list[SamplePair]:
    """Match images in ``images_dir`` with masks in ``masks_dir`` by stem."""
    img_root = Path(images_dir)
    msk_root = Path(masks_dir)
    if not img_root.is_dir():
        raise FileNotFoundError(f"Images directory not found: {img_root}")
    if not msk_root.is_dir():
        raise FileNotFoundError(f"Masks directory not found: {msk_root}")

    mask_by_stem: dict[str, Path] = {}
    for p in sorted(msk_root.iterdir()):
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
            mask_by_stem[p.stem] = p

    pairs: list[SamplePair] = []
    for img_path in sorted(img_root.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in _IMAGE_EXTS:
            continue
        stem = img_path.stem
        mask_path = mask_by_stem.get(stem) or mask_by_stem.get(f"{stem}_mask")
        if mask_path is not None:
            pairs.append(SamplePair(image_path=img_path, mask_path=mask_path))

    if not pairs:
        raise ValueError(f"No matching image/mask pairs found in {img_root} and {msk_root}.")
    return pairs


def load_manifest_pairs(manifest_csv: str | Path) -> list[SamplePair]:
    """Load paired samples from a CSV with ``image_path,mask_path`` columns."""
    path = Path(manifest_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {path}")

    pairs: list[SamplePair] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"image_path", "mask_path"}.issubset(reader.fieldnames):
            raise ValueError("Manifest CSV must have 'image_path' and 'mask_path' columns.")
        for row in reader:
            img_p = Path(row["image_path"])
            msk_p = Path(row["mask_path"])
            if not img_p.is_file():
                raise FileNotFoundError(f"Manifest image not found: {img_p}")
            if not msk_p.is_file():
                raise FileNotFoundError(f"Manifest mask not found: {msk_p}")
            pairs.append(SamplePair(image_path=img_p, mask_path=msk_p))

    if not pairs:
        raise ValueError(f"Manifest CSV {path} contains no sample rows.")
    return pairs


def split_samples(
    pairs: list[SamplePair],
    val_split: float = 0.2,
    seed: int = 42,
) -> tuple[list[SamplePair], list[SamplePair]]:
    """Deterministically split sample pairs into ``(train_pairs, val_pairs)``."""
    if not (0.0 <= val_split < 1.0):
        raise ValueError(f"val_split must be in [0.0, 1.0), got {val_split}.")
    if len(pairs) < 2 or val_split == 0.0:
        return list(pairs), []

    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_split))
    val_count = min(val_count, len(shuffled) - 1)
    return shuffled[val_count:], shuffled[:val_count]


def encode_mask_for_stage(
    mask_arr: np.ndarray,
    stage: Literal["similarity", "manipulation", "fusion"],
) -> np.ndarray:
    """Convert an RGB or grayscale ground-truth mask into stage target tensor.

    For RGB masks, follows BusterNet / ``Method.jpg``:
        - channel 0 (R): target / forged
        - channel 1 (G): source / copied
        - channel 2 (B): background / pristine

    For grayscale masks: ``> 127`` is treated as target/forged region.
    """
    arr = np.asarray(mask_arr, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0

    if arr.ndim == 2:
        target = (arr > 0.5).astype(np.float32)
        source = np.zeros_like(target)
        background = 1.0 - target
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        # Argmax gives crisp one-hot class masks even after JPEG compression.
        cls = np.argmax(np.stack([r, g, b], axis=-1), axis=-1)
        target = (cls == 0).astype(np.float32)
        source = (cls == 1).astype(np.float32)
        background = (cls == 2).astype(np.float32)
    else:
        raise ValueError(f"Unsupported mask shape: {arr.shape}.")

    if stage == "similarity":
        return np.clip(target + source, 0.0, 1.0)[..., None]
    if stage == "manipulation":
        return target[..., None]
    if stage == "fusion":
        return np.stack([target, source, background], axis=-1)
    raise ValueError(f"Unsupported training stage: {stage!r}.")


def _load_pair_numpy(
    img_path: bytes,
    msk_path: bytes,
    height: int,
    width: int,
    stage: str,
) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(img_path.decode("utf-8")) as im:
        rgb = np.asarray(im.convert("RGB").resize((width, height), Image.Resampling.BILINEAR))
    with Image.open(msk_path.decode("utf-8")) as mk:
        raw_mask = np.asarray(mk.resize((width, height), Image.Resampling.NEAREST))

    target = encode_mask_for_stage(raw_mask, stage=stage)  # type: ignore[arg-type]
    return rgb.astype(np.float32), target.astype(np.float32)


def build_tf_dataset(
    pairs: list[SamplePair],
    *,
    input_size: tuple[int, int] = (256, 256),
    stage: Literal["similarity", "manipulation", "fusion"] = "fusion",
    batch_size: int = 4,
    shuffle: bool = True,
    augment: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Build a ``tf.data.Dataset`` yielding ``(image_float32_0_255, target_mask)``."""
    height, width = input_size
    out_channels = 3 if stage == "fusion" else 1

    img_paths = [str(p.image_path) for p in pairs]
    msk_paths = [str(p.mask_path) for p in pairs]
    ds = tf.data.Dataset.from_tensor_slices((img_paths, msk_paths))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(pairs), seed=seed, reshuffle_each_iteration=True)

    def _py_load(ip: tf.Tensor, mp: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        img, tgt = tf.numpy_function(
            func=lambda a, b: _load_pair_numpy(a, b, height, width, stage),
            inp=[ip, mp],
            Tout=[tf.float32, tf.float32],
        )
        img.set_shape((height, width, 3))
        tgt.set_shape((height, width, out_channels))
        return img, tgt

    ds = ds.map(_py_load, num_parallel_calls=tf.data.AUTOTUNE)

    if augment:

        def _augment(img: tf.Tensor, tgt: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            if tf.random.uniform(()) > 0.5:
                img = tf.image.flip_left_right(img)
                tgt = tf.image.flip_left_right(tgt)
            if tf.random.uniform(()) > 0.5:
                img = tf.image.flip_up_down(img)
                tgt = tf.image.flip_up_down(tgt)
            return img, tgt

        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def soft_dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1e-6) -> tf.Tensor:
    """Mean soft Dice loss across batch and classes."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    axes = (1, 2)
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    denom = tf.reduce_sum(y_true + y_pred, axis=axes)
    dice = (2.0 * intersection + smooth) / (denom + smooth)
    return 1.0 - tf.reduce_mean(dice)


def _align_pred_to_target(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    target_hw = tf.shape(y_true)[1:3]
    pred_hw = tf.shape(y_pred)[1:3]
    return tf.cond(
        tf.reduce_all(tf.equal(target_hw, pred_hw)),
        lambda: y_pred,
        lambda: tf.image.resize(y_pred, target_hw, method=tf.image.ResizeMethod.BILINEAR),
    )


def build_training_loss(
    stage: Literal["similarity", "manipulation", "fusion"],
    dice_loss_weight: float = 0.0,
) -> tf.keras.losses.Loss | object:
    """Construct the stage-appropriate loss (cross-entropy + optional soft Dice).

    Automatically resizes ``y_pred`` to ``y_true``'s spatial resolution when
    training standalone similarity/manipulation subnetworks (whose published
    4x upsampling cascade outputs 8x the input dimensions).
    """
    base_loss = (
        tf.keras.losses.CategoricalCrossentropy()
        if stage == "fusion"
        else tf.keras.losses.BinaryCrossentropy()
    )
    w = float(dice_loss_weight)

    @tf.keras.utils.register_keras_serializable(package="qdl_cmfd")
    def stage_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        aligned_pred = _align_pred_to_target(y_true, y_pred)
        total = base_loss(y_true, aligned_pred)
        if w > 0.0:
            total = total + w * soft_dice_loss(y_true, aligned_pred)
        return total

    if stage == "fusion" and w <= 0.0:
        return base_loss
    return stage_loss


@tf.keras.utils.register_keras_serializable(package="qdl_cmfd")
class ResizedBinaryAccuracy(tf.keras.metrics.BinaryAccuracy):
    """Binary accuracy that aligns ``y_pred`` spatial dims to ``y_true``."""

    def update_state(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        sample_weight: tf.Tensor | None = None,
    ) -> None:
        aligned = _align_pred_to_target(y_true, y_pred)
        super().update_state(y_true, aligned, sample_weight=sample_weight)


def compute_pixel_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    class_names: tuple[str, ...] = ("target", "source", "background"),
) -> EvaluationMetrics:
    """Compute pixel-level Precision, Recall, F1, and IoU for 3-class masks."""
    gt = np.asarray(y_true)
    pr = np.asarray(y_pred)
    gt_labels = np.argmax(gt, axis=-1) if gt.ndim == 4 else gt
    pr_labels = np.argmax(pr, axis=-1) if pr.ndim == 4 else pr

    eps = 1e-8
    per_f1: dict[str, float] = {}
    per_iou: dict[str, float] = {}
    for idx, cname in enumerate(class_names):
        tp = float(np.sum((gt_labels == idx) & (pr_labels == idx)))
        fp = float(np.sum((gt_labels != idx) & (pr_labels == idx)))
        fn = float(np.sum((gt_labels == idx) & (pr_labels != idx)))
        per_f1[cname] = (2.0 * tp) / max(2.0 * tp + fp + fn, eps)
        per_iou[cname] = tp / max(tp + fp + fn, eps)

    # Forged pixel metrics (union of target + source vs background).
    gt_fg = gt_labels != (len(class_names) - 1)
    pr_fg = pr_labels != (len(class_names) - 1)
    tp = float(np.sum(gt_fg & pr_fg))
    fp = float(np.sum(~gt_fg & pr_fg))
    fn = float(np.sum(gt_fg & ~pr_fg))
    precision = tp / max(tp + fp, eps)
    recall = tp / max(tp + fn, eps)
    f1 = (2.0 * precision * recall) / max(precision + recall, eps)
    iou = tp / max(tp + fp + fn, eps)

    return EvaluationMetrics(
        pixel_precision=precision,
        pixel_recall=recall,
        pixel_f1=f1,
        pixel_iou=iou,
        per_class_f1=per_f1,
        per_class_iou=per_iou,
    )


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and TensorFlow RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_stage_model(
    config: TrainingConfig,
    *,
    init_weights: str | Path | None = None,
    similarity_weights: str | Path | None = None,
    manipulation_weights: str | Path | None = None,
) -> tf.keras.Model:
    """Instantiate and compile the model for the requested training stage."""
    img_shape = (config.input_size[0], config.input_size[1], 3)

    if config.stage == "similarity":
        model = create_similarity_subnetwork(
            img_shape=img_shape,
            nb_pools=config.nb_pools,
            chunk_size=config.chunk_size,
        )
    elif config.stage == "manipulation":
        model = create_manipulation_subnetwork(img_shape=img_shape)
    elif config.stage == "fusion":
        model = create_qdlcmfd_model(
            weight_file=None,
            input_size=config.input_size,
            nb_pools=config.nb_pools,
            chunk_size=config.chunk_size,
            preprocess_mode=config.preprocess_mode,
        )
        sim_layer = model.get_layer("QDL-CMFD-S")
        man_layer = next(
            (layer for layer in model.layers if layer.name in ("QDL-CMFD-M", "QDL-CMFD-M_dconv")),
            None,
        )
        if man_layer is None:
            raise ValueError("Could not locate manipulation subnetwork layer in fusion model.")

        if similarity_weights is not None:
            sim_path = Path(similarity_weights)
            if not sim_path.is_file():
                raise FileNotFoundError(f"Similarity weights not found: {sim_path}")
            sim_layer.load_weights(str(sim_path))
        if manipulation_weights is not None:
            man_path = Path(manipulation_weights)
            if not man_path.is_file():
                raise FileNotFoundError(f"Manipulation weights not found: {man_path}")
            man_layer.load_weights(str(man_path))
        if config.freeze_subnetworks:
            sim_layer.trainable = False
            man_layer.trainable = False
    else:
        raise ValueError(f"Unsupported stage: {config.stage!r}.")

    if init_weights is not None:
        wpath = Path(init_weights)
        if not wpath.is_file():
            raise FileNotFoundError(f"Initial weights not found: {wpath}")
        model.load_weights(str(wpath))

    loss_fn = build_training_loss(config.stage, dice_loss_weight=config.dice_loss_weight)
    metrics: list[object] = (
        ["accuracy"] if config.stage == "fusion" else [ResizedBinaryAccuracy(name="accuracy")]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss=loss_fn,
        metrics=metrics,
    )
    return model


def train_qdlcmfd(
    pairs: list[SamplePair],
    config: TrainingConfig,
    *,
    init_weights: str | Path | None = None,
    similarity_weights: str | Path | None = None,
    manipulation_weights: str | Path | None = None,
) -> dict[str, list[float]]:
    """Run reproducible training for one stage and save best checkpoint + metadata."""
    set_global_seed(config.seed)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_pairs, val_pairs = split_samples(pairs, val_split=config.val_split, seed=config.seed)
    train_ds = build_tf_dataset(
        train_pairs,
        input_size=config.input_size,
        stage=config.stage,
        batch_size=config.batch_size,
        shuffle=True,
        augment=config.augment,
        seed=config.seed,
    )
    val_ds = (
        build_tf_dataset(
            val_pairs,
            input_size=config.input_size,
            stage=config.stage,
            batch_size=config.batch_size,
            shuffle=False,
            augment=False,
            seed=config.seed,
        )
        if val_pairs
        else None
    )

    model = build_stage_model(
        config,
        init_weights=init_weights,
        similarity_weights=similarity_weights,
        manipulation_weights=manipulation_weights,
    )

    monitor = "val_loss" if val_ds is not None else "loss"
    ckpt_path = out_dir / f"qdlcmfd_{config.stage}_best.keras"
    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor=monitor,
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=config.early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=config.reduce_lr_factor,
            patience=config.reduce_lr_patience,
            min_lr=config.min_lr,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(out_dir / f"history_{config.stage}.csv")),
    ]

    meta = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()},
        "train_samples": len(train_pairs),
        "val_samples": len(val_pairs),
    }
    (out_dir / f"run_config_{config.stage}.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    logger.info(
        "Training stage=%s on %d train / %d val samples for %d epochs",
        config.stage,
        len(train_pairs),
        len(val_pairs),
        config.epochs,
    )
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.epochs,
        callbacks=callbacks,
        shuffle=False,
    )
    return {k: [float(v) for v in vals] for k, vals in history.history.items()}
