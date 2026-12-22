"""Tests for Keras 3 QDL-CMFD layers, model, inference, and training scaffold."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

tf = pytest.importorskip("tensorflow")

from qdl_cmfd.cmfd.inference import mask_to_label_map, mask_to_rgb, predict_mask  # noqa: E402
from qdl_cmfd.cmfd.layers import (  # noqa: E402
    BilinearUpSampling2D,
    ChannelStdNorm,
    Preprocess,
    ResizeBack,
    SelfCorrelationPercPooling,
    get_custom_objects,
)
from qdl_cmfd.cmfd.model import (  # noqa: E402
    create_manipulation_subnetwork,
    create_qdlcmfd_model,
    create_similarity_subnetwork,
)
from qdl_cmfd.cmfd.training import (  # noqa: E402
    compute_pixel_metrics,
    discover_paired_samples,
    encode_mask_for_stage,
    split_samples,
    train_qdlcmfd,
)
from qdl_cmfd.config import TrainingConfig  # noqa: E402


@pytest.mark.tf
def test_chunked_self_correlation_matches_unchunked() -> None:
    rng = np.random.default_rng(0)
    x = tf.constant(rng.standard_normal((2, 6, 6, 8)).astype(np.float32))

    unchunked = SelfCorrelationPercPooling(nb_pools=12, chunk_size=None)
    chunked = SelfCorrelationPercPooling(nb_pools=12, chunk_size=7)

    y_ref = unchunked(x).numpy()
    y_chk = chunked(x).numpy()
    assert y_ref.shape == (2, 6, 6, 12)
    assert y_chk.shape == (2, 6, 6, 12)
    assert np.allclose(y_ref, y_chk, atol=1e-6, rtol=1e-6)


@pytest.mark.tf
def test_custom_layers_shapes_and_serialization() -> None:
    x = tf.random.uniform((1, 10, 12, 3), minval=0.0, maxval=255.0)
    norm = ChannelStdNorm()(x)
    assert norm.shape == x.shape

    up = BilinearUpSampling2D()(x)
    assert up.shape == (1, 20, 24, 3)

    rb = ResizeBack()([up, x])
    assert rb.shape == x.shape

    p_pass = Preprocess(target_size=(8, 8), mode="passthrough")(x)
    assert p_pass.shape == (1, 8, 8, 3)
    assert float(tf.reduce_max(p_pass)) > 1.0

    p_unit = Preprocess(target_size=(8, 8), mode="unit")(x)
    assert float(tf.reduce_max(p_unit)) <= 1.0

    p_vgg = Preprocess(target_size=(8, 8), mode="vgg16")(x)
    assert p_vgg.shape == (1, 8, 8, 3)

    assert "SelfCorrelationPercPooling" in get_custom_objects()


@pytest.mark.tf
def test_missing_weights_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        create_qdlcmfd_model(weight_file=tmp_path / "does_not_exist.hd5", input_size=(16, 16))


@pytest.mark.tf
def test_small_model_forward_and_keras_roundtrip(tmp_path: Path) -> None:
    # Small input keeps the 4x upsampling cascade fast on CPU (8 -> 16 -> 32 -> 64 -> 128).
    model = create_qdlcmfd_model(input_size=(16, 16), nb_pools=8, chunk_size=16)
    img = Image.fromarray(np.full((24, 20, 3), 100, dtype=np.uint8))
    pred = predict_mask(model, img)
    assert pred.shape == (24, 20, 3)
    assert np.allclose(pred.sum(axis=-1), 1.0, atol=1e-5)

    labels = mask_to_label_map(pred)
    assert labels.shape == (24, 20)
    rgb = mask_to_rgb(pred, hard=True)
    assert rgb.shape == (24, 20, 3)
    assert rgb.dtype == np.uint8

    # Confirm Keras 3 .keras save/reload round-trip succeeds cleanly.
    save_path = tmp_path / "roundtrip.keras"
    model.save(save_path)
    reloaded = tf.keras.models.load_model(save_path)
    pred2 = predict_mask(reloaded, img)
    assert np.allclose(pred, pred2, atol=1e-5)


@pytest.mark.tf
def test_training_scaffold_helpers_and_smoke(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    msk_dir = tmp_path / "masks"
    img_dir.mkdir()
    msk_dir.mkdir()

    rng = np.random.default_rng(1)
    for idx in range(4):
        im = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        mk = np.zeros((16, 16, 3), dtype=np.uint8)
        mk[:, :, 2] = 255  # background blue
        mk[2:6, 2:6] = [0, 255, 0]  # source green
        mk[8:12, 8:12] = [255, 0, 0]  # target red
        Image.fromarray(im).save(img_dir / f"sample_{idx}.png")
        Image.fromarray(mk).save(msk_dir / f"sample_{idx}.png")

    pairs = discover_paired_samples(img_dir, msk_dir)
    assert len(pairs) == 4
    train_p, val_p = split_samples(pairs, val_split=0.25, seed=42)
    assert len(train_p) == 3 and len(val_p) == 1

    mk_arr = np.asarray(Image.open(pairs[0].mask_path))
    assert encode_mask_for_stage(mk_arr, "similarity").shape == (16, 16, 1)
    assert encode_mask_for_stage(mk_arr, "manipulation").shape == (16, 16, 1)
    assert encode_mask_for_stage(mk_arr, "fusion").shape == (16, 16, 3)

    # Metrics sanity check (perfect match == 1.0).
    one_hot = encode_mask_for_stage(mk_arr, "fusion")[None, ...]
    metrics = compute_pixel_metrics(one_hot, one_hot)
    assert np.isclose(metrics.pixel_f1, 1.0)
    assert np.isclose(metrics.pixel_iou, 1.0)

    # Smoke test 1 epoch of manipulation subnetwork training + fusion stage with frozen subnetworks.
    cfg_man = TrainingConfig(
        stage="manipulation",
        input_size=(16, 16),
        batch_size=2,
        epochs=1,
        val_split=0.25,
        dice_loss_weight=0.5,
        output_dir=tmp_path / "runs_man",
    )
    history = train_qdlcmfd(pairs, cfg_man)
    assert "loss" in history and len(history["loss"]) == 1
    assert (tmp_path / "runs_man" / "qdlcmfd_manipulation_best.keras").is_file()

    cfg_fus = TrainingConfig(
        stage="fusion",
        input_size=(16, 16),
        nb_pools=8,
        chunk_size=16,
        batch_size=2,
        epochs=1,
        val_split=0.25,
        dice_loss_weight=0.25,
        freeze_subnetworks=True,
        output_dir=tmp_path / "runs_fus",
    )
    history_fus = train_qdlcmfd(pairs, cfg_fus)
    assert "loss" in history_fus and len(history_fus["loss"]) == 1
    assert (tmp_path / "runs_fus" / "qdlcmfd_fusion_best.keras").is_file()

    # Check nb_pools argument is actually honored on similarity subnetwork.
    sim = create_similarity_subnetwork(img_shape=(16, 16, 3), nb_pools=12, chunk_size=8)
    assert sim.get_layer("QDL-CMFD-S_corr_corr").nb_pools == 12
    man = create_manipulation_subnetwork(img_shape=(16, 16, 3))
    assert man.name == "QDL-CMFD-M_dconv"
