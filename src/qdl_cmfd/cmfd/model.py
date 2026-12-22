"""QDL-CMFD dual-branch CNN architecture and strict weight loader.

Architecture fidelity notes:
- Preserves original weight-bearing layer names (``QDL-CMFD-S_cnn_c1..c3``,
  ``QDL-CMFD-M_cnn_c1..c3``, ``_dconv_*``, ``fusion_*``, ``pred_mask``) and
  submodel naming (``QDL-CMFD-M_dconv``) for compatibility with existing
  ``QDL-CMFD-Model.hd5`` checkpoints.
- Replaces ``Conv2D(..., activation=LeakyReLU())`` with ``activation="linear"``
  followed by explicit ``LeakyReLU(negative_slope=0.3)`` layers (matching
  TF 2.x default ``alpha=0.3``) so Keras 3 serialization works reliably.
- Passes ``nb_pools`` explicitly to ``SelfCorrelationPercPooling`` (fixing the
  ignored parameter bug in the original notebook; default remains ``256``).
- Preserves the 4x ``BilinearUpSampling2D`` cascade inherited from BusterNet
  after the single 2x2 ``MaxPooling2D`` stage (note: on a 256x256 input, the
  decoder feature map expands 128 -> 256 -> 512 -> 1024 -> 2048 before
  ``ResizeBack`` restores the input resolution).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import regularizers
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Concatenate,
    Conv2D,
    Input,
    LeakyReLU,
    MaxPooling2D,
)
from tensorflow.keras.models import Model

from qdl_cmfd.cmfd.layers import (
    BilinearUpSampling2D,
    ChannelStdNorm,
    Preprocess,
    ResizeBack,
    SelfCorrelationPercPooling,
)

logger = logging.getLogger(__name__)

_DEFAULT_PATCH_LIST: tuple[tuple[int, int], ...] = ((1, 1), (3, 3), (5, 5))
_FINAL_PATCH_LIST: tuple[tuple[int, int], ...] = ((5, 5), (7, 7), (11, 11))


def bn_inception(
    x: tf.Tensor,
    nb_inc: int = 16,
    inc_filt_list: Sequence[tuple[int, int]] = _DEFAULT_PATCH_LIST,
    name: str = "uinc",
) -> tf.Tensor:
    """Multi-scale Inception block followed by BatchNorm and ReLU."""
    uc_list = [
        Conv2D(nb_inc, ftuple, activation="linear", padding="same", name=f"{name}_c{idx}")(x)
        for idx, ftuple in enumerate(inc_filt_list)
    ]
    uc_merge = (
        Concatenate(axis=-1, name=f"{name}_merge")(uc_list) if len(uc_list) > 1 else uc_list[0]
    )
    uc_norm = BatchNormalization(name=f"{name}_bn")(uc_merge)
    return Activation("relu", name=f"{name}_re")(uc_norm)


def _conv_lrelu_bn(
    x: tf.Tensor,
    filters: int,
    conv_name: str,
    bn_name: str,
    lrelu_name: str,
    slope: float,
) -> tf.Tensor:
    x = Conv2D(
        filters,
        (3, 3),
        activation="linear",
        kernel_regularizer=regularizers.L1L2(l2=1e-4),
        padding="same",
        name=conv_name,
    )(x)
    x = LeakyReLU(negative_slope=slope, name=lrelu_name)(x)
    return BatchNormalization(axis=-1, name=bn_name)(x)


def create_similarity_subnetwork(
    img_shape: tuple[int, int, int] = (256, 256, 3),
    nb_pools: int | None = 256,
    chunk_size: int | None = 512,
    leaky_relu_slope: float = 0.3,
    name: str = "QDL-CMFD-S",
) -> Model:
    """Build the QDL-CMFD similarity detection subnetwork."""
    img_input = Input(shape=img_shape, name=f"{name}_in")
    bname = f"{name}_cnn"

    x = _conv_lrelu_bn(img_input, 64, f"{bname}_c1", f"{bname}_b1", f"{bname}_l1", leaky_relu_slope)
    x = _conv_lrelu_bn(x, 256, f"{bname}_c2", f"{bname}_b2", f"{bname}_l2", leaky_relu_slope)
    x = _conv_lrelu_bn(x, 512, f"{bname}_c3", f"{bname}_b3", f"{bname}_l3", leaky_relu_slope)
    x = MaxPooling2D((2, 2), strides=(2, 2), name=f"{bname}_mp")(x)
    x = ChannelStdNorm(name=f"{bname}_sn")(x)

    bname = f"{name}_corr"
    xcorr = SelfCorrelationPercPooling(
        nb_pools=nb_pools, chunk_size=chunk_size, name=f"{bname}_corr"
    )(x)
    xn = BatchNormalization(name=f"{bname}_bn")(xcorr)

    # Preserve exact 4x upsampling cascade from the published architecture.
    bname = f"{name}_dconv"
    f16 = bn_inception(xn, 8, _DEFAULT_PATCH_LIST, name=f"{bname}_mpf")
    f32 = BilinearUpSampling2D(name=f"{bname}_bx2")(f16)
    dx32 = bn_inception(f32, 6, _DEFAULT_PATCH_LIST, name=f"{bname}_dx2")
    f64a = BilinearUpSampling2D(name=f"{bname}_bx4a")(f32)
    f64b = BilinearUpSampling2D(name=f"{bname}_bx4b")(dx32)
    f64 = Concatenate(axis=-1, name=f"{name}_dx4_m")([f64a, f64b])
    dx64 = bn_inception(f64, 4, _DEFAULT_PATCH_LIST, name=f"{bname}_dx4")
    f128a = BilinearUpSampling2D(name=f"{bname}_bx8a")(f64a)
    f128b = BilinearUpSampling2D(name=f"{bname}_bx8b")(dx64)
    f128 = Concatenate(axis=-1, name=f"{name}_dx8_m")([f128a, f128b])
    dx128 = bn_inception(f128, 2, _DEFAULT_PATCH_LIST, name=f"{bname}_dx8")
    f256a = BilinearUpSampling2D(name=f"{bname}_bx16a")(f128a)
    f256b = BilinearUpSampling2D(name=f"{bname}_bx16b")(dx128)
    f256 = Concatenate(axis=-1, name=f"{name}_dx16_m")([f256a, f256b])
    dx256 = bn_inception(f256, 2, _DEFAULT_PATCH_LIST, name=f"{bname}_dx16")
    fm256 = Concatenate(axis=-1, name=f"{name}_mfeat")([f256a, dx256])
    masks = bn_inception(fm256, 2, _FINAL_PATCH_LIST, name=f"{bname}_dxF")

    pred_mask = Conv2D(1, (3, 3), activation="sigmoid", name=f"{name}_pred_mask", padding="same")(
        masks
    )
    return Model(inputs=img_input, outputs=pred_mask, name=name)


def create_manipulation_subnetwork(
    img_shape: tuple[int, int, int] = (256, 256, 3),
    leaky_relu_slope: float = 0.3,
    name: str = "QDL-CMFD-M",
    preserve_legacy_model_name: bool = True,
) -> Model:
    """Build the QDL-CMFD manipulation detection subnetwork."""
    img_input = Input(shape=img_shape, name=f"{name}_in")
    bname = f"{name}_cnn"

    x = _conv_lrelu_bn(img_input, 64, f"{bname}_c1", f"{bname}_b1", f"{bname}_l1", leaky_relu_slope)
    x = _conv_lrelu_bn(x, 256, f"{bname}_c2", f"{bname}_b2", f"{bname}_l2", leaky_relu_slope)
    x = _conv_lrelu_bn(x, 512, f"{bname}_c3", f"{bname}_b3", f"{bname}_l3", leaky_relu_slope)
    x = MaxPooling2D((2, 2), strides=(2, 2), name=f"{bname}_mp")(x)

    bname = f"{name}_dconv"
    f16 = bn_inception(x, 8, _DEFAULT_PATCH_LIST, name=f"{bname}_mpf")
    f32 = BilinearUpSampling2D(name=f"{bname}_bx2")(f16)
    dx32 = bn_inception(f32, 6, _DEFAULT_PATCH_LIST, name=f"{bname}_dx2")
    f64 = BilinearUpSampling2D(name=f"{bname}_bx4")(dx32)
    dx64 = bn_inception(f64, 4, _DEFAULT_PATCH_LIST, name=f"{bname}_dx4")
    f128 = BilinearUpSampling2D(name=f"{bname}_bx8")(dx64)
    dx128 = bn_inception(f128, 2, _DEFAULT_PATCH_LIST, name=f"{bname}_dx8")
    f256 = BilinearUpSampling2D(name=f"{bname}_bx16")(dx128)
    dx256 = bn_inception(f256, 2, _FINAL_PATCH_LIST, name=f"{bname}_dx16")

    pred_mask = Conv2D(1, (3, 3), activation="sigmoid", name=f"{bname}_pred_mask", padding="same")(
        dx256
    )
    model_name = bname if preserve_legacy_model_name else name
    return Model(inputs=img_input, outputs=pred_mask, name=model_name)


def create_qdlcmfd_model(
    weight_file: str | Path | None = None,
    *,
    input_size: tuple[int, int] = (256, 256),
    nb_pools: int | None = 256,
    chunk_size: int | None = 512,
    preprocess_mode: str = "passthrough",
    leaky_relu_slope: float = 0.3,
    by_name: bool = False,
    skip_mismatch: bool = False,
) -> Model:
    """Build the full dual-branch QDL-CMFD fusion model.

    Raises:
        FileNotFoundError: If ``weight_file`` is provided but does not exist.
    """
    img_shape = (input_size[0], input_size[1], 3)
    similarity_subnetwork = create_similarity_subnetwork(
        img_shape=img_shape,
        nb_pools=nb_pools,
        chunk_size=chunk_size,
        leaky_relu_slope=leaky_relu_slope,
    )
    manipulation_subnetwork = create_manipulation_subnetwork(
        img_shape=img_shape,
        leaky_relu_slope=leaky_relu_slope,
    )

    sim_features = Model(
        inputs=similarity_subnetwork.inputs,
        outputs=similarity_subnetwork.layers[-2].output,
        name=similarity_subnetwork.name,
    )
    man_features = Model(
        inputs=manipulation_subnetwork.inputs,
        outputs=manipulation_subnetwork.layers[-2].output,
        name=manipulation_subnetwork.name,
    )

    img_raw = Input(shape=(None, None, 3), name="image_in")
    img_in = Preprocess(target_size=input_size, mode=preprocess_mode, name="preprocess")(img_raw)
    branch_sim = sim_features(img_in)
    branch_man = man_features(img_in)
    merged = Concatenate(axis=-1, name="merge")([branch_sim, branch_man])
    fused = bn_inception(merged, 3, name="fusion")
    mask_out = Conv2D(3, (3, 3), padding="same", activation="softmax", name="pred_mask")(fused)
    mask_out = ResizeBack(name="restore")([mask_out, img_raw])

    model = Model(inputs=img_raw, outputs=mask_out, name="QDL-CMFD")
    if weight_file is not None:
        wpath = Path(weight_file)
        if not wpath.is_file():
            raise FileNotFoundError(f"QDL-CMFD weight file not found: {wpath}")
        if by_name:
            model.load_weights(str(wpath), by_name=True, skip_mismatch=skip_mismatch)
        else:
            model.load_weights(str(wpath))
        logger.info("Loaded QDL-CMFD weights from %s", wpath)
    return model


def create_QDLCMFD_test_model(weight_file: str | Path | None = None) -> Model:  # noqa: N802
    """Backward-compatible alias matching the original notebook API."""
    return create_qdlcmfd_model(weight_file=weight_file)
