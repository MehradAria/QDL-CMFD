"""Keras 3 / TensorFlow 2.16+ compatible custom layers for QDL-CMFD.

All layers implement ``get_config()`` and are registered via
``register_keras_serializable(package="qdl_cmfd")`` for reliable saving and
reloading. Removed Keras 2 backend helpers (``K.int_shape``,
``K.permute_dimensions``, ``K.dtype``) have been replaced with pure ``tf.*`` ops.
"""

from __future__ import annotations

from typing import Any

import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_preprocess_input
from tensorflow.keras.layers import Layer


@tf.keras.utils.register_keras_serializable(package="qdl_cmfd")
class ChannelStdNorm(Layer):
    """Zero-mean, unit-variance normalization along the channel axis."""

    def __init__(self, eps: float = 1e-4, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eps = float(eps)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        avg = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        std = tf.maximum(self.eps, tf.math.reduce_std(inputs, axis=-1, keepdims=True))
        return (inputs - avg) / std

    def compute_output_shape(self, input_shape: tuple[int | None, ...]) -> tuple[int | None, ...]:
        return tuple(input_shape)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"eps": self.eps})
        return config


@tf.keras.utils.register_keras_serializable(package="qdl_cmfd")
class SelfCorrelationPercPooling(Layer):
    """Row-chunked self-correlation with sorted percentile pooling.

    Computes the exact same output as the original dense implementation:
    for every spatial location, correlates its normalized feature vector against
    all ``H * W`` locations, sorts in descending order, and gathers ``nb_pools``
    evenly spaced ranks spanning ``[1, H*W - 1]``.

    When ``chunk_size`` is set (default: ``512``), correlations and ``top_k``
    sorting run in row chunks to reduce peak memory by roughly 16x at 128x128
    resolution without changing numerical results.
    """

    def __init__(
        self,
        nb_pools: int | None = 256,
        chunk_size: int | None = 512,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if nb_pools is not None and nb_pools < 1:
            raise ValueError(f"nb_pools must be >= 1 or None, got {nb_pools}.")
        if chunk_size is not None and chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1 or None, got {chunk_size}.")
        self.nb_pools = nb_pools
        self.chunk_size = chunk_size

    def _compute_ranks(self, nb_maps: tf.Tensor) -> tf.Tensor:
        start = tf.where(nb_maps > 1, 1.0, 0.0)
        end = tf.cast(tf.maximum(nb_maps - 1, 0), tf.float32)
        if self.nb_pools is not None:
            return tf.cast(tf.round(tf.linspace(start, end, self.nb_pools)), tf.int32)
        return tf.range(tf.cast(start, tf.int32), nb_maps, dtype=tf.int32)

    def _pool_chunk(
        self,
        x_chunk: tf.Tensor,
        x_3d: tf.Tensor,
        nb_maps: tf.Tensor,
        nb_feats_f: tf.Tensor,
        ranks: tf.Tensor,
    ) -> tf.Tensor:
        corr = tf.matmul(x_chunk, x_3d, transpose_a=False, transpose_b=True) / nb_feats_f
        sorted_corr, _ = tf.nn.top_k(corr, k=nb_maps, sorted=True)
        return tf.gather(sorted_corr, ranks, axis=2)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        shape_dyn = tf.shape(inputs)
        batch_size = shape_dyn[0]
        nb_rows = shape_dyn[1]
        nb_cols = shape_dyn[2]
        nb_feats = shape_dyn[3]
        nb_maps = nb_rows * nb_cols
        nb_feats_f = tf.cast(nb_feats, inputs.dtype)

        x_3d = tf.reshape(inputs, [batch_size, nb_maps, nb_feats])
        ranks = self._compute_ranks(nb_maps)
        out_ch = tf.shape(ranks)[0]

        if self.chunk_size is None:
            pooled = self._pool_chunk(x_3d, x_3d, nb_maps, nb_feats_f, ranks)
        else:
            chunk = self.chunk_size
            num_chunks = (nb_maps + chunk - 1) // chunk
            ta = tf.TensorArray(dtype=inputs.dtype, size=num_chunks, infer_shape=False)

            def cond(idx: tf.Tensor, _: tf.TensorArray) -> tf.Tensor:
                return idx < num_chunks

            def body(idx: tf.Tensor, arr: tf.TensorArray) -> tuple[tf.Tensor, tf.TensorArray]:
                start = idx * chunk
                end = tf.minimum(start + chunk, nb_maps)
                x_chunk = x_3d[:, start:end, :]
                pooled_chunk = self._pool_chunk(x_chunk, x_3d, nb_maps, nb_feats_f, ranks)
                return idx + 1, arr.write(idx, pooled_chunk)

            _, ta_final = tf.while_loop(cond, body, [tf.constant(0), ta])

            def _concat_cond(i: tf.Tensor, _: tf.Tensor) -> tf.Tensor:
                return i < num_chunks

            def _concat_body(i: tf.Tensor, acc: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
                return i + 1, tf.concat([acc, ta_final.read(i)], axis=1)

            init_acc = ta_final.read(0)
            _, pooled = tf.while_loop(
                _concat_cond,
                _concat_body,
                [tf.constant(1), init_acc],
                shape_invariants=[
                    tf.TensorShape([]),
                    tf.TensorShape([None, None, None]),
                ],
            )

        return tf.reshape(pooled, [batch_size, nb_rows, nb_cols, out_ch])

    def compute_output_shape(self, input_shape: tuple[int | None, ...]) -> tuple[int | None, ...]:
        bsize, nb_rows, nb_cols, _ = input_shape
        if self.nb_pools is not None:
            nb_pools: int | None = self.nb_pools
        elif nb_rows is not None and nb_cols is not None:
            nb_pools = max(1, nb_rows * nb_cols - 1)
        else:
            nb_pools = None
        return (bsize, nb_rows, nb_cols, nb_pools)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"nb_pools": self.nb_pools, "chunk_size": self.chunk_size})
        return config


@tf.keras.utils.register_keras_serializable(package="qdl_cmfd")
class BilinearUpSampling2D(Layer):
    """2x bilinear spatial upsampling compatible with dynamic spatial sizes."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        shape = tf.shape(inputs)
        new_size = tf.stack([shape[1] * 2, shape[2] * 2])
        return tf.image.resize(inputs, new_size, method=tf.image.ResizeMethod.BILINEAR)

    def compute_output_shape(self, input_shape: tuple[int | None, ...]) -> tuple[int | None, ...]:
        bsize, nb_rows, nb_cols, nb_filts = input_shape
        new_rows = nb_rows * 2 if nb_rows is not None else None
        new_cols = nb_cols * 2 if nb_cols is not None else None
        return (bsize, new_rows, new_cols, nb_filts)


@tf.keras.utils.register_keras_serializable(package="qdl_cmfd")
class ResizeBack(Layer):
    """Resize prediction tensor ``t`` to match spatial dimensions of reference ``r``."""

    def call(self, inputs: list[tf.Tensor] | tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        target, reference = inputs
        ref_shape = tf.shape(reference)
        new_size = tf.stack([ref_shape[1], ref_shape[2]])
        return tf.image.resize(target, new_size, method=tf.image.ResizeMethod.BILINEAR)

    def compute_output_shape(
        self, input_shape: list[tuple[int | None, ...]] | tuple[tuple[int | None, ...], ...]
    ) -> tuple[int | None, ...]:
        tshape, rshape = input_shape
        return (tshape[0], rshape[1], rshape[2], tshape[-1])


@tf.keras.utils.register_keras_serializable(package="qdl_cmfd")
class Preprocess(Layer):
    """Resize raw input images to ``target_size`` and apply normalization mode.

    Modes:
        - ``"passthrough"`` (default): Keeps ``float32`` values in ``[0, 255]``,
          matching the runtime behavior of the original ``QDL-CMFD.ipynb`` for
          pretrained checkpoint compatibility.
        - ``"vgg16"``: Applies ``keras.applications.vgg16.preprocess_input``.
        - ``"unit"``: Scales values from ``[0, 255]`` to ``[0, 1]``.
    """

    def __init__(
        self,
        target_size: tuple[int, int] = (256, 256),
        mode: str = "passthrough",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if mode not in ("passthrough", "vgg16", "unit"):
            raise ValueError(
                f"Unsupported preprocess mode {mode!r}; expected 'passthrough', 'vgg16', or 'unit'."
            )
        self.target_size = (int(target_size[0]), int(target_size[1]))
        self.mode = mode

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        x = tf.cast(inputs, tf.float32)
        resized = tf.image.resize(x, list(self.target_size), method=tf.image.ResizeMethod.BILINEAR)
        if self.mode == "vgg16":
            return vgg16_preprocess_input(resized)
        if self.mode == "unit":
            return resized / 255.0
        return resized

    def compute_output_shape(self, input_shape: tuple[int | None, ...]) -> tuple[int | None, ...]:
        return (input_shape[0], self.target_size[0], self.target_size[1], input_shape[-1])

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"target_size": list(self.target_size), "mode": self.mode})
        return config


def get_custom_objects() -> dict[str, type[Layer]]:
    """Return mapping of custom Keras layer classes for deserialization."""
    return {
        "ChannelStdNorm": ChannelStdNorm,
        "SelfCorrelationPercPooling": SelfCorrelationPercPooling,
        "BilinearUpSampling2D": BilinearUpSampling2D,
        "ResizeBack": ResizeBack,
        "Preprocess": Preprocess,
    }
