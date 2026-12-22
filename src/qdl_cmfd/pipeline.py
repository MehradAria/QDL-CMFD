"""End-to-end quality-gated QDL-CMFD pipeline matching ``Method.jpg``.

Flow:
    1. Score input image quality using BRISQUE (inverted scale ``100 - raw``).
    2. If ``quality_score < quality_threshold`` and ``enable_sr=True``, enhance
       the image with OSRGAN (RRDBNet).
    3. Optionally re-score the enhanced image for reporting.
    4. Run the dual-branch QDL-CMFD model (when weights are provided) to predict
       the 3-class copy-move forgery mask ``[target, source, background]``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from qdl_cmfd.brisque.scorer import BrisqueScorer, ScoreResult
from qdl_cmfd.config import PipelineConfig
from qdl_cmfd.image_io import ImageLike, to_rgb_uint8

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectionResult:
    """Structured output returned by :class:`QDLCMFDPipeline`."""

    original_image: np.ndarray
    processed_image: np.ndarray
    quality_before: ScoreResult
    quality_after: ScoreResult | None
    sr_applied: bool
    pred_mask: np.ndarray | None
    label_map: np.ndarray | None


class QDLCMFDPipeline:
    """Lazy-loading end-to-end QDL-CMFD pipeline."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        brisque_scorer: BrisqueScorer | None = None,
        enhancer: object | None = None,
        cmfd_model: object | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self._brisque_scorer = brisque_scorer
        self._enhancer = enhancer
        self._cmfd_model = cmfd_model

    @property
    def brisque_scorer(self) -> BrisqueScorer:
        if self._brisque_scorer is None:
            self._brisque_scorer = BrisqueScorer(self.config.brisque)
        return self._brisque_scorer

    @property
    def enhancer(self) -> object:
        if self._enhancer is None:
            from qdl_cmfd.sr.enhancer import OSRGANEnhancer

            self._enhancer = OSRGANEnhancer(self.config.osrgan)
        return self._enhancer

    def _get_cmfd_model(self, *, require_weights: bool) -> object | None:
        if self._cmfd_model is not None:
            return self._cmfd_model
        weights_path = self.config.cmfd.weights_path
        if weights_path is None:
            if require_weights:
                raise FileNotFoundError(
                    "QDL-CMFD model weights are not configured. Set --weights or "
                    "the QDL_CMFD_WEIGHTS environment variable."
                )
            return None
        from qdl_cmfd.cmfd.model import create_qdlcmfd_model

        self._cmfd_model = create_qdlcmfd_model(
            weight_file=weights_path,
            input_size=self.config.cmfd.input_size,
            nb_pools=self.config.cmfd.nb_pools,
            chunk_size=self.config.cmfd.chunk_size,
            preprocess_mode=self.config.cmfd.preprocess_mode,
            leaky_relu_slope=self.config.cmfd.leaky_relu_slope,
        )
        return self._cmfd_model

    def run(
        self,
        image: ImageLike,
        *,
        run_detection: bool = True,
        require_cmfd_weights: bool = False,
    ) -> DetectionResult:
        """Execute quality assessment, optional OSRGAN enhancement, and detection."""
        rgb = to_rgb_uint8(image)
        quality_before = self.brisque_scorer.score_image(rgb)
        logger.info(
            "Input quality score: %.2f (raw BRISQUE: %.2f, threshold: %.2f)",
            quality_before.quality_score,
            quality_before.raw_brisque,
            self.config.quality_threshold,
        )

        should_enhance = (
            self.config.enable_sr and quality_before.quality_score < self.config.quality_threshold
        )
        if should_enhance:
            logger.info("Low quality detected; running OSRGAN enhancement.")
            processed, _ = self.enhancer.enhance_array(  # type: ignore[attr-defined]
                rgb,
                color_order="RGB",
                outscale=self.config.osrgan.outscale,
                alpha_upsampler=self.config.osrgan.alpha_upsampler,
            )
            quality_after = (
                self.brisque_scorer.score_image(processed) if self.config.rescore_after_sr else None
            )
            if quality_after is not None:
                logger.info(
                    "Post-SR quality score: %.2f (raw BRISQUE: %.2f)",
                    quality_after.quality_score,
                    quality_after.raw_brisque,
                )
        else:
            processed = rgb
            quality_after = None

        pred_mask: np.ndarray | None = None
        label_map: np.ndarray | None = None
        if run_detection:
            model = self._get_cmfd_model(require_weights=require_cmfd_weights)
            if model is not None:
                from qdl_cmfd.cmfd.inference import mask_to_label_map, predict_mask

                pred_mask = predict_mask(model, processed)
                label_map = mask_to_label_map(pred_mask)

        return DetectionResult(
            original_image=rgb,
            processed_image=processed,
            quality_before=quality_before,
            quality_after=quality_after,
            sr_applied=should_enhance,
            pred_mask=pred_mask,
            label_map=label_map,
        )
