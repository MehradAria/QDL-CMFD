"""Hardened OSRGAN inference wrapper replacing ``OSRGAN/realesrgan/utils.py``.

Key fixes over the original vendored implementation:
- Safe checkpoint loading with ``map_location`` and ``weights_only=True``.
- Explicit device selection (``auto``, ``cpu``, ``cuda``, ``mps``) and safe
  fallback when ``half=True`` is requested on CPU.
- Exact 16-bit detection using ``dtype == np.uint16`` instead of ``max > 256``.
- Safe ``squeeze(0)`` (does not collapse 1x1 spatial dimensions).
- Proper error propagation in ``tile_process`` (no ``UnboundLocalError``).
- Honors ``alpha_upsampler`` (``"realesrgan"`` or ``"bicubic"``).
- Uses ``max(1, round(size * outscale))`` instead of ``int()`` truncation.
- Validates ``cv2.imread`` / ``cv2.imwrite`` results and handles extensionless names.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from qdl_cmfd.config import AlphaUpsampler, OsrganConfig
from qdl_cmfd.sr.rrdbnet import RRDBNet

logger = logging.getLogger(__name__)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve a torch device string (``auto``, ``cpu``, ``cuda``, ``mps``)."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _extract_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Unexpected checkpoint format: expected dict, got {type(checkpoint).__name__}."
        )
    if "params_ema" in checkpoint and isinstance(checkpoint["params_ema"], dict):
        return checkpoint["params_ema"]
    if "params" in checkpoint and isinstance(checkpoint["params"], dict):
        return checkpoint["params"]
    if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        return checkpoint
    raise KeyError(
        "Checkpoint dictionary does not contain 'params_ema', 'params', or tensor weights."
    )


class OSRGANEnhancer:
    """Image quality enhancement and super-resolution using OSRGAN (RRDBNet)."""

    def __init__(
        self,
        config: OsrganConfig | None = None,
        *,
        model: RRDBNet | None = None,
    ) -> None:
        self.config = config or OsrganConfig()
        self.scale = self.config.netscale
        self.tile_size = self.config.tile
        self.tile_pad = self.config.tile_pad
        self.pre_pad = self.config.pre_pad
        self.alpha_upsampler: AlphaUpsampler = self.config.alpha_upsampler

        if self.tile_size < 0:
            raise ValueError(f"tile must be >= 0, got {self.tile_size}.")
        if self.tile_pad < 0 or self.pre_pad < 0:
            raise ValueError("tile_pad and pre_pad must be >= 0.")

        self.device = resolve_device(self.config.device)
        self.half = self.config.half
        if self.half and self.device.type == "cpu":
            logger.warning("FP16 (--half) is not supported reliably on CPU; falling back to FP32.")
            self.half = False

        if model is None:
            model = RRDBNet(
                num_in_ch=3,
                num_out_ch=3,
                scale=self.scale,
                num_feat=self.config.num_feat,
                num_block=self.config.num_block,
                num_grow_ch=self.config.num_grow_ch,
            )

        model_path = Path(self.config.model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"OSRGAN model weights not found: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        state_dict = _extract_state_dict(checkpoint)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        self.model = model.to(self.device)
        if self.half:
            self.model = self.model.half()

    def _prepare_tensor(self, img_rgb_float: np.ndarray) -> tuple[torch.Tensor, int, int]:
        tensor = torch.from_numpy(np.transpose(img_rgb_float, (2, 0, 1))).float()
        tensor = tensor.unsqueeze(0).to(self.device)
        if self.half:
            tensor = tensor.half()

        if self.pre_pad > 0:
            tensor = F.pad(tensor, (0, self.pre_pad, 0, self.pre_pad), mode="reflect")

        mod_scale = 2 if self.scale == 2 else (4 if self.scale == 1 else None)
        mod_pad_h = 0
        mod_pad_w = 0
        if mod_scale is not None:
            _, _, h, w = tensor.shape
            if h % mod_scale != 0:
                mod_pad_h = mod_scale - (h % mod_scale)
            if w % mod_scale != 0:
                mod_pad_w = mod_scale - (w % mod_scale)
            if mod_pad_h or mod_pad_w:
                tensor = F.pad(tensor, (0, mod_pad_w, 0, mod_pad_h), mode="reflect")

        return tensor, mod_pad_h, mod_pad_w

    def _run_tiled(self, inp: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = inp.shape
        output = inp.new_zeros((batch, channels, height * self.scale, width * self.scale))
        tiles_x = math.ceil(width / self.tile_size)
        tiles_y = math.ceil(height / self.tile_size)
        total_tiles = tiles_x * tiles_y

        for y in range(tiles_y):
            for x in range(tiles_x):
                ofs_x = x * self.tile_size
                ofs_y = y * self.tile_size
                in_x0 = ofs_x
                in_x1 = min(ofs_x + self.tile_size, width)
                in_y0 = ofs_y
                in_y1 = min(ofs_y + self.tile_size, height)

                pad_x0 = max(in_x0 - self.tile_pad, 0)
                pad_x1 = min(in_x1 + self.tile_pad, width)
                pad_y0 = max(in_y0 - self.tile_pad, 0)
                pad_y1 = min(in_y1 + self.tile_pad, height)

                in_tile = inp[:, :, pad_y0:pad_y1, pad_x0:pad_x1]
                out_tile = self.model(in_tile)

                tile_w = in_x1 - in_x0
                tile_h = in_y1 - in_y0
                out_tile_x0 = (in_x0 - pad_x0) * self.scale
                out_tile_y0 = (in_y0 - pad_y0) * self.scale

                output[
                    :,
                    :,
                    in_y0 * self.scale : in_y1 * self.scale,
                    in_x0 * self.scale : in_x1 * self.scale,
                ] = out_tile[
                    :,
                    :,
                    out_tile_y0 : out_tile_y0 + tile_h * self.scale,
                    out_tile_x0 : out_tile_x0 + tile_w * self.scale,
                ]
                logger.debug("Processed tile %d/%d", y * tiles_x + x + 1, total_tiles)

        return output

    def _run_rgb_array(self, img_rgb_float: np.ndarray) -> np.ndarray:
        inp, mod_pad_h, mod_pad_w = self._prepare_tensor(img_rgb_float)
        output = self._run_tiled(inp) if self.tile_size > 0 else self.model(inp)

        _, _, h, w = output.shape
        crop_h = h - (mod_pad_h + self.pre_pad) * self.scale
        crop_w = w - (mod_pad_w + self.pre_pad) * self.scale
        output = output[:, :, :crop_h, :crop_w]

        out_np = output.detach().squeeze(0).float().cpu().clamp_(0.0, 1.0).numpy()
        return np.transpose(out_np, (1, 2, 0))  # RGB float32 in [0, 1]

    @torch.inference_mode()
    def enhance_array(
        self,
        img: np.ndarray,
        *,
        color_order: Literal["BGR", "RGB"] = "RGB",
        outscale: float | None = None,
        alpha_upsampler: AlphaUpsampler | None = None,
    ) -> tuple[np.ndarray, Literal["L", "RGB", "RGBA"]]:
        """Enhance a NumPy image array and return ``(enhanced_img, mode)``.

        Preserves input ``color_order`` (``"RGB"`` or ``"BGR"``) and bit depth
        (``uint8`` or ``uint16``).
        """
        if not isinstance(img, np.ndarray) or img.size == 0:
            raise ValueError("Input image must be a non-empty numpy.ndarray.")
        if img.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D image array, got shape {img.shape}.")

        h_input, w_input = img.shape[:2]
        if img.dtype == np.uint16:
            max_range = 65535.0
            out_dtype = np.uint16
        elif img.dtype == np.uint8:
            max_range = 255.0
            out_dtype = np.uint8
        else:
            max_range = 1.0 if float(np.max(img)) <= 1.0 else 255.0
            out_dtype = np.uint8

        img_f = img.astype(np.float32) / max_range
        alpha_mode = alpha_upsampler or self.alpha_upsampler

        if img_f.ndim == 2:
            mode: Literal["L", "RGB", "RGBA"] = "L"
            rgb_in = cv2.cvtColor(img_f, cv2.COLOR_GRAY2RGB)
            alpha_in = None
        elif img_f.shape[2] == 4:
            mode = "RGBA"
            alpha_in = img_f[:, :, 3]
            color = img_f[:, :, :3]
            rgb_in = cv2.cvtColor(color, cv2.COLOR_BGR2RGB) if color_order == "BGR" else color
        elif img_f.shape[2] == 3:
            mode = "RGB"
            rgb_in = cv2.cvtColor(img_f, cv2.COLOR_BGR2RGB) if color_order == "BGR" else img_f
            alpha_in = None
        else:
            raise ValueError(f"Unsupported channel count: {img_f.shape[2]}.")

        rgb_out = self._run_rgb_array(rgb_in)

        if mode == "L":
            out_f = cv2.cvtColor(rgb_out, cv2.COLOR_RGB2GRAY)
        elif mode == "RGBA" and alpha_in is not None:
            if alpha_mode == "realesrgan":
                alpha_rgb = cv2.cvtColor(alpha_in, cv2.COLOR_GRAY2RGB)
                alpha_out_rgb = self._run_rgb_array(alpha_rgb)
                alpha_out = cv2.cvtColor(alpha_out_rgb, cv2.COLOR_RGB2GRAY)
            elif alpha_mode == "bicubic":
                alpha_out = cv2.resize(
                    alpha_in,
                    (w_input * self.scale, h_input * self.scale),
                    interpolation=cv2.INTER_CUBIC,
                )
            else:
                raise ValueError(f"Unsupported alpha_upsampler: {alpha_mode!r}.")
            color_out = (
                cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR) if color_order == "BGR" else rgb_out
            )
            out_f = np.dstack([color_out, np.clip(alpha_out, 0.0, 1.0)])
        else:
            out_f = cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR) if color_order == "BGR" else rgb_out

        scale_out = float(self.scale if outscale is None else outscale)
        if scale_out <= 0.0:
            raise ValueError(f"outscale must be > 0, got {scale_out}.")

        scale_max = 65535.0 if out_dtype == np.uint16 else 255.0
        result = np.clip(out_f * scale_max, 0.0, scale_max).round().astype(out_dtype)

        if not math.isclose(scale_out, float(self.scale), rel_tol=1e-6):
            target_w = max(1, round(w_input * scale_out))
            target_h = max(1, round(h_input * scale_out))
            result = cv2.resize(result, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

        return result, mode

    def enhance_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        outscale: float | None = None,
        alpha_upsampler: AlphaUpsampler | None = None,
    ) -> Path:
        """Read an image from disk, enhance it, and write the output image."""
        src = Path(input_path)
        if not src.is_file():
            raise FileNotFoundError(f"Input image not found: {src}")

        img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to decode image file: {src}")

        h, w = img.shape[:2]
        if max(h, w) > 1000 and self.scale == 4:
            logger.warning(
                "Input image %s is large (%dx%d); consider --tile to limit memory usage.",
                src.name,
                w,
                h,
            )

        enhanced, mode = self.enhance_array(
            img,
            color_order="BGR",
            outscale=outscale,
            alpha_upsampler=alpha_upsampler,
        )

        dst = Path(output_path)
        if mode == "RGBA" and dst.suffix.lower() != ".png":
            dst = dst.with_suffix(".png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(dst), enhanced):
            raise OSError(f"Failed to write enhanced image to: {dst}")
        return dst
