"""Configuration dataclasses and asset path resolution for QDL-CMFD."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ENV_ASSETS_DIR = "QDL_CMFD_ASSETS_DIR"
ENV_CMFD_WEIGHTS = "QDL_CMFD_WEIGHTS"

PreprocessMode = Literal["passthrough", "vgg16", "unit"]
AlphaUpsampler = Literal["realesrgan", "bicubic"]


def get_repo_root() -> Path:
    """Resolve the repository or assets root directory independent of CWD.

    If the ``QDL_CMFD_ASSETS_DIR`` environment variable is set, it takes
    precedence (useful for non-editable wheel installs where ``BRISQUE/`` and
    ``OSRGAN/Model/`` live outside site-packages).
    """
    env_dir = os.environ.get(ENV_ASSETS_DIR)
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    # src/qdl_cmfd/config.py -> repository root is three parents up.
    return Path(__file__).resolve().parents[2]


def default_brisque_model_path() -> Path:
    return get_repo_root() / "BRISQUE" / "brisque_svm.txt"


def default_brisque_scaler_path() -> Path:
    """Prefer the safe JSON scaler; fall back to normalize.pickle if absent."""
    json_path = get_repo_root() / "BRISQUE" / "normalize.json"
    if json_path.is_file():
        return json_path
    return get_repo_root() / "BRISQUE" / "normalize.pickle"


def default_osrgan_model_path() -> Path:
    return get_repo_root() / "OSRGAN" / "Model" / "OSRGAN.pth"


def default_cmfd_weights_path() -> Path | None:
    env_path = os.environ.get(ENV_CMFD_WEIGHTS)
    if env_path:
        return Path(env_path).expanduser().resolve()
    candidate = get_repo_root() / "Model" / "QDL-CMFD-Model.hd5"
    return candidate if candidate.is_file() else None


@dataclass(frozen=True)
class BrisqueConfig:
    """Configuration for no-reference BRISQUE image quality assessment."""

    model_path: Path = field(default_factory=default_brisque_model_path)
    scaler_path: Path = field(default_factory=default_brisque_scaler_path)
    kernel_size: int = 7
    sigma: float = 7.0 / 6.0
    mscn_c: float = 1.0 / 255.0


@dataclass(frozen=True)
class OsrganConfig:
    """Configuration for OSRGAN (RRDBNet) super-resolution enhancement."""

    model_path: Path = field(default_factory=default_osrgan_model_path)
    netscale: int = 4
    outscale: float = 4.0
    num_block: int = 23
    num_feat: int = 64
    num_grow_ch: int = 32
    tile: int = 0
    tile_pad: int = 10
    pre_pad: int = 0
    half: bool = False
    device: str = "auto"
    alpha_upsampler: AlphaUpsampler = "realesrgan"


@dataclass(frozen=True)
class CmfdConfig:
    """Configuration for the dual-branch QDL-CMFD detector.

    Note on defaults for checkpoint compatibility:
        - ``preprocess_mode="passthrough"`` preserves the original notebook's
          runtime behavior (float32 values in [0, 255]).
        - ``nb_pools=256`` matches ``SelfCorrelationPercPooling``'s actual
          default used in the published notebook.
        - Mask RGB channel convention follows BusterNet / ``Method.jpg``:
          channel 0 (Red) = target/forged, channel 1 (Green) = source/copied,
          channel 2 (Blue) = background/pristine.
    """

    weights_path: Path | None = field(default_factory=default_cmfd_weights_path)
    input_size: tuple[int, int] = (256, 256)
    nb_pools: int = 256
    chunk_size: int | None = 512
    preprocess_mode: PreprocessMode = "passthrough"
    leaky_relu_slope: float = 0.3
    class_names: tuple[str, str, str] = ("target", "source", "background")
    channel_colors: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]] = (
        (255, 0, 0),  # Target / forged (Red)
        (0, 255, 0),  # Source / copied (Green)
        (0, 0, 255),  # Background / pristine (Blue)
    )


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the end-to-end quality-gated QDL-CMFD pipeline.

    Images with an inverted BRISQUE quality score (``100 - raw_brisque``;
    higher is better) strictly below ``quality_threshold`` are enhanced with
    OSRGAN prior to copy-move forgery detection, matching ``Method.jpg``.
    """

    brisque: BrisqueConfig = field(default_factory=BrisqueConfig)
    osrgan: OsrganConfig = field(default_factory=OsrganConfig)
    cmfd: CmfdConfig = field(default_factory=CmfdConfig)
    quality_threshold: float = 50.0
    enable_sr: bool = True
    rescore_after_sr: bool = True


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for training QDL-CMFD subnetworks or the full fusion model."""

    stage: Literal["similarity", "manipulation", "fusion"] = "fusion"
    input_size: tuple[int, int] = (256, 256)
    batch_size: int = 4
    epochs: int = 50
    learning_rate: float = 1e-4
    val_split: float = 0.2
    seed: int = 42
    nb_pools: int = 256
    chunk_size: int | None = 512
    preprocess_mode: PreprocessMode = "passthrough"
    dice_loss_weight: float = 0.0
    freeze_subnetworks: bool = False
    augment: bool = True
    early_stopping_patience: int = 10
    reduce_lr_patience: int = 5
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-6
    output_dir: Path = Path("runs/qdl_cmfd")
