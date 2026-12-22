"""Pure-NumPy LIBSVM RBF epsilon-SVR parser and BRISQUE quality scorer.

Replaces the external ``libsvm`` C-extension dependency and avoids unsafe
``pickle.load`` by defaulting to ``BRISQUE/normalize.json`` while still
supporting ``normalize.pickle`` when explicitly provided.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qdl_cmfd.brisque.features import extract_brisque_features
from qdl_cmfd.config import BrisqueConfig
from qdl_cmfd.image_io import ImageLike


@dataclass(frozen=True)
class LibsvmRbfSvrModel:
    """Parsed LIBSVM ``epsilon_svr`` model with RBF kernel."""

    gamma: float
    rho: float
    sv_coeffs: np.ndarray  # shape (n_sv,)
    support_vectors: np.ndarray  # shape (n_sv, n_features)

    @property
    def n_support_vectors(self) -> int:
        return int(self.sv_coeffs.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.support_vectors.shape[1])

    def predict(self, features: np.ndarray) -> float:
        """Evaluate the RBF SVR decision function ``sum(c_i * exp(-gamma * ||sv_i - x||^2)) - rho``."""
        x = np.asarray(features, dtype=np.float64).ravel()
        if x.shape != (self.n_features,):
            raise ValueError(
                f"Expected feature vector of length {self.n_features}, got shape {x.shape}."
            )
        diff = self.support_vectors - x
        sq_dists = np.einsum("ij,ij->i", diff, diff)
        kernel_vals = np.exp(-self.gamma * sq_dists)
        return float(np.dot(self.sv_coeffs, kernel_vals) - self.rho)


def load_libsvm_svr_model(path: str | Path) -> LibsvmRbfSvrModel:
    """Parse a LIBSVM text model file for ``epsilon_svr`` with ``rbf`` kernel."""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"BRISQUE SVM model file not found: {model_path}")

    header: dict[str, str] = {}
    sv_coeffs: list[float] = []
    sv_rows: list[dict[int, float]] = []
    max_index = 0
    in_sv = False

    with model_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if not in_sv:
                if line == "SV":
                    in_sv = True
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    header[parts[0]] = parts[1]
            else:
                tokens = line.split()
                sv_coeffs.append(float(tokens[0]))
                row: dict[int, float] = {}
                for token in tokens[1:]:
                    idx_str, val_str = token.split(":", 1)
                    idx = int(idx_str)
                    if idx > max_index:
                        max_index = idx
                    row[idx] = float(val_str)
                sv_rows.append(row)

    svm_type = header.get("svm_type")
    kernel_type = header.get("kernel_type")
    if svm_type != "epsilon_svr":
        raise ValueError(f"Unsupported svm_type: {svm_type!r} (expected 'epsilon_svr').")
    if kernel_type != "rbf":
        raise ValueError(f"Unsupported kernel_type: {kernel_type!r} (expected 'rbf').")
    if not sv_rows:
        raise ValueError(f"No support vectors found in {model_path}.")

    gamma = float(header["gamma"])
    rho = float(header["rho"])

    support_vectors = np.zeros((len(sv_rows), max_index), dtype=np.float64)
    for row_idx, row in enumerate(sv_rows):
        for col_idx, val in row.items():
            # LIBSVM feature indices are 1-based.
            support_vectors[row_idx, col_idx - 1] = val

    return LibsvmRbfSvrModel(
        gamma=gamma,
        rho=rho,
        sv_coeffs=np.asarray(sv_coeffs, dtype=np.float64),
        support_vectors=support_vectors,
    )


def load_scaler_params(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load BRISQUE feature scaling bounds (``min_``, ``max_``) from JSON or pickle."""
    scaler_path = Path(path)
    if not scaler_path.is_file():
        raise FileNotFoundError(f"BRISQUE scaler file not found: {scaler_path}")

    if scaler_path.suffix.lower() == ".json":
        with scaler_path.open("r", encoding="utf-8") as handle:
            params = json.load(handle)
    else:
        # Backward compatibility when explicitly pointed at BRISQUE/normalize.pickle.
        with scaler_path.open("rb") as handle:
            params = pickle.load(handle)  # noqa: S301

    if "min_" not in params or "max_" not in params:
        raise ValueError(f"Scaler file {scaler_path} must contain 'min_' and 'max_' keys.")

    min_arr = np.asarray(params["min_"], dtype=np.float64)
    max_arr = np.asarray(params["max_"], dtype=np.float64)
    if min_arr.shape != max_arr.shape or min_arr.ndim != 1:
        raise ValueError("Scaler 'min_' and 'max_' must be 1D arrays of identical length.")
    if np.any((max_arr - min_arr) == 0.0):
        raise ValueError("Scaler contains zero range (max_ == min_) for one or more features.")
    return min_arr, max_arr


@dataclass(frozen=True)
class ScoreResult:
    """Output of BRISQUE quality scoring.

    Attributes:
        raw_brisque: Standard BRISQUE distortion score (lower = better quality).
        quality_score: Inverted score ``100.0 - raw_brisque`` used in the original
            ``QDL-CMFD.ipynb`` notebook (higher = better quality).
        features: Extracted 36-dimensional dual-scale NSS feature vector.
    """

    raw_brisque: float
    quality_score: float
    features: np.ndarray


class BrisqueScorer:
    """Cached, dependency-free BRISQUE scorer."""

    def __init__(self, config: BrisqueConfig | None = None) -> None:
        self.config = config or BrisqueConfig()
        self.model = load_libsvm_svr_model(self.config.model_path)
        self.min_, self.max_ = load_scaler_params(self.config.scaler_path)
        if self.model.n_features != self.min_.shape[0]:
            raise ValueError(
                f"Model expects {self.model.n_features} features, but scaler has "
                f"{self.min_.shape[0]}."
            )

    def scale_features(self, features: np.ndarray) -> np.ndarray:
        """Affine-scale features into ``[-1, 1]`` using stored bounds."""
        x = np.asarray(features, dtype=np.float64)
        return -1.0 + (2.0 / (self.max_ - self.min_)) * (x - self.min_)

    def score_features(self, features: np.ndarray) -> ScoreResult:
        """Predict raw and inverted BRISQUE scores from a 36-D feature vector."""
        feat = np.asarray(features, dtype=np.float64).ravel()
        scaled = self.scale_features(feat)
        raw = self.model.predict(scaled)
        return ScoreResult(
            raw_brisque=raw,
            quality_score=100.0 - raw,
            features=feat,
        )

    def score_image(self, image: ImageLike) -> ScoreResult:
        """Extract NSS features and score an image."""
        features = extract_brisque_features(
            image,
            kernel_size=self.config.kernel_size,
            sigma=self.config.sigma,
            c=self.config.mscn_c,
        )
        return self.score_features(features)


def calculate_image_quality_score(
    brisque_features: np.ndarray,
    config: BrisqueConfig | None = None,
) -> float:
    """Compatibility helper returning the inverted quality score (``100 - raw_brisque``)."""
    scorer = BrisqueScorer(config=config)
    return scorer.score_features(brisque_features).quality_score
