"""Tests for BRISQUE NSS feature extraction and pure-NumPy LIBSVM SVR scorer."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from qdl_cmfd.brisque.features import (
    asymmetric_generalized_gaussian,
    asymmetric_generalized_gaussian_fit,
    calculate_brisque_features,
    calculate_mscn_coefficients,
    calculate_pair_product_coefficients,
    extract_brisque_features,
    gaussian_kernel2d,
    generalized_gaussian_dist,
)
from qdl_cmfd.brisque.scorer import BrisqueScorer, load_libsvm_svr_model, load_scaler_params
from qdl_cmfd.image_io import to_grayscale_float


def test_gaussian_kernel_centered_and_normalized() -> None:
    kernel = gaussian_kernel2d(7, sigma=7.0 / 6.0)
    assert kernel.shape == (7, 7)
    assert np.isclose(kernel.sum(), 1.0)
    assert np.allclose(kernel, kernel.T)
    assert np.allclose(kernel, np.flipud(kernel))
    assert np.argmax(kernel) == 3 * 7 + 3

    with pytest.raises(ValueError, match="odd"):
        gaussian_kernel2d(6, sigma=1.0)


def test_ggd_and_aggd_no_typeerror() -> None:
    x = np.linspace(-2.0, 2.0, 21)
    ggd = generalized_gaussian_dist(x, alpha=2.0, sigma=1.0)
    assert ggd.shape == x.shape
    assert np.all(np.isfinite(ggd))
    assert np.all(ggd > 0)

    aggd = asymmetric_generalized_gaussian(x, nu=1.5, sigma_l=0.8, sigma_r=1.2)
    assert aggd.shape == x.shape
    assert np.all(np.isfinite(aggd))
    assert np.all(aggd > 0)


def test_aggd_fit_handles_degenerate_and_random() -> None:
    zeros = np.zeros((16, 16), dtype=np.float64)
    alpha, mean, sigma_l, sigma_r = asymmetric_generalized_gaussian_fit(zeros)
    assert np.isfinite([alpha, mean, sigma_l, sigma_r]).all()
    assert sigma_l == 0.0 and sigma_r == 0.0

    rng = np.random.default_rng(0)
    samples = rng.normal(size=(64, 64))
    alpha, mean, sigma_l, sigma_r = asymmetric_generalized_gaussian_fit(samples)
    assert 0.2 <= alpha <= 10.0
    assert np.isclose(alpha, 2.0, atol=0.3)
    assert np.isclose(mean, 0.0, atol=0.15)
    assert np.isclose(sigma_l, 1.0, atol=0.15)
    assert np.isclose(sigma_r, 1.0, atol=0.15)


def test_extract_features_handles_modes_and_blank(lr_image_path: Path, sr_image_path: Path) -> None:
    for path in (lr_image_path, sr_image_path):
        feat = extract_brisque_features(path)
        assert feat.shape == (36,)
        assert feat.dtype == np.float64
        assert np.all(np.isfinite(feat))

    # Grayscale, RGBA, constant blank, and tiny image.
    rng = np.random.default_rng(42)
    gray = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
    rgba = rng.integers(0, 256, size=(32, 32, 4), dtype=np.uint8)
    blank = np.full((32, 32, 3), 128, dtype=np.uint8)
    tiny = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)

    for arr in (gray, rgba, blank, tiny):
        feat = extract_brisque_features(arr)
        assert feat.shape == (36,)
        assert np.all(np.isfinite(feat))


def test_normalize_json_matches_pickle(repo_root: Path) -> None:
    json_path = repo_root / "BRISQUE" / "normalize.json"
    pkl_path = repo_root / "BRISQUE" / "normalize.pickle"
    min_j, max_j = load_scaler_params(json_path)
    min_p, max_p = load_scaler_params(pkl_path)
    assert np.array_equal(min_j, min_p)
    assert np.array_equal(max_j, max_p)
    assert min_j.shape == (36,)

    raw_json = json.loads(json_path.read_text(encoding="utf-8"))
    with pkl_path.open("rb") as f:
        raw_pkl = pickle.load(f)
    assert raw_json["min_"] == raw_pkl["min_"]
    assert raw_json["max_"] == raw_pkl["max_"]


def test_libsvm_parser_matches_scalar_reference(repo_root: Path) -> None:
    model = load_libsvm_svr_model(repo_root / "BRISQUE" / "brisque_svm.txt")
    assert model.n_support_vectors == 770
    assert model.n_features == 36

    rng = np.random.default_rng(123)
    x = rng.uniform(-1.0, 1.0, size=36)
    pred_vec = model.predict(x)

    ref = -model.rho
    for c, sv in zip(model.sv_coeffs, model.support_vectors, strict=True):
        diff = sv - x
        ref += c * np.exp(-model.gamma * float(np.dot(diff, diff)))
    assert np.isclose(pred_vec, ref, rtol=1e-12, atol=1e-12)


def test_brisque_scorer_on_sample_images(lr_image_path: Path, sr_image_path: Path) -> None:
    scorer = BrisqueScorer()
    lr_res = scorer.score_image(lr_image_path)
    sr_res = scorer.score_image(sr_image_path)

    assert np.isfinite(lr_res.raw_brisque)
    assert np.isfinite(sr_res.raw_brisque)
    assert np.isclose(lr_res.quality_score, 100.0 - lr_res.raw_brisque)
    assert np.isclose(sr_res.quality_score, 100.0 - sr_res.raw_brisque)

    # Confirm MSCN and pair product shapes.
    gray = to_grayscale_float(lr_image_path)
    mscn = calculate_mscn_coefficients(gray, kernel_size=7, sigma=7.0 / 6.0)
    coeffs = calculate_pair_product_coefficients(mscn)
    assert list(coeffs.keys()) == [
        "mscn",
        "horizontal",
        "vertical",
        "main_diagonal",
        "secondary_diagonal",
    ]
    assert calculate_brisque_features(gray).shape == (18,)
