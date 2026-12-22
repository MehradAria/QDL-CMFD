"""Tests for end-to-end pipeline, visualization helpers, CLI, and notebook JSON."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qdl_cmfd.brisque.scorer import BrisqueScorer, ScoreResult
from qdl_cmfd.cli import brisque_main, detect_main
from qdl_cmfd.config import PipelineConfig
from qdl_cmfd.pipeline import QDLCMFDPipeline
from qdl_cmfd.visualization import plot_mscn_histograms, visualize_1result, visualize_result


class _FakeEnhancer:
    def __init__(self) -> None:
        self.called = 0

    def enhance_array(self, img: np.ndarray, **_: object) -> tuple[np.ndarray, str]:
        self.called += 1
        return np.clip(img.astype(np.int16) + 5, 0, 255).astype(np.uint8), "RGB"


class _FakeScorer:
    def __init__(self, score: float) -> None:
        self.score = score

    def score_image(self, _: object) -> ScoreResult:
        return ScoreResult(
            raw_brisque=100.0 - self.score,
            quality_score=self.score,
            features=np.zeros(36, dtype=np.float64),
        )


class _FakeCmfdModel:
    def __call__(self, batch: np.ndarray, training: bool = False) -> np.ndarray:
        assert not training
        b, h, w, _ = batch.shape
        out = np.zeros((b, h, w, 3), dtype=np.float32)
        out[..., 2] = 1.0  # background
        return out


def test_pipeline_quality_gating() -> None:
    img = np.full((16, 16, 3), 100, dtype=np.uint8)

    # Low quality triggers enhancer.
    enh_low = _FakeEnhancer()
    pipe_low = QDLCMFDPipeline(
        PipelineConfig(quality_threshold=50.0, enable_sr=True),
        brisque_scorer=_FakeScorer(30.0),  # type: ignore[arg-type]
        enhancer=enh_low,
        cmfd_model=_FakeCmfdModel(),
    )
    res_low = pipe_low.run(img)
    assert res_low.sr_applied is True
    assert enh_low.called == 1
    assert res_low.pred_mask is not None
    assert res_low.pred_mask.shape == (16, 16, 3)

    # High quality bypasses enhancer.
    enh_high = _FakeEnhancer()
    pipe_high = QDLCMFDPipeline(
        PipelineConfig(quality_threshold=50.0, enable_sr=True),
        brisque_scorer=_FakeScorer(80.0),  # type: ignore[arg-type]
        enhancer=enh_high,
        cmfd_model=_FakeCmfdModel(),
    )
    res_high = pipe_high.run(img)
    assert res_high.sr_applied is False
    assert enh_high.called == 0
    assert res_high.quality_after is None


def test_visualization_safe_for_constant_arrays(tmp_path: Path) -> None:
    coeffs = {"mscn": np.zeros((16, 16)), "horizontal": np.ones((16, 15))}
    fig = plot_mscn_histograms(coeffs, save_path=tmp_path / "hist.png")
    plt.close(fig)
    assert (tmp_path / "hist.png").is_file()

    dummy = np.zeros((16, 16, 3), dtype=np.uint8)
    fig1 = visualize_1result(dummy, dummy, save_path=tmp_path / "v1.png")
    plt.close(fig1)
    fig2 = visualize_result(dummy, dummy, dummy, save_path=tmp_path / "v2.png")
    plt.close(fig2)
    assert (tmp_path / "v1.png").is_file()
    assert (tmp_path / "v2.png").is_file()


def test_cli_brisque_and_detect_no_sr(
    lr_image_path: Path, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert brisque_main([str(lr_image_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "quality_score" in payload and "raw_brisque" in payload

    # Missing file returns non-zero exit code.
    assert brisque_main([str(tmp_path / "nonexistent.jpg")]) == 1

    # Full pipeline with --no-sr and no weights succeeds and outputs JSON.
    assert detect_main([str(lr_image_path), "--no-sr", "--output-dir", str(tmp_path)]) == 0
    det = json.loads(capsys.readouterr().out)
    assert det["sr_applied"] is False


def test_osrgan_wrapper_help(repo_root: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(repo_root / "OSRGAN" / "OSRGAN.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--model_path" in proc.stdout


def test_notebook_valid_json(repo_root: Path) -> None:
    nb_path = repo_root / "QDL-CMFD.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
    # Ensure no reference to removed LR_out.jpg mismatch or obsolete Python 3.8.
    joined = "".join("".join(c["source"]) for c in nb["cells"])
    assert "from __future__" not in joined
    assert "libsvm" not in joined
    assert nb["metadata"]["language_info"]["version"].startswith("3.1")
    # Also ensure BrisqueScorer loads cleanly from repo root.
    assert BrisqueScorer().model.n_support_vectors == 770
