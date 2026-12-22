"""Tests for self-contained PyTorch RRDBNet and hardened OSRGANEnhancer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from qdl_cmfd.config import OsrganConfig  # noqa: E402
from qdl_cmfd.sr.enhancer import OSRGANEnhancer  # noqa: E402
from qdl_cmfd.sr.rrdbnet import RRDBNet  # noqa: E402


def _tiny_enhancer(
    tmp_path: Path, *, tile: int = 0, half: bool = False, reuse: bool = False
) -> OSRGANEnhancer:
    ckpt_path = tmp_path / "tiny_osrgan.pth"
    if not (reuse and ckpt_path.is_file()):
        torch.manual_seed(0)
        model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=8, num_block=1, num_grow_ch=4)
        torch.save({"params_ema": model.state_dict()}, ckpt_path)
    cfg = OsrganConfig(
        model_path=ckpt_path,
        netscale=4,
        outscale=4.0,
        num_feat=8,
        num_block=1,
        num_grow_ch=4,
        tile=tile,
        tile_pad=4,
        half=half,
        device="cpu",
    )
    return OSRGANEnhancer(cfg)


@pytest.mark.torch
def test_osrgan_checkpoint_loads_strictly(repo_root: Path) -> None:
    model_path = repo_root / "OSRGAN" / "Model" / "OSRGAN.pth"
    enhancer = OSRGANEnhancer(OsrganConfig(model_path=model_path, device="cpu"))
    assert enhancer.device.type == "cpu"

    # Run a tiny crop to verify end-to-end forward pass with real weights.
    crop = np.full((16, 16, 3), 120, dtype=np.uint8)
    out, mode = enhancer.enhance_array(crop, color_order="RGB", outscale=1.0)
    assert mode == "RGB"
    assert out.shape == (16, 16, 3)
    assert out.dtype == np.uint8


@pytest.mark.torch
def test_tiled_matches_untiled_and_modes(tmp_path: Path) -> None:
    untiled = _tiny_enhancer(tmp_path, tile=0, reuse=False)
    tiled = _tiny_enhancer(tmp_path, tile=8, reuse=True)

    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(16, 20, 3), dtype=np.uint8)
    out_u, mode_u = untiled.enhance_array(rgb, color_order="RGB", outscale=4.0)
    out_t, mode_t = tiled.enhance_array(rgb, color_order="RGB", outscale=4.0)
    assert mode_u == mode_t == "RGB"
    assert out_u.shape == (64, 80, 3)
    assert np.allclose(out_u.astype(np.float32), out_t.astype(np.float32), atol=1.0)

    # Grayscale
    gray = rng.integers(0, 256, size=(10, 12), dtype=np.uint8)
    out_g, mode_g = untiled.enhance_array(gray, outscale=2.0)
    assert mode_g == "L"
    assert out_g.shape == (20, 24)

    # RGBA with both alpha upsamplers
    rgba = rng.integers(0, 256, size=(10, 12, 4), dtype=np.uint8)
    out_a1, mode_a1 = untiled.enhance_array(rgba, alpha_upsampler="realesrgan")
    out_a2, mode_a2 = untiled.enhance_array(rgba, alpha_upsampler="bicubic")
    assert mode_a1 == mode_a2 == "RGBA"
    assert out_a1.shape == out_a2.shape == (40, 48, 4)

    # Dark 16-bit image (max <= 256 must STILL be treated as uint16!)
    dark16 = np.full((8, 8, 3), 200, dtype=np.uint16)
    out_16, _ = untiled.enhance_array(dark16, outscale=1.0)
    assert out_16.dtype == np.uint16
    assert out_16.shape == (8, 8, 3)


@pytest.mark.torch
def test_half_on_cpu_falls_back_and_bad_file_raises(tmp_path: Path) -> None:
    enhancer = _tiny_enhancer(tmp_path, half=True)
    assert enhancer.half is False

    bad_file = tmp_path / "corrupt.png"
    bad_file.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Failed to decode"):
        enhancer.enhance_file(bad_file, tmp_path / "out.png")

    with pytest.raises(FileNotFoundError):
        enhancer.enhance_file(tmp_path / "missing.png", tmp_path / "out.png")


@pytest.mark.torch
def test_rrdbnet_scales() -> None:
    for scale in (1, 2, 4):
        model = RRDBNet(scale=scale, num_feat=8, num_block=1, num_grow_ch=4)
        x = torch.randn(1, 3, 8, 8)
        y = model(x)
        assert y.shape == (1, 3, 8 * scale, 8 * scale)
