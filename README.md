# QDL-CMFD

## A Quality-independent and Deep Learning-based Copy-Move Image Forgery Detection Method

One of the prevalent methods of image forgery is copy-move, where one or more regions of an image are duplicated and moved elsewhere in the image. It is usually challenging to detect this type of forgery due to the similarity of the copied and forged areas. Forgers also perform pre-processing and/or post-processing operations on the manipulated areas to make it even more difficult to detect.

This study presents an image quality-independent method based on deep learning, termed **QDL-CMFD**, combining:
1. **No-Reference Image Quality Assessment (BRISQUE)** — pure-NumPy/SciPy Natural Scene Statistics (MSCN, GGD, AGGD) and an RBF epsilon-SVR scorer (no external `libsvm` dependency).
2. **OSRGAN Super-Resolution Enhancement** — self-contained PyTorch `RRDBNet` enhancer (`OSRGAN/Model/OSRGAN.pth`, no vendored `basicsr`/`realesrgan` or `torchvision` required) applied adaptively when an image's quality falls below the configured threshold.
3. **Dual-Branch Copy-Move Forgery Detection CNN** — TensorFlow 2.x / Keras 3 compatible manipulation and similarity subnetworks with row-chunked percentile self-correlation pooling, predicting a 3-class segmentation mask (**Red** = target/forged, **Green** = source/copied, **Blue** = background/pristine).

## Architecture

![QDL-CMFD Architecture](./Method.jpg)

## Installation

Python `>=3.10` is required.

```bash
# Core package (BRISQUE quality assessment, image I/O, visualization)
pip install -e .

# With OSRGAN super-resolution (PyTorch) and QDL-CMFD detector (TensorFlow / Keras 3)
pip install -e ".[all]"

# Optional extras for notebooks and development
pip install -e ".[all,notebook,dev]"
```

For CPU-only PyTorch environments:

```bash
uv venv && source .venv/bin/activate
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[all,dev]"
```

## Quick Start (CLI)

```bash
# 1. Assess image quality with BRISQUE (inverted score: 100 - raw_brisque; higher = better)
qdl-brisque Images/LR.jpg --json

# 2. Enhance a low-quality image with OSRGAN
qdl-osrgan --input Images/LR.jpg --output outputs/ --outscale 1.0 --tile 128

# (Backward-compatible wrapper also works)
python OSRGAN/OSRGAN.py --input Images/LR.jpg --output outputs/ --outscale 1.0 --tile 128

# 3. End-to-end quality-gated pipeline (BRISQUE -> optional OSRGAN -> optional CMFD)
qdl-detect Images/LR.jpg --output-dir outputs/ --quality-threshold 50.0 --outscale 1.0
qdl-detect Images/LR.jpg --weights path/to/QDL-CMFD-Model.hd5 --output-dir outputs/

# 4. Direct QDL-CMFD inference (when trained/pretrained weights are available)
qdl-cmfd Images/SR.jpg --weights path/to/QDL-CMFD-Model.hd5 --output-dir outputs/ --save-plot
```

## Python API

```python
from qdl_cmfd.brisque import BrisqueScorer
from qdl_cmfd.cmfd import create_qdlcmfd_model, mask_to_rgb, predict_mask
from qdl_cmfd.config import CmfdConfig, PipelineConfig
from qdl_cmfd.pipeline import QDLCMFDPipeline

# No-reference quality score
scorer = BrisqueScorer()
score = scorer.score_image("Images/LR.jpg")
print(f"Quality score: {score.quality_score:.2f} (raw BRISQUE: {score.raw_brisque:.2f})")

# End-to-end pipeline
pipeline = QDLCMFDPipeline(
    PipelineConfig(
        cmfd=CmfdConfig(weights_path="path/to/QDL-CMFD-Model.hd5"),
        quality_threshold=50.0,
    )
)
result = pipeline.run("Images/LR.jpg")
if result.pred_mask is not None:
    mask_rgb = mask_to_rgb(result.pred_mask, hard=True)
```

An interactive walkthrough is available in [QDL-CMFD.ipynb](QDL-CMFD.ipynb).

## Training Scaffold

A reproducible 3-stage training pipeline (`similarity` → `manipulation` → `fusion`) is included via `qdl-train`:

```bash
# Stage 1: Similarity subnetwork (binary mask: source U target)
qdl-train --stage similarity --images-dir data/images --masks-dir data/masks --epochs 50 --output-dir runs/sim

# Stage 2: Manipulation subnetwork (binary mask: target)
qdl-train --stage manipulation --images-dir data/images --masks-dir data/masks --epochs 50 --output-dir runs/man

# Stage 3: Dual-branch fusion model (3-class RGB mask: R=target, G=source, B=background)
qdl-train --stage fusion --images-dir data/images --masks-dir data/masks \
  --similarity-weights runs/sim/qdlcmfd_similarity_best.keras \
  --manipulation-weights runs/man/qdlcmfd_manipulation_best.keras \
  --dice-loss-weight 0.5 --epochs 50 --output-dir runs/fusion
```

You can also pass `--manifest pairs.csv` with `image_path,mask_path` columns for exact dataset splits. Each run saves best `.keras` checkpoints, `history_<stage>.csv`, and `run_config_<stage>.json`.

## Model & Data Availability

- **OSRGAN weights** (`OSRGAN/Model/OSRGAN.pth`): included and ready for inference.
- **BRISQUE assets** (`BRISQUE/brisque_svm.txt`, `BRISQUE/normalize.json`, `BRISQUE/normalize.pickle`): included. `normalize.json` is loaded by default for safety and portability; `normalize.pickle` is retained for reference/compatibility.
- **QDL-CMFD detection weights / benchmark datasets (`CASIA`, `CoMoFoD`)**: not publicly available in this repository at this moment. Inference commands fail explicitly when `--weights` is missing rather than returning random-weight predictions.

## Repository Structure

```text
QDL-CMFD/
├── src/qdl_cmfd/
│   ├── config.py          # CWD-independent paths & typed configs
│   ├── image_io.py        # Unified RGB / grayscale / RGBA / 16-bit loading
│   ├── brisque/           # Numerically safe MSCN/AGGD + pure-NumPy LIBSVM SVR
│   ├── sr/                # Self-contained PyTorch RRDBNet + OSRGANEnhancer
│   ├── cmfd/              # Keras 3 layers, dual-branch model, inference, training
│   ├── pipeline.py        # Quality-gated end-to-end QDL-CMFD pipeline
│   ├── visualization.py   # Histogram and mask plotting utilities
│   └── cli.py             # qdl-brisque, qdl-osrgan, qdl-cmfd, qdl-detect, qdl-train
├── BRISQUE/               # Pre-trained BRISQUE SVR model and feature scaler
├── OSRGAN/                # OSRGAN.pth weights + backward-compatible OSRGAN.py wrapper
├── Images/                # Sample LR.jpg and SR.jpg images
├── tests/                 # Unit and integration tests
├── QDL-CMFD.ipynb         # Modernized demo notebook
├── Method.jpg             # Architecture diagram
├── CITATION.cff           # Machine-readable citation metadata
└── pyproject.toml         # Package configuration, extras, CLI scripts, Ruff & pytest
```

## Architecture & Compatibility Notes

- **Pretrained checkpoint compatibility**: `Preprocess` defaults to `mode="passthrough"` (`float32` in `[0, 255]`), `SelfCorrelationPercPooling` defaults to `nb_pools=256`, `LeakyReLU` uses `negative_slope=0.3` as separate layers, and all weight-bearing layer names (including legacy `QDL-CMFD-M_dconv` submodel naming) match the original release.
- **Memory optimization**: `SelfCorrelationPercPooling` computes self-correlation and `top_k` sorting in row chunks (`chunk_size=512` by default), yielding mathematically identical outputs while cutting peak memory ~16× at `128×128` feature resolution.
- **Asset root override**: Set `QDL_CMFD_ASSETS_DIR=/path/to/assets` if running from a non-editable install.

## Running Tests & Linting

```bash
ruff check src tests OSRGAN/OSRGAN.py
ruff format --check src tests OSRGAN/OSRGAN.py
pytest -v
```

---

### Condition and terms to use any sources of this project (Codes, Datasets, etc.):

1) Please cite the following paper:
```
Aria M, Hashemzadeh M, Farajzadeh N.
“QDL-CMFD: a Quality-independent and Deep Learning-based Copy-Move image Forgery Detection method”.
Neurocomputing. 2022; 511:213-36.
DOI: [10.1016/j.neucom.2022.09.017](https://doi.org/10.1016/j.neucom.2022.09.017)
```

```bibtex
@article{aria2022qdlcmfd,
  title   = {QDL-CMFD: a Quality-independent and Deep Learning-based Copy-Move image Forgery Detection method},
  author  = {Aria, Mehrad and Hashemzadeh, Mahdi and Farajzadeh, Nacer},
  journal = {Neurocomputing},
  volume  = {511},
  pages   = {213--236},
  year    = {2022},
  doi     = {10.1016/j.neucom.2022.09.017}
}
```

2) Please do not distribute the database or source codes to others without author authorization.
Authors’ Email: `mehrad.aria[at]shirazu.ac.ir` (M. Aria).
