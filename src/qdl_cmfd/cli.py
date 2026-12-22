"""Command-line entry points for QDL-CMFD tools."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib
from PIL import Image

from qdl_cmfd.config import (
    BrisqueConfig,
    CmfdConfig,
    OsrganConfig,
    PipelineConfig,
    TrainingConfig,
    default_brisque_model_path,
    default_brisque_scaler_path,
    default_osrgan_model_path,
)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _collect_image_paths(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        paths = sorted(
            p for p in target.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        if not paths:
            raise FileNotFoundError(f"No supported image files found in directory: {target}")
        return paths
    raise FileNotFoundError(f"Input path does not exist: {target}")


def brisque_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for BRISQUE image quality scoring."""
    parser = argparse.ArgumentParser(
        prog="qdl-brisque",
        description="Compute no-reference BRISQUE quality scores for one or more images.",
    )
    parser.add_argument("input", type=Path, help="Input image file or directory.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=default_brisque_model_path(),
        help="Path to BRISQUE LIBSVM model file.",
    )
    parser.add_argument(
        "--scaler-path",
        type=Path,
        default=default_brisque_scaler_path(),
        help="Path to BRISQUE feature scaler JSON or pickle file.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        from qdl_cmfd.brisque.scorer import BrisqueScorer

        paths = _collect_image_paths(args.input)
        scorer = BrisqueScorer(
            BrisqueConfig(model_path=args.model_path, scaler_path=args.scaler_path)
        )
        results = []
        for path in paths:
            score = scorer.score_image(path)
            results.append(
                {
                    "path": str(path),
                    "raw_brisque": round(score.raw_brisque, 4),
                    "quality_score": round(score.quality_score, 4),
                }
            )
    except Exception as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    else:
        for row in results:
            print(
                f"{row['path']}: quality_score={row['quality_score']:.2f} "
                f"(raw_brisque={row['raw_brisque']:.2f})"
            )
    return 0


def osrgan_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for OSRGAN image enhancement / super-resolution."""
    parser = argparse.ArgumentParser(
        prog="qdl-osrgan",
        description="Enhance or super-resolve images with OSRGAN (RRDBNet).",
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input image or folder.")
    parser.add_argument(
        "--model_path",
        "--model-path",
        dest="model_path",
        type=Path,
        default=default_osrgan_model_path(),
        help="Path to the pre-trained OSRGAN .pth checkpoint.",
    )
    parser.add_argument("--output", "-o", type=Path, default=Path("outputs"), help="Output folder.")
    parser.add_argument("--netscale", type=int, default=4, help="Network upscale factor (1, 2, 4).")
    parser.add_argument("--outscale", type=float, default=4.0, help="Final output upscale factor.")
    parser.add_argument("--suffix", type=str, default="out", help="Suffix for output filenames.")
    parser.add_argument("--tile", type=int, default=0, help="Tile size (0 disables tiling).")
    parser.add_argument("--tile_pad", "--tile-pad", dest="tile_pad", type=int, default=10)
    parser.add_argument("--pre_pad", "--pre-pad", dest="pre_pad", type=int, default=0)
    parser.add_argument("--block", type=int, default=23, help="Number of RRDB blocks.")
    parser.add_argument("--half", action="store_true", help="Use FP16 inference (GPU only).")
    parser.add_argument(
        "--device", type=str, default="auto", help="Device: auto | cpu | cuda | mps."
    )
    parser.add_argument(
        "--alpha_upsampler",
        "--alpha-upsampler",
        dest="alpha_upsampler",
        choices=("realesrgan", "bicubic"),
        default="realesrgan",
    )
    parser.add_argument(
        "--ext",
        choices=("auto", "png", "jpg"),
        default="auto",
        help="Output image extension.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        from qdl_cmfd.sr.enhancer import OSRGANEnhancer

        paths = _collect_image_paths(args.input)
        config = OsrganConfig(
            model_path=args.model_path,
            netscale=args.netscale,
            outscale=args.outscale,
            num_block=args.block,
            tile=args.tile,
            tile_pad=args.tile_pad,
            pre_pad=args.pre_pad,
            half=args.half,
            device=args.device,
            alpha_upsampler=args.alpha_upsampler,
        )
        enhancer = OSRGANEnhancer(config)
        args.output.mkdir(parents=True, exist_ok=True)
        for src in paths:
            ext = src.suffix.lstrip(".") if args.ext == "auto" else args.ext
            if not ext:
                ext = "png"
            suffix = f"_{args.suffix}" if args.suffix else ""
            dst = args.output / f"{src.stem}{suffix}.{ext}"
            saved = enhancer.enhance_file(src, dst, outscale=args.outscale)
            logging.getLogger(__name__).info("Saved enhanced image to %s", saved)
    except Exception as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 1
    return 0


def cmfd_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for direct QDL-CMFD dual-branch forgery detection."""
    parser = argparse.ArgumentParser(
        prog="qdl-cmfd",
        description="Run QDL-CMFD dual-branch copy-move forgery detection on images.",
    )
    parser.add_argument("input", type=Path, help="Input image or folder.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to QDL-CMFD weights.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output folder.")
    parser.add_argument(
        "--preprocess-mode",
        choices=("passthrough", "vgg16", "unit"),
        default="passthrough",
    )
    parser.add_argument("--nb-pools", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--soft-mask", action="store_true", help="Save soft RGB probability mask.")
    parser.add_argument("--save-plot", action="store_true", help="Save side-by-side figure.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        from qdl_cmfd.cmfd.inference import mask_to_rgb, predict_mask, prepare_rgb_image
        from qdl_cmfd.cmfd.model import create_qdlcmfd_model

        paths = _collect_image_paths(args.input)
        model = create_qdlcmfd_model(
            weight_file=args.weights,
            nb_pools=args.nb_pools,
            chunk_size=args.chunk_size,
            preprocess_mode=args.preprocess_mode,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for src in paths:
            rgb = prepare_rgb_image(src)
            pred = predict_mask(model, rgb)
            mask_rgb = mask_to_rgb(pred, hard=not args.soft_mask)
            out_mask = args.output_dir / f"{src.stem}_mask.png"
            Image.fromarray(mask_rgb).save(out_mask)
            if args.save_plot:
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                from qdl_cmfd.visualization import visualize_1result

                fig = visualize_1result(
                    rgb.astype("uint8"),
                    mask_rgb,
                    title=src.name,
                    save_path=args.output_dir / f"{src.stem}_comparison.png",
                )
                plt.close(fig)
            logging.getLogger(__name__).info("Saved mask to %s", out_mask)
    except Exception as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 1
    return 0


def detect_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the full quality-gated QDL-CMFD pipeline."""
    parser = argparse.ArgumentParser(
        prog="qdl-detect",
        description="Run end-to-end QDL-CMFD: BRISQUE gating -> optional OSRGAN -> CMFD.",
    )
    parser.add_argument("input", type=Path, help="Input image or folder.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output folder.")
    parser.add_argument(
        "--quality-threshold",
        type=float,
        default=50.0,
        help="Inverted BRISQUE score threshold (100 - raw). Below triggers OSRGAN.",
    )
    parser.add_argument("--no-sr", action="store_true", help="Disable OSRGAN enhancement stage.")
    parser.add_argument("--osrgan-model", type=Path, default=default_osrgan_model_path())
    parser.add_argument("--outscale", type=float, default=1.0, help="OSRGAN output scale.")
    parser.add_argument("--tile", type=int, default=0, help="OSRGAN tile size.")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device for OSRGAN.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional QDL-CMFD weights path. If omitted, runs quality+SR stages only.",
    )
    parser.add_argument(
        "--preprocess-mode",
        choices=("passthrough", "vgg16", "unit"),
        default="passthrough",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        from qdl_cmfd.cmfd.inference import mask_to_rgb
        from qdl_cmfd.pipeline import QDLCMFDPipeline

        paths = _collect_image_paths(args.input)
        config = PipelineConfig(
            osrgan=OsrganConfig(
                model_path=args.osrgan_model,
                outscale=args.outscale,
                tile=args.tile,
                device=args.device,
            ),
            cmfd=CmfdConfig(
                weights_path=args.weights,
                preprocess_mode=args.preprocess_mode,
            ),
            quality_threshold=args.quality_threshold,
            enable_sr=not args.no_sr,
        )
        pipeline = QDLCMFDPipeline(config)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        summary = []

        for src in paths:
            result = pipeline.run(src, run_detection=args.weights is not None)
            entry: dict[str, object] = {
                "path": str(src),
                "quality_before": round(result.quality_before.quality_score, 4),
                "raw_brisque_before": round(result.quality_before.raw_brisque, 4),
                "sr_applied": result.sr_applied,
                "quality_after": (
                    round(result.quality_after.quality_score, 4)
                    if result.quality_after is not None
                    else None
                ),
            }
            if result.sr_applied:
                sr_path = args.output_dir / f"{src.stem}_enhanced.png"
                Image.fromarray(result.processed_image).save(sr_path)
                entry["enhanced_path"] = str(sr_path)
            if result.pred_mask is not None:
                mask_path = args.output_dir / f"{src.stem}_mask.png"
                Image.fromarray(mask_to_rgb(result.pred_mask, hard=True)).save(mask_path)
                entry["mask_path"] = str(mask_path)
            summary.append(entry)

        print(json.dumps(summary if len(summary) > 1 else summary[0], indent=2))
    except Exception as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 1
    return 0


def train_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the QDL-CMFD 3-stage training scaffold."""
    parser = argparse.ArgumentParser(
        prog="qdl-train",
        description="Train QDL-CMFD similarity branch, manipulation branch, or fusion model.",
    )
    parser.add_argument(
        "--stage",
        choices=("similarity", "manipulation", "fusion"),
        default="fusion",
    )
    parser.add_argument("--images-dir", type=Path, default=None, help="Directory of forged images.")
    parser.add_argument("--masks-dir", type=Path, default=None, help="Directory of GT masks.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional CSV with image_path,mask_path columns (overrides --images-dir/--masks-dir).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/qdl_cmfd"))
    parser.add_argument("--input-size", type=int, default=256, help="Square input resolution.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nb-pools", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument(
        "--preprocess-mode",
        choices=("passthrough", "vgg16", "unit"),
        default="passthrough",
    )
    parser.add_argument("--dice-loss-weight", type=float, default=0.0)
    parser.add_argument("--freeze-subnetworks", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--init-weights", type=Path, default=None)
    parser.add_argument("--similarity-weights", type=Path, default=None)
    parser.add_argument("--manipulation-weights", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        from qdl_cmfd.cmfd.training import (
            discover_paired_samples,
            load_manifest_pairs,
            train_qdlcmfd,
        )

        if args.manifest is not None:
            pairs = load_manifest_pairs(args.manifest)
        elif args.images_dir is not None and args.masks_dir is not None:
            pairs = discover_paired_samples(args.images_dir, args.masks_dir)
        else:
            parser.error("Provide either --manifest or both --images-dir and --masks-dir.")
            return 2

        cfg = TrainingConfig(
            stage=args.stage,
            input_size=(args.input_size, args.input_size),
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.lr,
            val_split=args.val_split,
            seed=args.seed,
            nb_pools=args.nb_pools,
            chunk_size=args.chunk_size,
            preprocess_mode=args.preprocess_mode,
            dice_loss_weight=args.dice_loss_weight,
            freeze_subnetworks=args.freeze_subnetworks,
            augment=not args.no_augment,
            output_dir=args.output_dir,
        )
        train_qdlcmfd(
            pairs,
            cfg,
            init_weights=args.init_weights,
            similarity_weights=args.similarity_weights,
            manipulation_weights=args.manipulation_weights,
        )
    except Exception as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(detect_main())
