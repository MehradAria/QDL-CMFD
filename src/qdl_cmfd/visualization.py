"""Visualization helpers for NSS histograms and forgery detection masks."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


def plot_histogram(
    x: np.ndarray,
    label: str,
    *,
    ax: plt.Axes | None = None,
    bins: int = 50,
) -> plt.Axes:
    """Plot a normalized histogram using bin centers (safe for constant arrays)."""
    axis = ax if ax is not None else plt.gca()
    counts, edges = np.histogram(np.asarray(x, dtype=np.float64).ravel(), bins=bins)
    peak = float(np.max(counts)) if counts.size else 0.0
    norm_counts = counts / peak if peak > 0.0 else counts.astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    axis.plot(centers, norm_counts, label=label, marker="o", markersize=3)
    return axis


def plot_mscn_histograms(
    coefficients: Mapping[str, np.ndarray],
    *,
    title: str = "MSCN & Pairwise Product Distributions",
    figsize: tuple[float, float] = (10.0, 6.0),
    xlim: tuple[float, float] = (-2.5, 2.5),
    ylim: tuple[float, float] = (0.0, 1.05),
    save_path: str | Path | None = None,
) -> Figure:
    """Create a figure displaying MSCN and orientation product histograms."""
    fig, ax = plt.subplots(figsize=figsize)
    for name, coeff in coefficients.items():
        plot_histogram(coeff, label=name, ax=ax)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_xlabel("Coefficient value")
    ax.set_ylabel("Normalized frequency")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def visualize_result(
    rgb: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    *,
    figsize: tuple[float, float] = (12.0, 4.0),
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Display input image, ground-truth mask, and QDL-CMFD prediction side by side."""
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    panels = [
        (rgb, "Input Image"),
        (gt, "Ground Truth"),
        (pred, "QDL-CMFD Prediction"),
    ]
    for ax, (img, label) in zip(axes, panels, strict=True):
        ax.imshow(img)
        ax.set_title(label)
        ax.axis("off")
    if title is not None:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def visualize_1result(
    rgb: np.ndarray,
    pred: np.ndarray,
    *,
    figsize: tuple[float, float] = (10.0, 4.5),
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Display input image and QDL-CMFD prediction side by side."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, (img, label) in zip(
        axes, [(rgb, "Input Image"), (pred, "QDL-CMFD Prediction")], strict=True
    ):
        ax.imshow(img)
        ax.set_title(label)
        ax.axis("off")
    if title is not None:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
