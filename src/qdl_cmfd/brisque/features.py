"""Natural Scene Statistics (MSCN, GGD, AGGD) feature extraction for BRISQUE.

Modernized and bug-fixed from the original ``QDL-CMFD.ipynb`` implementation:
- Fixed ``generalized_gaussian_dist`` TypeError (``beta()`` -> ``beta``).
- Fixed NumPy 1.24+/2.x inhomogeneous shape error (``/ arr.shape`` -> ``/ arr.size``).
- Fixed default ``kernel_size`` from 6 (shifted even kernel) to 7 (centered odd kernel).
- Replaced unbounded ``scipy.optimize.root`` with bounded monotonic ``brentq``.
- Guarded blank/constant/degenerate regions against divide-by-zero and empty slices.
- Passed ``constant`` explicitly into ``estimate_mean``.
- Removed mutable default argument ``accum=np.array([])``.
"""

from __future__ import annotations

import collections
from itertools import chain

import cv2
import numpy as np
import scipy.optimize as optimize
import scipy.signal as signal
import scipy.special as special

from qdl_cmfd.image_io import ImageLike, to_grayscale_float

_EPS = 1e-12
_ALPHA_MIN = 0.2
_ALPHA_MAX = 10.0


def normalize_kernel(kernel: np.ndarray) -> np.ndarray:
    """Normalize a 2D kernel so its entries sum to 1."""
    kernel = np.asarray(kernel, dtype=np.float64)
    total = float(np.sum(kernel))
    if total == 0.0:
        raise ValueError("Cannot normalize a kernel whose entries sum to zero.")
    return kernel / total


def gaussian_kernel2d(n: int = 7, sigma: float = 7.0 / 6.0) -> np.ndarray:
    """Return a normalized 2D centered Gaussian kernel of size ``(n, n)``."""
    if n <= 0 or n % 2 == 0:
        raise ValueError(f"Gaussian kernel size must be a positive odd integer, got {n}.")
    if sigma <= 0.0:
        raise ValueError(f"Gaussian sigma must be positive, got {sigma}.")
    half = n // 2
    y, x = np.indices((n, n)) - half
    gaussian_kernel = (1.0 / (2.0 * np.pi * sigma**2)) * np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    return normalize_kernel(gaussian_kernel)


def local_mean(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Compute local weighted mean via 2D convolution."""
    return signal.convolve2d(image, kernel, mode="same", boundary="symm")


def local_deviation(image: np.ndarray, mean: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Compute local weighted standard deviation (clamped non-negative)."""
    sq_mean = signal.convolve2d(image**2, kernel, mode="same", boundary="symm")
    variance = np.maximum(0.0, sq_mean - mean**2)
    return np.sqrt(variance)


def calculate_mscn_coefficients(
    image: np.ndarray,
    kernel_size: int = 7,
    sigma: float = 7.0 / 6.0,
    c: float = 1.0 / 255.0,
) -> np.ndarray:
    """Compute Mean Subtracted Contrast Normalized (MSCN) coefficients."""
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {img.shape}.")
    kernel = gaussian_kernel2d(kernel_size, sigma=sigma)
    mu = local_mean(img, kernel)
    std = local_deviation(img, mu, kernel)
    return (img - mu) / (std + c)


def generalized_gaussian_dist(x: np.ndarray, alpha: float, sigma: float) -> np.ndarray:
    """Evaluate the zero-mean Generalized Gaussian Distribution (GGD) PDF."""
    if alpha <= 0.0 or sigma <= 0.0:
        raise ValueError("GGD parameters alpha and sigma must be strictly positive.")
    beta = sigma * np.sqrt(special.gamma(1.0 / alpha) / special.gamma(3.0 / alpha))
    coefficient = alpha / (2.0 * beta * special.gamma(1.0 / alpha))
    return coefficient * np.exp(-((np.abs(x) / beta) ** alpha))


def calculate_pair_product_coefficients(
    mscn_coefficients: np.ndarray,
) -> collections.OrderedDict[str, np.ndarray]:
    """Compute MSCN and pairwise neighboring products along 4 orientations."""
    if mscn_coefficients.ndim != 2 or min(mscn_coefficients.shape) < 2:
        raise ValueError(
            f"MSCN map must be 2D with height/width >= 2, got shape {mscn_coefficients.shape}."
        )
    return collections.OrderedDict(
        {
            "mscn": mscn_coefficients,
            "horizontal": mscn_coefficients[:, :-1] * mscn_coefficients[:, 1:],
            "vertical": mscn_coefficients[:-1, :] * mscn_coefficients[1:, :],
            "main_diagonal": mscn_coefficients[:-1, :-1] * mscn_coefficients[1:, 1:],
            "secondary_diagonal": mscn_coefficients[1:, :-1] * mscn_coefficients[:-1, 1:],
        }
    )


def asymmetric_generalized_gaussian(
    x: np.ndarray,
    nu: float,
    sigma_l: float,
    sigma_r: float,
) -> np.ndarray:
    """Evaluate the Asymmetric Generalized Gaussian Distribution (AGGD) PDF."""
    if nu <= 0.0 or sigma_l <= 0.0 or sigma_r <= 0.0:
        raise ValueError("AGGD parameters nu, sigma_l, and sigma_r must be strictly positive.")
    scale = np.sqrt(special.gamma(1.0 / nu) / special.gamma(3.0 / nu))
    beta_l = sigma_l * scale
    beta_r = sigma_r * scale
    coefficient = nu / ((beta_l + beta_r) * special.gamma(1.0 / nu))
    x_arr = np.asarray(x, dtype=np.float64)
    neg = np.maximum(-x_arr, 0.0)
    pos = np.maximum(x_arr, 0.0)
    return np.where(
        x_arr < 0.0,
        coefficient * np.exp(-((neg / beta_l) ** nu)),
        coefficient * np.exp(-((pos / beta_r) ** nu)),
    )


def _estimate_phi(alpha: float) -> float:
    return float(
        (special.gamma(2.0 / alpha) ** 2)
        / (special.gamma(1.0 / alpha) * special.gamma(3.0 / alpha))
    )


def _side_rms(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(values**2)))


def asymmetric_generalized_gaussian_fit(x: np.ndarray) -> tuple[float, float, float, float]:
    """Fit an AGGD to ``x`` via moment matching.

    Returns:
        ``(alpha, mean, sigma_l, sigma_r)`` as Python floats.
    """
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size == 0:
        return 2.0, 0.0, 0.0, 0.0

    sigma_l = _side_rms(arr[arr < 0.0])
    sigma_r = _side_rms(arr[arr >= 0.0])

    energy = float(np.mean(arr**2))
    if energy <= _EPS:
        # Degenerate constant/zero patch.
        return 2.0, 0.0, 0.0, 0.0

    mean_abs = float(np.mean(np.abs(arr)))
    r_hat = (mean_abs**2) / energy

    gamma = 1.0 if sigma_r <= _EPS else sigma_l / sigma_r

    r_hat_aggd = r_hat * ((gamma**3 + 1.0) * (gamma + 1.0)) / ((gamma**2 + 1.0) ** 2)

    # _estimate_phi(alpha) is strictly increasing on (0, +inf).
    phi_min = _estimate_phi(_ALPHA_MIN)
    phi_max = _estimate_phi(_ALPHA_MAX)
    if r_hat_aggd <= phi_min:
        alpha = _ALPHA_MIN
    elif r_hat_aggd >= phi_max:
        alpha = _ALPHA_MAX
    else:
        alpha = float(
            optimize.brentq(
                lambda z: _estimate_phi(z) - r_hat_aggd,
                _ALPHA_MIN,
                _ALPHA_MAX,
            )
        )

    constant = float(np.sqrt(special.gamma(1.0 / alpha) / special.gamma(3.0 / alpha)))
    mean = float(
        (sigma_r - sigma_l) * constant * (special.gamma(2.0 / alpha) / special.gamma(1.0 / alpha))
    )
    return alpha, mean, sigma_l, sigma_r


def calculate_brisque_features(
    image: np.ndarray,
    kernel_size: int = 7,
    sigma: float = 7.0 / 6.0,
    c: float = 1.0 / 255.0,
) -> np.ndarray:
    """Compute the 18 single-scale BRISQUE NSS features for a grayscale image."""
    mscn_coefficients = calculate_mscn_coefficients(
        image, kernel_size=kernel_size, sigma=sigma, c=c
    )
    coefficients = calculate_pair_product_coefficients(mscn_coefficients)

    def _fit_one(name: str, coeff: np.ndarray) -> list[float]:
        alpha, mean, sigma_l, sigma_r = asymmetric_generalized_gaussian_fit(coeff)
        if name == "mscn":
            var = (sigma_l**2 + sigma_r**2) / 2.0
            return [alpha, var]
        return [alpha, mean, sigma_l**2, sigma_r**2]

    features = [_fit_one(name, coeff) for name, coeff in coefficients.items()]
    return np.asarray(list(chain.from_iterable(features)), dtype=np.float64)


def extract_brisque_features(
    image: ImageLike,
    kernel_size: int = 7,
    sigma: float = 7.0 / 6.0,
    c: float = 1.0 / 255.0,
) -> np.ndarray:
    """Extract the full 36-dimensional dual-scale BRISQUE feature vector."""
    gray = to_grayscale_float(image)
    if min(gray.shape) < 4:
        raise ValueError(
            f"Image must be at least 4x4 for dual-scale BRISQUE, got shape {gray.shape}."
        )

    full_features = calculate_brisque_features(gray, kernel_size=kernel_size, sigma=sigma, c=c)
    downscaled = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_CUBIC)
    half_features = calculate_brisque_features(
        downscaled, kernel_size=kernel_size, sigma=sigma, c=c
    )
    combined = np.concatenate((full_features, half_features))
    if combined.shape != (36,):
        raise RuntimeError(f"Expected 36 BRISQUE features, got shape {combined.shape}.")
    return combined
