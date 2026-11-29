"""Multi-filtration scalar field constructors on 2D cubical grids.

Implements the three complementary channels of MFP-TDA:
1. Bidirectional Intensity Filtration (F_int): sublevel & superlevel scalar fields.
2. Soft-Masked Directional PHT (F_dir): K angular height sweeps over smooth support.
3. Regularized Structure-Tensor Coherence (F_curv): smoothed gradient anisotropy field.

All operators are 100% box-free and kernel-free (no learned convolutional filters).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu


@dataclass(frozen=True)
class FiltrationConfig:
    """Configuration for the three complementary cubical filtrations."""

    rgb_mode: str = "luminance"  # "luminance" | "opponent"
    sigma_pre: float = 0.0  # Optional pre-smoothing scale for noisy imaging
    n_angles: int = 16
    soft_mask_beta: float = 12.0
    soft_mask_penalty: float = 4.0
    threshold_mode: str = "otsu"  # "otsu" | "quantile_50"
    center_mode: str = "geometric"  # "geometric" | "centroid"
    rho_grad: float = 1.5
    rho_window: float = 2.0
    eps: float = 1e-4
    eps0: float = 1e-6
    kappa_gain: float = 4.0
    coupled_lambdas: tuple[float, ...] = (0.25, 0.50, 0.75)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize a 2D grayscale (H, W) or multi-channel (H, W, C) image to float64 in [0, 1]."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    max_val = float(np.max(arr)) if arr.size else 0.0
    min_val = float(np.min(arr)) if arr.size else 0.0
    if max_val > 1.0 or min_val < 0.0:
        is_uint_range = np.issubdtype(np.asarray(image).dtype, np.integer) or (
            max_val <= 255.0 and min_val >= 0.0
        )
        if is_uint_range:
            arr = arr / 255.0
        else:
            span = max_val - min_val
            arr = (arr - min_val) / span if span > 1e-12 else np.zeros_like(arr)
    return np.clip(arr, 0.0, 1.0)


def to_luminance(image: np.ndarray) -> np.ndarray:
    """Convert normalized image (H, W) or (H, W, C) to a single luminance field in [0, 1]."""
    arr = normalize_image(image)
    if arr.ndim == 2:
        return arr
    if arr.shape[2] >= 3:
        return 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    return np.mean(arr, axis=2)


def to_scalar_channels(image: np.ndarray, rgb_mode: str = "luminance") -> dict[str, np.ndarray]:
    """Extract deterministic scalar channels from grayscale or RGB input."""
    arr = normalize_image(image)
    lum = to_luminance(arr)
    channels = {"lum": lum}
    if rgb_mode == "opponent" and arr.ndim == 3 and arr.shape[2] >= 3:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        channels["rg"] = np.clip(0.5 * (r - g + 1.0), 0.0, 1.0)
        channels["by"] = np.clip(0.25 * (r + g - 2.0 * b + 2.0), 0.0, 1.0)
    elif rgb_mode not in ("luminance", "opponent"):
        raise ValueError(f"Unknown rgb_mode: {rgb_mode}")
    return channels


def compute_bidirectional_intensity(
    image: np.ndarray, rgb_mode: str = "luminance", sigma_pre: float = 0.0
) -> dict[str, np.ndarray]:
    """Construct Channel 1 (F_int): sublevel and superlevel intensity filtrations."""
    scalars = to_scalar_channels(image, rgb_mode=rgb_mode)
    fields: dict[str, np.ndarray] = {}
    for name, field in scalars.items():
        smoothed = (
            gaussian_filter(field, sigma=sigma_pre, mode="reflect") if sigma_pre > 0.0 else field
        )
        prefix = "int" if name == "lum" else f"int_{name}"
        fields[f"{prefix}_sub"] = smoothed
        fields[f"{prefix}_super"] = 1.0 - smoothed
    return fields


def compute_soft_support(
    scalar: np.ndarray,
    threshold_mode: str = "otsu",
    beta: float = 12.0,
) -> np.ndarray:
    """Compute smooth foreground support weight s(x) in (0, 1) with Lipschitz constant beta/4."""
    if np.ptp(scalar) < 1e-8:
        tau = 0.5
    elif threshold_mode == "otsu":
        tau = float(threshold_otsu(scalar))
    elif threshold_mode == "quantile_50":
        tau = float(np.median(scalar))
    else:
        raise ValueError(f"Unknown threshold_mode: {threshold_mode}")
    z = np.clip(beta * (scalar - tau), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_directional_filtrations(
    image: np.ndarray,
    n_angles: int = 16,
    soft_mask_beta: float = 12.0,
    soft_mask_penalty: float = 4.0,
    threshold_mode: str = "otsu",
    center_mode: str = "geometric",
    sigma_pre: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct Channel 2 (F_dir): K soft-masked directional height fields.

    Returns:
        fields: Array of shape (n_angles, H, W) containing directional filtrations.
        thetas: Array of shape (n_angles,) with sweep angles in [0, 2*pi).
    """
    lum = to_luminance(image)
    if sigma_pre > 0.0:
        lum = gaussian_filter(lum, sigma=sigma_pre, mode="reflect")
    h, w = lum.shape
    support = compute_soft_support(lum, threshold_mode=threshold_mode, beta=soft_mask_beta)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    if center_mode == "geometric":
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
    elif center_mode == "centroid":
        mass = float(np.sum(support))
        if mass > 1e-8:
            cx = float(np.sum(xx * support) / mass)
            cy = float(np.sum(yy * support) / mass)
        else:
            cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    else:
        raise ValueError(f"Unknown center_mode: {center_mode}")

    scale = max(w / 2.0, h / 2.0, 1.0)
    x_norm = (xx - cx) / scale
    y_norm = (yy - cy) / scale

    thetas = np.linspace(0.0, 2.0 * np.pi, num=n_angles, endpoint=False)
    penalty_term = soft_mask_penalty * (1.0 - support)

    fields = np.empty((n_angles, h, w), dtype=np.float64)
    for k, theta in enumerate(thetas):
        height = x_norm * np.cos(theta) + y_norm * np.sin(theta)
        fields[k] = height + penalty_term
    return fields, thetas


def compute_structure_tensor_coherence(
    image: np.ndarray,
    rho_grad: float = 1.5,
    rho_window: float = 2.0,
    eps: float = 1e-4,
    eps0: float = 1e-6,
    kappa_gain: float = 4.0,
) -> dict[str, np.ndarray]:
    """Construct Channel 3 (F_curv): regularized structure-tensor coherence-strength field.

    Uses bounded monotone transform 1 - tanh(kappa_gain * kappa) so the output spans (0, 1]
    effectively while preserving exact Lipschitz continuity under perturbations (Theorem 1).
    """
    arr = normalize_image(image)
    if arr.ndim == 2:
        arr = arr[:, :, None]

    j11 = np.zeros(arr.shape[:2], dtype=np.float64)
    j12 = np.zeros(arr.shape[:2], dtype=np.float64)
    j22 = np.zeros(arr.shape[:2], dtype=np.float64)

    for c in range(arr.shape[2]):
        ch = arr[:, :, c]
        dy = gaussian_filter(ch, sigma=rho_grad, order=(1, 0), mode="reflect")
        dx = gaussian_filter(ch, sigma=rho_grad, order=(0, 1), mode="reflect")
        j11 += dx * dx
        j12 += dx * dy
        j22 += dy * dy

    j11 = gaussian_filter(j11, sigma=rho_window, mode="reflect")
    j12 = gaussian_filter(j12, sigma=rho_window, mode="reflect")
    j22 = gaussian_filter(j22, sigma=rho_window, mode="reflect")

    trace = j11 + j22
    diff = j11 - j22
    disc = np.sqrt(np.maximum(diff * diff + 4.0 * j12 * j12, 0.0))
    lam1 = 0.5 * (trace + disc)
    lam2 = np.maximum(0.5 * (trace - disc), 0.0)

    coherence = (lam1 - lam2) / (lam1 + lam2 + eps)
    kappa = coherence * np.sqrt(lam1 + eps0)
    bounded_kappa = np.tanh(kappa_gain * kappa)
    return {
        "curv_super": 1.0 - bounded_kappa,
        "curv_raw": kappa,
    }


def compute_coupled_filtrations(
    int_fields: dict[str, np.ndarray],
    curv_field: np.ndarray,
    lambdas: tuple[float, ...] = (0.25, 0.50, 0.75),
) -> dict[str, np.ndarray]:
    """Construct Channel 4 (F_coupled): Radon-sliced intensity-curvature filtrations.

    Computes f_lambda^pm = (1 - lambda) * f_int^pm + lambda * f_curv in O(N) per slice,
    resolving joint intensity-curvature binding (Theorem 6).
    """
    coupled: dict[str, np.ndarray] = {}
    f_sub = int_fields["int_sub"]
    f_super = int_fields["int_super"]
    for idx, lam in enumerate(lambdas):
        coupled[f"coupled_sub_{idx:02d}"] = (1.0 - lam) * f_sub + lam * curv_field
        coupled[f"coupled_super_{idx:02d}"] = (1.0 - lam) * f_super + lam * curv_field
    return coupled


def extract_all_filtrations(
    image: np.ndarray,
    config: FiltrationConfig | None = None,
    channels: tuple[str, ...] = ("int", "dir", "curv", "coupled"),
) -> dict[str, np.ndarray]:
    """Compute selected filtration channels for a single 2D image.

    Returns a dictionary mapping channel keys (e.g. 'int_sub', 'dir_00', 'curv_super',
    'coupled_sub_01') to 2D float64 scalar arrays ready for cubical persistence extraction.
    """
    cfg = config or FiltrationConfig()
    out: dict[str, np.ndarray] = {}

    int_fields: dict[str, np.ndarray] | None = None
    if "int" in channels or "coupled" in channels:
        int_fields = compute_bidirectional_intensity(
            image, rgb_mode=cfg.rgb_mode, sigma_pre=cfg.sigma_pre
        )
    if "int" in channels and int_fields is not None:
        out.update(int_fields)

    if "dir" in channels:
        dir_fields, _ = compute_directional_filtrations(
            image,
            n_angles=cfg.n_angles,
            soft_mask_beta=cfg.soft_mask_beta,
            soft_mask_penalty=cfg.soft_mask_penalty,
            threshold_mode=cfg.threshold_mode,
            center_mode=cfg.center_mode,
            sigma_pre=cfg.sigma_pre,
        )
        for k in range(cfg.n_angles):
            out[f"dir_{k:02d}"] = dir_fields[k]

    curv_fields: dict[str, np.ndarray] | None = None
    if "curv" in channels or "coupled" in channels:
        curv_fields = compute_structure_tensor_coherence(
            image,
            rho_grad=cfg.rho_grad,
            rho_window=cfg.rho_window,
            eps=cfg.eps,
            eps0=cfg.eps0,
            kappa_gain=cfg.kappa_gain,
        )
    if "curv" in channels and curv_fields is not None:
        out["curv_super"] = curv_fields["curv_super"]

    if "coupled" in channels and int_fields is not None and curv_fields is not None:
        out.update(
            compute_coupled_filtrations(
                int_fields,
                curv_fields["curv_super"],
                lambdas=cfg.coupled_lambdas,
            )
        )

    return out
