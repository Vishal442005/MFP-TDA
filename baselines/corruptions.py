"""Deterministic Regime C (noise & geometric) and Regime E (stain-shift) corruptions."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates, rotate

from mfptda.filtrations import normalize_image


def _to_uint8_or_float(arr: np.ndarray, orig_dtype: np.dtype) -> np.ndarray:
    clipped = np.clip(arr, 0.0, 1.0)
    if np.issubdtype(orig_dtype, np.integer):
        return np.round(clipped * 255.0).astype(orig_dtype)
    return clipped.astype(orig_dtype)


def add_gaussian_snr(image: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    """Add calibrated zero-mean Gaussian noise at target Signal-to-Noise Ratio (dB)."""
    rng = np.random.default_rng(seed)
    x = normalize_image(image)
    sig_power = max(float(np.mean(x * x)), 1e-8)
    noise_std = np.sqrt(sig_power / (10.0 ** (snr_db / 10.0)))
    noisy = x + rng.normal(0.0, noise_std, size=x.shape)
    return _to_uint8_or_float(noisy, np.asarray(image).dtype)


def add_rician_snr(image: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    """Add MRI Rician magnitude noise calibrated to target SNR (dB)."""
    rng = np.random.default_rng(seed)
    x = normalize_image(image)
    sig_power = max(float(np.mean(x * x)), 1e-8)
    sigma = np.sqrt(sig_power / (2.0 * (10.0 ** (snr_db / 10.0))))
    n1 = rng.normal(0.0, sigma, size=x.shape)
    n2 = rng.normal(0.0, sigma, size=x.shape)
    noisy = np.sqrt((x + n1) ** 2 + n2**2)
    return _to_uint8_or_float(noisy, np.asarray(image).dtype)


def add_speckle_snr(image: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    """Add multiplicative ultrasound speckle noise calibrated to target SNR (dB)."""
    rng = np.random.default_rng(seed)
    x = normalize_image(image)
    noise_var = 1.0 / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_var), size=x.shape)
    noisy = x + x * noise
    return _to_uint8_or_float(noisy, np.asarray(image).dtype)


def elastic_deform(
    image: np.ndarray,
    alpha: float = 25.0,
    sigma: float = 4.0,
    seed: int = 42,
) -> np.ndarray:
    """Apply smooth elastic grid deformation with amplitude alpha and Gaussian smoothing sigma."""
    rng = np.random.default_rng(seed)
    x = normalize_image(image)
    h, w = x.shape[:2]
    scale = (alpha / 100.0) * (min(h, w) / 8.0)
    dx = gaussian_filter(rng.uniform(-1.0, 1.0, size=(h, w)), sigma=sigma, mode="reflect") * scale
    dy = gaussian_filter(rng.uniform(-1.0, 1.0, size=(h, w)), sigma=sigma, mode="reflect") * scale

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    coords = np.array([yy + dy, xx + dx])

    if x.ndim == 2:
        warped = map_coordinates(x, coords, order=1, mode="reflect")
    else:
        warped = np.stack(
            [
                map_coordinates(x[:, :, c], coords, order=1, mode="reflect")
                for c in range(x.shape[2])
            ],
            axis=2,
        )
    return _to_uint8_or_float(warped, np.asarray(image).dtype)


def rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate 2D/3D image by arbitrary angle in degrees keeping dimensions."""
    x = normalize_image(image)
    rot = rotate(x, angle=angle_deg, axes=(0, 1), reshape=False, order=1, mode="reflect")
    return _to_uint8_or_float(rot, np.asarray(image).dtype)


def affine_shear_image(image: np.ndarray, shear: float = 0.2) -> np.ndarray:
    """Apply centered affine shear transformation."""
    x = normalize_image(image)
    h, w = x.shape[:2]
    center = np.array([(h - 1) / 2.0, (w - 1) / 2.0])
    mat = np.array([[1.0, shear], [0.0, 1.0]])
    offset = center - mat @ center
    if x.ndim == 2:
        out = affine_transform(x, mat, offset=offset, order=1, mode="reflect")
    else:
        out = np.stack(
            [
                affine_transform(x[:, :, c], mat, offset=offset, order=1, mode="reflect")
                for c in range(x.shape[2])
            ],
            axis=2,
        )
    return _to_uint8_or_float(out, np.asarray(image).dtype)


def salt_pepper_occlusion(image: np.ndarray, prob: float = 0.05, seed: int = 42) -> np.ndarray:
    """Inject salt-and-pepper pixel corruption at rate prob."""
    rng = np.random.default_rng(seed)
    x = normalize_image(image).copy()
    mask = rng.random(size=x.shape[:2])
    salt = mask < (prob / 2.0)
    pepper = (mask >= (prob / 2.0)) & (mask < prob)
    x[salt] = 1.0
    x[pepper] = 0.0
    return _to_uint8_or_float(x, np.asarray(image).dtype)


def brightness_contrast_shift(
    image: np.ndarray, contrast: float = 1.25, brightness: float = 0.1
) -> np.ndarray:
    """Apply global affine illumination shift."""
    x = normalize_image(image)
    shifted = (x - 0.5) * contrast + 0.5 + brightness
    return _to_uint8_or_float(shifted, np.asarray(image).dtype)


def stain_shift_perturbation(
    image: np.ndarray, seed: int = 42, strength: float = 0.25
) -> np.ndarray:
    """Simulate cross-site H&E histology color/stain variation in RGB space (Regime E)."""
    rng = np.random.default_rng(seed)
    x = normalize_image(image)
    if x.ndim != 3 or x.shape[2] < 3:
        return brightness_contrast_shift(image, contrast=1.0 + strength, brightness=0.05)
    gains = rng.uniform(1.0 - strength, 1.0 + strength, size=(1, 1, 3))
    biases = rng.uniform(-0.08, 0.08, size=(1, 1, 3))
    return _to_uint8_or_float(x * gains + biases, np.asarray(image).dtype)


def apply_corruption_batch(
    images: np.ndarray,
    corruption: str,
    level: float,
    seed: int = 42,
) -> np.ndarray:
    """Apply a named Regime C/E corruption deterministically across a batch of images."""
    out = np.empty_like(images)
    for i, img in enumerate(images):
        s = seed + i
        if corruption == "gaussian":
            out[i] = add_gaussian_snr(img, snr_db=level, seed=s)
        elif corruption == "rician":
            out[i] = add_rician_snr(img, snr_db=level, seed=s)
        elif corruption == "speckle":
            out[i] = add_speckle_snr(img, snr_db=level, seed=s)
        elif corruption == "elastic":
            out[i] = elastic_deform(img, alpha=level, seed=s)
        elif corruption == "rotation":
            ang = float(np.random.default_rng(s).uniform(0.0, 360.0)) if level < 0 else float(level)
            out[i] = rotate_image(img, angle_deg=ang)
        elif corruption == "shear":
            out[i] = affine_shear_image(img, shear=level)
        elif corruption == "salt_pepper":
            out[i] = salt_pepper_occlusion(img, prob=level, seed=s)
        elif corruption == "illumination":
            out[i] = brightness_contrast_shift(img, contrast=1.0 + level, brightness=level * 0.4)
        elif corruption == "stain_shift":
            out[i] = stain_shift_perturbation(img, seed=s, strength=level)
        else:
            raise ValueError(f"Unknown corruption type: {corruption}")
    return out
