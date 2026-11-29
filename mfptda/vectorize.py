"""Vectorization of persistence diagrams into stable Banach/Hilbert representations.

Supports:
- Persistence Landscapes (top k layers over uniform threshold grid)
- Weighted Persistence Images (2D Gaussian kernel over birth-persistence coordinates)
- Betti Curves (baseline ablation representation)
- Circular 1D DFT Angular Magnitude Pooling for SO(2)-invariant F_dir PHT
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VectorizationConfig:
    """Configuration for persistence diagram vectorization."""

    mode: str = "landscape"  # "landscape" | "persistence_image" | "betti" | "landscape+pi"
    n_layers: int = 5
    resolution: int = 50
    pi_grid_size: int = 20
    pi_sigma: float = 0.05
    pi_alpha: float = 5.0
    pi_gamma: float = 1.0
    dft_rotation_invariant: bool = True


def _channel_range(channel_name: str, penalty: float = 4.0) -> tuple[float, float]:
    """Deterministic filtration domain [t_min, t_max] per channel type."""
    if channel_name.startswith("dir_"):
        return (-1.5, float(np.sqrt(2.0) + penalty + 0.5))
    return (0.0, 1.05)


def persistence_landscape(
    diagram: np.ndarray,
    n_layers: int = 5,
    resolution: int = 50,
    t_range: tuple[float, float] = (0.0, 1.05),
) -> np.ndarray:
    """Compute top-k Persistence Landscape layers on a uniform grid.

    Returns array of shape (n_layers, resolution).
    """
    t_grid = np.linspace(t_range[0], t_range[1], num=resolution, dtype=np.float64)
    if diagram.size == 0:
        return np.zeros((n_layers, resolution), dtype=np.float64)

    births = diagram[:, 0:1]
    deaths = diagram[:, 1:2]
    valid = np.isfinite(births[:, 0]) & np.isfinite(deaths[:, 0]) & (deaths[:, 0] > births[:, 0])
    if not np.any(valid):
        return np.zeros((n_layers, resolution), dtype=np.float64)

    births = births[valid]
    deaths = deaths[valid]
    tents = np.maximum(0.0, np.minimum(t_grid[None, :] - births, deaths - t_grid[None, :]))

    if tents.shape[0] < n_layers:
        padded = np.zeros((n_layers, resolution), dtype=np.float64)
        sorted_tents = np.sort(tents, axis=0)[::-1]
        padded[: tents.shape[0]] = sorted_tents
        return padded

    # Partial sort for top-k largest tent values at every grid point
    part = np.partition(tents, kth=tents.shape[0] - n_layers, axis=0)[-n_layers:]
    return np.sort(part, axis=0)[::-1]


def persistence_image(
    diagram: np.ndarray,
    grid_size: int = 20,
    sigma: float = 0.05,
    alpha: float = 5.0,
    gamma: float = 1.0,
    t_range: tuple[float, float] = (0.0, 1.05),
) -> np.ndarray:
    """Compute weighted Persistence Image in birth-persistence coordinates.

    Weighting w(p) = arctan(alpha * p^gamma) smoothly suppresses diagonal noise.
    """
    if diagram.size == 0:
        return np.zeros((grid_size, grid_size), dtype=np.float64)

    valid = (
        np.isfinite(diagram[:, 0]) & np.isfinite(diagram[:, 1]) & (diagram[:, 1] > diagram[:, 0])
    )
    if not np.any(valid):
        return np.zeros((grid_size, grid_size), dtype=np.float64)

    births = diagram[valid, 0]
    pers = diagram[valid, 1] - births
    weights = np.arctan(alpha * np.power(np.maximum(pers, 0.0), gamma))

    b_grid = np.linspace(t_range[0], t_range[1], num=grid_size, dtype=np.float64)
    p_max = max(t_range[1] - t_range[0], 1e-3)
    p_grid = np.linspace(0.0, p_max, num=grid_size, dtype=np.float64)
    bb, pp = np.meshgrid(b_grid, p_grid, indexing="xy")

    bw = sigma * p_max
    denom = 2.0 * bw * bw
    diff_b = bb[None, :, :] - births[:, None, None]
    diff_p = pp[None, :, :] - pers[:, None, None]
    gauss = np.exp(-(diff_b * diff_b + diff_p * diff_p) / denom)
    return np.tensordot(weights, gauss, axes=(0, 0))


def betti_curve(
    diagram: np.ndarray,
    resolution: int = 50,
    t_range: tuple[float, float] = (0.0, 1.05),
) -> np.ndarray:
    """Compute Betti curve (number of alive topological features at each threshold t)."""
    t_grid = np.linspace(t_range[0], t_range[1], num=resolution, dtype=np.float64)
    if diagram.size == 0:
        return np.zeros(resolution, dtype=np.float64)
    valid = np.isfinite(diagram[:, 0]) & np.isfinite(diagram[:, 1])
    if not np.any(valid):
        return np.zeros(resolution, dtype=np.float64)
    births = diagram[valid, 0:1]
    deaths = diagram[valid, 1:2]
    alive = (births <= t_grid[None, :]) & (t_grid[None, :] < deaths)
    return np.sum(alive, axis=0, dtype=np.float64)


def vectorize_diagram(
    diagram: np.ndarray,
    channel_name: str,
    cfg: VectorizationConfig,
    soft_mask_penalty: float = 4.0,
) -> np.ndarray:
    """Vectorize a single persistence diagram according to cfg.mode."""
    t_range = _channel_range(channel_name, penalty=soft_mask_penalty)
    parts: list[np.ndarray] = []
    if "landscape" in cfg.mode:
        parts.append(
            persistence_landscape(
                diagram,
                n_layers=cfg.n_layers,
                resolution=cfg.resolution,
                t_range=t_range,
            ).ravel()
        )
    if "persistence_image" in cfg.mode or cfg.mode == "landscape+pi":
        parts.append(
            persistence_image(
                diagram,
                grid_size=cfg.pi_grid_size,
                sigma=cfg.pi_sigma,
                alpha=cfg.pi_alpha,
                gamma=cfg.pi_gamma,
                t_range=t_range,
            ).ravel()
        )
    if cfg.mode == "betti":
        parts.append(
            betti_curve(
                diagram,
                resolution=cfg.resolution,
                t_range=t_range,
            )
        )
    if not parts:
        raise ValueError(f"Unsupported vectorization mode: {cfg.mode}")
    return np.concatenate(parts, axis=0)


def angular_dft_pool(directional_vectors: np.ndarray) -> np.ndarray:
    """Apply 1D real FFT magnitude across angular axis K for discrete SO(2) invariance.

    Args:
        directional_vectors: Shape (K, D) for K uniformly spaced sweep angles.

    Returns:
        Flattened rotation-invariant spectral vector of shape ((K // 2 + 1) * D,).
    """
    if directional_vectors.ndim != 2:
        raise ValueError(f"Expected 2D array (K, D), got {directional_vectors.shape}")
    spectrum = np.abs(np.fft.rfft(directional_vectors, axis=0))
    return spectrum.ravel()


def vectorize_image_diagrams(
    diagrams: dict[str, dict[int, np.ndarray]],
    cfg: VectorizationConfig | None = None,
    homology_dims: tuple[int, ...] = (0, 1),
    soft_mask_penalty: float = 4.0,
    return_grouped: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    """Vectorize all channels of one image, applying DFT pooling to F_dir when enabled."""
    vcfg = cfg or VectorizationConfig()
    groups: dict[str, list[np.ndarray]] = {"int": [], "curv": [], "coupled": []}
    dir_rows: list[np.ndarray] = []

    for ch_name in sorted(diagrams.keys()):
        ch_vecs = [
            vectorize_diagram(
                diagrams[ch_name][dim],
                channel_name=ch_name,
                cfg=vcfg,
                soft_mask_penalty=soft_mask_penalty,
            )
            for dim in homology_dims
            if dim in diagrams[ch_name]
        ]
        if not ch_vecs:
            continue
        vec = np.concatenate(ch_vecs, axis=0)
        if ch_name.startswith("dir_"):
            dir_rows.append(vec)
        elif ch_name.startswith("curv"):
            groups["curv"].append(vec)
        elif ch_name.startswith("coupled"):
            groups["coupled"].append(vec)
        else:
            groups["int"].append(vec)

    grouped_out: dict[str, np.ndarray] = {}
    if groups["int"]:
        grouped_out["int"] = np.concatenate(groups["int"], axis=0)
    if dir_rows:
        dir_mat = np.stack(dir_rows, axis=0)
        grouped_out["dir"] = (
            angular_dft_pool(dir_mat) if vcfg.dft_rotation_invariant else dir_mat.ravel()
        )
    if groups["curv"]:
        grouped_out["curv"] = np.concatenate(groups["curv"], axis=0)
    if groups["coupled"]:
        grouped_out["coupled"] = np.concatenate(groups["coupled"], axis=0)

    if return_grouped:
        return grouped_out
    ordered = [grouped_out[k] for k in ("int", "dir", "curv", "coupled") if k in grouped_out]
    return np.concatenate(ordered, axis=0) if ordered else np.empty(0, dtype=np.float64)
