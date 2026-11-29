"""Fast C++-backed cubical persistent homology extraction (H0 and H1) and cycle back-projection."""

from __future__ import annotations

from dataclasses import dataclass

import gudhi
import numpy as np
from joblib import Parallel, delayed

from mfptda.filtrations import FiltrationConfig, extract_all_filtrations


@dataclass(frozen=True)
class PersistenceConfig:
    """Configuration for cubical persistent homology extraction."""

    homology_dims: tuple[int, ...] = (0, 1)
    min_persistence: float = 1e-4
    cap_infinity: bool = True


def _channel_ceiling(channel_name: str, field: np.ndarray, penalty: float = 4.0) -> float:
    """Return deterministic finite upper bound for infinite-persistence features."""
    if channel_name.startswith("dir_"):
        return float(np.sqrt(2.0) + penalty + 0.5)
    if channel_name.startswith(("int", "curv", "coupled")):
        return 1.05
    return float(np.max(field)) + 0.1


def compute_cubical_diagrams(
    field: np.ndarray,
    channel_name: str = "generic",
    homology_dims: tuple[int, ...] = (0, 1),
    min_persistence: float = 1e-4,
    cap_infinity: bool = True,
    soft_mask_penalty: float = 4.0,
) -> dict[int, np.ndarray]:
    """Compute H0 and H1 persistence diagrams from a 2D scalar field using GUDHI CubicalComplex.

    Returns:
        Dictionary mapping homology dimension q -> (N_q, 2) float64 array of (birth, death).
    """
    cc = gudhi.CubicalComplex(top_dimensional_cells=np.asarray(field, dtype=np.float64))
    cc.persistence(homology_coeff_field=2, min_persistence=min_persistence)

    ceiling = _channel_ceiling(channel_name, field, penalty=soft_mask_penalty)
    diagrams: dict[int, np.ndarray] = {}

    for dim in homology_dims:
        intervals = np.asarray(cc.persistence_intervals_in_dimension(dim), dtype=np.float64)
        if intervals.size == 0:
            diagrams[dim] = np.empty((0, 2), dtype=np.float64)
            continue
        if cap_infinity:
            inf_mask = np.isinf(intervals[:, 1])
            if np.any(inf_mask):
                intervals = intervals.copy()
                intervals[inf_mask, 1] = np.maximum(ceiling, intervals[inf_mask, 0] + 1e-3)
        diagrams[dim] = intervals
    return diagrams


def extract_critical_generators(
    field: np.ndarray,
    top_k: int = 5,
    homology_dims: tuple[int, ...] = (0, 1),
) -> dict[int, list[dict[str, object]]]:
    """Back-project top-k most persistent H0/H1 birth/death critical pixels onto 2D coordinates.

    Uses GUDHI's cofaces_of_persistence_pairs() to locate the exact 2-cells (pixels)
    responsible for creating and destroying topological components and loops.
    """
    h, w = field.shape
    cc = gudhi.CubicalComplex(top_dimensional_cells=np.asarray(field, dtype=np.float64))
    cc.persistence(homology_coeff_field=2, min_persistence=0.0)
    cofaces_finite, cofaces_infinite = cc.cofaces_of_persistence_pairs()

    results: dict[int, list[dict[str, object]]] = {dim: [] for dim in homology_dims}

    def _idx_to_rc(flat_idx: int) -> tuple[int, int]:
        return int(flat_idx // w), int(flat_idx % w)

    for dim in homology_dims:
        items: list[dict[str, object]] = []
        if dim < len(cofaces_finite):
            for birth_idx, death_idx in cofaces_finite[dim]:
                br, bc = _idx_to_rc(int(birth_idx))
                dr, dc = _idx_to_rc(int(death_idx))
                b_val = float(field[br, bc])
                d_val = float(field[dr, dc])
                items.append(
                    {
                        "birth": b_val,
                        "death": d_val,
                        "persistence": max(0.0, d_val - b_val),
                        "birth_rc": (br, bc),
                        "death_rc": (dr, dc),
                        "infinite": False,
                    }
                )
        if dim < len(cofaces_infinite):
            for birth_idx in cofaces_infinite[dim]:
                br, bc = _idx_to_rc(int(birth_idx))
                b_val = float(field[br, bc])
                items.append(
                    {
                        "birth": b_val,
                        "death": float("inf"),
                        "persistence": float("inf"),
                        "birth_rc": (br, bc),
                        "death_rc": None,
                        "infinite": True,
                    }
                )
        items.sort(key=lambda x: float(x["persistence"]), reverse=True)
        results[dim] = items[:top_k]
    return results


def extract_image_diagrams(
    image: np.ndarray,
    filt_cfg: FiltrationConfig | None = None,
    pers_cfg: PersistenceConfig | None = None,
    channels: tuple[str, ...] = ("int", "dir", "curv", "coupled"),
) -> dict[str, dict[int, np.ndarray]]:
    """Extract persistence diagrams across all selected filtration channels for one image."""
    fcfg = filt_cfg or FiltrationConfig()
    pcfg = pers_cfg or PersistenceConfig()
    fields = extract_all_filtrations(image, config=fcfg, channels=channels)
    return {
        ch_name: compute_cubical_diagrams(
            field,
            channel_name=ch_name,
            homology_dims=pcfg.homology_dims,
            min_persistence=pcfg.min_persistence,
            cap_infinity=pcfg.cap_infinity,
            soft_mask_penalty=fcfg.soft_mask_penalty,
        )
        for ch_name, field in fields.items()
    }


def extract_batch_diagrams(
    images: np.ndarray | list[np.ndarray],
    filt_cfg: FiltrationConfig | None = None,
    pers_cfg: PersistenceConfig | None = None,
    channels: tuple[str, ...] = ("int", "dir", "curv", "coupled"),
    n_jobs: int = -1,
) -> list[dict[str, dict[int, np.ndarray]]]:
    """Extract multi-filtration persistence diagrams for a batch of images in parallel."""
    fcfg = filt_cfg or FiltrationConfig()
    pcfg = pers_cfg or PersistenceConfig()
    return list(
        Parallel(n_jobs=n_jobs)(
            delayed(extract_image_diagrams)(img, fcfg, pcfg, channels) for img in images
        )
    )
