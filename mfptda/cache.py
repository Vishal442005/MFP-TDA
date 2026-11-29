"""HDF5 streaming cache for vectorized MFP-TDA features and persistence summaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from mfptda.filtrations import FiltrationConfig
from mfptda.persistence import PersistenceConfig, extract_image_diagrams
from mfptda.vectorize import VectorizationConfig, vectorize_image_diagrams


def compute_config_hash(
    dataset_name: str,
    split_name: str,
    filt_cfg: FiltrationConfig,
    pers_cfg: PersistenceConfig,
    vec_cfg: VectorizationConfig,
    channels: tuple[str, ...],
) -> str:
    """Compute deterministic SHA-256 prefix for cache invalidation."""
    payload = {
        "dataset": dataset_name,
        "split": split_name,
        "filtrations": filt_cfg.__dict__,
        "persistence": pers_cfg.__dict__,
        "vectorization": vec_cfg.__dict__,
        "channels": list(channels),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def _extract_and_vectorize_one(
    image: np.ndarray,
    filt_cfg: FiltrationConfig,
    pers_cfg: PersistenceConfig,
    vec_cfg: VectorizationConfig,
    channels: tuple[str, ...],
) -> dict[str, np.ndarray]:
    diagrams = extract_image_diagrams(
        image, filt_cfg=filt_cfg, pers_cfg=pers_cfg, channels=channels
    )
    grouped = vectorize_image_diagrams(
        diagrams,
        cfg=vec_cfg,
        homology_dims=pers_cfg.homology_dims,
        soft_mask_penalty=filt_cfg.soft_mask_penalty,
        return_grouped=True,
    )
    assert isinstance(grouped, dict)
    return grouped


def extract_or_load_cached_features(
    images: np.ndarray | list[np.ndarray],
    labels: np.ndarray,
    cache_dir: str | Path,
    dataset_name: str,
    split_name: str,
    filt_cfg: FiltrationConfig,
    pers_cfg: PersistenceConfig,
    vec_cfg: VectorizationConfig,
    channels: tuple[str, ...] = ("int", "dir", "curv", "coupled"),
    n_jobs: int = -1,
    chunk_size: int = 256,
) -> tuple[dict[str, np.ndarray], np.ndarray, Path]:
    """Stream-extract grouped features to HDF5 or load instantaneously if cached."""
    from joblib import Parallel, delayed

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cfg_hash = compute_config_hash(dataset_name, split_name, filt_cfg, pers_cfg, vec_cfg, channels)
    h5_path = cache_root / f"{dataset_name}_{split_name}_{cfg_hash}.h5"

    if h5_path.exists():
        with h5py.File(h5_path, "r") as hf:
            if len(hf["labels"]) == len(labels):
                grouped_loaded = {k: np.asarray(hf[f"groups/{k}"]) for k in hf["groups"].keys()}
                labels_loaded = np.asarray(hf["labels"])
                return grouped_loaded, labels_loaded, h5_path

    n_total = len(images)
    if n_total == 0:
        raise ValueError("Cannot extract features from an empty image sequence.")

    sample_groups = _extract_and_vectorize_one(images[0], filt_cfg, pers_cfg, vec_cfg, channels)
    group_dims = {k: v.shape[0] for k, v in sample_groups.items()}

    tmp_path = h5_path.with_suffix(".tmp.h5")
    with h5py.File(tmp_path, "w") as hf:
        hf.attrs["dataset"] = dataset_name
        hf.attrs["split"] = split_name
        hf.attrs["config_hash"] = cfg_hash
        hf.create_dataset("labels", data=np.asarray(labels, dtype=np.int64))
        grp = hf.create_group("groups")
        datasets: dict[str, Any] = {
            k: grp.create_dataset(
                k,
                shape=(n_total, dim),
                dtype=np.float32,
                compression="gzip",
                compression_opts=4,
            )
            for k, dim in group_dims.items()
        }

        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            batch_res = Parallel(n_jobs=n_jobs)(
                delayed(_extract_and_vectorize_one)(
                    images[i], filt_cfg, pers_cfg, vec_cfg, channels
                )
                for i in range(start, end)
            )
            for k in group_dims:
                datasets[k][start:end] = np.stack([item[k] for item in batch_res], axis=0).astype(
                    np.float32
                )

    tmp_path.replace(h5_path)
    with h5py.File(h5_path, "r") as hf:
        grouped_out = {k: np.asarray(hf[f"groups/{k}"]) for k in hf["groups"].keys()}
        labels_out = np.asarray(hf["labels"])
    return grouped_out, labels_out, h5_path
