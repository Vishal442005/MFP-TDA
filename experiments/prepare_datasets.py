"""Dataset loading, SHA-256 / dHash deduplication, leakage verification, and CV split utilities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.ndimage import zoom
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit

from mfptda.filtrations import FiltrationConfig, normalize_image
from mfptda.persistence import PersistenceConfig
from mfptda.vectorize import VectorizationConfig


@dataclass
class DatasetBundle:
    """In-memory dataset container with deduplication & group provenance."""

    name: str
    images: np.ndarray  # (N, H, W) or (N, H, W, C) uint8/float32
    labels: np.ndarray  # (N,) int64
    n_classes: int
    class_names: list[str]
    groups: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def load_yaml_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load YAML experiment configuration."""
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_configs_from_yaml(
    cfg: dict[str, Any],
) -> tuple[FiltrationConfig, PersistenceConfig, VectorizationConfig]:
    """Instantiate FiltrationConfig, PersistenceConfig, and VectorizationConfig from YAML."""
    f_dict = cfg.get("filtrations", {})
    pht_dict = f_dict.get("pht", {})
    curv_dict = f_dict.get("curvature", {})
    coup_dict = f_dict.get("coupled", {})

    filt_cfg = FiltrationConfig(
        rgb_mode=str(f_dict.get("rgb_mode", "opponent")),
        sigma_pre=float(f_dict.get("sigma_pre", 0.85)),
        n_angles=int(pht_dict.get("n_angles", 16)),
        soft_mask_beta=float(pht_dict.get("soft_mask_beta", 12.0)),
        soft_mask_penalty=float(pht_dict.get("soft_mask_penalty", 4.0)),
        threshold_mode=str(pht_dict.get("threshold_mode", "otsu")),
        rho_grad=float(curv_dict.get("rho_grad", 1.5)),
        rho_window=float(curv_dict.get("rho_window", 2.0)),
        eps=float(curv_dict.get("eps", 1e-4)),
        eps0=float(curv_dict.get("eps0", 1e-6)),
        kappa_gain=float(curv_dict.get("kappa_gain", 4.0)),
        coupled_lambdas=tuple(float(x) for x in coup_dict.get("lambdas", [0.25, 0.50, 0.75])),
    )

    p_dict = cfg.get("persistence", {})
    pers_cfg = PersistenceConfig(
        homology_dims=tuple(int(d) for d in p_dict.get("homology_dims", [0, 1])),
        min_persistence=float(p_dict.get("min_persistence", 0.015)),
        cap_infinity=True,
    )

    v_dict = cfg.get("vectorization", {})
    l_dict = v_dict.get("landscape", {})
    pi_dict = v_dict.get("persistence_image", {})
    vec_cfg = VectorizationConfig(
        mode=str(v_dict.get("mode", "landscape+pi")),
        n_layers=int(l_dict.get("n_layers", 5)),
        resolution=int(l_dict.get("resolution", 40)),
        pi_grid_size=int(pi_dict.get("grid_size", 16)),
        pi_sigma=float(pi_dict.get("sigma", 0.05)),
        pi_alpha=float(pi_dict.get("alpha", 5.0)),
        pi_gamma=float(pi_dict.get("gamma", 2.0)),
        dft_rotation_invariant=bool(pht_dict.get("dft_rotation_invariant", True)),
    )
    return filt_cfg, pers_cfg, vec_cfg


def compute_image_sha256(image: np.ndarray) -> str:
    """Compute exact content SHA-256 hex digest of an image array."""
    arr = np.ascontiguousarray(image)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def compute_image_dhash(image: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) for near-duplicate grouping."""
    arr = normalize_image(image)
    if arr.ndim == 3:
        arr = np.mean(arr, axis=-1)
    h, w = arr.shape
    resized = zoom(arr, (hash_size / h, (hash_size + 1) / w), order=1)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for idx, val in enumerate(diff.ravel()):
        if bool(val):
            bits |= 1 << idx
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Bitwise Hamming distance between two integer perceptual hashes."""
    return (a ^ b).bit_count()


def deduplicate_bundle(
    bundle: DatasetBundle,
    hamming_threshold: int = 0,
) -> DatasetBundle:
    """Remove exact (SHA-256) and optional near-duplicate (dHash <= threshold) images."""
    seen_sha: set[str] = set()
    kept_hashes: list[int] = []
    kept_indices: list[int] = []

    for i in range(len(bundle.images)):
        sha = compute_image_sha256(bundle.images[i])
        if sha in seen_sha:
            continue
        if hamming_threshold > 0:
            dh = compute_image_dhash(bundle.images[i])
            if any(hamming_distance(dh, prev) <= hamming_threshold for prev in kept_hashes):
                continue
            kept_hashes.append(dh)
        seen_sha.add(sha)
        kept_indices.append(i)

    idx = np.asarray(kept_indices, dtype=int)
    new_groups = bundle.groups[idx] if bundle.groups is not None else None
    meta = dict(bundle.metadata)
    meta["n_original"] = int(len(bundle.images))
    meta["n_deduplicated"] = int(len(idx))
    meta["n_removed_duplicates"] = int(len(bundle.images) - len(idx))

    return DatasetBundle(
        name=bundle.name,
        images=bundle.images[idx],
        labels=bundle.labels[idx],
        n_classes=bundle.n_classes,
        class_names=bundle.class_names,
        groups=new_groups,
        metadata=meta,
    )


def verify_no_fold_leakage(
    images: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: np.ndarray | None = None,
) -> None:
    """Assert zero exact-hash or group overlap between train and test folds."""
    train_set = set(map(int, train_idx))
    test_set = set(map(int, test_idx))
    if train_set & test_set:
        raise AssertionError("Index overlap detected between train and test splits.")

    train_hashes = {compute_image_sha256(images[i]) for i in train_idx}
    test_hashes = {compute_image_sha256(images[i]) for i in test_idx}
    overlap = train_hashes & test_hashes
    if overlap:
        raise AssertionError(
            f"Duplicate image SHA-256 leakage detected across split ({len(overlap)} shared hashes)."
        )

    if groups is not None:
        g_train = {groups[i] for i in train_idx}
        g_test = {groups[i] for i in test_idx}
        if g_train & g_test:
            raise AssertionError("Group overlap detected between train and test splits.")


def build_cv_splits(
    bundle: DatasetBundle,
    n_folds: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create reproducible stratified (and group-aware if groups present) CV folds."""
    n = len(bundle.labels)
    if bundle.groups is not None and len(np.unique(bundle.groups)) >= n_folds:
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(n), bundle.labels, bundle.groups))
    else:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(n), bundle.labels))

    for tr, te in splits:
        verify_no_fold_leakage(bundle.images, tr, te, groups=bundle.groups)
    return splits


def sample_few_shot_subset(
    train_idx: np.ndarray,
    labels: np.ndarray,
    shots_per_class: int,
    seed: int = 42,
) -> np.ndarray:
    """Stratified few-shot subset sampling from a fold's training indices."""
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    train_labels = labels[train_idx]
    for c in np.unique(train_labels):
        c_idx = train_idx[train_labels == c]
        if len(c_idx) <= shots_per_class:
            chosen.extend(map(int, c_idx))
        else:
            perm = rng.choice(c_idx, size=shots_per_class, replace=False)
            chosen.extend(map(int, perm))
    return np.asarray(sorted(chosen), dtype=int)


def subsample_bundle_stratified(
    bundle: DatasetBundle,
    max_samples: int,
    seed: int = 42,
) -> DatasetBundle:
    """Stratified subsample capping total images at max_samples."""
    if max_samples <= 0 or len(bundle.labels) <= max_samples:
        return bundle
    sss = StratifiedShuffleSplit(n_splits=1, train_size=max_samples, random_state=seed)
    idx, _ = next(sss.split(np.zeros(len(bundle.labels)), bundle.labels))
    idx = np.sort(idx)
    new_groups = bundle.groups[idx] if bundle.groups is not None else None
    meta = dict(bundle.metadata)
    meta["subsampled_from"] = int(len(bundle.labels))
    meta["subsampled_to"] = int(len(idx))
    return DatasetBundle(
        name=bundle.name,
        images=bundle.images[idx],
        labels=bundle.labels[idx],
        n_classes=bundle.n_classes,
        class_names=bundle.class_names,
        groups=new_groups,
        metadata=meta,
    )


def _resize_batch_to_64(imgs: np.ndarray) -> np.ndarray:
    """Vectorized bilinear resize of (N, H, W[, C]) uint8 images to (N, 64, 64[, C])."""
    arr = np.asarray(imgs)
    if arr.shape[1] == 64 and arr.shape[2] == 64:
        return arr.astype(np.uint8)
    import torch
    import torch.nn.functional as F

    if arr.ndim == 3:
        t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(1)
        out = F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=False).squeeze(1)
    else:
        t = torch.from_numpy(arr.astype(np.float32)).permute(0, 3, 1, 2)
        out = F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=False).permute(
            0, 2, 3, 1
        )
    return np.clip(np.rint(out.numpy()), 0, 255).astype(np.uint8)


def load_synthetic_dataset(
    n_samples: int = 120,
    image_size: int = 64,
    seed: int = 42,
) -> DatasetBundle:
    """Generate an offline synthetic 3-class geometric topology dataset (blobs/rings/crosses)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:image_size, 0:image_size]
    images = []
    labels = []
    for i in range(n_samples):
        c = i % 3
        cy = rng.uniform(image_size * 0.35, image_size * 0.65)
        cx = rng.uniform(image_size * 0.35, image_size * 0.65)
        r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        img = np.zeros((image_size, image_size), dtype=np.float32)
        if c == 0:
            # Solid bright disk (H0 dominant)
            rad = rng.uniform(image_size * 0.14, image_size * 0.24)
            img = np.exp(-((r / max(rad, 1.0)) ** 4))
        elif c == 1:
            # Annular ring (H1 loop dominant)
            rad = rng.uniform(image_size * 0.18, image_size * 0.26)
            img = np.exp(-(((r - rad) / (image_size * 0.06)) ** 2))
        else:
            # Double-hole figure-eight (2x H1 loops)
            off = image_size * 0.12
            r1 = np.sqrt((yy - cy) ** 2 + (xx - (cx - off)) ** 2)
            r2 = np.sqrt((yy - cy) ** 2 + (xx - (cx + off)) ** 2)
            rad = image_size * 0.13
            img = np.maximum(
                np.exp(-(((r1 - rad) / (image_size * 0.045)) ** 2)),
                np.exp(-(((r2 - rad) / (image_size * 0.045)) ** 2)),
            )
        img += rng.normal(0.0, 0.04, size=img.shape).astype(np.float32)
        img = np.clip(img, 0.0, 1.0)
        images.append((img * 255.0).astype(np.uint8))
        labels.append(c)

    return DatasetBundle(
        name="synthetic",
        images=np.stack(images, axis=0),
        labels=np.asarray(labels, dtype=np.int64),
        n_classes=3,
        class_names=["disk", "ring", "double_ring"],
        metadata={"source": "synthetic"},
    )


def load_medmnist_dataset(
    name: str,
    data_dir: str | Path = "data",
    size: int = 64,
    deduplicate: bool = True,
    hamming_threshold: int = 0,
    max_samples: int = 0,
    seed: int = 42,
) -> DatasetBundle:
    """Load any supported MedMNIST, EuroSAT, FashionMNIST, or synthetic dataset cleanly."""
    key = name.lower().strip()
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    if key == "synthetic":
        bundle = load_synthetic_dataset(seed=seed)
        if deduplicate:
            bundle = deduplicate_bundle(bundle, hamming_threshold=hamming_threshold)
        if max_samples > 0:
            bundle = subsample_bundle_stratified(bundle, max_samples=max_samples, seed=seed)
        return bundle

    if key == "fashion_mnist":
        from torchvision.datasets import FashionMNIST

        imgs_list = []
        lbls_list = []
        for is_train in (True, False):
            ds = FashionMNIST(root=str(data_path), train=is_train, download=True)
            imgs_list.append(ds.data.numpy().astype(np.uint8))
            lbls_list.append(ds.targets.numpy().astype(np.int64))
        bundle = DatasetBundle(
            name="fashion_mnist",
            images=np.concatenate(imgs_list, axis=0),
            labels=np.concatenate(lbls_list, axis=0),
            n_classes=10,
            class_names=[
                "T-shirt",
                "Trouser",
                "Pullover",
                "Dress",
                "Coat",
                "Sandal",
                "Shirt",
                "Sneaker",
                "Bag",
                "Ankle boot",
            ],
            metadata={"source": "torchvision.FashionMNIST", "size": 64},
        )
    elif key == "eurosat":
        import io
        import urllib.request

        from PIL import Image

        pq_file = data_path / "eurosat_test.parquet"
        npz_file = data_path / "eurosat_64.npz"
        if npz_file.exists():
            d = np.load(npz_file, allow_pickle=False)
            imgs = d["images"]
            lbls = d["labels"].astype(np.int64)
            cls_names = (
                list(d["class_names"].tolist())
                if "class_names" in d
                else [f"class_{i}" for i in range(10)]
            )
        else:
            if not pq_file.exists():
                hf_url = (
                    "https://huggingface.co/datasets/timm/eurosat-rgb/resolve/main/"
                    "data/test-00000-of-00001.parquet"
                )
                urllib.request.urlretrieve(hf_url, pq_file)
            import pyarrow.parquet as pq

            tbl = pq.read_table(pq_file)
            py_dict = tbl.to_pydict()
            imgs = np.stack(
                [
                    np.asarray(Image.open(io.BytesIO(rec["bytes"])).convert("RGB"), dtype=np.uint8)
                    for rec in py_dict["image"]
                ],
                axis=0,
            )
            lbls = np.asarray(py_dict["label"], dtype=np.int64)
            cls_names = [
                "AnnualCrop",
                "Forest",
                "HerbaceousVegetation",
                "Highway",
                "Industrial",
                "Pasture",
                "PermanentCrop",
                "Residential",
                "River",
                "SeaLake",
            ]
        bundle = DatasetBundle(
            name="eurosat",
            images=imgs,
            labels=lbls,
            n_classes=len(cls_names),
            class_names=cls_names,
            metadata={"source": "hf.timm/eurosat-rgb", "size": 64},
        )
    else:
        import urllib.request

        from medmnist import INFO

        if key not in INFO:
            raise ValueError(f"Unknown dataset '{name}'. Available MedMNIST: {sorted(INFO.keys())}")
        info = INFO[key]
        npz64 = data_path / f"{key}_64.npz"
        npz28 = data_path / f"{key}.npz"
        if npz64.exists():
            d = np.load(npz64, allow_pickle=False)
            src_tag = f"medmnist_{size}"
        elif npz28.exists():
            d = np.load(npz28, allow_pickle=False)
            src_tag = "hf.medmnist_v2_resized_64"
        else:
            hf_url = (
                "https://huggingface.co/datasets/albertvillanova/medmnist-v2/"
                f"resolve/main/data/{key}.npz"
            )
            urllib.request.urlretrieve(hf_url, npz28)
            d = np.load(npz28, allow_pickle=False)
            src_tag = "hf.medmnist_v2_resized_64"

        imgs = np.concatenate([d[f"{sp}_images"] for sp in ("train", "val", "test")], axis=0)
        lbls = np.concatenate(
            [d[f"{sp}_labels"].squeeze(-1).astype(np.int64) for sp in ("train", "val", "test")],
            axis=0,
        )
        label_map = info.get("label", {})
        n_classes = len(label_map) if label_map else int(np.max(lbls) + 1)
        class_names = [label_map.get(str(i), f"class_{i}") for i in range(n_classes)]
        bundle = DatasetBundle(
            name=key,
            images=imgs,
            labels=lbls,
            n_classes=n_classes,
            class_names=class_names,
            metadata={"source": src_tag, "task": info.get("task", "unknown")},
        )

    if deduplicate:
        bundle = deduplicate_bundle(bundle, hamming_threshold=hamming_threshold)
    if max_samples > 0:
        bundle = subsample_bundle_stratified(bundle, max_samples=max_samples, seed=seed)
    bundle.images = _resize_batch_to_64(bundle.images)
    return bundle
