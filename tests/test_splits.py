"""Tests for deduplication, group-aware CV splitting, and zero-leakage checks."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.prepare_datasets import (
    DatasetBundle,
    build_cv_splits,
    deduplicate_bundle,
    load_synthetic_dataset,
    sample_few_shot_subset,
    verify_no_fold_leakage,
)


def test_deduplicate_removes_exact_duplicates() -> None:
    base = load_synthetic_dataset(n_samples=30, image_size=32, seed=42)
    dup_imgs = np.concatenate([base.images, base.images[:5]], axis=0)
    dup_lbls = np.concatenate([base.labels, base.labels[:5]], axis=0)
    bundle = DatasetBundle(
        name="dup_test",
        images=dup_imgs,
        labels=dup_lbls,
        n_classes=3,
        class_names=base.class_names,
    )
    clean = deduplicate_bundle(bundle, hamming_threshold=0)
    assert len(clean.images) == 30
    assert clean.metadata["n_removed_duplicates"] == 5


def test_verify_no_fold_leakage_catches_duplicates() -> None:
    base = load_synthetic_dataset(n_samples=12, image_size=32, seed=42)
    imgs = np.concatenate([base.images, base.images[:1]], axis=0)
    tr = np.arange(0, 10)
    te = np.array([10, 11, 12])  # index 12 is an exact copy of index 0
    with pytest.raises(AssertionError, match="leakage"):
        verify_no_fold_leakage(imgs, tr, te)


def test_build_cv_splits_and_few_shot_subset() -> None:
    bundle = load_synthetic_dataset(n_samples=45, image_size=32, seed=42)
    splits = build_cv_splits(bundle, n_folds=5, seed=42)
    assert len(splits) == 5
    tr0, te0 = splits[0]
    verify_no_fold_leakage(bundle.images, tr0, te0)

    few = sample_few_shot_subset(tr0, bundle.labels, shots_per_class=3, seed=42)
    assert len(few) == 9
    for c in range(3):
        assert int(np.sum(bundle.labels[few] == c)) == 3
