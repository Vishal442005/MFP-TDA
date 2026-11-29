"""Tests for statistical audit functions, corruptions, and baseline classifiers."""

from __future__ import annotations

import numpy as np

from baselines.classical_tda import (
    HOGRBFSVM,
    LBPRandomForest,
    SingleFiltrationTDA,
    WECTClassifier,
)
from baselines.cnn_vit import TorchVisionBaseline
from baselines.corruptions import apply_corruption_batch
from baselines.gnn_superpixel import SuperpixelGNNBaseline
from experiments.metrics import compute_classification_metrics, compute_robustness_aurc
from experiments.prepare_datasets import load_synthetic_dataset
from experiments.run_stats import (
    bayesian_rope_test,
    friedman_nemenyi,
    holm_bonferroni,
    nadeau_bengio_ttest,
)


def test_statistical_tests_and_rope_sum_to_one() -> None:
    a = np.array([0.88, 0.89, 0.87, 0.90, 0.88])
    b = np.array([0.81, 0.82, 0.80, 0.83, 0.81])
    nb = nadeau_bengio_ttest(a, b, test_train_ratio=0.25)
    assert nb["mean_diff"] > 0.05
    assert 0.0 <= nb["p_value"] < 0.05

    adj = holm_bonferroni([0.001, 0.04, 0.2])
    assert np.all(adj >= np.array([0.001, 0.04, 0.2]))
    assert adj[0] <= adj[1] <= adj[2] <= 1.0

    rope = bayesian_rope_test(a, b, rope=0.01)
    assert abs((rope["p_left"] + rope["p_rope"] + rope["p_right"]) - 1.0) < 1e-6
    assert rope["p_right"] > 0.9

    mat = np.array(
        [
            [0.92, 0.85, 0.80],
            [0.90, 0.84, 0.79],
            [0.91, 0.86, 0.82],
            [0.89, 0.83, 0.78],
        ]
    )
    fn = friedman_nemenyi(mat, ["Ours", "Cmp1", "Cmp2"])
    assert fn["avg_ranks"]["Ours"] == 1.0
    assert fn["critical_difference"] > 0.0


def test_corruptions_and_metrics_shapes() -> None:
    bundle = load_synthetic_dataset(n_samples=9, image_size=32, seed=42)
    for mode, lvl in (
        ("gaussian", 15.0),
        ("rician", 15.0),
        ("speckle", 15.0),
        ("elastic", 2.0),
        ("rotation", 45.0),
        ("salt_pepper", 0.05),
    ):
        out = apply_corruption_batch(bundle.images, mode, level=lvl, seed=42)
        assert out.shape == bundle.images.shape
        assert out.dtype == np.uint8

    aurc = compute_robustness_aurc([0.0, 0.5, 1.0], [0.9, 0.8, 0.7])
    assert abs(aurc - 0.8) < 1e-6

    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    m = compute_classification_metrics(np.array([0, 1, 2]), probs, n_classes=3)
    assert m["accuracy"] == 1.0
    assert m["auroc"] == 1.0


def test_baselines_smoke_fit_predict() -> None:
    bundle = load_synthetic_dataset(n_samples=24, image_size=32, seed=42)
    imgs, y = bundle.images, bundle.labels

    for mod in (
        HOGRBFSVM(),
        LBPRandomForest(n_estimators=10),
        SingleFiltrationTDA(),
        WECTClassifier(n_angles=8),
    ):
        mod.fit(imgs, y)
        pr = mod.predict_proba(imgs[:6])
        assert pr.shape == (6, 3)

    gnn = SuperpixelGNNBaseline(n_segments=12, hidden_dim=16, epochs=2).fit(imgs, y)
    assert gnn.predict_proba(imgs[:6]).shape == (6, 3)

    vit = TorchVisionBaseline(arch="vit_tiny", epochs=1, batch_size=8).fit(imgs, y)
    assert vit.predict_proba(imgs[:6]).shape == (6, 3)
