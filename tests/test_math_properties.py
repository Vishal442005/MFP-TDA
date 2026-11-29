"""Mathematical invariance, stability, and capacity-bound property tests."""

from __future__ import annotations

import numpy as np

from mfptda.filtrations import FiltrationConfig, extract_all_filtrations
from mfptda.memory_models import SparseTopologicalMLP, TopologicalPrototypeClassifier
from mfptda.persistence import compute_cubical_diagrams, extract_image_diagrams
from mfptda.vectorize import VectorizationConfig, vectorize_image_diagrams


def _make_ring_and_disk() -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:48, 0:48]
    r = np.sqrt((yy - 24.0) ** 2 + (xx - 24.0) ** 2)
    disk = np.exp(-((r / 9.0) ** 4)).astype(np.float32)
    ring = np.exp(-(((r - 12.0) / 2.5) ** 2)).astype(np.float32)
    return disk, ring


def test_filtrations_range_and_stability() -> None:
    _, ring = _make_ring_and_disk()
    cfg = FiltrationConfig(rgb_mode="opponent", sigma_pre=0.85, n_angles=8, kappa_gain=4.0)
    f1 = extract_all_filtrations(ring, config=cfg)

    rng = np.random.default_rng(7)
    eps_noise = rng.normal(0.0, 0.01, size=ring.shape).astype(np.float32)
    ring_pert = np.clip(ring + eps_noise, 0.0, 1.0)
    f2 = extract_all_filtrations(ring_pert, config=cfg)

    assert "int_sub" in f1 and "curv_super" in f1 and "coupled_sub_01" in f1
    for name, arr in f1.items():
        assert arr.shape == ring.shape
        assert np.all(np.isfinite(arr))
        diff_inf = float(np.max(np.abs(arr - f2[name])))
        assert diff_inf < 0.75, f"Unbounded instability in {name}: {diff_inf}"


def test_cubical_ring_detects_h1_loop() -> None:
    disk, ring = _make_ring_and_disk()
    cfg = FiltrationConfig(sigma_pre=0.5)
    f_ring = extract_all_filtrations(ring, config=cfg, channels=("int",))["int_super"]
    f_disk = extract_all_filtrations(disk, config=cfg, channels=("int",))["int_super"]

    d_ring = compute_cubical_diagrams(f_ring, min_persistence=0.02)[1]
    d_disk = compute_cubical_diagrams(f_disk, min_persistence=0.02)[1]

    max_p_ring = float(np.max(d_ring[:, 1] - d_ring[:, 0])) if len(d_ring) else 0.0
    max_p_disk = float(np.max(d_disk[:, 1] - d_disk[:, 0])) if len(d_disk) else 0.0
    assert max_p_ring > 0.3, f"Expected persistent H1 loop on ring, got {max_p_ring}"
    assert max_p_ring > max_p_disk + 0.2


def test_pht_dft_rotation_invariance() -> None:
    yy, xx = np.mgrid[0:32, 0:32]
    # Asymmetric L-shape foreground
    img = np.zeros((32, 32), dtype=np.float32)
    img[(yy >= 8) & (yy <= 22) & (xx >= 10) & (xx <= 13)] = 1.0
    img[(yy >= 19) & (yy <= 22) & (xx >= 10) & (xx <= 20)] = 1.0
    img_rot = np.rot90(img)

    f_cfg = FiltrationConfig(n_angles=8, sigma_pre=0.5, threshold_mode="otsu")
    v_cfg = VectorizationConfig(
        mode="landscape", n_layers=3, resolution=20, dft_rotation_invariant=True
    )

    d1 = extract_image_diagrams(img, filt_cfg=f_cfg, channels=("dir",))
    d2 = extract_image_diagrams(img_rot, filt_cfg=f_cfg, channels=("dir",))

    g1 = vectorize_image_diagrams(d1, cfg=v_cfg, return_grouped=True)
    g2 = vectorize_image_diagrams(d2, cfg=v_cfg, return_grouped=True)

    pht1 = g1["dir"]
    pht2 = g2["dir"]
    rel_err = float(np.linalg.norm(pht1 - pht2) / max(1e-6, np.linalg.norm(pht1)))
    assert rel_err < 0.15, f"90-deg rotation altered DFT PHT magnitude by {rel_err:.4f}"


def test_tpmc_and_sparse_mlp_capacity_and_fit() -> None:
    rng = np.random.default_rng(42)
    n, k = 30, 3
    y = np.repeat(np.arange(k), n // k)
    grouped = {
        "ch0": (rng.normal(0.0, 0.2, (n, 64)) + y[:, None] * 0.8).astype(np.float32),
        "ch1": (rng.normal(0.0, 0.2, (n, 64)) - y[:, None] * 0.5).astype(np.float32),
    }

    tpmc = TopologicalPrototypeClassifier(mode="tpmc_pp", anchor_lambda=0.25).fit(grouped, y)
    probs = tpmc.predict_proba(grouped)
    assert probs.shape == (n, k)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert np.mean(np.argmax(probs, axis=1) == y) > 0.90

    X = np.concatenate([grouped["ch0"], grouped["ch1"]], axis=1)
    mlp = SparseTopologicalMLP(hidden_dim=64, proj_dim=512, max_params=50_000, epochs=25).fit(X, y)
    assert mlp.n_parameters < 50_000
    probs_mlp = mlp.predict_proba(X)
    assert probs_mlp.shape == (n, k)
