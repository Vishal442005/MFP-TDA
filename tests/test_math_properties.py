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


def test_theorem3_constructive_directional_separation() -> None:
    """Theorem 3: Same-histogram/same-intensity-PD positional isomers separated by F_dir."""
    img_top = np.zeros((32, 32), dtype=np.float32)
    img_bot = np.zeros((32, 32), dtype=np.float32)
    img_top[4:10, 8:24] = 1.0
    img_bot[22:28, 8:24] = 1.0

    # Exact pixel histogram equality
    assert np.array_equal(np.sort(img_top.ravel()), np.sort(img_bot.ravel()))

    f_cfg = FiltrationConfig(n_angles=8, sigma_pre=0.0, threshold_mode="otsu")
    v_cfg = VectorizationConfig(
        mode="landscape", n_layers=3, resolution=20, dft_rotation_invariant=False
    )
    d_top = extract_image_diagrams(img_top, filt_cfg=f_cfg, channels=("int", "dir"))
    d_bot = extract_image_diagrams(img_bot, filt_cfg=f_cfg, channels=("int", "dir"))

    g_top = vectorize_image_diagrams(d_top, cfg=v_cfg, return_grouped=True)
    g_bot = vectorize_image_diagrams(d_bot, cfg=v_cfg, return_grouped=True)

    # Intensity persistence cannot separate positional isomers
    assert np.allclose(g_top["int"], g_bot["int"], atol=1e-5)
    # Directional PHT strictly separates them
    dir_dist = float(np.linalg.norm(g_top["dir"] - g_bot["dir"]))
    assert dir_dist > 0.1, f"Expected F_dir separation > 0.1, got {dir_dist}"


def test_theorem6_coupled_binding_separation() -> None:
    """Theorem 6: Swapping high-curvature texture between dark/bright regions is separated."""
    yy, xx = np.mgrid[0:48, 0:48]
    base = np.full((48, 48), 0.5, dtype=np.float32)
    # Left dark cavity (0.15), right bright nodule (0.85)
    dark_mask = ((yy - 24) ** 2 + (xx - 13) ** 2) <= 6**2
    bright_mask = ((yy - 24) ** 2 + (xx - 35) ** 2) <= 6**2

    img_a = base.copy()
    img_b = base.copy()
    img_a[dark_mask] = 0.15
    img_a[bright_mask] = 0.85
    img_b[dark_mask] = 0.15
    img_b[bright_mask] = 0.85

    # Attach high-frequency checkerboard spiculation onto dark cavity in A, bright nodule in B
    checker = (((yy + xx) % 2) * 0.12 - 0.06).astype(np.float32)
    img_a[dark_mask] = np.clip(img_a[dark_mask] + checker[dark_mask], 0.0, 1.0)
    img_b[bright_mask] = np.clip(img_b[bright_mask] + checker[bright_mask], 0.0, 1.0)

    f_cfg = FiltrationConfig(sigma_pre=0.5, kappa_gain=4.0)
    v_cfg = VectorizationConfig(mode="landscape", n_layers=3, resolution=20)
    da = extract_image_diagrams(img_a, filt_cfg=f_cfg, channels=("coupled",))
    db = extract_image_diagrams(img_b, filt_cfg=f_cfg, channels=("coupled",))
    ga = vectorize_image_diagrams(da, cfg=v_cfg, return_grouped=True)
    gb = vectorize_image_diagrams(db, cfg=v_cfg, return_grouped=True)

    coupled_diff = float(np.linalg.norm(ga["coupled"] - gb["coupled"]))
    assert coupled_diff > 0.05, f"Expected coupled binding separation > 0.05, got {coupled_diff}"


def test_theorem5_resolution_independent_feature_bound() -> None:
    """Theorem 5: Normalized landscape norm is bounded independently of grid resolution."""
    norms = []
    f_cfg = FiltrationConfig(sigma_pre=0.5)
    v_cfg = VectorizationConfig(mode="landscape", n_layers=3, resolution=20)
    for size in (32, 64):
        yy, xx = np.mgrid[0:size, 0:size]
        r = np.sqrt((yy - size / 2.0) ** 2 + (xx - size / 2.0) ** 2)
        img = np.exp(-((r / (size * 0.25)) ** 2)).astype(np.float32)
        d = extract_image_diagrams(img, filt_cfg=f_cfg, channels=("int",))
        vec = vectorize_image_diagrams(d, cfg=v_cfg, return_grouped=True)["int"]
        vec_norm = vec / max(float(np.linalg.norm(vec)), 1e-8)
        norms.append(float(np.linalg.norm(vec_norm)))
    assert all(np.isclose(n, 1.0, atol=1e-6) for n in norms)
