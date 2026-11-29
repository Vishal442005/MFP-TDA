"""Benchmark regimes A (full CV), B (few-shot scarcity), C (corruptions), and D (Pareto)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
from experiments.prepare_datasets import (
    build_configs_from_yaml,
    build_cv_splits,
    load_medmnist_dataset,
    load_yaml_config,
    sample_few_shot_subset,
)
from mfptda.cache import extract_or_load_cached_features
from mfptda.memory_models import SparseTopologicalMLP, TopologicalPrototypeClassifier
from mfptda.persistence import extract_batch_diagrams
from mfptda.vectorize import vectorize_image_diagrams

CHANNELS_ALL = ("int", "dir", "curv", "coupled")


def _slice_grouped(grouped: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in grouped.items()}


def _concat_grouped(grouped: dict[str, np.ndarray], idx: np.ndarray | None = None) -> np.ndarray:
    keys = sorted(grouped.keys())
    mats = [grouped[k][idx] if idx is not None else grouped[k] for k in keys]
    return np.concatenate(mats, axis=1)


def _featurize_tda_images(
    images: np.ndarray,
    filt_cfg,
    pers_cfg,
    vec_cfg,
    n_jobs: int = -1,
) -> dict[str, np.ndarray]:
    diags = extract_batch_diagrams(
        images, filt_cfg=filt_cfg, pers_cfg=pers_cfg, channels=CHANNELS_ALL, n_jobs=n_jobs
    )
    vecs = [
        vectorize_image_diagrams(
            d,
            cfg=vec_cfg,
            homology_dims=pers_cfg.homology_dims,
            soft_mask_penalty=filt_cfg.soft_mask_penalty,
            return_grouped=True,
        )
        for d in diags
    ]
    keys = sorted(vecs[0].keys())
    return {k: np.stack([v[k] for v in vecs], axis=0).astype(np.float32) for k in keys}


class _PCARBFSVM:
    """RBF-SVM on PCA-compressed multi-filtration vectors."""

    def __init__(self, n_components: int = 128, C: float = 2.0, random_state: int = 42) -> None:
        self.n_components = n_components
        self.C = C
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.svm = SVC(
            C=self.C,
            kernel="rbf",
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=self.random_state,
        )
        self.n_parameters = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> _PCARBFSVM:
        Xs = self.scaler.fit_transform(X)
        k = min(self.n_components, max(1, X.shape[0] - 1), X.shape[1])
        self.pca = PCA(n_components=k, random_state=self.random_state)
        Zp = self.pca.fit_transform(Xs)
        if len(np.unique(y)) < 2:
            raise ValueError("Need >=2 classes to fit SVM.")
        self.svm.fit(Zp, y)
        self.n_parameters = int(self.svm.support_vectors_.size + Zp.shape[1] * X.shape[1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        Zp = self.pca.transform(Xs) if self.pca is not None else Xs
        return self.svm.predict_proba(Zp)


def _pad_probs(probs: np.ndarray, seen_classes: np.ndarray, n_classes: int) -> np.ndarray:
    """Align probability columns to 0..n_classes-1 if a few-shot split misses a class."""
    if probs.shape[1] == n_classes and len(seen_classes) == n_classes:
        return probs
    out = np.full((probs.shape[0], n_classes), 1e-6, dtype=float)
    for col_idx, cls_id in enumerate(seen_classes):
        if 0 <= int(cls_id) < n_classes and col_idx < probs.shape[1]:
            out[:, int(cls_id)] = probs[:, col_idx]
    out /= np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)
    return out


def _eval_fold_record(
    method: str,
    seed: int,
    fold: int,
    y_true: np.ndarray,
    probs: np.ndarray,
    n_classes: int,
    n_params: int,
    train_s: float,
    infer_s: float,
) -> dict[str, Any]:
    metrics = compute_classification_metrics(y_true, probs, n_classes=n_classes)
    return {
        "method": method,
        "seed": int(seed),
        "fold": int(fold),
        **metrics,
        "n_parameters": int(n_params),
        "train_time_s": float(train_s),
        "infer_time_ms_per_img": float(1000.0 * infer_s / max(1, len(y_true))),
    }


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_method: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_method.setdefault(rec["method"], []).append(rec)
    summary: dict[str, dict[str, Any]] = {}
    keys = [
        "accuracy",
        "macro_f1",
        "auroc",
        "ece",
        "brier",
        "n_parameters",
        "train_time_s",
        "infer_time_ms_per_img",
    ]
    for m, recs in by_method.items():
        s: dict[str, Any] = {"n_evals": len(recs)}
        for k in keys:
            vals = [float(r[k]) for r in recs if not np.isnan(float(r[k]))]
            s[f"{k}_mean"] = float(np.mean(vals)) if vals else float("nan")
            s[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary[m] = s
    return summary


def run_dataset_regimes(
    dataset_name: str,
    config_path: str | Path = "configs/default.yaml",
    output_path: str | Path | None = None,
    n_folds: int = 5,
    n_seeds: int = 5,
    dl_seeds: int = 1,
    max_samples: int = 800,
    cnn_epochs: int = 10,
    shots: list[int] | None = None,
    skip_corruptions: bool = False,
) -> dict[str, Any]:
    """Execute Regimes A, B, C, and D for one dataset and save JSON results."""
    cfg = load_yaml_config(config_path)
    filt_cfg, pers_cfg, vec_cfg = build_configs_from_yaml(cfg)
    paths_cfg = cfg.get("paths", {})
    data_dir = paths_cfg.get("data_dir", "data")
    cache_dir = paths_cfg.get("cache_dir", "features_cache")
    results_dir = Path(paths_cfg.get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    n_jobs = int(cfg.get("n_jobs", -1))

    seeds_all = [int(s) for s in cfg.get("seeds", [42, 123, 456, 789, 2026])][:n_seeds]
    shots = shots if shots is not None else [5, 10, 20, 50]

    print(f"[Regimes] Loading dataset '{dataset_name}' (max_samples={max_samples})...")
    bundle = load_medmnist_dataset(
        dataset_name,
        data_dir=data_dir,
        deduplicate=True,
        max_samples=max_samples,
        seed=seeds_all[0],
    )
    print(
        f"[Regimes] Loaded {bundle.name}: N={len(bundle.labels)}, C={bundle.n_classes}, "
        f"shape={bundle.images.shape}"
    )

    t0_cache = time.perf_counter()
    grouped_feats, labels, cache_file = extract_or_load_cached_features(
        images=bundle.images,
        labels=bundle.labels,
        cache_dir=cache_dir,
        dataset_name=bundle.name,
        split_name=f"full_n{len(bundle.labels)}",
        filt_cfg=filt_cfg,
        pers_cfg=pers_cfg,
        vec_cfg=vec_cfg,
        channels=CHANNELS_ALL,
        n_jobs=n_jobs,
    )
    t_tda_extract = time.perf_counter() - t0_cache
    X_concat = _concat_grouped(grouped_feats)
    print(
        f"[Regimes] TDA features ready ({X_concat.shape}, {t_tda_extract:.2f}s) from {cache_file}"
    )

    # Pre-featurize classical & graph baselines ONCE to avoid redundant CV recomputation
    hog_model = HOGRBFSVM()
    X_hog = hog_model.featurize(bundle.images)
    lbp_model = LBPRandomForest()
    X_lbp = lbp_model.featurize(bundle.images)
    single_tda = SingleFiltrationTDA(n_jobs=n_jobs)
    X_single = single_tda.featurize(bundle.images)
    wect = WECTClassifier(n_angles=filt_cfg.n_angles)
    X_wect = wect.featurize(bundle.images)
    slic_proto = SuperpixelGNNBaseline(n_segments=32, hidden_dim=32, epochs=20)
    gnn_tensors = slic_proto.build_batch_tensors(bundle.images)

    # ------------------------------------------------------------------
    # REGIME A: Full 5-fold Stratified CV across seeds
    # ------------------------------------------------------------------
    regime_a_records: list[dict[str, Any]] = []
    # Keep trained models from seed 0 folds [0..2] for Regime C corruptions
    rob_folds_limit = min(2, n_folds)
    clean_models_for_rob: dict[int, dict[str, Any]] = {f: {} for f in range(rob_folds_limit)}

    for s_idx, seed in enumerate(seeds_all):
        splits = build_cv_splits(bundle, n_folds=n_folds, seed=seed)
        run_dl_this_seed = s_idx < dl_seeds

        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            y_tr, y_te = labels[tr_idx], labels[te_idx]
            g_tr, g_te = (
                _slice_grouped(grouped_feats, tr_idx),
                _slice_grouped(grouped_feats, te_idx),
            )
            X_tr, X_te = X_concat[tr_idx], X_concat[te_idx]

            # 1. TPMC
            t0 = time.perf_counter()
            tpmc = TopologicalPrototypeClassifier(mode="tpmc", random_state=seed).fit(g_tr, y_tr)
            t_tr = time.perf_counter() - t0
            t0 = time.perf_counter()
            p = tpmc.predict_proba(g_te)
            t_in = time.perf_counter() - t0
            regime_a_records.append(
                _eval_fold_record(
                    "MFP-TDA (TPMC)",
                    seed,
                    fold_idx,
                    y_te,
                    p,
                    bundle.n_classes,
                    tpmc.n_parameters,
                    t_tr,
                    t_in,
                )
            )
            if s_idx == 0 and fold_idx < rob_folds_limit:
                clean_models_for_rob[fold_idx]["MFP-TDA (TPMC)"] = tpmc

            # 2. TPMC++
            t0 = time.perf_counter()
            tpmc_pp = TopologicalPrototypeClassifier(
                mode="tpmc_pp", anchor_lambda=0.25, random_state=seed
            ).fit(g_tr, y_tr)
            t_tr = time.perf_counter() - t0
            t0 = time.perf_counter()
            p = tpmc_pp.predict_proba(g_te)
            t_in = time.perf_counter() - t0
            regime_a_records.append(
                _eval_fold_record(
                    "MFP-TDA (TPMC++)",
                    seed,
                    fold_idx,
                    y_te,
                    p,
                    bundle.n_classes,
                    tpmc_pp.n_parameters,
                    t_tr,
                    t_in,
                )
            )
            if s_idx == 0 and fold_idx < rob_folds_limit:
                clean_models_for_rob[fold_idx]["MFP-TDA (TPMC++)"] = tpmc_pp

            # 3. SparseTopologicalMLP
            mlp_cfg = cfg.get("classifiers", {}).get("sparse_mlp", {})
            t0 = time.perf_counter()
            mlp = SparseTopologicalMLP(
                hidden_dim=int(mlp_cfg.get("hidden_dim", 64)),
                proj_dim=512,
                dropout=float(mlp_cfg.get("dropout", 0.3)),
                l1_lambda=float(mlp_cfg.get("l1_lambda", 1e-4)),
                epochs=int(mlp_cfg.get("epochs", 100)),
                lr=float(mlp_cfg.get("lr", 1e-3)),
                random_state=seed,
            ).fit(X_tr, y_tr)
            t_tr = time.perf_counter() - t0
            t0 = time.perf_counter()
            p = mlp.predict_proba(X_te)
            t_in = time.perf_counter() - t0
            regime_a_records.append(
                _eval_fold_record(
                    "MFP-TDA (SparseMLP)",
                    seed,
                    fold_idx,
                    y_te,
                    p,
                    bundle.n_classes,
                    mlp.n_parameters,
                    t_tr,
                    t_in,
                )
            )
            if s_idx == 0 and fold_idx < rob_folds_limit:
                clean_models_for_rob[fold_idx]["MFP-TDA (SparseMLP)"] = mlp

            # 4. PCA-RBF-SVM
            t0 = time.perf_counter()
            rsvm = _PCARBFSVM(random_state=seed).fit(X_tr, y_tr)
            t_tr = time.perf_counter() - t0
            t0 = time.perf_counter()
            p = rsvm.predict_proba(X_te)
            t_in = time.perf_counter() - t0
            regime_a_records.append(
                _eval_fold_record(
                    "MFP-TDA (RBF-SVM)",
                    seed,
                    fold_idx,
                    y_te,
                    p,
                    bundle.n_classes,
                    rsvm.n_parameters,
                    t_tr,
                    t_in,
                )
            )

            # 5. Classical & Single-TDA baselines
            classical_specs = [
                ("HOG-SVM", HOGRBFSVM(random_state=seed), X_hog),
                ("LBP-RF", LBPRandomForest(random_state=seed), X_lbp),
                ("Single-TDA", SingleFiltrationTDA(random_state=seed), X_single),
                ("WECT", WECTClassifier(random_state=seed), X_wect),
            ]
            for cname, cmodel, cfeat in classical_specs:
                t0 = time.perf_counter()
                cmodel.fit_features(cfeat[tr_idx], y_tr)
                t_tr = time.perf_counter() - t0
                t0 = time.perf_counter()
                p = cmodel.predict_proba_features(cfeat[te_idx])
                t_in = time.perf_counter() - t0
                regime_a_records.append(
                    _eval_fold_record(
                        cname,
                        seed,
                        fold_idx,
                        y_te,
                        p,
                        bundle.n_classes,
                        cmodel.n_parameters,
                        t_tr,
                        t_in,
                    )
                )
                if (
                    s_idx == 0
                    and fold_idx < rob_folds_limit
                    and cname in ("HOG-SVM", "Single-TDA", "WECT")
                ):
                    clean_models_for_rob[fold_idx][cname] = cmodel

            # 6. SLIC-GAT
            t0 = time.perf_counter()
            gnn = SuperpixelGNNBaseline(n_segments=32, hidden_dim=32, epochs=20, random_state=seed)
            tr_tens = tuple(t[tr_idx] for t in gnn_tensors)
            te_tens = tuple(t[te_idx] for t in gnn_tensors)
            gnn.fit_tensors(tr_tens, y_tr)
            t_tr = time.perf_counter() - t0
            t0 = time.perf_counter()
            p = gnn.predict_proba_tensors(te_tens)
            t_in = time.perf_counter() - t0
            regime_a_records.append(
                _eval_fold_record(
                    "SLIC-GAT",
                    seed,
                    fold_idx,
                    y_te,
                    p,
                    bundle.n_classes,
                    gnn.n_parameters,
                    t_tr,
                    t_in,
                )
            )

            # 7. Deep Learning Baselines (CNN / ViT)
            if run_dl_this_seed:
                dl_specs = [
                    ("ResNet-18", "resnet18"),
                    ("MobileNetV3", "mobilenet_v3_small"),
                    ("ViT-Tiny", "vit_tiny"),
                ]
                for dl_name, arch in dl_specs:
                    t0 = time.perf_counter()
                    dl_mod = TorchVisionBaseline(
                        arch=arch,
                        pretrained=False,
                        epochs=cnn_epochs,
                        batch_size=64,
                        random_state=seed,
                    ).fit(bundle.images[tr_idx], y_tr)
                    t_tr = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    p = dl_mod.predict_proba(bundle.images[te_idx])
                    t_in = time.perf_counter() - t0
                    regime_a_records.append(
                        _eval_fold_record(
                            dl_name,
                            seed,
                            fold_idx,
                            y_te,
                            p,
                            bundle.n_classes,
                            dl_mod.n_parameters,
                            t_tr,
                            t_in,
                        )
                    )
                    if s_idx == 0 and fold_idx < rob_folds_limit:
                        clean_models_for_rob[fold_idx][dl_name] = dl_mod

    # ------------------------------------------------------------------
    # REGIME B: Label Scarcity (k shots per class)
    # ------------------------------------------------------------------
    print(f"[Regimes:{bundle.name}] Finished Regime A; starting Regime B scarcity...", flush=True)
    scarcity_records: list[dict[str, Any]] = []
    splits_b = build_cv_splits(bundle, n_folds=n_folds, seed=seeds_all[0])
    for shot in shots:
        for fold_idx, (tr_idx, te_idx) in enumerate(splits_b[: min(3, len(splits_b))]):
            sub_tr = sample_few_shot_subset(
                tr_idx, labels, shots_per_class=shot, seed=seeds_all[0] + fold_idx + shot
            )
            y_sub = labels[sub_tr]
            y_te = labels[te_idx]
            seen = np.unique(y_sub)
            if len(seen) < 2:
                continue

            # Remap y_sub to 0..len(seen)-1 cleanly via numpy or check full coverage
            full_classes = len(seen) == bundle.n_classes
            g_sub = _slice_grouped(grouped_feats, sub_tr)
            g_te = _slice_grouped(grouped_feats, te_idx)

            for m_name, mode in [("MFP-TDA (TPMC)", "tpmc"), ("MFP-TDA (TPMC++)", "tpmc_pp")]:
                cls_mod = TopologicalPrototypeClassifier(mode=mode, random_state=seeds_all[0]).fit(
                    g_sub, y_sub
                )
                probs = _pad_probs(cls_mod.predict_proba(g_te), seen, bundle.n_classes)
                scarcity_records.append(
                    {
                        "shots_per_class": int(shot),
                        **_eval_fold_record(
                            m_name,
                            seeds_all[0],
                            fold_idx,
                            y_te,
                            probs,
                            bundle.n_classes,
                            cls_mod.n_parameters,
                            0.0,
                            0.0,
                        ),
                    }
                )

            if full_classes:
                mlp_s = SparseTopologicalMLP(epochs=80, random_state=seeds_all[0]).fit(
                    X_concat[sub_tr], y_sub
                )
                probs = mlp_s.predict_proba(X_concat[te_idx])
                scarcity_records.append(
                    {
                        "shots_per_class": int(shot),
                        **_eval_fold_record(
                            "MFP-TDA (SparseMLP)",
                            seeds_all[0],
                            fold_idx,
                            y_te,
                            probs,
                            bundle.n_classes,
                            mlp_s.n_parameters,
                            0.0,
                            0.0,
                        ),
                    }
                )

                for cname, cmodel, cfeat in [
                    ("Single-TDA", SingleFiltrationTDA(random_state=seeds_all[0]), X_single),
                    ("WECT", WECTClassifier(random_state=seeds_all[0]), X_wect),
                    ("HOG-SVM", HOGRBFSVM(random_state=seeds_all[0]), X_hog),
                ]:
                    cmodel.fit_features(cfeat[sub_tr], y_sub)
                    probs = cmodel.predict_proba_features(cfeat[te_idx])
                    scarcity_records.append(
                        {
                            "shots_per_class": int(shot),
                            **_eval_fold_record(
                                cname,
                                seeds_all[0],
                                fold_idx,
                                y_te,
                                probs,
                                bundle.n_classes,
                                cmodel.n_parameters,
                                0.0,
                                0.0,
                            ),
                        }
                    )

                for dl_name, arch in [("ResNet-18", "resnet18"), ("ViT-Tiny", "vit_tiny")]:
                    dl_s = TorchVisionBaseline(
                        arch=arch,
                        epochs=cnn_epochs,
                        batch_size=min(64, max(8, len(sub_tr) // 2)),
                        random_state=seeds_all[0],
                    ).fit(bundle.images[sub_tr], y_sub)
                    probs = dl_s.predict_proba(bundle.images[te_idx])
                    scarcity_records.append(
                        {
                            "shots_per_class": int(shot),
                            **_eval_fold_record(
                                dl_name,
                                seeds_all[0],
                                fold_idx,
                                y_te,
                                probs,
                                bundle.n_classes,
                                dl_s.n_parameters,
                                0.0,
                                0.0,
                            ),
                        }
                    )

    # ------------------------------------------------------------------
    # REGIME C: Zero-Shot Corruption Generalization
    # ------------------------------------------------------------------
    print(
        f"[Regimes:{bundle.name}] Finished Regime B; starting Regime C corruptions...", flush=True
    )
    robustness_results: dict[str, dict[str, Any]] = {}
    if not skip_corruptions:
        corruptions = [
            "gaussian",
            "rician",
            "speckle",
            "elastic",
            "rotation",
            "salt_pepper",
        ]
        severities = [0.0, 0.25, 0.5, 0.75, 1.0]

        def _sev_to_level(corr_name: str, sev: float) -> float:
            if corr_name in ("gaussian", "rician", "speckle"):
                return 25.0 - 20.0 * sev  # 20 -> 5 dB SNR
            if corr_name == "elastic":
                return 4.0 * sev
            if corr_name == "rotation":
                return 45.0 * sev
            if corr_name == "salt_pepper":
                return 0.16 * sev
            return sev

        for corr in corruptions:
            per_method_sev: dict[str, dict[float, list[float]]] = {}
            for sev in severities:
                for fold_idx in range(rob_folds_limit):
                    _, te_idx = splits_b[fold_idx]
                    y_te = labels[te_idx]
                    if sev == 0.0:
                        corr_imgs = bundle.images[te_idx]
                        g_corr = _slice_grouped(grouped_feats, te_idx)
                        X_corr = X_concat[te_idx]
                    else:
                        corr_imgs = apply_corruption_batch(
                            bundle.images[te_idx],
                            corr,
                            level=_sev_to_level(corr, sev),
                            seed=42 + fold_idx,
                        )
                        g_corr = _featurize_tda_images(
                            corr_imgs, filt_cfg, pers_cfg, vec_cfg, n_jobs=n_jobs
                        )
                        X_corr = _concat_grouped(g_corr)

                    mods = clean_models_for_rob[fold_idx]
                    for m_name, mod in mods.items():
                        if m_name in ("MFP-TDA (TPMC)", "MFP-TDA (TPMC++)"):
                            pr = mod.predict_proba(g_corr)
                        elif m_name == "MFP-TDA (SparseMLP)":
                            pr = mod.predict_proba(X_corr)
                        elif m_name in ("Single-TDA", "WECT", "HOG-SVM"):
                            pr = mod.predict_proba(corr_imgs)
                        else:
                            pr = mod.predict_proba(corr_imgs)
                        m_res = compute_classification_metrics(y_te, pr, n_classes=bundle.n_classes)
                        per_method_sev.setdefault(m_name, {}).setdefault(sev, []).append(
                            float(m_res["auroc"])
                            if not np.isnan(m_res["auroc"])
                            else float(m_res["accuracy"])
                        )

            corr_summary: dict[str, Any] = {}
            for m_name, sev_map in per_method_sev.items():
                curve = [float(np.mean(sev_map[s])) for s in severities]
                aurc = compute_robustness_aurc(severities, curve)
                corr_summary[m_name] = {"severities": severities, "scores": curve, "aurc": aurc}
            robustness_results[corr] = corr_summary

    summary_a = _aggregate_records(regime_a_records)
    payload = {
        "dataset": bundle.name,
        "n_samples": int(len(bundle.labels)),
        "n_classes": int(bundle.n_classes),
        "n_original": int(bundle.metadata.get("n_original", len(bundle.labels))),
        "n_removed_duplicates": int(bundle.metadata.get("n_removed_duplicates", 0)),
        "tda_feature_dim": int(X_concat.shape[1]),
        "tda_extract_time_s": float(t_tda_extract),
        "regime_a_records": regime_a_records,
        "regime_a_summary": summary_a,
        "regime_b_records": scarcity_records,
        "regime_c_robustness": robustness_results,
    }

    out = (
        Path(output_path)
        if output_path is not None
        else results_dir / f"regimes_{bundle.name}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Regimes] Saved {out}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Regimes A/B/C/D benchmark on one dataset.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--dl-seeds", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=800)
    parser.add_argument("--cnn-epochs", type=int, default=10)
    parser.add_argument("--shots", type=int, nargs="+", default=[5, 10, 20, 50])
    parser.add_argument("--skip-corruptions", action="store_true")
    args = parser.parse_args()
    res = run_dataset_regimes(
        dataset_name=args.dataset,
        config_path=args.config,
        output_path=args.output,
        n_folds=args.n_folds,
        n_seeds=args.n_seeds,
        dl_seeds=args.dl_seeds,
        max_samples=args.max_samples,
        cnn_epochs=args.cnn_epochs,
        shots=args.shots,
        skip_corruptions=args.skip_corruptions,
    )
    for m, s in sorted(res["regime_a_summary"].items()):
        print(
            f"  {m:22s} | AUROC={s['auroc_mean']:.4f}±{s['auroc_std']:.4f} "
            f"| Acc={s['accuracy_mean']:.4f} | Params={s['n_parameters_mean']:.0f}"
        )


if __name__ == "__main__":
    main()
