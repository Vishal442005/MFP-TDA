"""Systematic ablation study across filtrations, vectorizations, heads, and hyperparameters."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experiments.metrics import compute_classification_metrics
from experiments.prepare_datasets import (
    build_configs_from_yaml,
    build_cv_splits,
    load_medmnist_dataset,
    load_yaml_config,
)
from mfptda.cache import extract_or_load_cached_features
from mfptda.memory_models import SparseTopologicalMLP, TopologicalPrototypeClassifier


def _eval_grouped_cv(
    grouped_feats: dict[str, np.ndarray],
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_classes: int,
    head: str = "tpmc_pp",
    seed: int = 42,
) -> dict[str, float]:
    accs, f1s, aurocs, eces = [], [], [], []
    keys = sorted(grouped_feats.keys())
    X_all = np.concatenate([grouped_feats[k] for k in keys], axis=1)

    for tr_idx, te_idx in splits:
        y_tr, y_te = labels[tr_idx], labels[te_idx]
        if head in ("tpmc", "tpmc_pp"):
            g_tr = {k: grouped_feats[k][tr_idx] for k in keys}
            g_te = {k: grouped_feats[k][te_idx] for k in keys}
            mod = TopologicalPrototypeClassifier(
                mode=head, anchor_lambda=0.25, max_iter=60, random_state=seed
            ).fit(g_tr, y_tr)
            probs = mod.predict_proba(g_te)
        elif head == "sparse_mlp":
            mod = SparseTopologicalMLP(epochs=80, random_state=seed).fit(X_all[tr_idx], y_tr)
            probs = mod.predict_proba(X_all[te_idx])
        elif head == "rbf_svm":
            sc = StandardScaler()
            Xtr = sc.fit_transform(X_all[tr_idx])
            Xte = sc.transform(X_all[te_idx])
            k_pca = min(128, max(1, Xtr.shape[0] - 1), Xtr.shape[1])
            pca = PCA(n_components=k_pca, random_state=seed)
            Ztr, Zte = pca.fit_transform(Xtr), pca.transform(Xte)
            svm = SVC(C=2.0, probability=True, class_weight="balanced", random_state=seed)
            svm.fit(Ztr, y_tr)
            probs = svm.predict_proba(Zte)
        elif head == "logistic":
            sc = StandardScaler()
            Xtr = sc.fit_transform(X_all[tr_idx])
            Xte = sc.transform(X_all[te_idx])
            k_pca = min(128, max(1, Xtr.shape[0] - 1), Xtr.shape[1])
            pca = PCA(n_components=k_pca, random_state=seed)
            Ztr, Zte = pca.fit_transform(Xtr), pca.transform(Xte)
            lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
            lr.fit(Ztr, y_tr)
            probs = lr.predict_proba(Zte)
        else:
            raise ValueError(f"Unknown head '{head}'.")

        m = compute_classification_metrics(y_te, probs, n_classes=n_classes)
        accs.append(m["accuracy"])
        f1s.append(m["macro_f1"])
        aurocs.append(m["auroc"])
        eces.append(m["ece"])

    valid_auc = [a for a in aurocs if not np.isnan(a)]
    return {
        "auroc_mean": float(np.mean(valid_auc)) if valid_auc else float("nan"),
        "auroc_std": float(np.std(valid_auc, ddof=1)) if len(valid_auc) > 1 else 0.0,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "macro_f1_mean": float(np.mean(f1s)),
        "ece_mean": float(np.mean(eces)),
        "feature_dim": int(X_all.shape[1]),
    }


def _filter_groups_by_channel_prefix(
    grouped: dict[str, np.ndarray],
    channel_families: tuple[str, ...],
) -> dict[str, np.ndarray]:
    return {k: v for k, v in grouped.items() if k in channel_families}


def run_ablations(
    dataset_name: str = "breastmnist",
    config_path: str | Path = "configs/default.yaml",
    output_path: str | Path | None = None,
    n_folds: int = 5,
    max_samples: int = 800,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 7 structural and hyperparameter ablations on one dataset."""
    cfg = load_yaml_config(config_path)
    filt_cfg, pers_cfg, vec_cfg = build_configs_from_yaml(cfg)
    paths_cfg = cfg.get("paths", {})
    data_dir = paths_cfg.get("data_dir", "data")
    cache_dir = paths_cfg.get("cache_dir", "features_cache")
    results_dir = Path(paths_cfg.get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    n_jobs = int(cfg.get("n_jobs", -1))

    bundle = load_medmnist_dataset(
        dataset_name, data_dir=data_dir, deduplicate=True, max_samples=max_samples, seed=seed
    )
    splits = build_cv_splits(bundle, n_folds=n_folds, seed=seed)

    base_grouped, labels, _ = extract_or_load_cached_features(
        bundle.images,
        bundle.labels,
        cache_dir=cache_dir,
        dataset_name=bundle.name,
        split_name=f"ablate_n{len(bundle.labels)}",
        filt_cfg=filt_cfg,
        pers_cfg=pers_cfg,
        vec_cfg=vec_cfg,
        n_jobs=n_jobs,
    )

    ablations: dict[str, dict[str, Any]] = {}

    # 1. Channel families (evaluated with TPMC++)
    print(f"[Ablations:{bundle.name}] 1/7 filtration_channels...", flush=True)
    ch_ablation = {}
    channel_sets = {
        "int_only": ("int",),
        "dir_only": ("dir",),
        "curv_only": ("curv",),
        "coupled_only": ("coupled",),
        "int+dir": ("int", "dir"),
        "int+curv": ("int", "curv"),
        "all_4_channels": ("int", "dir", "curv", "coupled"),
    }
    for label, fams in channel_sets.items():
        sub_g = _filter_groups_by_channel_prefix(base_grouped, fams)
        ch_ablation[label] = _eval_grouped_cv(
            sub_g, labels, splits, bundle.n_classes, head="tpmc_pp", seed=seed
        )
    ablations["filtration_channels"] = ch_ablation

    # 2. Vectorization modes
    print(f"[Ablations:{bundle.name}] 2/7 vectorization_mode...", flush=True)
    vec_ablation = {}
    for v_mode in ("landscape", "persistence_image", "betti", "landscape+pi"):
        if v_mode == vec_cfg.mode:
            vec_ablation[v_mode] = dict(ch_ablation["all_4_channels"])
            continue
        v_cfg = replace(vec_cfg, mode=v_mode)
        g_v, _, _ = extract_or_load_cached_features(
            bundle.images,
            bundle.labels,
            cache_dir=cache_dir,
            dataset_name=bundle.name,
            split_name=f"ablate_n{len(bundle.labels)}",
            filt_cfg=filt_cfg,
            pers_cfg=pers_cfg,
            vec_cfg=v_cfg,
            n_jobs=n_jobs,
        )
        vec_ablation[v_mode] = _eval_grouped_cv(
            g_v, labels, splits, bundle.n_classes, head="tpmc_pp", seed=seed
        )
    ablations["vectorization_mode"] = vec_ablation

    # 3. Classifier heads
    print(f"[Ablations:{bundle.name}] 3/7 classifier_head...", flush=True)
    head_ablation = {}
    for h_name in ("tpmc", "tpmc_pp", "sparse_mlp", "rbf_svm", "logistic"):
        if h_name == "tpmc_pp":
            head_ablation[h_name] = dict(ch_ablation["all_4_channels"])
            continue
        head_ablation[h_name] = _eval_grouped_cv(
            base_grouped, labels, splits, bundle.n_classes, head=h_name, seed=seed
        )
    ablations["classifier_head"] = head_ablation

    # 4. Homology dimensions
    print(f"[Ablations:{bundle.name}] 4/7 homology_dims...", flush=True)
    hom_ablation = {}
    for h_label, dims in [("H0_only", (0,)), ("H1_only", (1,)), ("H0+H1", (0, 1))]:
        if tuple(dims) == tuple(pers_cfg.homology_dims):
            hom_ablation[h_label] = dict(ch_ablation["all_4_channels"])
            continue
        p_cfg = replace(pers_cfg, homology_dims=dims)
        g_h, _, _ = extract_or_load_cached_features(
            bundle.images,
            bundle.labels,
            cache_dir=cache_dir,
            dataset_name=bundle.name,
            split_name=f"ablate_n{len(bundle.labels)}",
            filt_cfg=filt_cfg,
            pers_cfg=p_cfg,
            vec_cfg=vec_cfg,
            n_jobs=n_jobs,
        )
        hom_ablation[h_label] = _eval_grouped_cv(
            g_h, labels, splits, bundle.n_classes, head="tpmc_pp", seed=seed
        )
    ablations["homology_dims"] = hom_ablation

    # 5. Pre-smoothing sigma_pre
    print(f"[Ablations:{bundle.name}] 5/7 sigma_pre...", flush=True)
    sig_ablation = {}
    for sig in (0.0, 0.5, 0.85, 1.25):
        if abs(sig - filt_cfg.sigma_pre) < 1e-6:
            sig_ablation[f"sigma_{sig}"] = dict(ch_ablation["all_4_channels"])
            continue
        f_cfg = replace(filt_cfg, sigma_pre=sig)
        g_s, _, _ = extract_or_load_cached_features(
            bundle.images,
            bundle.labels,
            cache_dir=cache_dir,
            dataset_name=bundle.name,
            split_name=f"ablate_n{len(bundle.labels)}",
            filt_cfg=f_cfg,
            pers_cfg=pers_cfg,
            vec_cfg=vec_cfg,
            n_jobs=n_jobs,
        )
        sig_ablation[f"sigma_{sig}"] = _eval_grouped_cv(
            g_s, labels, splits, bundle.n_classes, head="tpmc_pp", seed=seed
        )
    ablations["sigma_pre"] = sig_ablation

    # 6. RGB mode
    print(f"[Ablations:{bundle.name}] 6/7 rgb_mode...", flush=True)
    rgb_ablation = {}
    for r_mode in ("luminance", "opponent"):
        if r_mode == filt_cfg.rgb_mode:
            rgb_ablation[r_mode] = dict(ch_ablation["all_4_channels"])
            continue
        f_cfg = replace(filt_cfg, rgb_mode=r_mode)
        g_r, _, _ = extract_or_load_cached_features(
            bundle.images,
            bundle.labels,
            cache_dir=cache_dir,
            dataset_name=bundle.name,
            split_name=f"ablate_n{len(bundle.labels)}",
            filt_cfg=f_cfg,
            pers_cfg=pers_cfg,
            vec_cfg=vec_cfg,
            n_jobs=n_jobs,
        )
        rgb_ablation[r_mode] = _eval_grouped_cv(
            g_r, labels, splits, bundle.n_classes, head="tpmc_pp", seed=seed
        )
    ablations["rgb_mode"] = rgb_ablation

    # 7. DFT rotation invariance on PHT
    print(f"[Ablations:{bundle.name}] 7/7 dft_rotation_invariant...", flush=True)
    dft_ablation = {}
    for dft_flag in (True, False):
        if dft_flag == vec_cfg.dft_rotation_invariant:
            dft_ablation[f"dft_{dft_flag}"] = dict(ch_ablation["all_4_channels"])
            continue
        v_cfg = replace(vec_cfg, dft_rotation_invariant=dft_flag)
        g_d, _, _ = extract_or_load_cached_features(
            bundle.images,
            bundle.labels,
            cache_dir=cache_dir,
            dataset_name=bundle.name,
            split_name=f"ablate_n{len(bundle.labels)}",
            filt_cfg=filt_cfg,
            pers_cfg=pers_cfg,
            vec_cfg=v_cfg,
            n_jobs=n_jobs,
        )
        dft_ablation[f"dft_{dft_flag}"] = _eval_grouped_cv(
            g_d, labels, splits, bundle.n_classes, head="tpmc_pp", seed=seed
        )
    ablations["dft_rotation_invariant"] = dft_ablation

    payload = {
        "dataset": bundle.name,
        "n_samples": int(len(bundle.labels)),
        "n_classes": int(bundle.n_classes),
        "ablations": ablations,
    }
    out = (
        Path(output_path)
        if output_path is not None
        else results_dir / f"ablations_{bundle.name}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Ablations] Saved {out}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 7-axis ablation study.")
    parser.add_argument("--dataset", default="breastmnist")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=800)
    args = parser.parse_args()
    res = run_ablations(
        dataset_name=args.dataset,
        config_path=args.config,
        output_path=args.output,
        n_folds=args.n_folds,
        max_samples=args.max_samples,
    )
    for axis, entries in res["ablations"].items():
        print(f"=== {axis} ===")
        for k, v in entries.items():
            print(f"  {k:20s}: AUROC={v['auroc_mean']:.4f}, Acc={v['accuracy_mean']:.4f}")


if __name__ == "__main__":
    main()
