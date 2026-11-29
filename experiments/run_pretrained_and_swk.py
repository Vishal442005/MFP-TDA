"""Supplementary benchmark: Sliced Wasserstein Kernel SVM & ImageNet-pretrained Hybrid CNN+TDA."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from baselines.cnn_vit import TorchVisionBaseline, _images_to_tensor
from experiments.metrics import compute_classification_metrics
from experiments.prepare_datasets import (
    build_configs_from_yaml,
    build_cv_splits,
    load_medmnist_dataset,
    load_yaml_config,
)
from mfptda.cache import extract_or_load_cached_features
from mfptda.memory_models import SlicedWassersteinKernelSVM
from mfptda.persistence import extract_batch_diagrams


def _extract_penultimate_features(
    dl_model: TorchVisionBaseline,
    images: np.ndarray,
    batch_size: int = 64,
) -> np.ndarray:
    """Extract L2-normalized penultimate ResNet-18 embeddings."""
    net = dl_model.model_
    if net is None:
        raise RuntimeError("Model must be fit before extracting penultimate features.")
    net.eval()
    feats: list[np.ndarray] = []

    # Hook fc input for torchvision resnet18
    captured: list[torch.Tensor] = []

    def _hook(_mod, inp, _out):
        captured.append(inp[0].detach().cpu())

    handle = net.fc.register_forward_hook(_hook)
    try:
        x_all = _images_to_tensor(images, target_size=dl_model.target_size_)
        with torch.no_grad():
            for start in range(0, len(x_all), batch_size):
                captured.clear()
                xb = x_all[start : start + batch_size].to(dl_model.device_)
                _ = net(xb)
                emb = captured[0].numpy()
                norms = np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
                feats.append(emb / norms)
    finally:
        handle.remove()
    return np.concatenate(feats, axis=0)


def _select_primary_diagrams(
    diagrams: list[dict[str, dict[int, np.ndarray]]],
    channels: tuple[str, ...] = ("int_super", "curv_super", "coupled_super_01"),
) -> list[dict[str, dict[int, np.ndarray]]]:
    """Select primary filtration channels per image for SWK-SVM."""
    return [{ch: img_d[ch] for ch in channels if ch in img_d} for img_d in diagrams]


def run_pretrained_and_swk(
    datasets: list[str],
    config_path: str | Path = "configs/default.yaml",
    output_path: str | Path = "results/pretrained_and_swk.json",
    n_folds: int = 5,
    max_samples: int = 800,
    cnn_epochs: int = 10,
    swk_max_train: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate SWK-SVM, ImageNet-pretrained ResNet-18, and Hybrid ResNet18+MFP-TDA."""
    cfg = load_yaml_config(config_path)
    filt_cfg, pers_cfg, vec_cfg = build_configs_from_yaml(cfg)
    paths_cfg = cfg.get("paths", {})
    data_dir = paths_cfg.get("data_dir", "data")
    cache_dir = paths_cfg.get("cache_dir", "features_cache")
    n_jobs = int(cfg.get("n_jobs", -1))

    all_results: dict[str, Any] = {}
    rng = np.random.default_rng(seed)

    for ds_name in datasets:
        print(f"[Supplementary] Processing '{ds_name}'...")
        bundle = load_medmnist_dataset(
            ds_name, data_dir=data_dir, deduplicate=True, max_samples=max_samples, seed=seed
        )
        splits = build_cv_splits(bundle, n_folds=n_folds, seed=seed)

        grouped_feats, labels, _ = extract_or_load_cached_features(
            bundle.images,
            bundle.labels,
            cache_dir=cache_dir,
            dataset_name=bundle.name,
            split_name=f"supp_n{len(bundle.labels)}",
            filt_cfg=filt_cfg,
            pers_cfg=pers_cfg,
            vec_cfg=vec_cfg,
            n_jobs=n_jobs,
        )
        X_tda_flat = np.concatenate([grouped_feats[k] for k in sorted(grouped_feats)], axis=1)

        raw_diags = extract_batch_diagrams(
            bundle.images,
            filt_cfg=filt_cfg,
            pers_cfg=pers_cfg,
            channels=("int", "curv", "coupled"),
            n_jobs=n_jobs,
        )
        swk_diags = _select_primary_diagrams(raw_diags)

        records: dict[str, list[dict[str, float]]] = {
            "SWK-SVM": [],
            "Pretrained-ResNet18": [],
            "Hybrid (ResNet18+TDA)": [],
        }

        for _fold_idx, (tr_idx, te_idx) in enumerate(splits):
            y_tr, y_te = labels[tr_idx], labels[te_idx]

            # 1. Sliced Wasserstein Kernel SVM
            if len(tr_idx) > swk_max_train:
                sub = rng.choice(tr_idx, size=swk_max_train, replace=False)
            else:
                sub = tr_idx
            t0 = time.perf_counter()
            swk = SlicedWassersteinKernelSVM(n_slices=24, gamma="auto", C=1.0, random_state=seed)
            swk.fit([swk_diags[i] for i in sub], labels[sub])
            p_swk = swk.predict_proba([swk_diags[i] for i in te_idx])
            m_swk = compute_classification_metrics(y_te, p_swk, n_classes=bundle.n_classes)
            m_swk["elapsed_s"] = time.perf_counter() - t0
            records["SWK-SVM"].append(m_swk)

            # 2. ImageNet-pretrained ResNet-18 (graceful fallback if weights offline)
            t0 = time.perf_counter()
            try:
                pre_mod = TorchVisionBaseline(
                    arch="resnet18",
                    pretrained=True,
                    epochs=cnn_epochs,
                    batch_size=64,
                    lr=3e-4,
                    random_state=seed,
                ).fit(bundle.images[tr_idx], y_tr)
                used_pretrained = True
            except Exception:
                pre_mod = TorchVisionBaseline(
                    arch="resnet18",
                    pretrained=False,
                    epochs=cnn_epochs,
                    batch_size=64,
                    lr=1e-3,
                    random_state=seed,
                ).fit(bundle.images[tr_idx], y_tr)
                used_pretrained = False

            p_pre = pre_mod.predict_proba(bundle.images[te_idx])
            m_pre = compute_classification_metrics(y_te, p_pre, n_classes=bundle.n_classes)
            m_pre["elapsed_s"] = time.perf_counter() - t0
            m_pre["pretrained_weights"] = float(1.0 if used_pretrained else 0.0)
            records["Pretrained-ResNet18"].append(m_pre)

            # 3. Hybrid ResNet-18 Embeddings + PCA(128) MFP-TDA -> LogisticRegression
            t0 = time.perf_counter()
            emb_tr = _extract_penultimate_features(pre_mod, bundle.images[tr_idx])
            emb_te = _extract_penultimate_features(pre_mod, bundle.images[te_idx])
            sc_tda = StandardScaler()
            tda_tr_s = sc_tda.fit_transform(X_tda_flat[tr_idx])
            tda_te_s = sc_tda.transform(X_tda_flat[te_idx])
            n_comp = min(128, max(1, len(tr_idx) - 1), tda_tr_s.shape[1])
            pca = PCA(n_components=n_comp, random_state=seed)
            tda_tr_p = pca.fit_transform(tda_tr_s)
            tda_te_p = pca.transform(tda_te_s)
            norms_tr = np.clip(np.linalg.norm(tda_tr_p, axis=1, keepdims=True), 1e-12, None)
            norms_te = np.clip(np.linalg.norm(tda_te_p, axis=1, keepdims=True), 1e-12, None)
            hyb_tr = np.concatenate([emb_tr, tda_tr_p / norms_tr], axis=1)
            hyb_te = np.concatenate([emb_te, tda_te_p / norms_te], axis=1)
            lr = LogisticRegression(
                C=1.0, max_iter=1000, class_weight="balanced", random_state=seed
            )
            lr.fit(hyb_tr, y_tr)
            p_hyb = lr.predict_proba(hyb_te)
            m_hyb = compute_classification_metrics(y_te, p_hyb, n_classes=bundle.n_classes)
            m_hyb["elapsed_s"] = time.perf_counter() - t0
            records["Hybrid (ResNet18+TDA)"].append(m_hyb)

        summary: dict[str, Any] = {}
        for m_name, recs in records.items():
            s: dict[str, float] = {}
            for key in ("accuracy", "macro_f1", "auroc", "ece", "brier", "elapsed_s"):
                vals = [r[key] for r in recs if not np.isnan(r[key])]
                s[f"{key}_mean"] = float(np.mean(vals)) if vals else float("nan")
                s[f"{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            summary[m_name] = s

        all_results[bundle.name] = {
            "n_samples": int(len(bundle.labels)),
            "n_classes": int(bundle.n_classes),
            "records": records,
            "summary": summary,
        }
        for m_name, s in summary.items():
            print(
                f"  [{bundle.name}] {m_name:22s}: AUROC={s['auroc_mean']:.4f} "
                f"| Acc={s['accuracy_mean']:.4f}"
            )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"[Supplementary] Saved {out}")
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SWK-SVM and pretrained Hybrid benchmark.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["breastmnist", "retinamnist", "dermamnist", "pathmnist", "eurosat"],
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/pretrained_and_swk.json")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=800)
    parser.add_argument("--cnn-epochs", type=int, default=10)
    args = parser.parse_args()
    run_pretrained_and_swk(
        datasets=args.datasets,
        config_path=args.config,
        output_path=args.output,
        n_folds=args.n_folds,
        max_samples=args.max_samples,
        cnn_epochs=args.cnn_epochs,
    )


if __name__ == "__main__":
    main()
