"""Automated booktabs LaTeX table exporters formatted for Elsevier 5p twocolumn."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash ")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def _ds_short(name: str) -> str:
    mapping = {
        "breastmnist": "Breast",
        "retinamnist": "Retina",
        "dermamnist": "Derma",
        "pathmnist": "Path",
        "pneumoniamnist": "Pneumo",
        "eurosat": "EuroSAT",
        "fashion_mnist": "F-MNIST",
    }
    return mapping.get(name, _tex_escape(name))


def export_main_benchmark_table(
    regimes_by_ds: dict[str, dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Export Regime A multi-dataset AUROC (± std) table* using tabular*."""
    ds_names = sorted(regimes_by_ds.keys())
    method_order = [
        "HOG-SVM",
        "LBP-RF",
        "Single-TDA",
        "WECT",
        "SLIC-GAT",
        "ResNet-18",
        "MobileNetV3",
        "ViT-Tiny",
        "MFP-TDA (RBF-SVM)",
        "MFP-TDA (SparseMLP)",
        "MFP-TDA (TPMC)",
        "MFP-TDA (TPMC++)",
    ]
    present = {m for d in ds_names for m in regimes_by_ds[d]["regime_a_summary"]}
    methods = [m for m in method_order if m in present] + sorted(present - set(method_order))

    best_per_ds: dict[str, float] = {}
    for d in ds_names:
        vals = []
        for m in methods:
            s = regimes_by_ds[d]["regime_a_summary"].get(m, {})
            v = s.get("auroc_mean", float("nan"))
            if not np.isnan(v):
                vals.append(float(v))
        best_per_ds[d] = max(vals) if vals else 0.0

    col_spec = "l" + "c" * len(ds_names) + "r"
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Multi-domain 5-fold stratified CV performance (macro-AUROC $\\pm$ std) "
        "across seven datasets. Best mean score per dataset is bolded.}",
        "\\label{tab:main_benchmark}",
        "\\scriptsize",
        f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}{col_spec}}}",
        "\\toprule",
        "Method & " + " & ".join(_ds_short(d) for d in ds_names) + " & Avg Params \\\\",
        "\\midrule",
    ]

    for m in methods:
        if m == "MFP-TDA (RBF-SVM)":
            lines.append("\\midrule")
        cells = [_tex_escape(m)]
        param_vals = []
        for d in ds_names:
            s = regimes_by_ds[d]["regime_a_summary"].get(m)
            if not s or np.isnan(s.get("auroc_mean", float("nan"))):
                cells.append("--")
                continue
            mu = float(s["auroc_mean"])
            sd = float(s.get("auroc_std", 0.0))
            txt = f"{mu:.3f}$\\pm${sd:.3f}"
            if mu >= best_per_ds[d] - 5e-4:
                txt = f"\\textbf{{{mu:.3f}}}$\\pm${sd:.3f}"
            cells.append(txt)
            p_mean = s.get("n_parameters_mean", float("nan"))
            if not np.isnan(p_mean):
                param_vals.append(float(p_mean))
        p_str = f"{np.mean(param_vals):,.0f}" if param_vals else "--"
        cells.append(p_str)
        lines.append(" & ".join(cells) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular*}", "\\end{table*}"])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_scarcity_table(
    regimes_by_ds: dict[str, dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Export Regime B mean AUROC across datasets at k=5, 10, 20, 50 shots per class."""
    shots = [5, 10, 20, 50]
    methods = [
        "Single-TDA",
        "WECT",
        "HOG-SVM",
        "ResNet-18",
        "ViT-Tiny",
        "MFP-TDA (SparseMLP)",
        "MFP-TDA (TPMC)",
        "MFP-TDA (TPMC++)",
    ]
    agg: dict[tuple[str, int], list[float]] = {}
    for ds_data in regimes_by_ds.values():
        for rec in ds_data.get("regime_b_records", []):
            val = float(rec.get("auroc", float("nan")))
            if np.isnan(val):
                val = float(rec.get("accuracy", float("nan")))
            if not np.isnan(val):
                agg.setdefault((rec["method"], int(rec["shots_per_class"])), []).append(val)

    best_k = {
        k: max((np.mean(agg.get((m, k), [0.0])) for m in methods), default=0.0) for k in shots
    }

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Regime B label-scarcity benchmark: mean AUROC across seven datasets at "
        "$k \\in \\{5, 10, 20, 50\\}$ labeled samples per class.}",
        "\\label{tab:scarcity}",
        "\\scriptsize",
        "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lcccc}",
        "\\toprule",
        "Method & $k=5$ & $k=10$ & $k=20$ & $k=50$ \\\\",
        "\\midrule",
    ]
    for m in methods:
        if m == "MFP-TDA (SparseMLP)":
            lines.append("\\midrule")
        row = [_tex_escape(m)]
        for k in shots:
            vals = agg.get((m, k), [])
            if not vals:
                row.append("--")
            else:
                mu = float(np.mean(vals))
                cell = f"\\textbf{{{mu:.3f}}}" if mu >= best_k[k] - 5e-4 else f"{mu:.3f}"
                row.append(cell)
        lines.append(" & ".join(row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular*}", "\\end{table}"])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_robustness_table(
    regimes_by_ds: dict[str, dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Export Regime C mean AURC across six zero-shot corruptions and all datasets."""
    corrs = ["gaussian", "rician", "speckle", "elastic", "rotation", "salt_pepper"]
    corr_labels = ["Gaussian", "Rician", "Speckle", "Elastic", "Rotation", "Salt\\&Pepper"]
    methods = [
        "HOG-SVM",
        "Single-TDA",
        "WECT",
        "ResNet-18",
        "ViT-Tiny",
        "MFP-TDA (SparseMLP)",
        "MFP-TDA (TPMC)",
        "MFP-TDA (TPMC++)",
    ]
    agg: dict[tuple[str, str], list[float]] = {}
    for ds_data in regimes_by_ds.values():
        rob = ds_data.get("regime_c_robustness", {})
        for c in corrs:
            for m, m_info in rob.get(c, {}).items():
                agg.setdefault((m, c), []).append(float(m_info.get("aurc", float("nan"))))

    best_c = {
        c: max((np.nanmean(agg.get((m, c), [0.0])) for m in methods), default=0.0) for c in corrs
    }

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Regime C zero-shot distribution-shift robustness (mean AURC across datasets, "
        "clean-trained models tested without corruption augmentation over five severity levels).}",
        "\\label{tab:robustness}",
        "\\scriptsize",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccccr}",
        "\\toprule",
        "Method & " + " & ".join(corr_labels) + " & Mean AURC \\\\",
        "\\midrule",
    ]
    for m in methods:
        if m == "MFP-TDA (SparseMLP)":
            lines.append("\\midrule")
        row = [_tex_escape(m)]
        all_c = []
        for c in corrs:
            vals = [v for v in agg.get((m, c), []) if not np.isnan(v)]
            if not vals:
                row.append("--")
            else:
                mu = float(np.mean(vals))
                all_c.append(mu)
                row.append(f"\\textbf{{{mu:.3f}}}" if mu >= best_c[c] - 5e-4 else f"{mu:.3f}")
        row.append(f"{np.mean(all_c):.3f}" if all_c else "--")
        lines.append(" & ".join(row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular*}", "\\end{table*}"])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_ablations_table(
    ablations_by_ds: dict[str, dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Export compact multi-axis ablation table."""
    ds_names = sorted(ablations_by_ds.keys())
    col_spec = "ll" + "cc" * len(ds_names)
    hdr_ds = " & ".join(f"\\multicolumn{{2}}{{c}}{{{_ds_short(d)}}}" for d in ds_names)
    sub_hdr = " & ".join("AUROC & Acc" for _ in ds_names)

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Systematic 7-axis ablation study (5-fold CV) evaluating filtration channels, "
        "vectorizations, classifier heads, homology, smoothing, color mode, and DFT.}",
        "\\label{tab:ablations}",
        "\\scriptsize",
        f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}{col_spec}}}",
        "\\toprule",
        f"Axis & Variant & {hdr_ds} \\\\",
        f" & & {sub_hdr} \\\\",
        "\\midrule",
    ]

    first_ds = ablations_by_ds[ds_names[0]]["ablations"]
    for axis, variants in first_ds.items():
        for idx, var_name in enumerate(variants.keys()):
            axis_cell = _tex_escape(axis) if idx == 0 else ""
            row = [axis_cell, _tex_escape(var_name)]
            for d in ds_names:
                entry = ablations_by_ds[d]["ablations"].get(axis, {}).get(var_name, {})
                auc = entry.get("auroc_mean", float("nan"))
                acc = entry.get("accuracy_mean", float("nan"))
                row.append(f"{auc:.3f}" if not np.isnan(auc) else "--")
                row.append(f"{acc:.3f}" if not np.isnan(acc) else "--")
            lines.append(" & ".join(row) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.extend(["\\end{tabular*}", "\\end{table*}"])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_pretrained_swk_table(
    supplementary: dict[str, Any],
    regimes_by_ds: dict[str, dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Export SWK-SVM, ImageNet-Pretrained ResNet-18, and Hybrid ResNet18+MFP-TDA table."""
    ds_names = sorted(supplementary.keys())
    methods = ["SWK-SVM", "MFP-TDA (TPMC++)", "Pretrained-ResNet18", "Hybrid (ResNet18+TDA)"]

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Supplementary comparison against SWK-SVM, "
        "ImageNet-pretrained ResNet-18, and Hybrid ResNet-18+MFP-TDA (5-fold AUROC / Acc).}",
        "\\label{tab:pretrained_swk}",
        "\\scriptsize",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l" + "c" * len(ds_names) + "}",
        "\\toprule",
        "Method & " + " & ".join(_ds_short(d) for d in ds_names) + " \\\\",
        "\\midrule",
    ]
    for m in methods:
        row = [_tex_escape(m)]
        for d in ds_names:
            if m == "MFP-TDA (TPMC++)":
                s = regimes_by_ds.get(d, {}).get("regime_a_summary", {}).get(m, {})
            else:
                s = supplementary.get(d, {}).get("summary", {}).get(m, {})
            auc = s.get("auroc_mean", float("nan"))
            acc = s.get("accuracy_mean", float("nan"))
            if np.isnan(auc):
                row.append("--")
            else:
                row.append(f"{auc:.3f} / {acc:.3f}")
        lines.append(" & ".join(row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular*}", "\\end{table*}"])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_stats_rope_table(
    stats_audit: dict[str, list[dict[str, Any]]],
    out_path: str | Path,
) -> Path:
    """Export Nadeau-Bengio Holm-Bonferroni & Bayesian ROPE summary across key comparators."""
    key_comparators = ["Single-TDA", "WECT", "SLIC-GAT", "ResNet-18", "ViT-Tiny"]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Statistical audit comparing \\textbf{MFP-TDA (TPMC++)} against baselines "
        "(Nadeau--Bengio test with Holm--Bonferroni $p_{\\mathrm{Holm}}$, "
        "and Bayesian ROPE for $\\Delta \\in [-0.01, +0.01]$).}",
        "\\label{tab:stats_rope}",
        "\\scriptsize",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrr}",
        "\\toprule",
        "Dataset & Comparator & $\\Delta$ AUROC & $p_{\\mathrm{Holm}}$ & "
        "$P(\\mathrm{Ours} > \\text{Cmp})$ & $P(\\mathrm{ROPE})$ & "
        "$P(\\mathrm{Cmp} > \\mathrm{Ours})$ \\\\",
        "\\midrule",
    ]
    for ds_name in sorted(stats_audit.keys()):
        rows = [r for r in stats_audit[ds_name] if r["comparator"] in key_comparators]
        for idx, r in enumerate(rows):
            ds_cell = _ds_short(ds_name) if idx == 0 else ""
            lines.append(
                f"{ds_cell} & {_tex_escape(r['comparator'])} & "
                f"{r['mean_diff']:+.3f} & {r['p_holm']:.4f} & "
                f"{r['p_right']:.3f} & {r['p_rope']:.3f} & {r['p_left']:.3f} \\\\"
            )
        if rows:
            lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"
    else:
        lines.append("\\bottomrule")
    lines.extend(["\\end{tabular*}", "\\end{table*}"])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
