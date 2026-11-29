"""Publication-grade 300-DPI vector PDF plots (CD diagram, scarcity, robustness, Pareto)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_critical_difference(cd_result: dict[str, Any], out_path: str | Path) -> Path:
    """Render Demsar (2006) Nemenyi Critical Difference diagram cleanly."""
    avg_ranks: dict[str, float] = cd_result["avg_ranks"]
    cd = float(cd_result["critical_difference"])
    sorted_items = sorted(avg_ranks.items(), key=lambda kv: kv[1])
    k = len(sorted_items)

    fig, ax = plt.subplots(figsize=(9.5, max(3.6, 0.42 * k + 1.4)), dpi=300)
    y_top = k * 0.55 + 1.2
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(0.0, y_top + 1.0)
    ax.invert_xaxis()  # Rank 1 (best) on right

    # Rank axis
    ax.plot([1, k], [y_top, y_top], color="black", linewidth=1.3)
    for tick in range(1, k + 1):
        ax.plot([tick, tick], [y_top, y_top + 0.14], color="black", linewidth=1.1)
        ax.text(tick, y_top + 0.25, str(tick), ha="center", va="bottom", fontsize=9)

    # CD bar above axis
    cd_start = min(k, 1.0 + cd)
    ax.plot([1.0, cd_start], [y_top + 0.72, y_top + 0.72], color="#b71c1c", linewidth=2.2)
    ax.plot([1.0, 1.0], [y_top + 0.62, y_top + 0.82], color="#b71c1c", linewidth=2.0)
    ax.plot([cd_start, cd_start], [y_top + 0.62, y_top + 0.82], color="#b71c1c", linewidth=2.0)
    ax.text(
        (1.0 + cd_start) / 2.0,
        y_top + 0.84,
        f"CD = {cd:.2f}",
        ha="center",
        fontsize=9,
        color="#b71c1c",
    )

    # Place labels left (worst ranks) and right (best ranks)
    mid = (k + 1) // 2
    best_side = sorted_items[:mid]
    worst_side = sorted_items[mid:][::-1]

    for idx, (name, rank) in enumerate(best_side):
        y = y_top - 0.55 * (idx + 1.2)
        ax.plot([rank, rank, 0.75], [y_top, y, y], color="#1f4e79", linewidth=1.0)
        weight = "bold" if "MFP-TDA" in name else "normal"
        ax.text(
            0.70, y, f"{name} ({rank:.2f})", ha="left", va="center", fontsize=8.5, fontweight=weight
        )

    for idx, (name, rank) in enumerate(worst_side):
        y = y_top - 0.55 * (idx + 1.2)
        ax.plot([rank, rank, k + 0.25], [y_top, y, y], color="#424242", linewidth=1.0)
        weight = "bold" if "MFP-TDA" in name else "normal"
        ax.text(
            k + 0.30,
            y,
            f"{name} ({rank:.2f})",
            ha="right",
            va="center",
            fontsize=8.5,
            fontweight=weight,
        )

    # Cliques (maximal groups within CD)
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and sorted_items[j + 1][1] - sorted_items[i][1] <= cd + 1e-9:
            j += 1
        if j > i:
            cliques.append((i, j))
    # Keep only maximal non-contained cliques
    maximal = [
        (i, j)
        for (i, j) in cliques
        if not any(oi <= i and oj >= j and (oi, oj) != (i, j) for (oi, oj) in cliques)
    ]
    for c_idx, (i, j) in enumerate(maximal):
        yc = y_top - 0.20 - 0.14 * c_idx
        r_lo = sorted_items[i][1] - 0.05
        r_hi = sorted_items[j][1] + 0.05
        ax.plot([r_lo, r_hi], [yc, yc], color="black", linewidth=3.0)

    ax.axis("off")
    fp = cd_result.get("friedman_p", 1.0)
    ax.set_title(
        f"Friedman--Nemenyi Critical Difference Diagram (p = {fp:.3g})", fontsize=10.5, pad=6
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def plot_pareto_efficiency(regimes_by_ds: dict[str, dict[str, Any]], out_path: str | Path) -> Path:
    """Plot Mean AUROC vs log10(Parameter Count) across all datasets."""
    methods_agg: dict[str, tuple[list[float], list[float]]] = {}
    for ds_data in regimes_by_ds.values():
        for m, s in ds_data["regime_a_summary"].items():
            auc = s.get("auroc_mean", float("nan"))
            prm = s.get("n_parameters_mean", float("nan"))
            if not np.isnan(auc) and not np.isnan(prm) and prm > 0:
                aucs, prms = methods_agg.setdefault(m, ([], []))
                aucs.append(float(auc))
                prms.append(float(prm))

    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=300)
    for m, (aucs, prms) in sorted(methods_agg.items()):
        x = float(np.mean(prms))
        y = float(np.mean(aucs))
        is_ours = "MFP-TDA" in m
        ax.scatter(
            x,
            y,
            s=95 if is_ours else 65,
            marker="*" if "TPMC" in m else ("D" if is_ours else "o"),
            c="#c62828" if is_ours else "#1565c0",
            edgecolors="black",
            linewidths=0.7,
            zorder=4 if is_ours else 3,
        )
        ax.annotate(m, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.8)

    ax.set_xscale("log")
    ax.set_xlabel("Trainable Parameters (log scale)", fontsize=9.5)
    ax.set_ylabel("Mean Cross-Domain AUROC", fontsize=9.5)
    ax.set_title("Accuracy vs. Parameter Complexity Pareto Frontier", fontsize=10.5)
    ax.grid(alpha=0.3, linestyle="--", which="both")
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def plot_scarcity_curves(
    dataset_name: str,
    records: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot Regime B AUROC vs labeled shots per class."""
    by_m: dict[str, dict[int, list[float]]] = {}
    for rec in records:
        val = float(rec.get("auroc", float("nan")))
        if np.isnan(val):
            val = float(rec.get("accuracy", float("nan")))
        if not np.isnan(val):
            by_m.setdefault(rec["method"], {}).setdefault(int(rec["shots_per_class"]), []).append(
                val
            )

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=300)
    for m, shot_map in sorted(by_m.items()):
        shots = sorted(shot_map.keys())
        means = [float(np.mean(shot_map[k])) for k in shots]
        stds = [float(np.std(shot_map[k], ddof=1)) if len(shot_map[k]) > 1 else 0.0 for k in shots]
        lw = 2.2 if "MFP-TDA" in m else 1.3
        ls = "-" if "MFP-TDA" in m else "--"
        ax.errorbar(
            shots, means, yerr=stds, marker="o", linewidth=lw, linestyle=ls, capsize=2.5, label=m
        )

    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 50])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Labeled Shots per Class (k)", fontsize=9.5)
    ax.set_ylabel("AUROC", fontsize=9.5)
    ax.set_title(f"Label Scarcity Curve — {dataset_name}", fontsize=10.5)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True)
    ax.grid(alpha=0.3, linestyle=":")
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def plot_robustness_curves(
    dataset_name: str,
    rob_dict: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot 2x3 panel of Regime C corruption degradation curves."""
    corrs = list(rob_dict.keys())[:6]
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.4), dpi=300, sharey=True)
    axes_flat = axes.ravel()

    for idx, corr in enumerate(corrs):
        ax = axes_flat[idx]
        for m, info in sorted(rob_dict[corr].items()):
            lw = 2.1 if "MFP-TDA" in m else 1.2
            ls = "-" if "MFP-TDA" in m else "--"
            ax.plot(
                info["severities"],
                info["scores"],
                marker="o",
                markersize=3.5,
                linewidth=lw,
                linestyle=ls,
                label=m,
            )
        ax.set_title(corr.replace("_", " ").title(), fontsize=9.5)
        ax.set_xlabel("Severity", fontsize=8.5)
        if idx % 3 == 0:
            ax.set_ylabel("AUROC", fontsize=8.5)
        ax.grid(alpha=0.25, linestyle=":")
        if idx == 0:
            ax.legend(fontsize=6.8, loc="lower left")

    for j in range(len(corrs), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(f"Zero-Shot Distribution Shift Robustness — {dataset_name}", fontsize=11)
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def plot_ablation_channels(
    ablations_by_ds: dict[str, dict[str, Any]], out_path: str | Path
) -> Path:
    """Plot bar comparison across filtration channel families."""
    ds_names = sorted(ablations_by_ds.keys())
    channels = [
        "int_only",
        "dir_only",
        "curv_only",
        "coupled_only",
        "int+dir",
        "int+curv",
        "all_4_channels",
    ]
    x = np.arange(len(channels))
    width = 0.8 / max(1, len(ds_names))

    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=300)
    for idx, d in enumerate(ds_names):
        ch_data = ablations_by_ds[d]["ablations"].get("filtration_channels", {})
        vals = [float(ch_data.get(c, {}).get("auroc_mean", 0.0)) for c in channels]
        ax.bar(x + (idx - (len(ds_names) - 1) / 2.0) * width, vals, width=width, label=d)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in channels], fontsize=8)
    ax.set_ylabel("5-Fold AUROC", fontsize=9.5)
    ax.set_title("Filtration Channel Family Ablation", fontsize=10.5)
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out
