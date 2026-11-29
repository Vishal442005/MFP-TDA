"""Aggregate experimental outputs, run statistical/ROPE audits, and export tables & plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.run_stats import (
    bayesian_rope_test,
    friedman_nemenyi,
    holm_bonferroni,
    nadeau_bengio_ttest,
)
from visualization.latex_tables import (
    export_ablations_table,
    export_main_benchmark_table,
    export_pretrained_swk_table,
    export_robustness_table,
    export_scarcity_table,
    export_stats_rope_table,
)
from visualization.plots import (
    plot_ablation_channels,
    plot_critical_difference,
    plot_pareto_efficiency,
    plot_robustness_curves,
    plot_scarcity_curves,
)


def _paired_scores_by_fold(
    records: list[dict[str, Any]],
    ref_method: str,
    cmp_method: str,
    metric: str = "auroc",
) -> tuple[list[float], list[float]]:
    """Align paired fold scores across matching (seed, fold) or fold_id fallback."""
    ref_map = {
        (r["seed"], r["fold"]): float(r[metric]) for r in records if r["method"] == ref_method
    }
    cmp_map = {
        (r["seed"], r["fold"]): float(r[metric]) for r in records if r["method"] == cmp_method
    }
    common = sorted(set(ref_map.keys()) & set(cmp_map.keys()))

    # If DL comparator only ran seed0 while ref ran 5 seeds, also compare fold-aligned mean per fold
    if len(common) <= 5 and len(ref_map) > len(cmp_map):
        cmp_folds = {r["fold"]: float(r[metric]) for r in records if r["method"] == cmp_method}
        ref_by_fold: dict[int, list[float]] = {}
        for r in records:
            if r["method"] == ref_method:
                ref_by_fold.setdefault(int(r["fold"]), []).append(float(r[metric]))
        folds = sorted(set(cmp_folds.keys()) & set(ref_by_fold.keys()))
        a = [float(np.mean(ref_by_fold[f])) for f in folds]
        b = [cmp_folds[f] for f in folds]
    else:
        a = [ref_map[k] for k in common]
        b = [cmp_map[k] for k in common]

    valid = [(x, y) for x, y in zip(a, b, strict=True) if not (np.isnan(x) or np.isnan(y))]
    return [v[0] for v in valid], [v[1] for v in valid]


def summarize_all(
    results_dir: str | Path = "results",
    tables_dir: str | Path = "paper/tables",
    figures_dir: str | Path = "paper/figures",
    ref_method: str = "MFP-TDA (TPMC++)",
    rope: float = 0.01,
) -> dict[str, Any]:
    """Load all JSON results, compute global Holm-Bonferroni & Friedman-Nemenyi, export TeX/PDF."""
    res_dir = Path(results_dir)
    tab_dir = Path(tables_dir)
    fig_dir = Path(figures_dir)
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    regime_files = sorted(res_dir.glob("regimes_*.json"))
    regimes_by_ds: dict[str, dict[str, Any]] = {}
    for rf in regime_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        regimes_by_ds[data["dataset"]] = data

    # Pairwise stats + global Holm-Bonferroni per dataset
    stats_audit: dict[str, list[dict[str, Any]]] = {}
    for ds_name, ds_data in regimes_by_ds.items():
        records = ds_data.get("regime_a_records", [])
        methods = sorted({r["method"] for r in records if r["method"] != ref_method})
        ds_rows: list[dict[str, Any]] = []
        p_vals: list[float] = []
        for cmp_m in methods:
            a, b = _paired_scores_by_fold(records, ref_method, cmp_m, metric="auroc")
            if not a:
                a, b = _paired_scores_by_fold(records, ref_method, cmp_m, metric="accuracy")
            nb = nadeau_bengio_ttest(a, b, test_train_ratio=0.25)
            rp = bayesian_rope_test(a, b, rope=rope, test_train_ratio=0.25)
            p_vals.append(nb["p_value"])
            ds_rows.append(
                {
                    "dataset": ds_name,
                    "ref_method": ref_method,
                    "comparator": cmp_m,
                    "n_pairs": len(a),
                    **nb,
                    **rp,
                }
            )
        p_adj = holm_bonferroni(p_vals)
        for row, pa in zip(ds_rows, p_adj, strict=True):
            row["p_holm"] = float(pa)
        stats_audit[ds_name] = ds_rows

    # Friedman + Nemenyi CD matrix across all datasets covering shared methods
    cd_result: dict[str, Any] = {}
    if len(regimes_by_ds) >= 2:
        ds_names = sorted(regimes_by_ds.keys())
        method_sets = [set(regimes_by_ds[d]["regime_a_summary"].keys()) for d in ds_names]
        shared_methods = sorted(set.intersection(*method_sets))
        if len(shared_methods) >= 3:
            mat = np.zeros((len(ds_names), len(shared_methods)), dtype=float)
            for i, d in enumerate(ds_names):
                summ = regimes_by_ds[d]["regime_a_summary"]
                for j, m in enumerate(shared_methods):
                    val = summ[m].get("auroc_mean", float("nan"))
                    if np.isnan(val):
                        val = summ[m].get("accuracy_mean", 0.0)
                    mat[i, j] = float(val)
            cd_result = friedman_nemenyi(mat, shared_methods, alpha=0.05)

    # Load ablations, localization, supplementary pretrained/SWK
    ablation_files = sorted(res_dir.glob("ablations_*.json"))
    ablations_by_ds = {
        (d := json.loads(f.read_text(encoding="utf-8")))["dataset"]: d for f in ablation_files
    }
    loc_file = res_dir / "localization.json"
    localization = json.loads(loc_file.read_text(encoding="utf-8")) if loc_file.exists() else {}
    supp_file = res_dir / "pretrained_and_swk.json"
    supplementary = json.loads(supp_file.read_text(encoding="utf-8")) if supp_file.exists() else {}

    summary_payload = {
        "datasets": list(regimes_by_ds.keys()),
        "friedman_nemenyi": cd_result,
        "pairwise_stats": stats_audit,
        "localization": localization,
        "supplementary_keys": list(supplementary.keys()),
        "ablation_keys": list(ablations_by_ds.keys()),
    }
    (res_dir / "summary_stats.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    # Export LaTeX tables
    if regimes_by_ds:
        export_main_benchmark_table(regimes_by_ds, tab_dir / "tab_main_benchmark.tex")
        export_scarcity_table(regimes_by_ds, tab_dir / "tab_scarcity.tex")
        export_robustness_table(regimes_by_ds, tab_dir / "tab_robustness.tex")
    if ablations_by_ds:
        export_ablations_table(ablations_by_ds, tab_dir / "tab_ablations.tex")
    if supplementary:
        export_pretrained_swk_table(
            supplementary, regimes_by_ds, tab_dir / "tab_pretrained_swk.tex"
        )
    if stats_audit:
        export_stats_rope_table(stats_audit, tab_dir / "tab_stats_rope.tex")

    # Export vector PDF plots
    if cd_result:
        plot_critical_difference(cd_result, fig_dir / "cd_diagram.pdf")
    if regimes_by_ds:
        plot_pareto_efficiency(regimes_by_ds, fig_dir / "pareto_efficiency.pdf")
        for ds_name, ds_data in regimes_by_ds.items():
            if ds_data.get("regime_b_records"):
                plot_scarcity_curves(
                    ds_name, ds_data["regime_b_records"], fig_dir / f"scarcity_{ds_name}.pdf"
                )
            if ds_data.get("regime_c_robustness"):
                plot_robustness_curves(
                    ds_name, ds_data["regime_c_robustness"], fig_dir / f"robust_{ds_name}.pdf"
                )
    if ablations_by_ds:
        plot_ablation_channels(ablations_by_ds, fig_dir / "ablation_channels.pdf")

    print(f"[Summarize] Exported tables to {tab_dir} and figures to {fig_dir}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize experiments and export TeX/PDF outputs."
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--tables-dir", default="paper/tables")
    parser.add_argument("--figures-dir", default="paper/figures")
    parser.add_argument("--ref-method", default="MFP-TDA (TPMC++)")
    parser.add_argument("--rope", type=float, default=0.01)
    args = parser.parse_args()
    summary = summarize_all(
        results_dir=args.results_dir,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        ref_method=args.ref_method,
        rope=args.rope,
    )
    if summary.get("friedman_nemenyi"):
        fn = summary["friedman_nemenyi"]
        print(
            f"[Friedman] stat={fn['friedman_stat']:.3f}, p={fn['friedman_p']:.4g}, "
            f"CD={fn['critical_difference']:.3f}"
        )
        for m, r in sorted(fn["avg_ranks"].items(), key=lambda kv: kv[1]):
            print(f"  {m:22s}: avg_rank={r:.3f}")


if __name__ == "__main__":
    main()
