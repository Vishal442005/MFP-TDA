"""Statistical tests: Nadeau-Bengio t-test, Holm-Bonferroni, Friedman-Nemenyi, Bayesian ROPE."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def holm_bonferroni(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Apply Holm-Bonferroni step-down correction to a list of p-values."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = p[idx] * (m - rank)
        running_max = max(running_max, float(val))
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def nadeau_bengio_ttest(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
    test_train_ratio: float = 0.25,
) -> dict[str, float]:
    """Compute corrected resampled paired t-test (Nadeau & Bengio 2003)."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("Score arrays must have equal length.")
    k = len(a)
    diff = a - b
    mean_diff = float(np.mean(diff))
    if k < 2:
        return {"mean_diff": mean_diff, "t_stat": 0.0, "p_value": 1.0, "cohen_d": 0.0}

    var_diff = float(np.var(diff, ddof=1))
    std_diff = math.sqrt(max(var_diff, 1e-18))
    cohen_d = mean_diff / std_diff if std_diff > 1e-12 else 0.0

    corrected_var = (1.0 / k + float(test_train_ratio)) * var_diff
    if corrected_var <= 1e-18:
        if abs(mean_diff) <= 1e-12:
            return {"mean_diff": 0.0, "t_stat": 0.0, "p_value": 1.0, "cohen_d": 0.0}
        t_stat = float(np.sign(mean_diff) * 1e6)
        return {"mean_diff": mean_diff, "t_stat": t_stat, "p_value": 0.0, "cohen_d": cohen_d}

    t_stat = mean_diff / math.sqrt(corrected_var)
    p_value = float(2.0 * stats.t.sf(abs(t_stat), df=k - 1))
    return {
        "mean_diff": mean_diff,
        "t_stat": float(t_stat),
        "p_value": p_value,
        "cohen_d": float(cohen_d),
    }


def bayesian_rope_test(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
    rope: float = 0.01,
    test_train_ratio: float = 0.25,
) -> dict[str, float]:
    """Bayesian correlated t-test (Benavoli et al. 2017) with ROPE [-rope, +rope]."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    k = len(a)
    diff = a - b
    mean_diff = float(np.mean(diff))
    if k < 2:
        if mean_diff > rope:
            return {"p_left": 0.0, "p_rope": 0.0, "p_right": 1.0, "mean_diff": mean_diff}
        if mean_diff < -rope:
            return {"p_left": 1.0, "p_rope": 0.0, "p_right": 0.0, "mean_diff": mean_diff}
        return {"p_left": 0.0, "p_rope": 1.0, "p_right": 0.0, "mean_diff": mean_diff}

    var_diff = float(np.var(diff, ddof=1))
    scale = math.sqrt(max((1.0 / k + float(test_train_ratio)) * var_diff, 1e-12))
    df = k - 1
    p_left = float(stats.t.cdf(-rope, df=df, loc=mean_diff, scale=scale))
    p_right = float(stats.t.sf(rope, df=df, loc=mean_diff, scale=scale))
    p_rope = float(max(0.0, 1.0 - p_left - p_right))
    return {
        "p_left": p_left,
        "p_rope": p_rope,
        "p_right": p_right,
        "mean_diff": mean_diff,
    }


def friedman_nemenyi(
    score_matrix: np.ndarray,
    method_names: list[str],
    alpha: float = 0.05,
) -> dict[str, object]:
    """Run Friedman rank test and Nemenyi post-hoc Critical Difference (Demsar 2006).

    Parameters
    ----------
    score_matrix : np.ndarray of shape (n_datasets, n_methods)
        Higher score = better performance.
    """
    mat = np.asarray(score_matrix, dtype=float)
    n_datasets, k_methods = mat.shape
    if len(method_names) != k_methods:
        raise ValueError("method_names length must match number of columns in score_matrix.")

    # Rank each dataset row descending (1 = best)
    ranks = np.zeros_like(mat, dtype=float)
    for i in range(n_datasets):
        ranks[i] = stats.rankdata(-mat[i], method="average")
    avg_ranks = np.mean(ranks, axis=0)

    if k_methods >= 3 and n_datasets >= 2:
        stat, p_val = stats.friedmanchisquare(*[mat[:, j] for j in range(k_methods)])
        friedman_stat = float(stat)
        friedman_p = float(p_val)
    else:
        friedman_stat = 0.0
        friedman_p = 1.0

    # Studentized range critical value q_alpha / sqrt(2) for Nemenyi
    # Exact values for alpha=0.05 from Demsar (2006) Table 5, fallback via studentized_range
    q_table_005 = {
        2: 1.960,
        3: 2.343,
        4: 2.569,
        5: 2.728,
        6: 2.850,
        7: 2.949,
        8: 3.031,
        9: 3.102,
        10: 3.164,
        11: 3.219,
        12: 3.268,
        13: 3.313,
        14: 3.354,
        15: 3.391,
    }
    if abs(alpha - 0.05) < 1e-6 and k_methods in q_table_005:
        q_alpha = q_table_005[k_methods]
    else:
        try:
            q_alpha = float(
                stats.studentized_range.ppf(1.0 - alpha, k_methods, np.inf) / math.sqrt(2.0)
            )
        except Exception:
            q_alpha = 2.569

    cd = float(q_alpha * math.sqrt(k_methods * (k_methods + 1) / (6.0 * max(1, n_datasets))))
    return {
        "methods": list(method_names),
        "avg_ranks": {name: float(r) for name, r in zip(method_names, avg_ranks, strict=True)},
        "friedman_stat": friedman_stat,
        "friedman_p": friedman_p,
        "critical_difference": cd,
        "n_datasets": n_datasets,
        "alpha": alpha,
    }
