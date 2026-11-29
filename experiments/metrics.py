"""Classification, calibration, and robustness evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over predicted confidences."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim == 1:
        y_prob = np.column_stack([1.0 - y_prob, y_prob])
    confidences = np.max(y_prob, axis=1)
    preds = np.argmax(y_prob, axis=1)
    correct = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count == 0:
            continue
        acc_bin = float(correct[mask].mean())
        conf_bin = float(confidences[mask].mean())
        ece += (count / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_brier(y_true: np.ndarray, y_prob: np.ndarray, n_classes: int | None = None) -> float:
    """Compute multiclass Brier score."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim == 1:
        y_prob = np.column_stack([1.0 - y_prob, y_prob])
    k = n_classes or y_prob.shape[1]
    onehot = np.zeros((len(y_true), k), dtype=float)
    valid = (y_true >= 0) & (y_true < k)
    onehot[valid, y_true[valid]] = 1.0
    return float(np.mean(np.sum((y_prob - onehot) ** 2, axis=1)))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_classes: int | None = None,
) -> dict[str, float]:
    """Compute Accuracy, Macro-F1, AUROC, ECE, and Brier score."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim == 1:
        y_prob = np.column_stack([1.0 - y_prob, y_prob])
    k = n_classes or y_prob.shape[1]
    row_sums = np.clip(y_prob.sum(axis=1, keepdims=True), 1e-12, None)
    y_prob = np.clip(y_prob / row_sums, 0.0, 1.0)
    preds = np.argmax(y_prob, axis=1)

    acc = float(accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))

    auroc = float("nan")
    unique_classes = np.unique(y_true)
    if len(unique_classes) >= 2:
        try:
            if k == 2:
                auroc = float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                present = np.unique(y_true)
                if len(present) == k:
                    auroc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
                else:
                    # Handle sparse folds cleanly
                    scores = []
                    for c in present:
                        y_bin = (y_true == c).astype(int)
                        if 0 < y_bin.sum() < len(y_bin):
                            scores.append(roc_auc_score(y_bin, y_prob[:, c]))
                    if scores:
                        auroc = float(np.mean(scores))
        except ValueError:
            auroc = float("nan")

    ece = compute_ece(y_true, y_prob)
    brier = compute_brier(y_true, y_prob, n_classes=k)
    return {
        "accuracy": acc,
        "macro_f1": f1,
        "auroc": auroc,
        "ece": ece,
        "brier": brier,
    }


def compute_robustness_aurc(severities: list[float], scores: list[float]) -> float:
    """Compute Area Under the Robustness Curve normalized by severity span."""
    if len(severities) == 0 or len(scores) == 0:
        return 0.0
    if len(severities) == 1:
        return float(scores[0])
    x = np.asarray(severities, dtype=float)
    y = np.asarray(scores, dtype=float)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    span = float(x[-1] - x[0])
    if span <= 1e-12:
        return float(np.mean(y))
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    if trapz_fn is None:
        area = float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(x)))
    else:
        area = float(trapz_fn(y, x))
    return area / span
