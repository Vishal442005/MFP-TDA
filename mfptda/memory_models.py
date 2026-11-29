"""Topological Object Memory & Lightweight Classification Heads (Zero CNN/GNN Backbones)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC


def _sample_normalize(arr: np.ndarray) -> np.ndarray:
    """L2-normalize each sample's group vector to suppress cardinality bursts under noise."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def _normalize_groups_fit(
    grouped_X: dict[str, np.ndarray],
    sample_l2_norm: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute per-group RMS scale factors preserving zero-noise stability."""
    scales: dict[str, float] = {}
    normed: dict[str, np.ndarray] = {}
    for name in sorted(grouped_X.keys()):
        arr = np.asarray(grouped_X[name], dtype=np.float64)
        if sample_l2_norm:
            arr = _sample_normalize(arr)
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 1.0
        scale = rms if rms > 1e-8 else 1.0
        scales[name] = scale
        normed[name] = arr / scale
    return normed, scales


def _normalize_groups_transform(
    grouped_X: dict[str, np.ndarray],
    scales: dict[str, float],
    sample_l2_norm: bool = True,
) -> dict[str, np.ndarray]:
    """Apply fitted per-group RMS scales."""
    out: dict[str, np.ndarray] = {}
    for name in sorted(scales.keys()):
        arr = np.asarray(grouped_X[name], dtype=np.float64)
        if sample_l2_norm:
            arr = _sample_normalize(arr)
        out[name] = arr / scales[name]
    return out


def flatten_grouped_features(
    grouped_X: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, slice]]:
    """Concatenate grouped feature matrices with optional sqrt-weights for L2 metrics."""
    keys = sorted(grouped_X.keys())
    blocks: list[np.ndarray] = []
    slices: dict[str, slice] = {}
    offset = 0
    for k in keys:
        arr = np.asarray(grouped_X[k], dtype=np.float64)
        w = 1.0 if weights is None else float(np.sqrt(max(weights[k], 0.0)))
        blocks.append(w * arr)
        width = arr.shape[1]
        slices[k] = slice(offset, offset + width)
        offset += width
    return np.hstack(blocks), slices


class TopologicalPrototypeClassifier(BaseEstimator, ClassifierMixin):
    """Topological Prototype Metric Classifier (TP-MC and discriminative TP-MC++)."""

    def __init__(
        self,
        mode: str = "tpmc_pp",
        anchor_lambda: float = 0.25,
        max_iter: int = 120,
        calibrate_temperature: bool = True,
        sample_l2_norm: bool = True,
        random_state: int = 42,
    ) -> None:
        self.mode = mode
        self.anchor_lambda = anchor_lambda
        self.max_iter = max_iter
        self.calibrate_temperature = calibrate_temperature
        self.sample_l2_norm = sample_l2_norm
        self.random_state = random_state

    def _compute_group_distances(
        self,
        normed_groups: dict[str, np.ndarray],
        prototypes: dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> np.ndarray:
        """Compute weighted squared Euclidean distances of shape (N, C_cls)."""
        keys = self.group_names_
        n_samples = normed_groups[keys[0]].shape[0]
        n_classes = len(self.classes_)
        dists = np.zeros((n_samples, n_classes), dtype=np.float64)
        for m, k in enumerate(keys):
            x_m = normed_groups[k]
            p_m = prototypes[k]
            x2 = np.sum(x_m * x_m, axis=1, keepdims=True)
            p2 = np.sum(p_m * p_m, axis=1, keepdims=True).T
            sq = np.maximum(x2 + p2 - 2.0 * (x_m @ p_m.T), 0.0)
            dists += weights[m] * sq
        return dists

    def _fit_temperature(self, neg_dists: np.ndarray, y_idx: np.ndarray) -> float:
        """Fit positive softmax temperature T minimizing cross-entropy."""

        def _nll(log_t: float) -> float:
            temp = float(np.exp(log_t))
            logits = neg_dists / temp
            lse = logsumexp(logits, axis=1)
            chosen = logits[np.arange(len(y_idx)), y_idx]
            return float(np.mean(lse - chosen))

        res = minimize_scalar(_nll, bounds=(-6.0, 10.0), method="bounded")
        return float(np.exp(res.x))

    def fit(
        self, X: dict[str, np.ndarray] | np.ndarray, y: np.ndarray
    ) -> TopologicalPrototypeClassifier:
        grouped = X if isinstance(X, dict) else {"all": np.asarray(X, dtype=np.float64)}
        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = len(self.classes_)
        self.group_names_ = sorted(grouped.keys())
        n_groups = len(self.group_names_)

        normed, self.scales_ = _normalize_groups_fit(grouped, sample_l2_norm=self.sample_l2_norm)
        self.group_dims_ = {k: normed[k].shape[1] for k in self.group_names_}

        frechet_means: dict[str, np.ndarray] = {}
        for k in self.group_names_:
            means_k = np.zeros((n_classes, self.group_dims_[k]), dtype=np.float64)
            for c in range(n_classes):
                mask = y_idx == c
                means_k[c] = np.mean(normed[k][mask], axis=0)
            frechet_means[k] = means_k

        self.frechet_means_ = frechet_means
        self.weights_ = np.full(n_groups, 1.0 / n_groups, dtype=np.float64)
        self.prototypes_ = {k: v.copy() for k, v in frechet_means.items()}

        if self.mode == "tpmc_pp" and len(y_idx) >= n_classes:
            self._optimize_prototypes(normed, y_idx, frechet_means)
        elif self.mode not in ("tpmc", "tpmc_pp"):
            raise ValueError(f"Unknown TP-MC mode: {self.mode}")

        if self.calibrate_temperature and len(y_idx) >= 3 * n_classes:
            rng = np.random.default_rng(self.random_state)
            perm = rng.permutation(len(y_idx))
            n_cal_folds = min(3, int(np.min(np.bincount(y_idx))))
            if n_cal_folds >= 2:
                cal_logits = np.zeros((len(y_idx), n_classes), dtype=np.float64)
                folds = np.array_split(perm, n_cal_folds)
                for va_idx in folds:
                    tr_mask = np.ones(len(y_idx), dtype=bool)
                    tr_mask[va_idx] = False
                    fold_protos: dict[str, np.ndarray] = {}
                    for k in self.group_names_:
                        p_k = np.zeros((n_classes, self.group_dims_[k]), dtype=np.float64)
                        for c in range(n_classes):
                            c_mask = tr_mask & (y_idx == c)
                            p_k[c] = (
                                np.mean(normed[k][c_mask], axis=0)
                                if np.any(c_mask)
                                else self.prototypes_[k][c]
                            )
                        fold_protos[k] = p_k
                    va_grp = {k: normed[k][va_idx] for k in self.group_names_}
                    cal_logits[va_idx] = -self._compute_group_distances(
                        va_grp, fold_protos, self.weights_
                    )
                self.temperature_ = self._fit_temperature(cal_logits, y_idx)
            else:
                dists = self._compute_group_distances(normed, self.prototypes_, self.weights_)
                self.temperature_ = self._fit_temperature(-dists, y_idx)
        elif self.calibrate_temperature:
            dists = self._compute_group_distances(normed, self.prototypes_, self.weights_)
            self.temperature_ = self._fit_temperature(-dists, y_idx)
        else:
            self.temperature_ = 1.0
        return self

    def _optimize_prototypes(
        self,
        normed: dict[str, np.ndarray],
        y_idx: np.ndarray,
        frechet_means: dict[str, np.ndarray],
    ) -> None:
        """Refine prototypes and simplex channel weights via anchored cross-entropy."""
        keys = self.group_names_
        n_groups = len(keys)
        n_classes = len(self.classes_)
        n_samples = len(y_idx)

        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
        sample_w = (n_samples / (n_classes * np.maximum(counts, 1.0)))[y_idx]
        sample_w /= np.sum(sample_w)

        def _pack(proto_dict: dict[str, np.ndarray], alpha: np.ndarray) -> np.ndarray:
            parts = [proto_dict[k].ravel() for k in keys]
            parts.append(alpha)
            return np.concatenate(parts)

        def _unpack(theta: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
            proto_dict: dict[str, np.ndarray] = {}
            idx = 0
            for k in keys:
                d_k = self.group_dims_[k]
                size = n_classes * d_k
                proto_dict[k] = theta[idx : idx + size].reshape(n_classes, d_k)
                idx += size
            alpha = theta[idx : idx + n_groups]
            return proto_dict, alpha

        x_list = [np.ascontiguousarray(normed[k], dtype=np.float64) for k in keys]
        x2_list = [np.sum(x_m * x_m, axis=1, keepdims=True) for x_m in x_list]
        f_list = [np.ascontiguousarray(frechet_means[k], dtype=np.float64) for k in keys]

        def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            protos, alpha = _unpack(theta)
            weights = softmax(alpha)

            group_sq: list[np.ndarray] = []
            total_dists = np.zeros((n_samples, n_classes), dtype=np.float64)
            for m in range(n_groups):
                x_m = x_list[m]
                p_m = protos[keys[m]]
                p2 = np.sum(p_m * p_m, axis=1, keepdims=True).T
                sq = np.maximum(x2_list[m] + p2 - 2.0 * (x_m @ p_m.T), 0.0)
                group_sq.append(sq)
                total_dists += weights[m] * sq

            logits = -total_dists
            probs = softmax(logits, axis=1)
            lse = logsumexp(logits, axis=1)
            chosen = logits[np.arange(n_samples), y_idx]
            ce_loss = float(np.sum(sample_w * (lse - chosen)))

            anchor_loss = 0.0
            for m in range(n_groups):
                diff = protos[keys[m]] - f_list[m]
                anchor_loss += 0.5 * self.anchor_lambda * float(np.sum(diff * diff))

            d_logits = probs
            d_logits[np.arange(n_samples), y_idx] -= 1.0
            d_logits *= sample_w[:, None]
            d_dists = -d_logits

            grad_protos: dict[str, np.ndarray] = {}
            d_weights = np.zeros(n_groups, dtype=np.float64)
            sum_d_ic = np.sum(d_dists, axis=0)[:, None]
            for m in range(n_groups):
                k = keys[m]
                p_m = protos[k]
                d_weights[m] = float(np.sum(d_dists * group_sq[m]))
                weighted_x = d_dists.T @ x_list[m]
                g_p = 2.0 * weights[m] * (sum_d_ic * p_m - weighted_x)
                g_p += self.anchor_lambda * (p_m - f_list[m])
                grad_protos[k] = g_p

            dot_dw = float(np.dot(weights, d_weights))
            grad_alpha = weights * (d_weights - dot_dw)
            return ce_loss + anchor_loss, _pack(grad_protos, grad_alpha)

        theta0 = _pack(frechet_means, np.zeros(n_groups, dtype=np.float64))
        res = minimize(
            _loss_and_grad,
            theta0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-4, "gtol": 1e-3, "maxcor": 5},
        )
        opt_protos, opt_alpha = _unpack(res.x)
        self.prototypes_ = opt_protos
        self.weights_ = softmax(opt_alpha)

    def predict_proba(self, X: dict[str, np.ndarray] | np.ndarray) -> np.ndarray:
        grouped = X if isinstance(X, dict) else {"all": np.asarray(X, dtype=np.float64)}
        normed = _normalize_groups_transform(
            grouped, self.scales_, sample_l2_norm=self.sample_l2_norm
        )
        dists = self._compute_group_distances(normed, self.prototypes_, self.weights_)
        return softmax(-dists / self.temperature_, axis=1)

    def predict(self, X: dict[str, np.ndarray] | np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    @property
    def n_parameters(self) -> int:
        total_dim = sum(self.group_dims_.values())
        return len(self.classes_) * total_dim + len(self.group_names_)

    def memory_bytes(self) -> int:
        return self.n_parameters * 8


def sliced_wasserstein_distance_pair(
    d1: np.ndarray,
    d2: np.ndarray,
    directions: np.ndarray,
) -> float:
    """Exact 1D Sliced Wasserstein-1 distance between two persistence diagrams."""
    v1 = np.isfinite(d1[:, 0]) & np.isfinite(d1[:, 1]) if d1.size else np.zeros(0, dtype=bool)
    v2 = np.isfinite(d2[:, 0]) & np.isfinite(d2[:, 1]) if d2.size else np.zeros(0, dtype=bool)
    p1 = d1[v1] if np.any(v1) else np.empty((0, 2), dtype=np.float64)
    p2 = d2[v2] if np.any(v2) else np.empty((0, 2), dtype=np.float64)

    if len(p1) == 0 and len(p2) == 0:
        return 0.0

    mid1 = 0.5 * (p1[:, 0] + p1[:, 1])
    diag1 = np.column_stack([mid1, mid1]) if len(p1) else np.empty((0, 2), dtype=np.float64)
    mid2 = 0.5 * (p2[:, 0] + p2[:, 1])
    diag2 = np.column_stack([mid2, mid2]) if len(p2) else np.empty((0, 2), dtype=np.float64)

    aug1 = np.vstack([p1, diag2])
    aug2 = np.vstack([p2, diag1])

    proj1 = np.sort(directions @ aug1.T, axis=1)
    proj2 = np.sort(directions @ aug2.T, axis=1)
    return float(np.mean(np.sum(np.abs(proj1 - proj2), axis=1)))


class SlicedWassersteinKernelSVM(BaseEstimator, ClassifierMixin):
    """Positive-definite Sliced Wasserstein Kernel SVM directly on Persistence Diagrams."""

    def __init__(
        self,
        n_slices: int = 32,
        gamma: float | str = 0.1,
        C: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.n_slices = n_slices
        self.gamma = gamma
        self.C = C
        self.random_state = random_state

    def _make_directions(self) -> np.ndarray:
        angles = np.linspace(-0.5 * np.pi, 0.5 * np.pi, num=self.n_slices, endpoint=False)
        return np.column_stack([np.cos(angles), np.sin(angles)])

    def _compute_distance_matrix(
        self,
        diagrams_a: list[dict[str, dict[int, np.ndarray]]],
        diagrams_b: list[dict[str, dict[int, np.ndarray]]],
        symmetric: bool = False,
    ) -> np.ndarray:
        n_a = len(diagrams_a)
        n_b = len(diagrams_b)
        dist_mat = np.zeros((n_a, n_b), dtype=np.float64)
        dirs = self.directions_
        keys = self.channel_keys_
        dims = self.homology_dims_

        def _calc_row(i: int) -> tuple[int, np.ndarray]:
            row = np.zeros(n_b, dtype=np.float64)
            j_start = i + 1 if symmetric else 0
            for j in range(j_start, n_b):
                tot = 0.0
                for ch in keys:
                    for dim in dims:
                        tot += sliced_wasserstein_distance_pair(
                            diagrams_a[i][ch][dim],
                            diagrams_b[j][ch][dim],
                            dirs,
                        )
                row[j] = tot
            return i, row

        results = Parallel(n_jobs=-1, prefer="threads")(
            delayed(_calc_row)(i) for i in range(n_a)
        )
        for i, row in results:
            dist_mat[i] = row
        if symmetric:
            dist_mat = dist_mat + dist_mat.T
        return dist_mat

    def fit(
        self,
        diagrams: list[dict[str, dict[int, np.ndarray]]],
        y: np.ndarray,
    ) -> SlicedWassersteinKernelSVM:
        self.directions_ = self._make_directions()
        self.train_diagrams_ = diagrams
        self.channel_keys_ = sorted(diagrams[0].keys())
        self.homology_dims_ = sorted(diagrams[0][self.channel_keys_[0]].keys())

        dists = self._compute_distance_matrix(diagrams, diagrams, symmetric=True)
        if self.gamma == "auto":
            med = float(np.median(dists[dists > 0])) if np.any(dists > 0) else 1.0
            self.gamma_eff_ = 1.0 / max(med, 1e-6)
        else:
            self.gamma_eff_ = float(self.gamma)

        gram = np.exp(-self.gamma_eff_ * dists)
        self.svc_ = SVC(
            kernel="precomputed",
            C=self.C,
            probability=True,
            class_weight="balanced",
            random_state=self.random_state,
        )
        self.svc_.fit(gram, y)
        self.classes_ = self.svc_.classes_
        return self

    def predict_proba(self, diagrams: list[dict[str, dict[int, np.ndarray]]]) -> np.ndarray:
        dists = self._compute_distance_matrix(diagrams, self.train_diagrams_, symmetric=False)
        gram = np.exp(-self.gamma_eff_ * dists)
        return self.svc_.predict_proba(gram)

    def predict(self, diagrams: list[dict[str, dict[int, np.ndarray]]]) -> np.ndarray:
        probs = self.predict_proba(diagrams)
        return self.classes_[np.argmax(probs, axis=1)]


class _CompactMLPNet(nn.Module):
    """2-layer sparse MLP strictly capped under 50K trainable parameters."""

    def __init__(self, in_dim: int, hidden_dim: int, n_classes: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SparseTopologicalMLP(BaseEstimator, ClassifierMixin):
    """L1-regularized compact 2-layer MLP (<50K parameters) on persistence vectors."""

    def __init__(
        self,
        hidden_dim: int = 64,
        proj_dim: int = 512,
        max_params: int = 50_000,
        dropout: float = 0.3,
        l1_lambda: float = 1e-4,
        feature_noise_std: float = 0.15,
        lr: float = 1e-3,
        epochs: int = 100,
        batch_size: int = 64,
        sample_l2_norm: bool = True,
        random_state: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.proj_dim = proj_dim
        self.max_params = max_params
        self.dropout = dropout
        self.l1_lambda = l1_lambda
        self.feature_noise_std = feature_noise_std
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.sample_l2_norm = sample_l2_norm
        self.random_state = random_state

    def _resolve_hidden_dim(self, in_dim: int, n_classes: int) -> int:
        denom = in_dim + 3 + n_classes
        max_h = max(4, (self.max_params - n_classes - 1) // denom)
        return min(self.hidden_dim, max_h)

    def _apply_jl_projection(self, x_flat: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            if x_flat.shape[1] > self.proj_dim:
                rng = np.random.default_rng(self.random_state)
                raw = rng.normal(
                    0.0, 1.0 / np.sqrt(self.proj_dim), size=(x_flat.shape[1], self.proj_dim)
                )
                self.jl_matrix_: np.ndarray | None = raw.astype(np.float64)
            else:
                self.jl_matrix_ = None
        if self.jl_matrix_ is None:
            return x_flat
        return x_flat @ self.jl_matrix_

    def fit(self, X: dict[str, np.ndarray] | np.ndarray, y: np.ndarray) -> SparseTopologicalMLP:
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        grouped = X if isinstance(X, dict) else {"all": np.asarray(X, dtype=np.float64)}
        normed, self.scales_ = _normalize_groups_fit(grouped, sample_l2_norm=self.sample_l2_norm)
        x_flat, _ = flatten_grouped_features(normed)
        x_flat = self._apply_jl_projection(x_flat, fit=True)
        self.group_names_ = sorted(grouped.keys())

        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = len(self.classes_)

        in_dim = x_flat.shape[1]
        h_dim = self._resolve_hidden_dim(in_dim, n_classes)
        self.model_ = _CompactMLPNet(in_dim, h_dim, n_classes, self.dropout)
        if self.n_parameters >= self.max_params:
            raise ValueError(
                f"MLP parameter count {self.n_parameters} exceeds budget {self.max_params}"
            )

        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float32)
        cls_w = torch.tensor(
            len(y_idx) / (n_classes * np.maximum(counts, 1.0)), dtype=torch.float32
        )
        criterion = nn.CrossEntropyLoss(weight=cls_w)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)

        x_t = torch.tensor(x_flat, dtype=torch.float32)
        y_t = torch.tensor(y_idx, dtype=torch.long)
        dataset = torch.utils.data.TensorDataset(x_t, y_t)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=min(self.batch_size, len(y_idx)), shuffle=True
        )

        self.model_.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                if self.feature_noise_std > 0.0:
                    xb = xb + self.feature_noise_std * torch.randn_like(xb)
                optimizer.zero_grad()
                logits = self.model_(xb)
                loss = criterion(logits, yb)
                l1_pen = sum(p.abs().sum() for p in self.model_.parameters())
                (loss + self.l1_lambda * l1_pen).backward()
                optimizer.step()

        self.model_.eval()
        return self

    def predict_proba(self, X: dict[str, np.ndarray] | np.ndarray) -> np.ndarray:
        grouped = X if isinstance(X, dict) else {"all": np.asarray(X, dtype=np.float64)}
        normed = _normalize_groups_transform(
            grouped, self.scales_, sample_l2_norm=self.sample_l2_norm
        )
        x_flat, _ = flatten_grouped_features(normed)
        x_flat = self._apply_jl_projection(x_flat, fit=False)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.tensor(x_flat, dtype=torch.float32)).numpy()
        return softmax(logits, axis=1)

    def predict(self, X: dict[str, np.ndarray] | np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model_.parameters() if p.requires_grad)
