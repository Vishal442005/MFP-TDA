"""Classical vision & pure single-filtration / WECT TDA baselines."""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog, local_binary_pattern
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from mfptda.filtrations import compute_directional_filtrations, compute_soft_support, to_luminance
from mfptda.persistence import compute_cubical_diagrams
from mfptda.vectorize import VectorizationConfig, angular_dft_pool, vectorize_diagram


def _hog_single(img: np.ndarray) -> np.ndarray:
    lum = to_luminance(img)
    return hog(
        lum,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True,
    )


class HOGRBFSVM(BaseEstimator, ClassifierMixin):
    """Histogram of Oriented Gradients + StandardScaler + RBF-SVM baseline."""

    def __init__(self, C: float = 1.0, n_jobs: int = -1, random_state: int = 42) -> None:
        self.C = C
        self.n_jobs = n_jobs
        self.random_state = random_state

    def featurize(self, images: np.ndarray) -> np.ndarray:
        feats = Parallel(n_jobs=self.n_jobs)(delayed(_hog_single)(img) for img in images)
        return np.vstack(feats)

    def fit_features(self, X: np.ndarray, y: np.ndarray) -> HOGRBFSVM:
        self.scaler_ = StandardScaler().fit(X)
        self.clf_ = SVC(
            kernel="rbf",
            C=self.C,
            probability=True,
            class_weight="balanced",
            random_state=self.random_state,
        ).fit(self.scaler_.transform(X), y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba_features(self, X: np.ndarray) -> np.ndarray:
        return self.clf_.predict_proba(self.scaler_.transform(X))

    def fit(self, images: np.ndarray, y: np.ndarray) -> HOGRBFSVM:
        return self.fit_features(self.featurize(images), y)

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self.predict_proba_features(self.featurize(images))

    def predict(self, images: np.ndarray) -> np.ndarray:
        return self.clf_.predict(self.scaler_.transform(self.featurize(images)))

    @property
    def n_parameters(self) -> int:
        return int(self.clf_.support_vectors_.size)


def _lbp_single(img: np.ndarray, n_points: int = 16, radius: float = 2.0) -> np.ndarray:
    lum = (to_luminance(img) * 255.0).astype(np.uint8)
    lbp = local_binary_pattern(lum, P=n_points, R=radius, method="uniform")
    n_bins = n_points + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    return hist.astype(np.float64)


class LBPRandomForest(BaseEstimator, ClassifierMixin):
    """Local Binary Patterns + Balanced Random Forest texture baseline."""

    def __init__(self, n_estimators: int = 200, n_jobs: int = -1, random_state: int = 42) -> None:
        self.n_estimators = n_estimators
        self.n_jobs = n_jobs
        self.random_state = random_state

    def featurize(self, images: np.ndarray) -> np.ndarray:
        feats = Parallel(n_jobs=self.n_jobs)(delayed(_lbp_single)(img) for img in images)
        return np.vstack(feats)

    def fit_features(self, X: np.ndarray, y: np.ndarray) -> LBPRandomForest:
        self.clf_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            class_weight="balanced",
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        ).fit(X, y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba_features(self, X: np.ndarray) -> np.ndarray:
        return self.clf_.predict_proba(X)

    def fit(self, images: np.ndarray, y: np.ndarray) -> LBPRandomForest:
        return self.fit_features(self.featurize(images), y)

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self.predict_proba_features(self.featurize(images))

    def predict(self, images: np.ndarray) -> np.ndarray:
        return self.clf_.predict(self.featurize(images))

    @property
    def n_parameters(self) -> int:
        return int(sum(est.tree_.node_count for est in self.clf_.estimators_))


def _single_tda_feature(img: np.ndarray, vec_cfg: VectorizationConfig) -> np.ndarray:
    lum = to_luminance(img)
    diags = compute_cubical_diagrams(lum, channel_name="int_sub", homology_dims=(0, 1))
    return np.concatenate(
        [
            vectorize_diagram(diags[0], "int_sub", vec_cfg),
            vectorize_diagram(diags[1], "int_sub", vec_cfg),
        ]
    )


class SingleFiltrationTDA(BaseEstimator, ClassifierMixin):
    """Standard Single-Intensity Cubical TDA baseline (essential Ablation 1 reference)."""

    def __init__(
        self,
        mode: str = "landscape",
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.mode = mode
        self.n_jobs = n_jobs
        self.random_state = random_state

    def featurize(self, images: np.ndarray) -> np.ndarray:
        vcfg = VectorizationConfig(mode=self.mode)
        feats = Parallel(n_jobs=self.n_jobs)(
            delayed(_single_tda_feature)(img, vcfg) for img in images
        )
        return np.vstack(feats)

    def fit_features(self, X: np.ndarray, y: np.ndarray) -> SingleFiltrationTDA:
        self.scaler_ = StandardScaler().fit(X)
        self.clf_ = LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=self.random_state
        ).fit(self.scaler_.transform(X), y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba_features(self, X: np.ndarray) -> np.ndarray:
        return self.clf_.predict_proba(self.scaler_.transform(X))

    def fit(self, images: np.ndarray, y: np.ndarray) -> SingleFiltrationTDA:
        return self.fit_features(self.featurize(images), y)

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self.predict_proba_features(self.featurize(images))

    def predict(self, images: np.ndarray) -> np.ndarray:
        return self.clf_.predict(self.scaler_.transform(self.featurize(images)))

    @property
    def n_parameters(self) -> int:
        return int(self.clf_.coef_.size + self.clf_.intercept_.size)


def _wect_single(img: np.ndarray, n_angles: int = 16, n_steps: int = 32) -> np.ndarray:
    """Weighted Euler Characteristic Transform over 2D cubical grid (Cisewski-Kehe et al., 2023)."""
    lum = to_luminance(img)
    weights = compute_soft_support(lum, threshold_mode="otsu", beta=12.0) * lum
    dir_fields, _ = compute_directional_filtrations(img, n_angles=n_angles)
    t_grid = np.linspace(-1.42, 1.42, num=n_steps, dtype=np.float64)

    curves = np.zeros((n_angles, n_steps), dtype=np.float64)
    for k in range(n_angles):
        h_field = dir_fields[k]
        for ti, t in enumerate(t_grid):
            active = h_field <= t
            if not np.any(active):
                continue
            v_w = float(np.sum(weights[active]))
            eh_w = float(
                np.sum(np.minimum(weights[:, :-1], weights[:, 1:])[active[:, :-1] & active[:, 1:]])
            )
            ev_w = float(
                np.sum(np.minimum(weights[:-1, :], weights[1:, :])[active[:-1, :] & active[1:, :]])
            )
            f_w = float(
                np.sum(
                    np.minimum(
                        np.minimum(weights[:-1, :-1], weights[:-1, 1:]),
                        np.minimum(weights[1:, :-1], weights[1:, 1:]),
                    )[active[:-1, :-1] & active[:-1, 1:] & active[1:, :-1] & active[1:, 1:]]
                )
            )
            curves[k, ti] = v_w - eh_w - ev_w + f_w
    return angular_dft_pool(curves)


class WECTClassifier(BaseEstimator, ClassifierMixin):
    """Weighted Euler Characteristic Transform + Calibrated Linear Classifier."""

    def __init__(
        self, n_angles: int = 16, n_steps: int = 32, n_jobs: int = -1, random_state: int = 42
    ) -> None:
        self.n_angles = n_angles
        self.n_steps = n_steps
        self.n_jobs = n_jobs
        self.random_state = random_state

    def featurize(self, images: np.ndarray) -> np.ndarray:
        feats = Parallel(n_jobs=self.n_jobs)(
            delayed(_wect_single)(img, self.n_angles, self.n_steps) for img in images
        )
        return np.vstack(feats)

    def fit_features(self, X: np.ndarray, y: np.ndarray) -> WECTClassifier:
        self.scaler_ = StandardScaler().fit(X)
        self.clf_ = LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=self.random_state
        ).fit(self.scaler_.transform(X), y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba_features(self, X: np.ndarray) -> np.ndarray:
        return self.clf_.predict_proba(self.scaler_.transform(X))

    def fit(self, images: np.ndarray, y: np.ndarray) -> WECTClassifier:
        return self.fit_features(self.featurize(images), y)

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self.predict_proba_features(self.featurize(images))

    def predict(self, images: np.ndarray) -> np.ndarray:
        return self.clf_.predict(self.scaler_.transform(self.featurize(images)))

    @property
    def n_parameters(self) -> int:
        return int(self.clf_.coef_.size + self.clf_.intercept_.size)
