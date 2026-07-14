"""
engine.py
=========
A small, dependency-light statistics & machine-learning engine built on
raw NumPy. No scikit-learn, no pandas required for the math itself -
everything here is vectorized NumPy to demonstrate array-programming
fundamentals: broadcasting, linear algebra, and vectorized iteration.

This module is intentionally framework-agnostic so it can be unit
tested (see tests/test_engine.py) completely independently of Django,
and reused from a CLI, a notebook, or a web view.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


class EngineError(ValueError):
    """Raised when the engine is given malformed or insufficient data."""


@dataclass
class RegressionResult:
    slope: float
    intercept: float
    r_squared: float
    predictions: np.ndarray = field(repr=False)
    residuals: np.ndarray = field(repr=False)

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return self.slope * x + self.intercept


@dataclass
class KMeansResult:
    centroids: np.ndarray
    labels: np.ndarray
    inertia: float
    n_iter: int


class StatsEngine:
    """
    Wraps a 2D numeric dataset (rows = observations, columns = features)
    and exposes vectorized statistical and ML operations.

    Parameters
    ----------
    data : array-like, shape (n_samples, n_features)
    columns : list[str], optional column names, defaults to c0, c1, ...
    """

    def __init__(self, data, columns: list[str] | None = None):
        arr = np.asarray(data, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise EngineError("data must be 1D or 2D")
        if arr.size == 0:
            raise EngineError("data must not be empty")

        self.data = arr
        self.n_samples, self.n_features = arr.shape
        self.columns = columns or [f"c{i}" for i in range(self.n_features)]
        if len(self.columns) != self.n_features:
            raise EngineError("columns length must match number of features")

    # ------------------------------------------------------------------
    # Descriptive statistics
    # ------------------------------------------------------------------
    def describe(self) -> dict:
        """
        Column-wise descriptive statistics, fully vectorized (no python
        loops over rows/columns for the numeric reductions).
        """
        d = self.data
        q25, q50, q75 = np.percentile(d, [25, 50, 75], axis=0)
        stats = {
            "count": self.n_samples,
            "mean": d.mean(axis=0),
            "std": d.std(axis=0, ddof=1) if self.n_samples > 1 else np.zeros(self.n_features),
            "min": d.min(axis=0),
            "q25": q25,
            "median": q50,
            "q75": q75,
            "max": d.max(axis=0),
        }
        return {
            col: {k: (v if k == "count" else float(v[i])) for k, v in stats.items()}
            for i, col in enumerate(self.columns)
        }

    def correlation_matrix(self) -> np.ndarray:
        """Pearson correlation matrix via np.corrcoef (rowvar=False)."""
        if self.n_samples < 2:
            raise EngineError("need at least 2 samples for correlation")
        return np.corrcoef(self.data, rowvar=False)

    def zscores(self) -> np.ndarray:
        """Standardize every column to zero mean / unit variance."""
        mean = self.data.mean(axis=0)
        std = self.data.std(axis=0, ddof=0)
        std_safe = np.where(std == 0, 1.0, std)
        return (self.data - mean) / std_safe

    def detect_outliers(self, threshold: float = 3.0) -> np.ndarray:
        """
        Boolean mask (n_samples, n_features) flagging entries whose
        |z-score| exceeds `threshold`. Pure broadcasting, no loops.
        """
        return np.abs(self.zscores()) > threshold

    def moving_average(self, column: int | str, window: int) -> np.ndarray:
        """Vectorized simple moving average via cumulative sums."""
        idx = self._col_index(column)
        series = self.data[:, idx]
        if window < 1 or window > len(series):
            raise EngineError("window must be between 1 and n_samples")
        cumsum = np.cumsum(np.insert(series, 0, 0))
        return (cumsum[window:] - cumsum[:-window]) / window

    # ------------------------------------------------------------------
    # Linear regression (closed-form normal equation, no gradient descent)
    # ------------------------------------------------------------------
    def linear_regression(self, x_column, y_column) -> RegressionResult:
        xi, yi = self._col_index(x_column), self._col_index(y_column)
        x, y = self.data[:, xi], self.data[:, yi]

        design = np.column_stack([x, np.ones_like(x)])
        # Normal equation: theta = (XtX)^-1 Xt y, solved via least squares
        # for numerical stability instead of explicit matrix inversion.
        theta, *_ = np.linalg.lstsq(design, y, rcond=None)
        slope, intercept = theta

        predictions = design @ theta
        residuals = y - predictions
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        return RegressionResult(
            slope=float(slope),
            intercept=float(intercept),
            r_squared=r_squared,
            predictions=predictions,
            residuals=residuals,
        )

    # ------------------------------------------------------------------
    # K-means clustering, implemented from scratch (no sklearn)
    # ------------------------------------------------------------------
    def kmeans(self, k: int, max_iter: int = 100, tol: float = 1e-4, seed: int | None = 42) -> KMeansResult:
        if k < 1 or k > self.n_samples:
            raise EngineError("k must be between 1 and n_samples")

        rng = np.random.default_rng(seed)
        # k-means++ style seeding for better convergence
        centroids = self._kmeans_plus_plus_init(k, rng)

        labels = np.zeros(self.n_samples, dtype=int)
        for iteration in range(1, max_iter + 1):
            # (n_samples, k) matrix of squared distances via broadcasting
            dists = np.sum((self.data[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1)

            new_centroids = np.array([
                self.data[new_labels == j].mean(axis=0) if np.any(new_labels == j) else centroids[j]
                for j in range(k)
            ])

            shift = np.linalg.norm(new_centroids - centroids)
            centroids, labels = new_centroids, new_labels
            if shift < tol:
                break

        dists = np.sum((self.data - centroids[labels]) ** 2, axis=1)
        inertia = float(np.sum(dists))
        return KMeansResult(centroids=centroids, labels=labels, inertia=inertia, n_iter=iteration)

    def _kmeans_plus_plus_init(self, k: int, rng: np.random.Generator) -> np.ndarray:
        centroids = [self.data[rng.integers(self.n_samples)]]
        for _ in range(1, k):
            dist_sq = np.min(
                [np.sum((self.data - c) ** 2, axis=1) for c in centroids], axis=0
            )
            probs = dist_sq / dist_sq.sum() if dist_sq.sum() > 0 else None
            next_idx = rng.choice(self.n_samples, p=probs)
            centroids.append(self.data[next_idx])
        return np.array(centroids)

    # ------------------------------------------------------------------
    def _col_index(self, column) -> int:
        if isinstance(column, str):
            if column not in self.columns:
                raise EngineError(f"unknown column '{column}'")
            return self.columns.index(column)
        if isinstance(column, int):
            if not (0 <= column < self.n_features):
                raise EngineError("column index out of range")
            return column
        raise EngineError("column must be a str name or int index")
