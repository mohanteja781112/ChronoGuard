"""Rolling-window out-of-time probability calibration (Platt, Temperature, Isotonic).

Maintains a strictly causal buffer of matured out-of-time predictions `(p_raw, y_true)`
and fits a lightweight calibrator on the most recent `rolling_window_size` matured commits
so predicted probabilities adapt cleanly to temporal prior drift without future leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def logit_transform(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Numerically safe logit transform log(p / (1 - p))."""
    p_clip = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


def sigmoid_transform(z: np.ndarray) -> np.ndarray:
    """Numerically safe logistic sigmoid."""
    z_clip = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


@dataclass
class RollingCalibrator:
    """Online rolling-window probability calibrator for chronological streams."""

    method: Literal["platt", "temperature", "isotonic", "none"] = "platt"
    rolling_window_size: int = 1200
    min_labeled_samples: int = 150
    min_positive_samples: int = 10
    _is_fitted: bool = field(default=False, init=False)
    _platt_model: LogisticRegression | None = field(default=None, init=False)
    _iso_model: IsotonicRegression | None = field(default=None, init=False)
    _temp_scale: float = field(default=1.0, init=False)
    _temp_bias: float = field(default=0.0, init=False)

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "RollingCalibrator":
        """Fit calibrator on the most recent `rolling_window_size` verified pairs."""
        self._is_fitted = False
        if self.method == "none":
            return self

        p = np.asarray(raw_probs, dtype=np.float64).ravel()
        y = np.asarray(y_true, dtype=int).ravel()
        if len(p) != len(y):
            raise ValueError("raw_probs and y_true must have identical length.")

        if len(p) > self.rolling_window_size:
            p = p[-self.rolling_window_size :]
            y = y[-self.rolling_window_size :]

        n_pos = int(y.sum())
        n_neg = int(len(y) - n_pos)
        if len(y) < self.min_labeled_samples or n_pos < self.min_positive_samples or n_neg < self.min_positive_samples:
            return self

        logits = logit_transform(p)

        if self.method == "platt":
            # Mildly regularized 1D logistic regression on logits (Platt scaling)
            lr = LogisticRegression(C=2.0, solver="lbfgs", max_iter=300)
            lr.fit(logits.reshape(-1, 1), y)
            # Guard against degenerate negative slope (must preserve ranking direction)
            if float(lr.coef_[0, 0]) <= 0.05:
                return self
            self._platt_model = lr
            self._is_fitted = True
            return self

        if self.method == "temperature":
            # Optimize NLL with positive inverse temperature a > 0 and shift b
            def _nll(params: np.ndarray) -> float:
                log_a, b = float(params[0]), float(params[1])
                a = np.exp(np.clip(log_a, -2.0, 2.0))
                z = a * logits + b
                q = sigmoid_transform(z)
                nll = -np.mean(y * np.log(np.clip(q, 1e-7, 1.0)) + (1 - y) * np.log(np.clip(1.0 - q, 1e-7, 1.0)))
                # Small quadratic prior toward identity (a=1, b=0) to prevent overfitting on small windows
                reg = 1e-3 * (log_a**2 + 0.25 * b**2)
                return float(nll + reg)

            res = minimize(_nll, x0=np.array([0.0, 0.0]), method="BFGS")
            if res.success:
                self._temp_scale = float(np.exp(np.clip(res.x[0], -2.0, 2.0)))
                self._temp_bias = float(res.x[1])
                self._is_fitted = True
            return self

        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            iso.fit(p, y)
            self._iso_model = iso
            self._is_fitted = True
            return self

        raise ValueError(f"Unsupported calibration method: {self.method}")

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        """Apply fitted calibration map to raw probabilities (identity fallback if unfitted)."""
        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if not self._is_fitted or self.method == "none":
            return p

        if self.method == "platt" and self._platt_model is not None:
            logits = logit_transform(p).reshape(-1, 1)
            return np.clip(self._platt_model.predict_proba(logits)[:, 1], 1e-6, 1.0 - 1e-6)

        if self.method == "temperature":
            logits = logit_transform(p)
            return np.clip(sigmoid_transform(self._temp_scale * logits + self._temp_bias), 1e-6, 1.0 - 1e-6)

        if self.method == "isotonic" and self._iso_model is not None:
            return np.clip(self._iso_model.transform(p), 1e-6, 1.0 - 1e-6)

        return p
