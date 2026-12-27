"""Regression conformal prediction: Split, Mondrian-Family, and Locally-Scaled OOF."""

from __future__ import annotations

import numpy as np


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(scores)
    n = len(s)
    k = int(np.ceil((1.0 - alpha) * (n + 1))) - 1
    k = max(0, min(n - 1, k))
    return float(s[k])


class SplitConformalReg:
    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.q_: float = 0.0

    def fit(self, y_cal: np.ndarray, y_pred_cal: np.ndarray) -> "SplitConformalReg":
        self.q_ = finite_sample_quantile(np.abs(y_cal - y_pred_cal), self.alpha)
        return self

    def interval(self, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hw = np.full(len(y_pred), self.q_, dtype=np.float64)
        return np.clip(y_pred - hw, 0.0, None), y_pred + hw, hw


class MondrianFamilyConformalReg:
    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.q_global_: float = 0.0
        self.q_by_family_: dict[str, float] = {}

    def fit(self, y_cal: np.ndarray, y_pred_cal: np.ndarray, fam_cal: np.ndarray) -> "MondrianFamilyConformalReg":
        res = np.abs(y_cal - y_pred_cal)
        self.q_global_ = finite_sample_quantile(res, self.alpha)
        self.q_by_family_ = {}
        for fam in sorted(set(str(f) for f in fam_cal)):
            m = fam_cal == fam
            self.q_by_family_[fam] = finite_sample_quantile(res[m], self.alpha)
        return self

    def interval(self, y_pred: np.ndarray, fam: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hw = np.array([self.q_by_family_.get(str(f), self.q_global_) for f in fam], dtype=np.float64)
        return np.clip(y_pred - hw, 0.0, None), y_pred + hw, hw


class LocallyScaledConformalReg:
    def __init__(self, alpha: float = 0.10, floor_k: float = 2.0) -> None:
        self.alpha = alpha
        self.floor_k = floor_k
        self.q_norm_: float = 1.0

    def fit(self, y_cal: np.ndarray, y_pred_cal: np.ndarray, sigma_cal: np.ndarray) -> "LocallyScaledConformalReg":
        scale = np.maximum(sigma_cal, self.floor_k)
        norm_res = np.abs(y_cal - y_pred_cal) / scale
        self.q_norm_ = finite_sample_quantile(norm_res, self.alpha)
        return self

    def interval(self, y_pred: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hw = self.q_norm_ * np.maximum(sigma, self.floor_k)
        return np.clip(y_pred - hw, 0.0, None), y_pred + hw, hw
