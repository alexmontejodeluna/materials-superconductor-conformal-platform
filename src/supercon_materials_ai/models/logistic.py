"""Damped pure-NumPy L2 IRLS Logistic Regression and Platt calibration."""

from __future__ import annotations

import numpy as np

from supercon_materials_ai.models.preprocessing import StandardScaler


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def binary_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            m = (probs >= lo) & (probs <= hi)
        else:
            m = (probs >= lo) & (probs < hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(float(probs[m].mean()) - float(y_true[m].mean()))
    return float(ece)


def binary_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((y_true - probs) ** 2))


def roc_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    yt = y_true[order]
    tp = np.cumsum(yt == 1)
    fp = np.cumsum(yt == 0)
    P = float(tp[-1])
    N = float(fp[-1])
    if P == 0.0 or N == 0.0:
        return 0.5
    tpr = np.concatenate(([0.0], tp / P))
    fpr = np.concatenate(([0.0], fp / N))
    return float(np.trapezoid(tpr, fpr))


def pr_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    yt = y_true[order]
    tp = np.cumsum(yt == 1)
    P = float(yt.sum())
    if P == 0.0:
        return 0.0
    prec = tp / np.arange(1, len(yt) + 1)
    rec = tp / P
    return float(np.trapezoid(prec, rec))


class IRLSLogistic:
    def __init__(self, lam: float = 20.0, max_iter: int = 25, damping: float = 0.7) -> None:
        self.lam = lam
        self.max_iter = max_iter
        self.damping = damping
        self.scaler = StandardScaler()
        self.weights_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "IRLSLogistic":
        Z = np.column_stack([np.ones(len(X)), self.scaler.fit_transform(X)])
        w = np.zeros(Z.shape[1], dtype=np.float64)
        reg = np.eye(Z.shape[1]) * self.lam
        reg[0, 0] = 0.0
        for _ in range(self.max_iter):
            p = sigmoid(Z @ w)
            W = np.clip(p * (1.0 - p), 1e-6, None)
            H = (Z * W[:, None]).T @ Z + reg
            g = Z.T @ (p - y) + reg @ w
            step = np.linalg.solve(H, g)
            w -= self.damping * step
            if float(np.max(np.abs(step))) < 1e-5:
                break
        self.weights_ = w
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.weights_ is not None
        Z = np.column_stack([np.ones(len(X)), self.scaler.transform(X)])
        return sigmoid(Z @ self.weights_)


class PlattCalibrator:
    def __init__(self, lam: float = 0.1) -> None:
        self.lam = lam
        self.a_: float = 1.0
        self.b_: float = 0.0

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "PlattCalibrator":
        z = logit(probs_cal)
        A = np.column_stack([np.ones(len(z)), z])
        theta = np.array([0.0, 1.0], dtype=np.float64)
        reg = np.diag([0.0, self.lam])
        for _ in range(30):
            p = sigmoid(A @ theta)
            W = np.clip(p * (1.0 - p), 1e-6, None)
            H = (A * W[:, None]).T @ A + reg
            g = A.T @ (p - y_cal) + reg @ (theta - np.array([0.0, 1.0]))
            step = np.linalg.solve(H, g)
            theta -= 0.7 * step
            if float(np.max(np.abs(step))) < 1e-6:
                break
        self.b_ = float(theta[0])
        self.a_ = float(max(theta[1], 0.05))
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return sigmoid(self.a_ * logit(probs) + self.b_)
