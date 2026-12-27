"""L2-regularized pure-NumPy Ridge regressor."""

from __future__ import annotations

import numpy as np

from supercon_materials_ai.models.preprocessing import StandardScaler


class RidgeRegressor:
    def __init__(self, lam: float = 15.0) -> None:
        self.lam = lam
        self.scaler = StandardScaler()
        self.intercept_: float = 0.0
        self.coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegressor":
        Z = self.scaler.fit_transform(X)
        self.intercept_ = float(y.mean())
        p = Z.shape[1]
        A = Z.T @ Z + self.lam * np.eye(p)
        b = Z.T @ (y - self.intercept_)
        self.coef_ = np.linalg.solve(A, b)
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return self.intercept_ + self.scaler.transform(X) @ self.coef_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.predict_raw(X), 0.0, None)
