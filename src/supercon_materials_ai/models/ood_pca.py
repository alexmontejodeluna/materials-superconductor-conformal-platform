"""SVD PCA + Mahalanobis/SPE OOD detector for unseen chemical families."""

from __future__ import annotations

import numpy as np

from supercon_materials_ai.models.preprocessing import StandardScaler


class PCAMahalanobisOOD:
    def __init__(self, n_components: int = 16) -> None:
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.V_: np.ndarray | None = None
        self.var_: np.ndarray | None = None
        self.thr95_: float = 0.0

    def fit(self, X: np.ndarray) -> "PCAMahalanobisOOD":
        Z = self.scaler.fit_transform(X)
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        k = min(self.n_components, Vt.shape[0])
        self.V_ = Vt[:k].T
        self.var_ = (S[:k] ** 2) / max(len(Z) - 1, 1)
        train_scores = self.score(X)
        self.thr95_ = float(np.percentile(train_scores, 95.0))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.V_ is not None and self.var_ is not None
        Z = self.scaler.transform(X)
        proj = Z @ self.V_
        recon = proj @ self.V_.T
        spe = np.sum((Z - recon) ** 2, axis=1)
        t2 = np.sum((proj ** 2) / (self.var_ + 1e-6), axis=1)
        return np.log1p(t2 + spe)
