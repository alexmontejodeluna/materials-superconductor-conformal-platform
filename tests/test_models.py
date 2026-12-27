"""Offline unit tests for pure-NumPy models and OOD detector on synthetic arrays."""

from __future__ import annotations

import numpy as np

from supercon_materials_ai.models.gbt_cls import HistGBTClassifier
from supercon_materials_ai.models.gbt_reg import HistGBTRegressor
from supercon_materials_ai.models.logistic import IRLSLogistic, PlattCalibrator, roc_auc_score
from supercon_materials_ai.models.ood_pca import PCAMahalanobisOOD
from supercon_materials_ai.models.ridge import RidgeRegressor


def test_ridge_recovers_linear_signal() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 5))
    y = np.clip(30.0 + 10.0 * X[:, 0] - 6.0 * X[:, 2], 0.0, None)
    m = RidgeRegressor(lam=1.0).fit(X, y)
    pred = m.predict(X)
    assert np.mean(np.abs(pred - y)) < 1.5
    assert np.all(pred >= 0.0)


def test_hist_gbt_regressor_fits_nonlinear_target() -> None:
    rng = np.random.default_rng(11)
    X = rng.uniform(-2.0, 2.0, size=(300, 4))
    y = 20.0 + 15.0 * (X[:, 0] > 0.0) + 10.0 * (X[:, 1] ** 2)
    m = HistGBTRegressor(n_trees=80, lr=0.1, max_depth=3, min_leaf=10).fit(X, y)
    rmse = float(np.sqrt(np.mean((m.predict(X) - y) ** 2)))
    assert rmse < 3.5


def test_irls_platt_and_gbt_classifier() -> None:
    rng = np.random.default_rng(19)
    X = rng.normal(size=(320, 4))
    logits = 2.0 * X[:, 0] - 1.5 * X[:, 1]
    y = (logits + rng.normal(scale=0.5, size=320) > 0.0).astype(int)
    irls = IRLSLogistic(lam=2.0).fit(X[:220], y[:220])
    p_cal = irls.predict_proba(X[220:])
    platt = PlattCalibrator().fit(p_cal, y[220:])
    p_t = platt.transform(p_cal)
    assert roc_auc_score(y[220:], p_t) > 0.90
    gbt = HistGBTClassifier(n_trees=50, lr=0.1, max_depth=2, min_leaf=10).fit(X[:220], y[:220])
    assert roc_auc_score(y[220:], gbt.predict_proba(X[220:])) > 0.90


def test_pca_mahalanobis_ood_separates_shift() -> None:
    rng = np.random.default_rng(23)
    X_in = rng.normal(loc=0.0, scale=1.0, size=(200, 8))
    X_ood = rng.normal(loc=4.5, scale=1.5, size=(60, 8))
    ood = PCAMahalanobisOOD(n_components=4).fit(X_in)
    assert float(np.median(ood.score(X_ood))) > float(np.median(ood.score(X_in))) + 1.0
