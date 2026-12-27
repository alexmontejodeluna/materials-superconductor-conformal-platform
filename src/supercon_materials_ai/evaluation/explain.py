"""Permutation feature importance and deterministic held-out case study selection."""

from __future__ import annotations

from typing import Any

import numpy as np

from supercon_materials_ai.config import SEED
from supercon_materials_ai.data.loader import SuperconDataset
from supercon_materials_ai.evaluation.benchmark import BenchmarkBundle


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 1e-12 else 0.0


def evaluate_explainability(ds: SuperconDataset, bundle: BenchmarkBundle) -> dict[str, Any]:
    X_te = ds.X[ds.idx_test]
    y_te = ds.y[ds.idx_test]
    base_r2 = _r2(y_te, bundle.y_pred_test)

    rng = np.random.default_rng(SEED)
    # Screen all 81 features fast via 1 permutation each (vectorized prediction)
    perm_drops: list[dict[str, Any]] = []
    for j, name in enumerate(ds.feature_names):
        Xp = X_te.copy()
        Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
        drop = base_r2 - _r2(y_te, bundle.gbt_reg.predict(Xp))
        perm_drops.append({"feature": name, "r2_drop": round(float(drop), 5)})
    perm_drops.sort(key=lambda d: -d["r2_drop"])

    # Select a real held-out LN2 (Tc >= 77 K) candidate rescued by Mondrian 95% AND covered by reg 90%
    in0_m, in1_m = bundle.ln2_mondrian_conf.predict_sets(bundle.p_gbt_test)
    err_te = np.abs(y_te - bundle.y_pred_test)
    reg_covered = err_te <= bundle.hw_mondrian_test
    y77_te = ds.is_ln2[ds.idx_test]

    # Prefer: real LN2 >= 77K where point p_gbt < 0.50 (missed by naive 0.50!), rescued into ["<77K", ">=77K"], reg covered
    rescue_candidates = np.flatnonzero(
        (y77_te == 1) & (bundle.p_gbt_test < 0.50) & in0_m & in1_m & reg_covered
    )
    if len(rescue_candidates) == 0:
        rescue_candidates = np.flatnonzero((y77_te == 1) & in0_m & in1_m & reg_covered)
    if len(rescue_candidates) == 0:
        rescue_candidates = np.flatnonzero((y77_te == 1) & reg_covered)
    if len(rescue_candidates) == 0:
        rescue_candidates = np.flatnonzero(y77_te == 1)

    # Pick the candidate closest to p=0.35 (clear illustrative borderline rescue)
    local_i = int(rescue_candidates[np.argmin(np.abs(bundle.p_gbt_test[rescue_candidates] - 0.35))])
    gi = int(ds.idx_test[local_i])

    lo_m = float(max(0.0, bundle.y_pred_test[local_i] - bundle.hw_mondrian_test[local_i]))
    hi_m = float(bundle.y_pred_test[local_i] + bundle.hw_mondrian_test[local_i])
    c_set: list[str] = []
    if in0_m[local_i]:
        c_set.append("<77K")
    if in1_m[local_i]:
        c_set.append(">=77K")

    # Additive Ridge feature contributions (z_j * coef_j)
    z_vec = bundle.ridge_reg.scaler.transform(ds.X[gi : gi + 1])[0]
    contribs = z_vec * bundle.ridge_reg.coef_
    top_j = np.argsort(-np.abs(contribs))[:6]
    top_contributions = [
        {
            "feature": ds.feature_names[int(j)],
            "value": round(float(ds.X[gi, int(j)]), 4),
            "ridge_delta_k": round(float(contribs[int(j)]), 2),
        }
        for j in top_j
    ]

    case_study = {
        "material_id": ds.material_ids[gi],
        "material": ds.materials[gi],
        "chem_system": str(ds.chem_systems[gi]),
        "chemical_family": str(ds.families[gi]),
        "n_measurements": int(ds.n_measurements[gi]),
        "true_tc_k": round(float(ds.y[gi]), 2),
        "pred_tc_gbt_k": round(float(bundle.y_pred_test[local_i]), 2),
        "pred_tc_ridge_k": round(float(bundle.ridge_reg.predict(ds.X[gi : gi + 1])[0]), 2),
        "mondrian_90_interval_k": [round(lo_m, 2), round(hi_m, 2)],
        "mondrian_90_covered": bool(reg_covered[local_i]),
        "ln2_prob_gbt": round(float(bundle.p_gbt_test[local_i]), 4),
        "ln2_prob_irls": round(float(bundle.p_irls_test[local_i]), 4),
        "ln2_naive_050_decision": ">=77K" if bundle.p_gbt_test[local_i] >= 0.50 else "<77K",
        "ln2_mondrian_95_set": c_set,
        "top_contributions": top_contributions,
        "raw_features": [round(float(v), 6) for v in ds.X[gi]],
    }

    return {
        "base_r2": round(base_r2, 4),
        "permutation_ranking": perm_drops[:12],
        "case_study": case_study,
    }
