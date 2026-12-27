"""Operational consistency audit across chemical families, Tc regimes, and polymorph floor."""

from __future__ import annotations

from typing import Any

import numpy as np

from supercon_materials_ai.config import FAMILIES
from supercon_materials_ai.evaluation.benchmark import reg_metrics


def evaluate_equity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    families: np.ndarray,
    hw_split: np.ndarray,
    hw_scaled: np.ndarray,
    hw_mondrian: np.ndarray,
    median_spread_k: float,
    p90_spread_k: float,
) -> dict[str, Any]:
    err = np.abs(y_true - y_pred)
    by_family: list[dict[str, Any]] = []
    for fam in FAMILIES:
        m = families == fam
        rm = reg_metrics(y_true[m], y_pred[m])
        by_family.append(
            {
                "chemical_family": fam,
                "n_test": int(m.sum()),
                "true_mean_k": round(float(y_true[m].mean()), 2),
                **rm,
                "split_cov_pct": round(float(np.mean(err[m] <= hw_split[m])) * 100.0, 2),
                "scaled_cov_pct": round(float(np.mean(err[m] <= hw_scaled[m])) * 100.0, 2),
                "mondrian_cov_pct": round(float(np.mean(err[m] <= hw_mondrian[m])) * 100.0, 2),
                "mondrian_hw_k": round(float(hw_mondrian[m].mean()), 2),
            }
        )

    regimes = [
        ("Cryogenic (<10 K)", y_true < 10.0),
        ("Intermediate (10-30 K)", (y_true >= 10.0) & (y_true < 30.0)),
        ("High-Tc (30-77 K)", (y_true >= 30.0) & (y_true < 77.0)),
        ("Liquid-N2 (>=77 K)", y_true >= 77.0),
    ]
    by_tc_regime: list[dict[str, Any]] = []
    for label, m in regimes:
        if not np.any(m):
            continue
        by_tc_regime.append(
            {
                "regime": label,
                "n_test": int(m.sum()),
                "mae_k": round(float(err[m].mean()), 2),
                "rmse_k": round(float(np.sqrt(np.mean((y_true[m] - y_pred[m]) ** 2))), 2),
                "bias_k": round(float((y_pred[m] - y_true[m]).mean()), 2),
                "mondrian_cov_pct": round(float(np.mean(err[m] <= hw_mondrian[m])) * 100.0, 2),
                "split_cov_pct": round(float(np.mean(err[m] <= hw_split[m])) * 100.0, 2),
            }
        )

    overall_mae = round(float(err.mean()), 2)
    return {
        "note": "Auditoría de consistencia científica por familia química y régimen de Tc (sin atributos humanos protegidos).",
        "by_chemical_family": by_family,
        "by_tc_regime": by_tc_regime,
        "polymorph_uncertainty_floor": {
            "test_mae_k": overall_mae,
            "repeated_formula_median_spread_k": median_spread_k,
            "repeated_formula_p90_spread_k": p90_spread_k,
            "note": (
                "Incluso un oráculo perfecto basado solo en composición tendría dispersión irreducible "
                "cuando la misma fórmula presenta distintos polimorfos, dopajes de oxígeno o presiones."
            ),
        },
    }
