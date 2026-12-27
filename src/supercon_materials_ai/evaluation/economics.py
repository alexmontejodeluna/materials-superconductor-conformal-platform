"""Illustrative R&D lab screening economics for LN2 (Tc >= 77 K) discovery."""

from __future__ import annotations

from typing import Any

import numpy as np

from supercon_materials_ai.config import (
    BAYES_P_STAR,
    DFT_PRESCREEN_EUR,
    MISSED_LN2_EUR,
    SYNTHESIS_TEST_EUR,
)


def evaluate_rd_economics(
    y_true: np.ndarray,
    families: np.ndarray,
    p_irls: np.ndarray,
    p_gbt: np.ndarray,
    in0_m: np.ndarray,
    in1_m: np.ndarray,
) -> dict[str, Any]:
    n = int(len(y_true))
    n_pos = int(y_true.sum())

    def _cost(name: str, synth_mask: np.ndarray, dft_mask: np.ndarray | None = None) -> dict[str, Any]:
        dft_m = np.zeros(n, dtype=bool) if dft_mask is None else dft_mask
        synth_eff = synth_mask & (~dft_m)
        # Assumption explicitly disclosed: DFT pre-screen resolves ambiguous {0,1} sets accurately.
        missed_fn = int(((y_true == 1) & (~synth_eff) & (~dft_m)).sum())
        lab_tests = int(synth_eff.sum())
        dft_runs = int(dft_m.sum())
        total_eur = missed_fn * MISSED_LN2_EUR + lab_tests * SYNTHESIS_TEST_EUR + dft_runs * DFT_PRESCREEN_EUR
        recall = 100.0 * (n_pos - missed_fn) / max(n_pos, 1)
        return {
            "policy": name,
            "lab_tests_run": lab_tests,
            "dft_prescreens": dft_runs,
            "missed_ln2_fn": missed_fn,
            "ln2_recall_pct": round(recall, 2),
            "total_cost_eur": round(float(total_eur), 2),
            "cost_per_1k_eur": round(float(total_eur * 1000.0 / n), 2),
        }

    ambig_or_empty = (in0_m & in1_m) | ((~in0_m) & (~in1_m))
    auto_pos = (~in0_m) & in1_m

    policies = {
        "synthesize_none": _cost("synthesize_none", np.zeros(n, dtype=bool)),
        "synthesize_all": _cost("synthesize_all", np.ones(n, dtype=bool)),
        "cuprate_heuristic": _cost("cuprate_heuristic", families == "Cuprate"),
        "gbt_050": _cost("gbt_050", p_gbt >= 0.50),
        "irls_bayes_pstar": _cost("irls_bayes_pstar", p_irls >= BAYES_P_STAR),
        "gbt_bayes_pstar": _cost("gbt_bayes_pstar", p_gbt >= BAYES_P_STAR),
        "gbt_mondrian95_hitl": _cost("gbt_mondrian95_hitl", auto_pos, dft_mask=ambig_or_empty),
    }

    return {
        "disclaimer": (
            "Tarifas ilustrativas de I+D para docencia y simulación (€12,000 descubrimiento Tc≥77K perdido, "
            "€600 síntesis/criostato por candidato, €45 pre-cribado DFT conformal); NO son precios reales de laboratorio. "
            "La política Mondrian+HITL supone que el pre-cribado DFT resuelve con precisión los conjuntos ambiguos {0,1}."
        ),
        "assumptions": {
            "test_candidates": n,
            "test_ln2_positives": n_pos,
            "missed_ln2_eur": MISSED_LN2_EUR,
            "synthesis_test_eur": SYNTHESIS_TEST_EUR,
            "dft_prescreen_eur": DFT_PRESCREEN_EUR,
            "bayes_p_star": round(BAYES_P_STAR, 4),
        },
        "policies": policies,
    }
