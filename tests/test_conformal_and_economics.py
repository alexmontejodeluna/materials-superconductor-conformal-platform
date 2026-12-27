"""Offline tests verifying regression conformal intervals, LN2 Mondrian rescue, and economics."""

from __future__ import annotations

import json

from supercon_materials_ai.config import METRICS_PATH


def test_regression_conformal_family_tradeoff() -> None:
    cr = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["benchmark"]["conformal_regression_90"]
    sp = cr["split_constant"]
    sc = cr["locally_scaled_oof"]
    mo = cr["mondrian_family"]
    assert 85.0 <= sp["overall_coverage_pct"] <= 95.0
    assert 85.0 <= sc["overall_coverage_pct"] <= 95.0
    assert 85.0 <= mo["overall_coverage_pct"] <= 95.0
    # Mondrian narrows low-variance Niobium_Alloy substantially vs constant Split
    assert mo["by_family"]["Niobium_Alloy"]["mean_half_width_k"] < sp["q_k"] * 0.60
    # Mondrian improves Cuprate coverage vs constant Split
    assert mo["by_family"]["Cuprate"]["coverage_pct"] >= sp["by_family"]["Cuprate"]["coverage_pct"]


def test_ln2_mondrian_rescues_minority_coverage() -> None:
    ln2 = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["benchmark"]["ln2_screening_77k"]
    assert ln2["gbt_platt"]["roc_auc"] > 0.90
    mar = ln2["conformal_95_marginal"]
    mon = ln2["conformal_95_mondrian"]
    assert mon["coverage_y1_pct"] > mar["coverage_y1_pct"]
    assert mon["coverage_y1_pct"] >= 92.0
    assert mon["empty_set_pct"] == 0.0


def test_illustrative_rd_economics_ordering() -> None:
    pols = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["economics"]["policies"]
    assert pols["gbt_bayes_pstar"]["cost_per_1k_eur"] < pols["gbt_050"]["cost_per_1k_eur"]
    assert pols["gbt_bayes_pstar"]["cost_per_1k_eur"] < pols["synthesize_all"]["cost_per_1k_eur"]
    assert pols["gbt_mondrian95_hitl"]["cost_per_1k_eur"] < pols["synthesize_none"]["cost_per_1k_eur"]
