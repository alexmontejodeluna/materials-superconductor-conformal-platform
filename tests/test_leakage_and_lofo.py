"""Offline tests verifying leakage ladder monotonicity, LOFO collapse, OOD blind spot, and CV."""

from __future__ import annotations

import json

from supercon_materials_ai.config import METRICS_PATH


def test_metrics_schema_complete() -> None:
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    for key in ("dataset", "sql_assertions", "benchmark", "economics", "equity", "explainability", "charts", "ledger"):
        assert key in m
    assert len(m["charts"]) == 3


def test_leakage_ladder_monotonic_drop() -> None:
    ll = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["benchmark"]["leakage_ladder"]
    r2_l1 = ll["level1_raw_random_gbt"]["r2"]
    r2_l2 = ll["level2_dedup_random_gbt"]["r2"]
    r2_l3 = ll["level3_chemsys_grouped"]["gbt_81"]["r2"]
    assert ll["level1_raw_random_gbt"]["formula_overlap_pct"] > 20.0
    assert ll["level2_dedup_random_gbt"]["chemsys_overlap_pct"] > 70.0
    assert ll["level3_chemsys_grouped"]["chemsys_overlap_pct"] == 0.0
    assert r2_l1 > r2_l3 + 0.05
    assert r2_l2 > r2_l3 + 0.05
    assert r2_l3 > ll["level3_chemsys_grouped"]["ridge_81"]["r2"]


def test_lofo_negative_r2_and_ood_cuprate_vs_iron() -> None:
    lofo = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["benchmark"]["lofo_extrapolation"]
    for fam in ("Cuprate", "Iron_Based", "Boride_Carbide", "Niobium_Alloy"):
        assert lofo[fam]["gbt"]["r2"] < 0.0
    assert lofo["Cuprate"]["ood_pca_mahal"]["auroc"] > 0.85
    assert lofo["Cuprate"]["ood_pca_mahal"]["auroc"] > lofo["Iron_Based"]["ood_pca_mahal"]["auroc"] + 0.15


def test_cv_5fold_chemsys_sanity() -> None:
    cv = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["benchmark"]["cv_5fold_chemsys"]
    assert cv["gbt_81"]["r2_mean"] > cv["ridge_81"]["r2_mean"]
    assert 0.65 < cv["gbt_81"]["r2_mean"] < 0.90
    assert cv["gbt_81"]["rmse_mean_k"] < cv["ridge_81"]["rmse_mean_k"]
