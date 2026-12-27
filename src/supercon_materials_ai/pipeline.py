"""End-to-end reproducible pipeline orchestrator."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from supercon_materials_ai.config import (
    ASSETS_DIR,
    AUTHOR,
    BENCHMARK_CSV_PATH,
    DOSSIER_PATH,
    LEDGER_PATH,
    METRICS_PATH,
    PLATFORM_NAME,
    SAMPLE_MATERIAL_PATH,
    SERVING_MODEL_PATH,
    STUDIO_PATH,
    VERSION,
)
from supercon_materials_ai.data.loader import load_and_build_warehouse
from supercon_materials_ai.evaluation.benchmark import run_benchmark
from supercon_materials_ai.evaluation.economics import evaluate_rd_economics
from supercon_materials_ai.evaluation.equity import evaluate_equity
from supercon_materials_ai.evaluation.explain import evaluate_explainability
from supercon_materials_ai.governance.dossier import build_dossier
from supercon_materials_ai.governance.ledger import AuditLedger, verify_ledger
from supercon_materials_ai.reporting.charts import generate_all_charts
from supercon_materials_ai.web.studio_builder import build_studio_html


def _save_benchmark_csv(metrics: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ll = metrics["benchmark"]["leakage_ladder"]
    rows = [
        ("level1_raw_random_gbt", ll["level1_raw_random_gbt"]["formula_overlap_pct"], ll["level1_raw_random_gbt"]["chemsys_overlap_pct"], ll["level1_raw_random_gbt"]["rmse_k"], ll["level1_raw_random_gbt"]["mae_k"], ll["level1_raw_random_gbt"]["r2"]),
        ("level2_dedup_random_gbt", ll["level2_dedup_random_gbt"]["formula_overlap_pct"], ll["level2_dedup_random_gbt"]["chemsys_overlap_pct"], ll["level2_dedup_random_gbt"]["rmse_k"], ll["level2_dedup_random_gbt"]["mae_k"], ll["level2_dedup_random_gbt"]["r2"]),
        ("level3_mean_baseline", 0.0, 0.0, ll["level3_chemsys_grouped"]["mean_baseline"]["rmse_k"], ll["level3_chemsys_grouped"]["mean_baseline"]["mae_k"], ll["level3_chemsys_grouped"]["mean_baseline"]["r2"]),
        ("level3_ridge_81", 0.0, 0.0, ll["level3_chemsys_grouped"]["ridge_81"]["rmse_k"], ll["level3_chemsys_grouped"]["ridge_81"]["mae_k"], ll["level3_chemsys_grouped"]["ridge_81"]["r2"]),
        ("level3_gbt_top20", 0.0, 0.0, ll["level3_chemsys_grouped"]["gbt_top20"]["rmse_k"], ll["level3_chemsys_grouped"]["gbt_top20"]["mae_k"], ll["level3_chemsys_grouped"]["gbt_top20"]["r2"]),
        ("level3_gbt_81", 0.0, 0.0, ll["level3_chemsys_grouped"]["gbt_81"]["rmse_k"], ll["level3_chemsys_grouped"]["gbt_81"]["mae_k"], ll["level3_chemsys_grouped"]["gbt_81"]["r2"]),
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_stage", "formula_overlap_pct", "chemsys_overlap_pct", "rmse_k", "mae_k", "r2"])
        w.writerows(rows)


def run_all_pipeline() -> dict[str, Any]:
    ds = load_and_build_warehouse(export_slice=True)
    bundle = run_benchmark(ds)

    in0_m, in1_m = bundle.ln2_mondrian_conf.predict_sets(bundle.p_gbt_test)
    economics = evaluate_rd_economics(
        y_true=ds.is_ln2[ds.idx_test],
        families=ds.families[ds.idx_test],
        p_irls=bundle.p_irls_test,
        p_gbt=bundle.p_gbt_test,
        in0_m=in0_m,
        in1_m=in1_m,
    )
    equity = evaluate_equity(
        y_true=ds.y[ds.idx_test],
        y_pred=bundle.y_pred_test,
        families=ds.families[ds.idx_test],
        hw_split=bundle.hw_split_test,
        hw_scaled=bundle.hw_scaled_test,
        hw_mondrian=bundle.hw_mondrian_test,
        median_spread_k=ds.audit["median_spread_repeated_k"],
        p90_spread_k=ds.audit["p90_spread_repeated_k"],
    )
    explain = evaluate_explainability(ds, bundle)

    # Record tamper-evident SHA-256 ledger
    ledger = AuditLedger(LEDGER_PATH, reset=True)
    try:
        ledger.append("INGEST", "uci464_raw_zip", {"rows": ds.audit["total_raw_rows"], "sha256": ds.raw_sha256})
        ledger.append("INGEST", "gold_unique_formulas", {"unique_formulas": ds.audit["unique_formulas"], "chem_systems": ds.audit["unique_chem_systems"]})
        ledger.append("AUDIT", "stoich_collisions", {"groups": ds.audit["proportional_stoich_collisions"], "affected": ds.audit["collision_materials_affected"]})
        ledger.append("AUDIT", "polymorph_spreads", {"gt_10k": ds.audit["spread_gt_10k_count"], "gt_30k": ds.audit["spread_gt_30k_count"]})
        for assertion in ds.sql_assertions:
            ledger.append("SQL_ASSERT", assertion["name"], assertion)
        for stage, vals in bundle.metrics["leakage_ladder"].items():
            ledger.append("LEAKAGE", stage, vals)
        for model_name, vals in bundle.metrics["cv_5fold_chemsys"].items():
            ledger.append("CV_5FOLD", model_name, vals)
        for fam, vals in bundle.metrics["lofo_extrapolation"].items():
            ledger.append("LOFO_OOD", fam, vals)
        for meth in ("split_constant", "locally_scaled_oof", "mondrian_family"):
            m = bundle.metrics["conformal_regression_90"][meth]
            ledger.append("CONF_REG_90", meth, {"overall_cov": m["overall_coverage_pct"], "mean_width_k": m["mean_width_k"]})
        for k in ("irls_platt", "gbt_platt", "conformal_95_marginal", "conformal_95_mondrian"):
            ledger.append("LN2_77K", k, bundle.metrics["ln2_screening_77k"][k])
        for pname, pvals in economics["policies"].items():
            ledger.append("ECONOMICS", pname, pvals)
        for row in equity["by_chemical_family"]:
            ledger.append("EQUITY_FAMILY", row["chemical_family"], row)
        for row in equity["by_tc_regime"]:
            ledger.append("EQUITY_REGIME", row["regime"], row)
        for feat in explain["permutation_ranking"][:8]:
            ledger.append("EXPLAIN_FEATURE", feat["feature"], feat)
        ledger.append("CASE_STUDY", explain["case_study"]["material_id"], {"material": explain["case_study"]["material"], "true_tc_k": explain["case_study"]["true_tc_k"]})
        ledger.append("ARTIFACT", "dossier_md", {"path": "results/superconductor_materials_dossier.md"})
        ledger.append("ARTIFACT", "studio_html", {"path": "docs/index.html"})
    finally:
        ledger.close()

    ledger_status = verify_ledger(LEDGER_PATH)

    # Save sample material payload (without raw_features leaking inside metrics.json)
    cs = explain["case_study"]
    sample_payload = {
        "material_id": cs["material_id"],
        "material": cs["material"],
        "chem_system": cs["chem_system"],
        "chemical_family": cs["chemical_family"],
        "features": {name: val for name, val in zip(ds.feature_names, cs["raw_features"])},
    }
    SAMPLE_MATERIAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_MATERIAL_PATH.write_text(json.dumps(sample_payload, indent=2), encoding="utf-8")

    cs_clean = {k: v for k, v in cs.items() if k != "raw_features"}
    explain_clean = {
        "base_r2": explain["base_r2"],
        "permutation_ranking": explain["permutation_ranking"],
        "case_study": cs_clean,
    }

    # Save compact serving artifact (pure JSON, zero pickle!)
    serving_model = {
        "platform": PLATFORM_NAME,
        "version": VERSION,
        "feature_names": ds.feature_names,
        "ridge_reg": {
            "mean": [round(float(x), 6) for x in bundle.ridge_reg.scaler.mean_],
            "std": [round(float(x), 6) for x in bundle.ridge_reg.scaler.std_],
            "intercept": round(float(bundle.ridge_reg.intercept_), 6),
            "coef": [round(float(x), 6) for x in bundle.ridge_reg.coef_],
        },
        "irls_ln2": {
            "mean": [round(float(x), 6) for x in bundle.irls_ln2.scaler.mean_],
            "std": [round(float(x), 6) for x in bundle.irls_ln2.scaler.std_],
            "weights": [round(float(x), 6) for x in bundle.irls_ln2.weights_],
            "platt_a": round(float(bundle.irls_ln2_platt.a_), 6),
            "platt_b": round(float(bundle.irls_ln2_platt.b_), 6),
        },
        "mondrian_90_q_by_family_k": {k: round(float(v), 4) for k, v in bundle.mondrian_conf.q_by_family_.items()},
        "mondrian_90_q_global_k": round(float(bundle.mondrian_conf.q_global_), 4),
        "split_90_q_k": round(float(bundle.split_conf.q_), 4),
        "ln2_mondrian_95": {
            "q0": round(float(bundle.ln2_mondrian_conf.q0_), 6),
            "q1": round(float(bundle.ln2_mondrian_conf.q1_), 6),
        },
        "ood_pca_mahal": {
            "mean": [round(float(x), 6) for x in bundle.ood_full.scaler.mean_],
            "std": [round(float(x), 6) for x in bundle.ood_full.scaler.std_],
            "components": [[round(float(x), 6) for x in row] for row in bundle.ood_full.V_.T],
            "var": [round(float(x), 6) for x in bundle.ood_full.var_],
            "thr95": round(float(bundle.ood_full.thr95_), 6),
        },
    }
    SERVING_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    SERVING_MODEL_PATH.write_text(json.dumps(serving_model), encoding="utf-8")

    # Charts
    chart_names = generate_all_charts(
        ds=ds,
        bundle=bundle,
        economics=economics,
        equity=equity,
        explain=explain_clean,
        out_dir=ASSETS_DIR,
    )

    metrics = {
        "platform": PLATFORM_NAME,
        "version": VERSION,
        "author": AUTHOR,
        "dataset": ds.audit,
        "sql_assertions": ds.sql_assertions,
        "benchmark": bundle.metrics,
        "economics": economics,
        "equity": equity,
        "explainability": explain_clean,
        "charts": chart_names,
        "ledger": ledger_status,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    _save_benchmark_csv(metrics, BENCHMARK_CSV_PATH)
    build_dossier(metrics, DOSSIER_PATH)
    build_studio_html(metrics, serving_model, STUDIO_PATH)
    return metrics
