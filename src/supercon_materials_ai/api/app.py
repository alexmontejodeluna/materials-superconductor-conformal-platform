"""15-endpoint FastAPI service for supercon_materials_ai."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from supercon_materials_ai.config import (
    AUTHOR,
    DOSSIER_PATH,
    FAMILIES,
    LEDGER_PATH,
    METRICS_PATH,
    PLATFORM_NAME,
    SERVING_MODEL_PATH,
    VERSION,
)
from supercon_materials_ai.governance.ledger import verify_ledger
from supercon_materials_ai.models.logistic import logit, sigmoid

app = FastAPI(
    title="Materials Superconductor Conformal Platform",
    version=VERSION,
    description="Real-data UCI #464 Superconductivty Data API (zero synthetic rows, illustrative R&D tariffs).",
)


def _load_metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=503, detail="metrics.json not found; run supercon-ops run-all")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _load_serving() -> dict[str, Any]:
    if not SERVING_MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="serving_model.json not found; run supercon-ops run-all")
    return json.loads(SERVING_MODEL_PATH.read_text(encoding="utf-8"))


class MaterialScoreRequest(BaseModel):
    material: str = Field(default="UNKNOWN_CANDIDATE")
    chemical_family: str = Field(default="Other_Conventional")
    features: dict[str, float] = Field(default_factory=dict)


def score_material_payload(req: MaterialScoreRequest, serving: dict[str, Any] | None = None) -> dict[str, Any]:
    sm = serving if serving is not None else _load_serving()
    fnames: list[str] = sm["feature_names"]
    r_cfg = sm["ridge_reg"]
    i_cfg = sm["irls_ln2"]
    o_cfg = sm["ood_pca_mahal"]

    # Missing descriptors default to training mean (transparently flagged)
    missing = [n for n in fnames if n not in req.features]
    x = np.array(
        [float(req.features.get(n, r_cfg["mean"][idx])) for idx, n in enumerate(fnames)],
        dtype=np.float64,
    )
    z_r = (x - np.array(r_cfg["mean"])) / np.array(r_cfg["std"])
    tc_pred = float(max(0.0, r_cfg["intercept"] + z_r @ np.array(r_cfg["coef"])))

    fam = req.chemical_family if req.chemical_family in FAMILIES else "Other_Conventional"
    hw_m = float(sm["mondrian_90_q_by_family_k"].get(fam, sm["mondrian_90_q_global_k"]))
    lo_m = max(0.0, tc_pred - hw_m)
    hi_m = tc_pred + hw_m

    z_i = (x - np.array(i_cfg["mean"])) / np.array(i_cfg["std"])
    w = np.array(i_cfg["weights"])
    p_raw = sigmoid(np.array([w[0] + z_i @ w[1:]]))[0]
    p_cal = float(sigmoid(np.array([i_cfg["platt_a"] * logit(np.array([p_raw]))[0] + i_cfg["platt_b"]]))[0])

    q0 = float(sm["ln2_mondrian_95"]["q0"])
    q1 = float(sm["ln2_mondrian_95"]["q1"])
    in0 = p_cal <= q0
    in1 = (1.0 - p_cal) <= q1
    c_set = (["<77K"] if in0 else []) + ([">=77K"] if in1 else [])
    if in0 and in1:
        action = "ESCALATE_TO_DFT_PRESCREEN"
    elif (not in0) and in1:
        action = "SYNTHESIZE_LN2_PRIORITY"
    elif in0 and (not in1):
        action = "DEPRIORITIZE_BELOW_77K"
    else:
        action = "ESCALATE_TO_DFT_PRESCREEN"

    z_o = (x - np.array(o_cfg["mean"])) / np.array(o_cfg["std"])
    V = np.array(o_cfg["components"]).T
    var = np.array(o_cfg["var"])
    proj = z_o @ V
    spe = float(np.sum((z_o - proj @ V.T) ** 2))
    t2 = float(np.sum((proj ** 2) / (var + 1e-6)))
    ood_score = float(np.log1p(t2 + spe))
    thr95 = float(o_cfg["thr95"])

    return {
        "material": req.material,
        "chemical_family": fam,
        "predicted_tc_k": round(tc_pred, 2),
        "mondrian_90_interval_k": [round(lo_m, 2), round(hi_m, 2)],
        "mondrian_90_half_width_k": round(hw_m, 2),
        "ln2_prob_77k": round(p_cal, 4),
        "ln2_mondrian_95_set": c_set,
        "screening_action": action,
        "ood_mahalanobis_score": round(ood_score, 4),
        "ood_flag_95": bool(ood_score > thr95),
        "missing_features_imputed_mean": len(missing),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "platform": PLATFORM_NAME, "version": VERSION, "author": AUTHOR}


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    return _load_metrics()


@app.get("/audit/warehouse")
def audit_warehouse() -> dict[str, Any]:
    m = _load_metrics()
    return {"sql_assertions": m["sql_assertions"], "split_counts": m["dataset"]["split_counts"], "total_raw_rows": m["dataset"]["total_raw_rows"], "unique_formulas": m["dataset"]["unique_formulas"]}


@app.get("/audit/stoichiometry")
def audit_stoichiometry() -> dict[str, Any]:
    ds = _load_metrics()["dataset"]
    return {
        "exact_row_duplicates": ds["exact_row_duplicates"],
        "proportional_stoich_collisions": ds["proportional_stoich_collisions"],
        "collision_materials_affected": ds["collision_materials_affected"],
        "notable_collision_groups": ds["notable_collision_groups"],
        "top_polymorph_spreads": ds["top_polymorph_spreads"],
        "all_zero_elements": ds["all_zero_elements"],
    }


@app.get("/benchmark/leakage")
def benchmark_leakage() -> dict[str, Any]:
    return _load_metrics()["benchmark"]["leakage_ladder"]


@app.get("/benchmark/cv")
def benchmark_cv() -> dict[str, Any]:
    return _load_metrics()["benchmark"]["cv_5fold_chemsys"]


@app.get("/benchmark/lofo")
def benchmark_lofo() -> dict[str, Any]:
    return _load_metrics()["benchmark"]["lofo_extrapolation"]


@app.get("/conformal/regression")
def conformal_regression() -> dict[str, Any]:
    return _load_metrics()["benchmark"]["conformal_regression_90"]


@app.get("/conformal/ln2")
def conformal_ln2() -> dict[str, Any]:
    return _load_metrics()["benchmark"]["ln2_screening_77k"]


@app.get("/economics")
def get_economics() -> dict[str, Any]:
    return _load_metrics()["economics"]


@app.get("/equity")
def get_equity() -> dict[str, Any]:
    return _load_metrics()["equity"]


@app.get("/explain")
def get_explain() -> dict[str, Any]:
    return _load_metrics()["explainability"]


@app.get("/ledger/verify")
def get_ledger_verify() -> dict[str, Any]:
    return verify_ledger(LEDGER_PATH)


@app.get("/dossier.md", response_class=PlainTextResponse)
def get_dossier() -> str:
    if not DOSSIER_PATH.exists():
        raise HTTPException(status_code=404, detail="dossier not found")
    return DOSSIER_PATH.read_text(encoding="utf-8")


@app.post("/predict/material")
def predict_material(req: MaterialScoreRequest) -> dict[str, Any]:
    return score_material_payload(req)
