"""Offline integration tests for FastAPI endpoints and supercon-ops CLI."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from supercon_materials_ai.api.app import app
from supercon_materials_ai.cli.main import main as cli_main
from supercon_materials_ai.config import SAMPLE_MATERIAL_PATH


def test_fastapi_get_endpoints() -> None:
    client = TestClient(app)
    for path in (
        "/health",
        "/metrics",
        "/audit/warehouse",
        "/audit/stoichiometry",
        "/benchmark/leakage",
        "/benchmark/cv",
        "/benchmark/lofo",
        "/conformal/regression",
        "/conformal/ln2",
        "/economics",
        "/equity",
        "/explain",
        "/ledger/verify",
        "/dossier.md",
    ):
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} returned {resp.status_code}"
    assert client.get("/ledger/verify").json()["valid"] is True


def test_fastapi_predict_material() -> None:
    client = TestClient(app)
    payload = json.loads(SAMPLE_MATERIAL_PATH.read_text(encoding="utf-8"))
    resp = client.post("/predict/material", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["missing_features_imputed_mean"] == 0
    assert data["predicted_tc_k"] >= 0.0
    assert len(data["mondrian_90_interval_k"]) == 2
    assert 0.0 <= data["ln2_prob_77k"] <= 1.0


def test_cli_verify_and_score(capsys) -> None:
    assert cli_main(["verify-saved"]) == 0
    out_v = json.loads(capsys.readouterr().out)
    assert out_v["verified"] is True
    assert cli_main(["score", str(SAMPLE_MATERIAL_PATH)]) == 0
    out_s = json.loads(capsys.readouterr().out)
    assert "screening_action" in out_s
    assert "ood_mahalanobis_score" in out_s
