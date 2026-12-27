"""Offline tests verifying SHA-256 ledger, PNG charts, dossier, and zero-CDN Studio."""

from __future__ import annotations

import json
import re

from supercon_materials_ai.config import ASSETS_DIR, DOSSIER_PATH, LEDGER_PATH, METRICS_PATH, STUDIO_PATH
from supercon_materials_ai.governance.ledger import verify_ledger


def test_audit_ledger_chain_valid() -> None:
    res = verify_ledger(LEDGER_PATH)
    assert res["valid"] is True
    assert res["rows"] >= 55
    assert isinstance(res["head_hash"], str) and len(res["head_hash"]) == 64


def test_charts_exist_and_nonempty() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    for fname in metrics["charts"]:
        p = ASSETS_DIR / fname
        assert p.exists()
        assert p.stat().st_size > 20_000


def test_studio_offline_and_dossier_exist() -> None:
    assert DOSSIER_PATH.exists() and DOSSIER_PATH.stat().st_size > 1_000
    assert STUDIO_PATH.exists()
    html = STUDIO_PATH.read_text(encoding="utf-8")
    # Ensure zero external CDN scripts/stylesheets
    assert not re.search(r'<(script|link)[^>]+(src|href)=["\']https?://', html, re.IGNORECASE)
    assert "Alejandro Montejo de Luna" in html
