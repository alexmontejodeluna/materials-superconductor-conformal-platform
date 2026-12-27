"""Offline tests for UCI #464 warehouse assertions, dedup, collisions, and sample slice."""

from __future__ import annotations

import csv
import json

from supercon_materials_ai.config import METRICS_PATH, SAMPLE_SLICE_PATH


def test_sql_assertions_all_pass() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assertions = metrics["sql_assertions"]
    assert len(assertions) == 8
    assert all(a["passed"] for a in assertions), f"Failed assertions: {[a for a in assertions if not a['passed']]}"


def test_stoichiometry_and_polymorph_audits() -> None:
    ds = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["dataset"]
    assert ds["total_raw_rows"] == 21263
    assert ds["synthetic_rows"] == 0
    assert ds["unique_formulas"] == 15542
    assert ds["exact_row_duplicates"] == 66
    assert ds["proportional_stoich_collisions"] >= 300
    assert ds["spread_gt_30k_count"] >= 120
    assert len(ds["all_zero_elements"]) == 9
    assert ds["split_counts"]["chemsys_overlap_pairs"] == 0


def test_sample_slice_integrity() -> None:
    assert SAMPLE_SLICE_PATH.exists()
    with SAMPLE_SLICE_PATH.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 60
    fams = {r["chemical_family"] for r in rows}
    assert len(fams) == 5
    assert all(float(r["tc_median_k"]) > 0.0 for r in rows)
