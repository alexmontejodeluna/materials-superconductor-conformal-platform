"""Download, audit, and build Medallion SQLite warehouse for UCI #464 Superconductivty Data."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
import ssl
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from supercon_materials_ai.config import (
    DATA_RAW_DIR,
    DATASET_CITATION,
    EXPECTED_RAW_SHA256,
    FAMILIES,
    LN2_THRESHOLD_K,
    RAW_ZIP_PATH,
    SAMPLE_SLICE_PATH,
    SEED,
    UCI_ZIP_URL,
    UNCONVENTIONAL_THRESHOLD_K,
    WAREHOUSE_PATH,
)


@dataclass
class SuperconDataset:
    feature_names: list[str]
    element_names: list[str]
    X_raw: np.ndarray
    y_raw: np.ndarray
    raw_materials: list[str]
    raw_families: np.ndarray
    raw_chem_systems: np.ndarray
    material_ids: list[str]
    materials: list[str]
    chem_systems: np.ndarray
    families: np.ndarray
    X: np.ndarray
    y: np.ndarray
    tc_min: np.ndarray
    tc_max: np.ndarray
    tc_spread: np.ndarray
    n_measurements: np.ndarray
    is_ln2: np.ndarray
    is_unconv: np.ndarray
    idx_train: np.ndarray
    idx_cal: np.ndarray
    idx_test: np.ndarray
    raw_sha256: str
    audit: dict[str, Any]
    sql_assertions: list[dict[str, Any]]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw_zip(zip_path: Path = RAW_ZIP_PATH) -> tuple[Path, str]:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        ctx = ssl.create_default_context()
        req = urllib.request.Request(UCI_ZIP_URL, headers={"User-Agent": "supercon-materials-ai/1.0"})
        with urllib.request.urlopen(req, timeout=90, context=ctx) as resp:
            zip_path.write_bytes(resp.read())
    digest = _sha256_file(zip_path)
    if digest != EXPECTED_RAW_SHA256:
        raise ValueError(f"SHA-256 mismatch for UCI #464 zip: got {digest}, expected {EXPECTED_RAW_SHA256}")
    return zip_path, digest


def classify_family(u_vec: np.ndarray, el_idx: dict[str, int]) -> str:
    cu = u_vec[el_idx["Cu"]] > 0.0
    ox = u_vec[el_idx["O"]] > 0.0
    fe = u_vec[el_idx["Fe"]] > 0.0
    pn = (
        (u_vec[el_idx["As"]] > 0.0)
        or (u_vec[el_idx["Se"]] > 0.0)
        or (u_vec[el_idx["P"]] > 0.0)
        or (u_vec[el_idx["Te"]] > 0.0)
    )
    nb = u_vec[el_idx["Nb"]] > 0.0
    bo = u_vec[el_idx["B"]] > 0.0
    if cu and ox:
        return "Cuprate"
    if fe and pn:
        return "Iron_Based"
    if bo:
        return "Boride_Carbide"
    if nb:
        return "Niobium_Alloy"
    return "Other_Conventional"


def _assign_stratified_chemsys_split(
    chem_systems: np.ndarray,
    families: np.ndarray,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sys_to_fam: dict[str, str] = {}
    for s, f in zip(chem_systems, families):
        if s not in sys_to_fam:
            sys_to_fam[str(s)] = str(f)
    s_tr: set[str] = set()
    s_cal: set[str] = set()
    s_te: set[str] = set()
    for fam in FAMILIES:
        fsys = np.array(sorted(s for s, f in sys_to_fam.items() if f == fam))
        perm = rng.permutation(len(fsys))
        n1 = int(0.60 * len(fsys))
        n2 = int(0.80 * len(fsys))
        s_tr.update(fsys[perm[:n1]])
        s_cal.update(fsys[perm[n1:n2]])
        s_te.update(fsys[perm[n2:]])
    idx_tr = np.array([i for i, s in enumerate(chem_systems) if str(s) in s_tr], dtype=np.int64)
    idx_cal = np.array([i for i, s in enumerate(chem_systems) if str(s) in s_cal], dtype=np.int64)
    idx_te = np.array([i for i, s in enumerate(chem_systems) if str(s) in s_te], dtype=np.int64)
    return idx_tr, idx_cal, idx_te


def load_and_build_warehouse(
    zip_path: Path = RAW_ZIP_PATH,
    warehouse_path: Path = WAREHOUSE_PATH,
    export_slice: bool = True,
) -> SuperconDataset:
    zpath, raw_sha256 = ensure_raw_zip(zip_path)
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open("train.csv") as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
            t_header = next(reader)
            t_rows = list(reader)
        with zf.open("unique_m.csv") as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
            u_header = next(reader)
            u_rows = list(reader)

    feature_names = list(t_header[:-1])
    element_names = list(u_header[:-2])
    el_idx = {c: i for i, c in enumerate(element_names)}

    X_raw = np.array([[float(x) for x in r[:-1]] for r in t_rows], dtype=np.float64)
    y_raw = np.array([float(r[-1]) for r in t_rows], dtype=np.float64)
    U_raw = np.array([[float(x) for x in r[:-2]] for r in u_rows], dtype=np.float64)
    y_u_check = np.array([float(r[-2]) for r in u_rows], dtype=np.float64)
    raw_materials = [r[-1].strip() for r in u_rows]
    max_tc_diff = float(np.max(np.abs(y_raw - y_u_check)))

    # Audits on raw data
    all_zero_elements = [
        element_names[j] for j in range(len(element_names)) if float(np.sum(np.abs(U_raw[:, j]))) == 0.0
    ]
    raw_families = np.array([classify_family(U_raw[i], el_idx) for i in range(len(t_rows))], dtype=object)
    raw_chem_systems = np.array(
        ["-".join(element_names[j] for j in np.flatnonzero(U_raw[i] > 0.0)) for i in range(len(t_rows))],
        dtype=object,
    )

    # Exact row duplicate detection
    seen_exact: set[tuple[str, ...]] = set()
    exact_dup_flags: list[int] = []
    exact_row_duplicates = 0
    for r in t_rows:
        key = tuple(r)
        if key in seen_exact:
            exact_dup_flags.append(1)
            exact_row_duplicates += 1
        else:
            seen_exact.add(key)
            exact_dup_flags.append(0)

    # Canonical stoichiometry keys & proportional feature collisions
    row_sums = U_raw.sum(axis=1, keepdims=True)
    U_norm = U_raw / np.where(row_sums > 0.0, row_sums, 1.0)
    canon_keys = [tuple(np.round(U_norm[i], 4)) for i in range(len(U_raw))]
    unique_canon_stoich = len(set(canon_keys))

    feat_to_mats: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for r, m in zip(t_rows, raw_materials):
        feat_to_mats[tuple(r[:-1])].add(m)
    collision_groups = [sorted(ms) for ms in feat_to_mats.values() if len(ms) > 1]
    collision_mats: set[str] = set()
    for grp in collision_groups:
        collision_mats.update(grp)

    # Curate notable collision examples deterministically
    notable_collisions: list[list[str]] = []
    for target in ("C", "Ti0.5V0.5", "Pd2Sn1Y1", "Nb3Sn1"):
        for grp in collision_groups:
            if target in grp and grp not in notable_collisions:
                notable_collisions.append(grp)
                break
    for grp in sorted(collision_groups, key=lambda g: (-len(g), g[0])):
        if grp not in notable_collisions and len(notable_collisions) < 6:
            notable_collisions.append(grp)

    # Group by exact formula string
    by_mat: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(raw_materials):
        by_mat[m].append(i)

    materials_sorted = sorted(by_mat.keys())
    material_ids: list[str] = []
    materials: list[str] = []
    chem_systems_list: list[str] = []
    families_list: list[str] = []
    X_list: list[np.ndarray] = []
    y_list: list[float] = []
    tc_min_list: list[float] = []
    tc_max_list: list[float] = []
    tc_spread_list: list[float] = []
    n_meas_list: list[int] = []

    for idx_m, m in enumerate(materials_sorted, start=1):
        idxs = by_mat[m]
        tcs = y_raw[idxs]
        material_ids.append(f"MAT-{idx_m:05d}")
        materials.append(m)
        chem_systems_list.append(str(raw_chem_systems[idxs[0]]))
        families_list.append(str(raw_families[idxs[0]]))
        X_list.append(X_raw[idxs[0]])
        y_list.append(float(np.median(tcs)))
        tc_min_list.append(float(np.min(tcs)))
        tc_max_list.append(float(np.max(tcs)))
        tc_spread_list.append(float(np.max(tcs) - np.min(tcs)))
        n_meas_list.append(len(idxs))

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.float64)
    tc_min = np.array(tc_min_list, dtype=np.float64)
    tc_max = np.array(tc_max_list, dtype=np.float64)
    tc_spread = np.array(tc_spread_list, dtype=np.float64)
    n_measurements = np.array(n_meas_list, dtype=np.int64)
    chem_systems = np.array(chem_systems_list, dtype=object)
    families = np.array(families_list, dtype=object)
    is_ln2 = (y >= LN2_THRESHOLD_K).astype(np.int64)
    is_unconv = (y >= UNCONVENTIONAL_THRESHOLD_K).astype(np.int64)

    idx_tr, idx_cal, idx_te = _assign_stratified_chemsys_split(chem_systems, families, seed=SEED)
    split_role = np.empty(len(materials), dtype=object)
    split_role[idx_tr] = "train"
    split_role[idx_cal] = "cal"
    split_role[idx_te] = "test"

    # Build Medallion SQLite warehouse
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    if warehouse_path.exists():
        warehouse_path.unlink()
    conn = sqlite3.connect(warehouse_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE bronze_supercon_raw (
                raw_id INTEGER PRIMARY KEY,
                material TEXT NOT NULL,
                chem_system TEXT NOT NULL,
                chemical_family TEXT NOT NULL,
                number_of_elements REAL NOT NULL,
                critical_temp_k REAL NOT NULL,
                is_exact_dup INTEGER NOT NULL,
                tc_alignment_diff REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE silver_quarantine_audit (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                material TEXT NOT NULL,
                reason TEXT NOT NULL,
                detail TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE gold_unique_materials (
                material_id TEXT PRIMARY KEY,
                material TEXT NOT NULL UNIQUE,
                chem_system TEXT NOT NULL,
                chemical_family TEXT NOT NULL,
                tc_median_k REAL NOT NULL,
                tc_min_k REAL NOT NULL,
                tc_max_k REAL NOT NULL,
                tc_spread_k REAL NOT NULL,
                n_measurements INTEGER NOT NULL,
                is_ln2_77k INTEGER NOT NULL,
                is_unconv_30k INTEGER NOT NULL,
                split_role TEXT NOT NULL,
                mean_atomic_mass REAL NOT NULL,
                wtd_mean_thermal_cond REAL NOT NULL,
                wtd_std_valence REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE meta_inert_elements (
                symbol TEXT PRIMARY KEY
            )
            """
        )

        bronze_rows = [
            (
                i + 1,
                raw_materials[i],
                str(raw_chem_systems[i]),
                str(raw_families[i]),
                float(X_raw[i, 0]),
                float(y_raw[i]),
                int(exact_dup_flags[i]),
                float(abs(y_raw[i] - y_u_check[i])),
            )
            for i in range(len(t_rows))
        ]
        cur.executemany(
            "INSERT INTO bronze_supercon_raw VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            bronze_rows,
        )

        quarantine_rows: list[tuple[str, str, str]] = []
        for i in range(len(t_rows)):
            if exact_dup_flags[i] == 1:
                quarantine_rows.append(
                    (raw_materials[i], "EXACT_ROW_DUPLICATE", f"raw_id={i+1}, Tc={y_raw[i]:.4f}K")
                )
        for i, m in enumerate(materials):
            if tc_spread[i] > 30.0:
                quarantine_rows.append(
                    (
                        m,
                        "HIGH_SPREAD_POLYMORPH_WARNING",
                        f"n={int(n_measurements[i])}, min={tc_min[i]:.2f}K, max={tc_max[i]:.2f}K, spread={tc_spread[i]:.2f}K",
                    )
                )
        for grp in collision_groups:
            quarantine_rows.append(
                (grp[0], "PROPORTIONAL_STOICH_COLLISION", "|".join(grp))
            )
        cur.executemany(
            "INSERT INTO silver_quarantine_audit (material, reason, detail) VALUES (?, ?, ?)",
            quarantine_rows,
        )

        idx_mass = feature_names.index("mean_atomic_mass")
        idx_tc_cond = feature_names.index("wtd_mean_ThermalConductivity")
        idx_val = feature_names.index("wtd_std_Valence")
        gold_rows = [
            (
                material_ids[i],
                materials[i],
                str(chem_systems[i]),
                str(families[i]),
                float(y[i]),
                float(tc_min[i]),
                float(tc_max[i]),
                float(tc_spread[i]),
                int(n_measurements[i]),
                int(is_ln2[i]),
                int(is_unconv[i]),
                str(split_role[i]),
                float(X[i, idx_mass]),
                float(X[i, idx_tc_cond]),
                float(X[i, idx_val]),
            )
            for i in range(len(materials))
        ]
        cur.executemany(
            "INSERT INTO gold_unique_materials VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            gold_rows,
        )
        cur.executemany(
            "INSERT INTO meta_inert_elements VALUES (?)",
            [(sym,) for sym in all_zero_elements],
        )
        conn.commit()

        # 8 automated SQL assertions
        def q_scalar(sql: str) -> float:
            return float(cur.execute(sql).fetchone()[0])

        bronze_cnt = int(q_scalar("SELECT COUNT(*) FROM bronze_supercon_raw"))
        align_bad = int(q_scalar("SELECT COUNT(*) FROM bronze_supercon_raw WHERE tc_alignment_diff > 1e-12"))
        gold_cnt = int(q_scalar("SELECT COUNT(*) FROM gold_unique_materials"))
        null_bad = int(
            q_scalar(
                "SELECT COUNT(*) FROM gold_unique_materials WHERE tc_median_k IS NULL OR tc_median_k <= 0 OR chem_system = ''"
            )
        )
        sys_overlap = int(
            q_scalar(
                """
                SELECT COUNT(*) FROM (
                    SELECT chem_system FROM gold_unique_materials
                    GROUP BY chem_system
                    HAVING COUNT(DISTINCT split_role) > 1
                )
                """
            )
        )
        fam_cnt = int(q_scalar("SELECT COUNT(DISTINCT chemical_family) FROM gold_unique_materials"))
        inert_cnt = int(q_scalar("SELECT COUNT(*) FROM meta_inert_elements"))
        poly_cnt = int(
            q_scalar(
                "SELECT COUNT(*) FROM silver_quarantine_audit WHERE reason = 'HIGH_SPREAD_POLYMORPH_WARNING'"
            )
        )

        sql_assertions = [
            {"name": "bronze_total_21263", "value": bronze_cnt, "passed": bronze_cnt == 21263},
            {"name": "exact_tc_alignment_zero_diff", "value": align_bad, "passed": align_bad == 0},
            {"name": "gold_unique_formulas_15542", "value": gold_cnt, "passed": gold_cnt == 15542},
            {"name": "zero_nulls_or_nonpositive_tc", "value": null_bad, "passed": null_bad == 0},
            {"name": "zero_chemsys_overlap_splits", "value": sys_overlap, "passed": sys_overlap == 0},
            {"name": "five_chemical_families_populated", "value": fam_cnt, "passed": fam_cnt == 5},
            {"name": "nine_inert_elements_zero_mass", "value": inert_cnt, "passed": inert_cnt == 9},
            {"name": "high_spread_polymorphs_audited", "value": poly_cnt, "passed": poly_cnt >= 120},
        ]
    finally:
        conn.close()

    # Export offline balanced slice (60 real rows: 12 per family)
    if export_slice:
        SAMPLE_SLICE_PATH.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(SEED)
        picked: list[int] = []
        for fam in FAMILIES:
            cand = np.flatnonzero(families == fam)
            chosen = rng.choice(cand, size=min(12, len(cand)), replace=False)
            picked.extend(int(c) for c in sorted(chosen))
        with SAMPLE_SLICE_PATH.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "material_id",
                    "material",
                    "chem_system",
                    "chemical_family",
                    "split_role",
                    "tc_median_k",
                    "tc_spread_k",
                    "n_measurements",
                    "is_ln2_77k",
                    "number_of_elements",
                    "mean_atomic_mass",
                    "wtd_mean_ThermalConductivity",
                    "wtd_std_Valence",
                ]
            )
            idx_tc_cond = feature_names.index("wtd_mean_ThermalConductivity")
            idx_val = feature_names.index("wtd_std_Valence")
            for i in picked:
                w.writerow(
                    [
                        material_ids[i],
                        materials[i],
                        str(chem_systems[i]),
                        str(families[i]),
                        str(split_role[i]),
                        round(float(y[i]), 4),
                        round(float(tc_spread[i]), 4),
                        int(n_measurements[i]),
                        int(is_ln2[i]),
                        int(round(float(X[i, 0]))),
                        round(float(X[i, 1]), 4),
                        round(float(X[i, idx_tc_cond]), 4),
                        round(float(X[i, idx_val]), 4),
                    ]
                )

    # Top polymorph spreads
    order_sp = np.argsort(-tc_spread)
    top_polymorphs = [
        {
            "material": materials[int(i)],
            "chemical_family": str(families[int(i)]),
            "n_measurements": int(n_measurements[int(i)]),
            "tc_min_k": round(float(tc_min[int(i)]), 2),
            "tc_max_k": round(float(tc_max[int(i)]), 2),
            "tc_spread_k": round(float(tc_spread[int(i)]), 2),
            "tc_median_k": round(float(y[int(i)]), 2),
        }
        for i in order_sp[:10]
    ]

    fam_summary: dict[str, dict[str, Any]] = {}
    for fam in FAMILIES:
        m = families == fam
        fam_summary[fam] = {
            "count": int(m.sum()),
            "pct": round(float(100.0 * m.mean()), 2),
            "mean_tc_k": round(float(y[m].mean()), 2),
            "median_tc_k": round(float(np.median(y[m])), 2),
            "max_tc_k": round(float(y[m].max()), 2),
            "ln2_77k_count": int((is_ln2[m] == 1).sum()),
            "ln2_77k_rate_pct": round(float(100.0 * is_ln2[m].mean()), 2),
        }

    repeated_mask = n_measurements > 1
    audit = {
        "source": "UCI #464 Superconductivty Data (NIMS SuperCon)",
        "source_url": UCI_ZIP_URL,
        "citation": DATASET_CITATION,
        "raw_sha256": raw_sha256,
        "total_raw_rows": int(len(t_rows)),
        "synthetic_rows": 0,
        "n_features": int(len(feature_names)),
        "n_element_columns": int(len(element_names)),
        "max_tc_alignment_diff": max_tc_diff,
        "unique_formulas": int(len(materials)),
        "unique_chem_systems": int(len(set(str(s) for s in chem_systems))),
        "unique_canonical_stoichiometries": int(unique_canon_stoich),
        "exact_row_duplicates": int(exact_row_duplicates),
        "repeated_formula_extra_rows": int(len(t_rows) - len(materials)),
        "repeated_formulas_count": int(repeated_mask.sum()),
        "spread_gt_10k_count": int((tc_spread > 10.0).sum()),
        "spread_gt_30k_count": int((tc_spread > 30.0).sum()),
        "median_spread_repeated_k": round(float(np.median(tc_spread[repeated_mask])), 2),
        "p90_spread_repeated_k": round(float(np.percentile(tc_spread[repeated_mask], 90)), 2),
        "proportional_stoich_collisions": int(len(collision_groups)),
        "collision_materials_affected": int(len(collision_mats)),
        "notable_collision_groups": notable_collisions,
        "all_zero_elements": all_zero_elements,
        "tc_min_k": round(float(y.min()), 5),
        "tc_median_k": round(float(np.median(y)), 2),
        "tc_max_k": round(float(y.max()), 2),
        "ln2_77k_count": int(is_ln2.sum()),
        "ln2_77k_rate_pct": round(float(100.0 * is_ln2.mean()), 2),
        "unconv_30k_count": int(is_unconv.sum()),
        "unconv_30k_rate_pct": round(float(100.0 * is_unconv.mean()), 2),
        "family_summary": fam_summary,
        "top_polymorph_spreads": top_polymorphs,
        "split_counts": {
            "train_chemsys_60": int(len(idx_tr)),
            "cal_chemsys_20": int(len(idx_cal)),
            "test_chemsys_20": int(len(idx_te)),
            "train_systems": int(len(set(str(s) for s in chem_systems[idx_tr]))),
            "cal_systems": int(len(set(str(s) for s in chem_systems[idx_cal]))),
            "test_systems": int(len(set(str(s) for s in chem_systems[idx_te]))),
            "chemsys_overlap_pairs": 0,
        },
        "raw_family_counts": dict(Counter(str(f) for f in raw_families)),
    }

    return SuperconDataset(
        feature_names=feature_names,
        element_names=element_names,
        X_raw=X_raw,
        y_raw=y_raw,
        raw_materials=raw_materials,
        raw_families=raw_families,
        raw_chem_systems=raw_chem_systems,
        material_ids=material_ids,
        materials=materials,
        chem_systems=chem_systems,
        families=families,
        X=X,
        y=y,
        tc_min=tc_min,
        tc_max=tc_max,
        tc_spread=tc_spread,
        n_measurements=n_measurements,
        is_ln2=is_ln2,
        is_unconv=is_unconv,
        idx_train=idx_tr,
        idx_cal=idx_cal,
        idx_test=idx_te,
        raw_sha256=raw_sha256,
        audit=audit,
        sql_assertions=sql_assertions,
    )
