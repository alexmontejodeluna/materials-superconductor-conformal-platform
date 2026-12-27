"""Central configuration constants for supercon_materials_ai."""

from pathlib import Path

AUTHOR = "Alejandro Montejo de Luna"
VERSION = "1.0.0"
PLATFORM_NAME = "materials-superconductor-conformal-platform"
SEED = 2026

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
EXPECTED_RAW_SHA256 = "87f4490d73390ff94ee01dbf0d7d32abc80b22f2c803d471765cfc46a9f6371e"
DATASET_CITATION = (
    "Hamidieh, K. (2018). A data-driven statistical model for predicting the critical "
    "temperature of a superconductor. Computational Materials Science, 154, 346-354. "
    "UCI Machine Learning Repository #464 (NIMS SuperCon). "
    "https://doi.org/10.24432/C53P47 (CC BY 4.0)."
)

LN2_THRESHOLD_K = 77.0
UNCONVENTIONAL_THRESHOLD_K = 30.0
FAMILIES = [
    "Cuprate",
    "Iron_Based",
    "Boride_Carbide",
    "Niobium_Alloy",
    "Other_Conventional",
]

# Illustrative R&D laboratory screening economics (NOT official laboratory pricing).
# Net cost if skipping a true LN2 (Tc >= 77 K) candidate: €12,000 missed discovery.
# Lab synthesis + cryostat measurement cost (TP or FP): €600 per candidate.
# Bayes break-even: synthesize when p * 12,000 >= 600  <=>  p >= 600 / 12,000 = 0.05.
MISSED_LN2_EUR = 12000.0
SYNTHESIS_TEST_EUR = 600.0
DFT_PRESCREEN_EUR = 45.0
BAYES_P_STAR = SYNTHESIS_TEST_EUR / MISSED_LN2_EUR

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_ZIP_PATH = DATA_RAW_DIR / "superconductivty_data.zip"
RESULTS_DIR = REPO_ROOT / "results"
WAREHOUSE_PATH = RESULTS_DIR / "warehouse.sqlite"
LEDGER_PATH = RESULTS_DIR / "audit_ledger.sqlite"
METRICS_PATH = RESULTS_DIR / "metrics.json"
SERVING_MODEL_PATH = RESULTS_DIR / "serving_model.json"
BENCHMARK_CSV_PATH = RESULTS_DIR / "supercon_benchmark.csv"
DOSSIER_PATH = RESULTS_DIR / "superconductor_materials_dossier.md"
ASSETS_DIR = REPO_ROOT / "assets"
DOCS_DIR = REPO_ROOT / "docs"
STUDIO_PATH = DOCS_DIR / "index.html"
EXAMPLES_DIR = REPO_ROOT / "examples"
SAMPLE_SLICE_PATH = EXAMPLES_DIR / "sample_uci464_slice.csv"
SAMPLE_MATERIAL_PATH = EXAMPLES_DIR / "sample_material.json"
