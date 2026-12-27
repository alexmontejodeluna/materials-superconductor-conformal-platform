"""CLI commands: run-all, verify-saved, score, serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from supercon_materials_ai.api.app import MaterialScoreRequest, score_material_payload
from supercon_materials_ai.config import (
    ASSETS_DIR,
    DOSSIER_PATH,
    LEDGER_PATH,
    METRICS_PATH,
    SERVING_MODEL_PATH,
    STUDIO_PATH,
)
from supercon_materials_ai.governance.ledger import verify_ledger


def cmd_verify_saved() -> dict[str, object]:
    for p in (METRICS_PATH, SERVING_MODEL_PATH, DOSSIER_PATH, STUDIO_PATH, LEDGER_PATH):
        if not p.exists():
            raise FileNotFoundError(f"Missing saved artifact: {p}")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    for ch in metrics["charts"]:
        cp = ASSETS_DIR / ch
        if not cp.exists() or cp.stat().st_size == 0:
            raise FileNotFoundError(f"Missing chart: {cp}")
    led = verify_ledger(LEDGER_PATH)
    ok = bool(led["valid"]) and all(a["passed"] for a in metrics["sql_assertions"])
    return {"verified": ok, "sql_assertions_passed": sum(1 for a in metrics["sql_assertions"] if a["passed"]), "ledger": led}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="supercon-ops", description="Materials Superconductor Conformal Platform CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run-all", help="Download/verify UCI #464, build warehouse, train, evaluate, render charts & Studio.")
    sub.add_parser("verify-saved", help="Verify saved JSON, SQLite SHA-256 ledger, charts, dossier, and Studio offline.")
    p_sc = sub.add_parser("score", help="Score a material JSON payload using serving_model.json.")
    p_sc.add_argument("json_path", type=str)
    p_sv = sub.add_parser("serve", help="Run FastAPI server with uvicorn.")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.cmd == "run-all":
        from supercon_materials_ai.pipeline import run_all_pipeline

        res = run_all_pipeline()
        print(json.dumps({"status": "ok", "ledger": res["ledger"], "charts": res["charts"]}, ensure_ascii=False))
        return 0
    if args.cmd == "verify-saved":
        res = cmd_verify_saved()
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res["verified"] else 1
    if args.cmd == "score":
        raw = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
        req = MaterialScoreRequest(**raw)
        print(json.dumps(score_material_payload(req), ensure_ascii=False))
        return 0
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("supercon_materials_ai.api.app:app", host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
