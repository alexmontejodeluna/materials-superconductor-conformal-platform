# Arquitectura — Materials Superconductor Conformal Platform v1.0.0

**Autor:** Alejandro Montejo de Luna

```text
UCI #464 Zip (SHA-256 verificado)
  ├── train.csv (21,263 × 82) + unique_m.csv (21,263 × 88)
  ▼
data/loader.py → Medallion SQLite (results/warehouse.sqlite)
  ├── bronze_supercon_raw (21,263 filas, diff alineamiento Tc = 0.0)
  ├── silver_quarantine_audit (duplicados, polimorfos >30 K, 345 colisiones)
  └── gold_unique_materials (15,542 fórmulas, 3,365 sistemas, split 60/20/20 estratificado sin solapamiento)
  ▼
evaluation/benchmark.py (100% NumPy puro)
  ├── Escalera L1→L2→L3 + CV 5-Fold GroupKFold (chem_system)
  ├── LOFO (4 familias) + OOD SVD PCA+Mahalanobis
  ├── Conformal Regresión 90%: Split / Locally-Scaled OOF (2-fold interno) / Mondrian Familia
  └── Cribado LN2 (≥77 K): IRLS+Platt / HistGBT+Platt + Conformal 95% Marginal/Mondrian
  ▼
Artefactos reproducibles
  ├── results/metrics.json · results/serving_model.json · results/supercon_benchmark.csv
  ├── results/audit_ledger.sqlite (cadena SHA-256 append-only)
  ├── results/superconductor_materials_dossier.md
  ├── assets/*.png (3 gráficos × 4 paneles, 180 dpi)
  ├── docs/index.html (Studio interactivo offline de 7 pestañas, 0 CDN)
  └── FastAPI (15 endpoints) + CLI (supercon-ops) + Docker + CI (Python 3.11/3.12)
```

## Decisiones de diseño clave
- **Cero `pickle` en servicio:** `results/serving_model.json` serializa coeficientes lineales, cuantiles conformales y proyección SVD en JSON auditable.
- **Cero red en CI:** `tests/` valida artefactos guardados, contratos FastAPI/CLI, invariantes matemáticos y ledger SHA-256 de forma 100 % offline.
- **Escala local sin fuga:** la magnitud residual `σ_hat(x)` en `LocallyScaledConformalReg` se ajusta sobre residuos **out-of-fold** agrupados en 2 folds por `chem_system` dentro de `train`.
