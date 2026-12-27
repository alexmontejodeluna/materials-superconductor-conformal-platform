# Materials Superconductor Conformal Platform v1.0.0

**Real-data Materials Informatics & Scientific ML flagship** on **UCI #464 Superconductivty Data** (`21,263` real experimental superconductors from NIMS Japan, Kam Hamidieh 2018, DOI `10.24432/C53P47`, `CC BY 4.0`, **`0` synthetic rows**).

- **Author:** Alejandro Montejo de Luna
- **Interactive Offline Studio (ES, 7 tabs, zero CDN):** [https://alexmontejodeluna.github.io/materials-superconductor-conformal-platform/](https://alexmontejodeluna.github.io/materials-superconductor-conformal-platform/)
- **Spanish Teaching Pack (`16 h`):** [docs/guia_docente_16h.md](docs/guia_docente_16h.md) · [Rúbrica](docs/rubrica_materiales_ia.md) · [Arquitectura](docs/arquitectura_materiales_conformal.md) · [Dossier](results/superconductor_materials_dossier.md)
- **License:** MIT (code) · CC BY 4.0 (dataset attribution below)

> **Honest scientific & economic disclaimers:**
> 1. Composition-only descriptors (`81` summary features) **omit crystal structure, external pressure, and synthesis route** — directly proven by `345` proportional stoichiometry collisions (e.g. `C = C1 = C60 = C70`) and `126` repeated formulas whose measured `Tc` varies by `> 30 K` (up to `125.0 K` for `H2S1` across pressure regimes, `99.7 K` for `Y1Ba2Cu3O7` across `110` measurements).
> 2. R&D screening tariffs (`€12,000` missed `Tc ≥ 77 K` discovery, `€600` synthesis/cryostat test, `€45` conformal DFT pre-screen) are **illustrative for teaching & simulation — NOT official laboratory pricing**. The `Mondrian 95%+DFT` policy assumes DFT pre-screening resolves ambiguous `{"<77K", ">=77K"}` sets accurately.

---

## Visual Overview

![Leakage Ladder, LOFO Collapse, OOD PCA+Mahalanobis & Polymorph Spreads](assets/supercon_leakage_and_lofo.png)

![Conformal 90% Regression Intervals & LN2 >=77 K R&D Screening](assets/supercon_conformal_and_ln2.png)

![Predictions, Descriptor Drivers, Tc Regimes & Held-Out Rescue Case](assets/supercon_regimes_and_case.png)

---

## Key Verified Findings (`results/metrics.json`)

- **Medallion SQLite Audit (`8/8` SQL assertions `PASS`, `raw_sha256: 87f4490d...`):** `21,263` raw rows aligned with `unique_m.csv` (`max_tc_alignment_diff = 0.0`) → `15,542` unique formulas, `3,365` chemical systems, `66` exact duplicates quarantined, `345` proportional stoichiometry collisions (`717` formulas affected), `9` inert zero-mass elements (`He, Ne, Ar, Kr, Xe, Pm, Po, At, Rn`), `2,261` repeated formulas (`median spread 2.5 K`, `P90 21.5 K`).
- **3-Level Chemical Leakage Ladder (`Tc` regression):**

| Level | Split | Formula Overlap | Chem-System Overlap | RMSE (K) | MAE (K) | R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| L1 | Raw Random GBT (`n_te=4,253`) | `34.23%` | `92.57%` | `13.0` | `8.9` | `0.8566` |
| L2 | Formula-Dedup Random GBT (`n_te=3,109`) | `0.0%` | `89.03%` | `13.75` | `9.42` | `0.835` |
| L3 | Chem-System Grouped Ridge-81 (`n_te=3,025`) | `0.0%` | `0.0%` | `18.17` | `13.37` | `0.6666` |
| L3 | Chem-System Grouped GBT-Top20 | `0.0%` | `0.0%` | `16.54` | `11.12` | `0.7237` |
| L3 | **Chem-System Grouped GBT-81** | **`0.0%`** | **`0.0%`** | **`14.95`** | **`10.0`** | **`0.7742`** |

- **5-Fold GroupKFold CV (`chem_system`):** `Ridge-81` `R² 0.7114 ± 0.0099` (`RMSE 18.09 ± 0.47 K`) · **`GBT-81` `R² 0.8062 ± 0.019`** (`RMSE 14.82 ± 0.91 K`, `MAE 10.15 K`).
- **Leave-One-Chemical-Family-Out (`LOFO`) & OOD PCA+Mahalanobis:** Every held-out family collapses to negative `R²` (`Cuprate`: Ridge `50.89 K / -1.7104`, GBT `48.09 K / -1.4206`; `Iron_Based`: Ridge `15.73 K / -0.6207`, GBT `19.86 K / -1.5832`; `Boride_Carbide`: GBT `14.34 K / -0.5041`; `Niobium_Alloy`: GBT `8.23 K / -0.9593`). PCA+Mahalanobis flags `Cuprate` strongly (**`0.945` AUROC**, `58.69%` @ 5% FPR) and `Boride_Carbide` (`0.8075` AUROC, `5.66%`), yet exhibits a severe blind spot on **`Iron_Based` (`0.6441` AUROC, `0.0%` @ 5% FPR)** and `Niobium_Alloy` (`0.68`, `1.83%`).
- **Regression Conformal `90%` (`chem_system` test set):**
  - **Split constant (`±22.33 K`):** `87.87%` overall (`mean_width 44.67 K`), under-covering `Cuprate` (`75.33%`) while over-covering `Niobium_Alloy` (`100.0%`, `±22.33 K`).
  - **Locally-Scaled OOF (`2-fold` grouped residuals inside `train`, `q_norm=1.802`):** `87.67%` overall (`mean_width 36.97 K`; `Cuprate 85.59% / ±28.01 K`, `Other_Conventional 94.0% / ±8.85 K`, `Niobium_Alloy 70.5% / ±7.85 K`).
  - **Mondrian by Family:** `85.98%` overall (`mean_width 37.94 K`; `Cuprate 85.03% / ±29.0 K`, `Iron_Based 86.72% / ±15.92 K`, `Boride_Carbide 80.95% / ±11.65 K`, `Niobium_Alloy 83.5% / ±8.82 K`, `Other_Conventional 88.41% / ±8.45 K`).
- **Liquid-Nitrogen Screening (`Tc ≥ 77 K`, `13.98%` test prevalence, `423/3,025`):**
  - `IRLS+Platt`: `0.9414 ROC / 0.6835 PR / 0.0229 ECE` (`0.0677` Brier).
  - **`GBT+Platt`:** `0.9466 ROC / 0.7066 PR / 0.0195 ECE` (`0.0643` Brier).
  - Conformal `95%`: Marginal `y=1 77.07%` (`y=0 97.16%`, `8.53%` HITL DFT) → **Mondrian `y=1 97.4%`** (`y=0 93.47%`, `16.17%` HITL DFT, **`0.0%` empty**).
- **Illustrative R&D Screening Cost *(NOT real lab pricing)*:** `synthesize_none €1,678,016.53/1k` · `gbt_050 €684,297.52/1k` (`64.07%` recall) · `synthesize_all €600,000.00/1k` · `cuprate_heuristic €290,181.82/1k` · `irls_bayes_pstar €256,859.50/1k` · `gbt_bayes_pstar €240,396.69/1k` (`98.35%` recall) · **`gbt_mondrian95_hitl €141,952.07/1k` (`97.4%` recall, `459` lab tests, `489` DFT pre-screens)**.
- **Real Held-Out Case Study (`MAT-05007` · `Ge0.4Cu0.6Sr2Ca1.7Y0.3Cu3O9.3`, unseen `O-Ca-Cu-Ge-Sr-Y`, `Cuprate`):** True `Tc = 77.0 K`, GBT `63.31 K`, Ridge `75.25 K`, Mondrian `90%` **`[34.31, 92.32] K`** (`covered=true`), `P(LN2) = 0.351` (naive `0.50` misses it as `<77K`), rescued by **Mondrian `95%`** into **`["<77K", ">=77K"]`**.
- **Tamper-Evident Audit Ledger:** `55` SHA-256 chained events, `valid=true`, head hash `de13089157abff42f67bfeb7dafd3c4b28188e6e92e670fdc60dd47e421df548`.

---

## Quickstart (CLI, FastAPI, Docker & Offline Tests)

```bash
pip install -e ".[dev]"

# Verify committed artifacts & SHA-256 ledger (offline, zero download)
supercon-ops verify-saved

# Score a real held-out material payload (no pickle, pure JSON serving_model.json)
supercon-ops score examples/sample_material.json

# Run 20 offline tests across 6 suites
python -m pytest -v

# Start 15-endpoint FastAPI service (or via Docker Compose)
supercon-ops serve --port 8000
docker compose up --build

# Full end-to-end rebuild (downloads & SHA-256 verifies UCI #464 zip)
supercon-ops run-all
```

---

## Dataset Citation

> Hamidieh, K. (2018). *A data-driven statistical model for predicting the critical temperature of a superconductor.* Computational Materials Science, 154, 346–354. UCI Machine Learning Repository #464 (NIMS SuperCon). [https://doi.org/10.24432/C53P47](https://doi.org/10.24432/C53P47) (`CC BY 4.0`).

---

## License & Author

MIT License © 2026 **Alejandro Montejo de Luna**.
