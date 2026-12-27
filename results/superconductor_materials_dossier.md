# Dossier Técnico — Materials Superconductor Conformal Platform v1.0.0

**Autor:** Alejandro Montejo de Luna  
**Fuente real:** UCI #464 Superconductivty Data (NIMS SuperCon) (`0` filas sintéticas, `CC BY 4.0`)  
**Cita:** Hamidieh, K. (2018). A data-driven statistical model for predicting the critical temperature of a superconductor. Computational Materials Science, 154, 346-354. UCI Machine Learning Repository #464 (NIMS SuperCon). https://doi.org/10.24432/C53P47 (CC BY 4.0).  
**SHA-256 original:** `87f4490d73390ff94ee01dbf0d7d32abc80b22f2c803d471765cfc46a9f6371e`  
**Ledger SHA-256:** `55` eventos · `valid=True` · `de13089157abff42f67bfeb7dafd3c4b28188e6e92e670fdc60dd47e421df548`

> **Advertencias científicas honestas:** Los descriptores solo representan la composición química media/ponderada y **omiten estructura cristalina, presión externa y ruta de síntesis** (evidenciado por las colisiones `C`/`C60` y el rango `60–185 K` en `H2S1`). Las tarifas de I+D son **ilustrativas para docencia y simulación**; no son precios reales de laboratorio.

## 1. Auditoría Medallion y Calidad de Datos

- Filas crudas (`train.csv` + `unique_m.csv`): **`21263`** (`max_tc_alignment_diff = 0.0`)
- Fórmulas únicas (`gold_unique_materials`): **`15542`** · Sistemas químicos únicos: **`3365`**
- Duplicados exactos de fila: **`66`** · Colisiones estequiométricas proporcionales: **`345`** (`717` fórmulas afectadas)
- Fórmulas repetidas con variación experimental: **`2261`** (`>10 K`: `545`, `>30 K`: `126`, mediana `2.5 K`, P90 `21.5 K`)
- Elementos inertes siempre cero (`9`): `He, Ne, Ar, Kr, Xe, Pm, Po, At, Rn`
- Aserciones SQL: **`8/8 PASS`**

## 2. Escalera de Fugas (Leakage Ladder) y CV 5-Fold

| Nivel | Split | Overlap Fórmula | Overlap Sistema | RMSE (K) | MAE (K) | R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Raw Random GBT (`n_te=4253`) | 34.23% | 92.57% | 13.0 | 8.9 | 0.8566 |
| 2 | Formula-Dedup Random GBT (`n_te=3109`) | 0.0% | 89.03% | 13.75 | 9.42 | 0.835 |
| 3 | Chem-System Grouped Ridge-81 (`n_te=3025`) | 0.0% | 0.0% | 18.17 | 13.37 | 0.6666 |
| 3 | Chem-System Grouped GBT-Top20 | 0.0% | 0.0% | 16.54 | 11.12 | 0.7237 |
| 3 | **Chem-System Grouped GBT-81** | **0.0%** | **0.0%** | **14.95** | **10.0** | **0.7742** |

**5-Fold GroupKFold CV (`chem_system`):** Ridge-81 `R² 0.7114 ± 0.0099` (`RMSE 18.09 K`) · GBT-81 `R² 0.8062 ± 0.019` (`RMSE 14.82 K`, `MAE 10.15 K`).

## 3. Extrapolación Leave-One-Chemical-Family-Out y Detector OOD

| Familia retenida | n_test | Media real (K) | Pred GBT (K) | Ridge RMSE / R² | GBT RMSE / R² | OOD AUROC | Flag @5% FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cuprate | 7598 | 58.79 | 20.54 | 50.89 / -1.7104 | 48.09 / -1.4206 | 0.945 | 58.69% |
| Iron_Based | 1249 | 21.14 | 5.9 | 15.73 / -0.6207 | 19.86 / -1.5832 | 0.6441 | 0.0% |
| Boride_Carbide | 778 | 12.57 | 11.96 | 14.46 / -0.5297 | 14.34 / -0.5041 | 0.8075 | 5.66% |
| Niobium_Alloy | 1041 | 10.0 | 5.31 | 9.31 / -1.5091 | 8.23 / -0.9593 | 0.68 | 1.83% |

## 4. Predicción Conformal de Regresión `Tc (K)` (objetivo `90%`)

- **Split constante (`±22.33 K`):** cobertura global `87.87%`, anchura media `44.67 K`.
- **Locally-Scaled OOF (`q_norm=1.802`):** cobertura global `87.67%`, anchura media `36.97 K`.
- **Mondrian por Familia Química:** cobertura global `85.98%`, anchura media `37.94 K`.

| Familia | n_test | Split cov / ±K | Scaled OOF cov / ±K | Mondrian cov / ±K |
| --- | ---: | ---: | ---: | ---: |
| Cuprate | 1423 | 75.33% / ±22.33 | 85.59% / ±28.01 | 85.03% / ±29.0 |
| Iron_Based | 271 | 97.05% / ±22.33 | 86.35% / ±14.46 | 86.72% / ±15.92 |
| Boride_Carbide | 147 | 99.32% / ±22.33 | 91.16% / ±12.64 | 80.95% / ±11.65 |
| Niobium_Alloy | 200 | 100.0% / ±22.33 | 70.5% / ±7.85 | 83.5% / ±8.82 |
| Other_Conventional | 984 | 99.29% / ±22.33 | 94.0% / ±8.85 | 88.41% / ±8.45 |

## 5. Cribado Binario de Nitrógeno Líquido (`Tc >= 77 K`) y Costes Ilustrativos de I+D

- `IRLS+Platt`: `ROC 0.9414` / `PR 0.6835` / `ECE 0.0229`
- `GBT+Platt`: `ROC 0.9466` / `PR 0.7066` / `ECE 0.0195`
- Marginal `95%`: `y=0 97.16%` · `y=1 77.07%` · HITL DFT `8.53%`
- **Mondrian `95%`:** `y=0 93.47%` · **`y=1 97.4%`** · HITL DFT `16.17%` · vacíos `0.0%`

> Tarifas ilustrativas de I+D para docencia y simulación (€12,000 descubrimiento Tc≥77K perdido, €600 síntesis/criostato por candidato, €45 pre-cribado DFT conformal); NO son precios reales de laboratorio. La política Mondrian+HITL supone que el pre-cribado DFT resuelve con precisión los conjuntos ambiguos {0,1}.

| Política | Tests lab | Pre-cribados DFT | FN perdidos | Recall LN2 | Coste / 1k (€) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `synthesize_none` | 0 | 0 | 423 | 0.0% | €1,678,016.53 |
| `synthesize_all` | 3025 | 0 | 0 | 100.0% | €600,000.00 |
| `cuprate_heuristic` | 1423 | 0 | 2 | 99.53% | €290,181.82 |
| `gbt_050` | 410 | 0 | 152 | 64.07% | €684,297.52 |
| `irls_bayes_pstar` | 1135 | 0 | 8 | 98.11% | €256,859.50 |
| `gbt_bayes_pstar` | 1072 | 0 | 7 | 98.35% | €240,396.69 |
| `gbt_mondrian95_hitl` | 459 | 489 | 11 | 97.4% | €141,952.07 |

## 6. Caso de Estudio Real en Test (`chem_system` nunca visto)

- **`MAT-05007` — `Ge0.4Cu0.6Sr2Ca1.7Y0.3Cu3O9.3`** (`O-Ca-Cu-Ge-Sr-Y`, familia `Cuprate`)
- `Tc` real: **`77.0 K`** · GBT: **`63.31 K`** · Intervalo Mondrian `90%`: **`[34.31, 92.32] K`** (cubierto: `True`)
- `P(LN2 >= 77K)` GBT: **`0.351`** (decisión ingenua `0.50`: `<77K`) → **Mondrian `95%`: `['<77K', '>=77K']`**
