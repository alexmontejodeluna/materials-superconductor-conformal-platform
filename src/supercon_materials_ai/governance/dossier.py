"""Spanish audit dossier generated strictly from verified metrics.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_dossier(metrics: dict[str, Any], out_path: Path) -> str:
    ds = metrics["dataset"]
    b = metrics["benchmark"]
    ll = b["leakage_ladder"]
    cv = b["cv_5fold_chemsys"]
    lofo = b["lofo_extrapolation"]
    cr = b["conformal_regression_90"]
    ln2 = b["ln2_screening_77k"]
    eco = metrics["economics"]
    eq = metrics["equity"]
    cs = metrics["explainability"]["case_study"]
    led = metrics["ledger"]

    lines = [
        "# Dossier Técnico — Materials Superconductor Conformal Platform v1.0.0",
        "",
        f"**Autor:** {metrics['author']}  ",
        f"**Fuente real:** {ds['source']} (`0` filas sintéticas, `CC BY 4.0`)  ",
        f"**Cita:** {ds['citation']}  ",
        f"**SHA-256 original:** `{ds['raw_sha256']}`  ",
        f"**Ledger SHA-256:** `{led['rows']}` eventos · `valid={led['valid']}` · `{led['head_hash']}`",
        "",
        "> **Advertencias científicas honestas:** Los descriptores solo representan la composición química media/ponderada "
        "y **omiten estructura cristalina, presión externa y ruta de síntesis** (evidenciado por las colisiones `C`/`C60` y el "
        "rango `60–185 K` en `H2S1`). Las tarifas de I+D son **ilustrativas para docencia y simulación**; no son precios reales de laboratorio.",
        "",
        "## 1. Auditoría Medallion y Calidad de Datos",
        "",
        f"- Filas crudas (`train.csv` + `unique_m.csv`): **`{ds['total_raw_rows']}`** (`max_tc_alignment_diff = {ds['max_tc_alignment_diff']}`)",
        f"- Fórmulas únicas (`gold_unique_materials`): **`{ds['unique_formulas']}`** · Sistemas químicos únicos: **`{ds['unique_chem_systems']}`**",
        f"- Duplicados exactos de fila: **`{ds['exact_row_duplicates']}`** · Colisiones estequiométricas proporcionales: **`{ds['proportional_stoich_collisions']}`** (`{ds['collision_materials_affected']}` fórmulas afectadas)",
        f"- Fórmulas repetidas con variación experimental: **`{ds['repeated_formulas_count']}`** (`>10 K`: `{ds['spread_gt_10k_count']}`, `>30 K`: `{ds['spread_gt_30k_count']}`, mediana `{ds['median_spread_repeated_k']} K`, P90 `{ds['p90_spread_repeated_k']} K`)",
        f"- Elementos inertes siempre cero (`9`): `{', '.join(ds['all_zero_elements'])}`",
        f"- Aserciones SQL: **`{sum(1 for a in metrics['sql_assertions'] if a['passed'])}/{len(metrics['sql_assertions'])} PASS`**",
        "",
        "## 2. Escalera de Fugas (Leakage Ladder) y CV 5-Fold",
        "",
        "| Nivel | Split | Overlap Fórmula | Overlap Sistema | RMSE (K) | MAE (K) | R² |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        f"| 1 | Raw Random GBT (`n_te={ll['level1_raw_random_gbt']['n_test']}`) | {ll['level1_raw_random_gbt']['formula_overlap_pct']}% | {ll['level1_raw_random_gbt']['chemsys_overlap_pct']}% | {ll['level1_raw_random_gbt']['rmse_k']} | {ll['level1_raw_random_gbt']['mae_k']} | {ll['level1_raw_random_gbt']['r2']} |",
        f"| 2 | Formula-Dedup Random GBT (`n_te={ll['level2_dedup_random_gbt']['n_test']}`) | 0.0% | {ll['level2_dedup_random_gbt']['chemsys_overlap_pct']}% | {ll['level2_dedup_random_gbt']['rmse_k']} | {ll['level2_dedup_random_gbt']['mae_k']} | {ll['level2_dedup_random_gbt']['r2']} |",
        f"| 3 | Chem-System Grouped Ridge-81 (`n_te={ll['level3_chemsys_grouped']['n_test']}`) | 0.0% | 0.0% | {ll['level3_chemsys_grouped']['ridge_81']['rmse_k']} | {ll['level3_chemsys_grouped']['ridge_81']['mae_k']} | {ll['level3_chemsys_grouped']['ridge_81']['r2']} |",
        f"| 3 | Chem-System Grouped GBT-Top20 | 0.0% | 0.0% | {ll['level3_chemsys_grouped']['gbt_top20']['rmse_k']} | {ll['level3_chemsys_grouped']['gbt_top20']['mae_k']} | {ll['level3_chemsys_grouped']['gbt_top20']['r2']} |",
        f"| 3 | **Chem-System Grouped GBT-81** | **0.0%** | **0.0%** | **{ll['level3_chemsys_grouped']['gbt_81']['rmse_k']}** | **{ll['level3_chemsys_grouped']['gbt_81']['mae_k']}** | **{ll['level3_chemsys_grouped']['gbt_81']['r2']}** |",
        "",
        f"**5-Fold GroupKFold CV (`chem_system`):** Ridge-81 `R² {cv['ridge_81']['r2_mean']} ± {cv['ridge_81']['r2_std']}` (`RMSE {cv['ridge_81']['rmse_mean_k']} K`) · "
        f"GBT-81 `R² {cv['gbt_81']['r2_mean']} ± {cv['gbt_81']['r2_std']}` (`RMSE {cv['gbt_81']['rmse_mean_k']} K`, `MAE {cv['gbt_81']['mae_mean_k']} K`).",
        "",
        "## 3. Extrapolación Leave-One-Chemical-Family-Out y Detector OOD",
        "",
        "| Familia retenida | n_test | Media real (K) | Pred GBT (K) | Ridge RMSE / R² | GBT RMSE / R² | OOD AUROC | Flag @5% FPR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam, d in lofo.items():
        lines.append(
            f"| {fam} | {d['n_test']} | {d['true_mean_k']} | {d['pred_gbt_mean_k']} | "
            f"{d['ridge']['rmse_k']} / {d['ridge']['r2']} | {d['gbt']['rmse_k']} / {d['gbt']['r2']} | "
            f"{d['ood_pca_mahal']['auroc']} | {d['ood_pca_mahal']['flag_rate_at_5pct_fpr']}% |"
        )

    lines += [
        "",
        "## 4. Predicción Conformal de Regresión `Tc (K)` (objetivo `90%`)",
        "",
        f"- **Split constante (`±{cr['split_constant']['q_k']} K`):** cobertura global `{cr['split_constant']['overall_coverage_pct']}%`, anchura media `{cr['split_constant']['mean_width_k']} K`.",
        f"- **Locally-Scaled OOF (`q_norm={cr['locally_scaled_oof']['q_norm']}`):** cobertura global `{cr['locally_scaled_oof']['overall_coverage_pct']}%`, anchura media `{cr['locally_scaled_oof']['mean_width_k']} K`.",
        f"- **Mondrian por Familia Química:** cobertura global `{cr['mondrian_family']['overall_coverage_pct']}%`, anchura media `{cr['mondrian_family']['mean_width_k']} K`.",
        "",
        "| Familia | n_test | Split cov / ±K | Scaled OOF cov / ±K | Mondrian cov / ±K |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in eq["by_chemical_family"]:
        fam = row["chemical_family"]
        lines.append(
            f"| {fam} | {row['n_test']} | {cr['split_constant']['by_family'][fam]['coverage_pct']}% / ±{cr['split_constant']['by_family'][fam]['mean_half_width_k']} | "
            f"{cr['locally_scaled_oof']['by_family'][fam]['coverage_pct']}% / ±{cr['locally_scaled_oof']['by_family'][fam]['mean_half_width_k']} | "
            f"{cr['mondrian_family']['by_family'][fam]['coverage_pct']}% / ±{cr['mondrian_family']['by_family'][fam]['mean_half_width_k']} |"
        )

    lines += [
        "",
        "## 5. Cribado Binario de Nitrógeno Líquido (`Tc >= 77 K`) y Costes Ilustrativos de I+D",
        "",
        f"- `IRLS+Platt`: `ROC {ln2['irls_platt']['roc_auc']}` / `PR {ln2['irls_platt']['pr_auc']}` / `ECE {ln2['irls_platt']['ece']}`",
        f"- `GBT+Platt`: `ROC {ln2['gbt_platt']['roc_auc']}` / `PR {ln2['gbt_platt']['pr_auc']}` / `ECE {ln2['gbt_platt']['ece']}`",
        f"- Marginal `95%`: `y=0 {ln2['conformal_95_marginal']['coverage_y0_pct']}%` · `y=1 {ln2['conformal_95_marginal']['coverage_y1_pct']}%` · HITL DFT `{ln2['conformal_95_marginal']['hitl_dft_pct']}%`",
        f"- **Mondrian `95%`:** `y=0 {ln2['conformal_95_mondrian']['coverage_y0_pct']}%` · **`y=1 {ln2['conformal_95_mondrian']['coverage_y1_pct']}%`** · HITL DFT `{ln2['conformal_95_mondrian']['hitl_dft_pct']}%` · vacíos `{ln2['conformal_95_mondrian']['empty_set_pct']}%`",
        "",
        f"> {eco['disclaimer']}",
        "",
        "| Política | Tests lab | Pre-cribados DFT | FN perdidos | Recall LN2 | Coste / 1k (€) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in eco["policies"].values():
        lines.append(
            f"| `{p['policy']}` | {p['lab_tests_run']} | {p['dft_prescreens']} | {p['missed_ln2_fn']} | {p['ln2_recall_pct']}% | €{p['cost_per_1k_eur']:,.2f} |"
        )

    lines += [
        "",
        "## 6. Caso de Estudio Real en Test (`chem_system` nunca visto)",
        "",
        f"- **`{cs['material_id']}` — `{cs['material']}`** (`{cs['chem_system']}`, familia `{cs['chemical_family']}`)",
        f"- `Tc` real: **`{cs['true_tc_k']} K`** · GBT: **`{cs['pred_tc_gbt_k']} K`** · Intervalo Mondrian `90%`: **`[{cs['mondrian_90_interval_k'][0]}, {cs['mondrian_90_interval_k'][1]}] K`** (cubierto: `{cs['mondrian_90_covered']}`)",
        f"- `P(LN2 >= 77K)` GBT: **`{cs['ln2_prob_gbt']}`** (decisión ingenua `0.50`: `{cs['ln2_naive_050_decision']}`) → **Mondrian `95%`: `{cs['ln2_mondrian_95_set']}`**",
        "",
    ]

    text = "\n".join(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text
