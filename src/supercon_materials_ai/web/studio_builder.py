"""Build self-contained offline 7-tab interactive Spanish Studio (docs/index.html)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_studio_html(metrics: dict[str, Any], serving_model: dict[str, Any], out_path: Path) -> None:
    payload = {
        "metrics": metrics,
        "serving": {
            "feature_names": serving_model["feature_names"],
            "ridge_reg": serving_model["ridge_reg"],
            "irls_ln2": serving_model["irls_ln2"],
            "mondrian_90_q_by_family_k": serving_model["mondrian_90_q_by_family_k"],
            "ln2_mondrian_95": serving_model["ln2_mondrian_95"],
        },
    }
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Materials Superconductor Conformal Studio — UCI #464</title>
<style>
  :root {{
    --bg: #f1f5f9;
    --card: #ffffff;
    --navy: #0f172a;
    --slate: #475569;
    --blue: #2563eb;
    --teal: #0d9488;
    --amber: #d97706;
    --red: #dc2626;
    --border: #e2e8f0;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--navy); line-height: 1.5; }}
  header {{ background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%); color: #fff; padding: 1.4rem 1.5rem 1.1rem; }}
  header h1 {{ margin: 0 0 .35rem; font-size: 1.45rem; }}
  header p {{ margin: 0; font-size: .92rem; color: #cbd5e1; }}
  .badge {{ display: inline-block; background: rgba(255,255,255,.16); padding: .18rem .55rem; border-radius: 999px; font-size: .74rem; margin-right: .35rem; margin-top: .5rem; }}
  nav.tabs {{ display: flex; flex-wrap: wrap; gap: .35rem; background: #fff; border-bottom: 1px solid var(--border); padding: .6rem 1rem; position: sticky; top: 0; z-index: 10; }}
  nav.tabs button {{ border: 1px solid var(--border); background: #f8fafc; color: var(--navy); padding: .45rem .8rem; border-radius: .5rem; cursor: pointer; font-size: .84rem; font-weight: 600; }}
  nav.tabs button.active {{ background: var(--navy); color: #fff; border-color: var(--navy); }}
  main {{ max-width: 1180px; margin: 1.1rem auto 2.5rem; padding: 0 1rem; }}
  section.tab {{ display: none; }}
  section.tab.active {{ display: block; }}
  .grid {{ display: grid; gap: .9rem; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); margin-bottom: 1rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: .75rem; padding: 1rem 1.1rem; box-shadow: 0 1px 2px rgba(15,23,42,.04); margin-bottom: 1rem; }}
  .kpi-val {{ font-size: 1.55rem; font-weight: 800; color: var(--blue); }}
  .kpi-lbl {{ font-size: .78rem; color: var(--slate); text-transform: uppercase; letter-spacing: .04em; }}
  .warn {{ background: #fef3c7; border-left: 4px solid var(--amber); padding: .7rem .9rem; border-radius: .4rem; font-size: .86rem; margin: .7rem 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .86rem; }}
  th, td {{ text-align: left; padding: .48rem .55rem; border-bottom: 1px solid var(--border); }}
  th {{ background: #f8fafc; font-weight: 700; color: var(--navy); }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pill-ok {{ background: #dcfce7; color: #166534; padding: .12rem .45rem; border-radius: 999px; font-size: .74rem; font-weight: 700; }}
  .pill-bad {{ background: #fee2e2; color: #991b1b; padding: .12rem .45rem; border-radius: 999px; font-size: .74rem; font-weight: 700; }}
  .bar-bg {{ background: #e2e8f0; border-radius: 4px; height: 10px; width: 100%; overflow: hidden; }}
  .bar-fill {{ background: var(--blue); height: 10px; border-radius: 4px; }}
  .sim-row {{ display: grid; grid-template-columns: 1fr 110px; gap: .6rem; align-items: center; margin-bottom: .5rem; }}
  input[type=range], select {{ width: 100%; }}
  .btn {{ background: var(--blue); color: #fff; border: none; padding: .5rem .9rem; border-radius: .45rem; cursor: pointer; font-weight: 600; font-size: .85rem; margin-right: .4rem; }}
  .btn.sec {{ background: var(--navy); }}
  footer {{ text-align: center; font-size: .78rem; color: var(--slate); padding: 1rem; }}
</style>
</head>
<body>
<header>
  <h1>Materials Superconductor Conformal Studio (v1.0.0)</h1>
  <p>UCI #464 Superconductivty Data (NIMS Japan, Hamidieh 2018) · Auditoría de fugas químicas, OOD y predicción conformal · Autor: Alejandro Montejo de Luna</p>
  <div>
    <span class="badge">21,263 materiales reales</span>
    <span class="badge">0 filas sintéticas</span>
    <span class="badge">CC BY 4.0</span>
    <span class="badge">Offline · 0 CDN</span>
    <span class="badge" id="hdr-ledger">Ledger SHA-256</span>
  </div>
</header>

<nav class="tabs" id="tab-nav">
  <button class="active" data-tab="t1">1. Resumen &amp; SQL</button>
  <button data-tab="t2">2. Fugas &amp; LOFO</button>
  <button data-tab="t3">3. Conformal Tc 90%</button>
  <button data-tab="t4">4. Cribado LN2 ≥77 K</button>
  <button data-tab="t5">5. Simulador Tc</button>
  <button data-tab="t6">6. Explicabilidad &amp; Caso</button>
  <button data-tab="t7">7. Guía 16 h &amp; Ética</button>
</nav>

<main>
  <section id="t1" class="tab active">
    <div class="grid" id="kpis-main"></div>
    <div class="warn"><strong>Aviso científico honesto:</strong> Los 81 descriptores representan únicamente composición elemental media/ponderada; omiten estructura cristalina, presión externa y ruta de síntesis (ej. colisión <code>C / C1 / C60 / C70</code> y dispersión <code>60–185 K</code> en <code>H2S1</code>). Los costes de I+D son ilustrativos para docencia.</div>
    <div class="card">
      <h3>Aserciones SQL Medallion (Bronze → Silver → Gold)</h3>
      <table id="tbl-sql"></table>
    </div>
    <div class="card">
      <h3>Top dispersiones experimentales (misma fórmula química) &amp; Colisiones estequiométricas</h3>
      <table id="tbl-poly"></table>
      <p id="collisions-note" style="font-size:.85rem;color:var(--slate);margin-top:.7rem;"></p>
    </div>
  </section>

  <section id="t2" class="tab">
    <div class="card">
      <h3>Escalera de fugas de 3 niveles (Raw → Formula-Dedup → Chem-System Grouped)</h3>
      <table id="tbl-leak"></table>
      <p id="cv-note" style="font-size:.86rem;color:var(--slate);margin-top:.7rem;"></p>
    </div>
    <div class="card">
      <h3>Extrapolación Leave-One-Chemical-Family-Out &amp; Detector OOD PCA+Mahalanobis</h3>
      <table id="tbl-lofo"></table>
      <div class="warn"><strong>Hallazgo honesto:</strong> Todos los modelos fallan al extrapolar a familias completamente inéditas (<code>R² &lt; 0</code>). El detector PCA+Mahalanobis detecta bien <code>Cuprate</code> pero tiene un punto ciego severo en <code>Iron_Based</code>.</div>
    </div>
  </section>

  <section id="t3" class="tab">
    <div class="card">
      <h3>Comparativa Conformal de Regresión Tc (objetivo 90%)</h3>
      <label style="font-size:.85rem;">Filtrar familia química:
        <select id="fam-filter" style="max-width:260px;display:inline-block;margin-left:.4rem;">
          <option value="ALL">Todas las familias</option>
        </select>
      </label>
      <table id="tbl-conf-reg" style="margin-top:.7rem;"></table>
    </div>
    <div class="card">
      <h3>Error operativo por régimen de Tc &amp; suelo irreducible por polimorfismo</h3>
      <table id="tbl-regimes"></table>
      <p id="poly-floor" style="font-size:.85rem;color:var(--slate);margin-top:.6rem;"></p>
    </div>
  </section>

  <section id="t4" class="tab">
    <div class="card">
      <h3>Cribado binario Nitrógeno Líquido (Tc ≥ 77 K): Marginal vs Mondrian 95%</h3>
      <table id="tbl-ln2"></table>
    </div>
    <div class="card">
      <h3>Simulador interactivo de presupuesto ilustrativo de I+D (NO precios reales)</h3>
      <div class="sim-row"><label>Coste descubrimiento perdido Tc ≥ 77 K (€): <strong id="lbl-fn">12000</strong></label><input type="range" id="sl-fn" min="4000" max="30000" step="1000" value="12000"></div>
      <div class="sim-row"><label>Coste síntesis + criostato por candidato (€): <strong id="lbl-fp">600</strong></label><input type="range" id="sl-fp" min="150" max="2000" step="50" value="600"></div>
      <div class="sim-row"><label>Coste pre-cribado DFT conformal (€): <strong id="lbl-dft">45</strong></label><input type="range" id="sl-dft" min="10" max="300" step="5" value="45"></div>
      <table id="tbl-eco" style="margin-top:.7rem;"></table>
      <p style="font-size:.82rem;color:var(--slate);margin-top:.5rem;">*Supuesto transparente: la política Mondrian 95%+DFT asume que el pre-cribado DFT resuelve con precisión los conjuntos ambiguos <code>{{&lt;77K, ≥77K}}</code>.</p>
    </div>
  </section>

  <section id="t5" class="tab">
    <div class="card">
      <h3>Simulador interactivo Ridge Tc (K) + Intervalo Mondrian 90% + Acción LN2 95%</h3>
      <p style="font-size:.85rem;color:var(--slate);">Ajusta descriptores físicos clave (los restantes toman la media real de entrenamiento) y la familia química. Ejecuta el modelo lineal real <code>serving_model.json</code> en tu navegador.</p>
      <div class="sim-row">
        <label>Familia química (para ancho Mondrian 90%):</label>
        <select id="sim-fam"></select>
      </div>
      <div id="sim-sliders"></div>
      <div class="grid" id="sim-output" style="margin-top:.9rem;"></div>
    </div>
  </section>

  <section id="t6" class="tab">
    <div class="card">
      <h3>Top-12 descriptores por importancia de permutación (ΔR² en sistemas inéditos)</h3>
      <div id="perm-bars"></div>
    </div>
    <div class="card">
      <h3>Caso de estudio real retenido (sistema químico nunca visto en entrenamiento)</h3>
      <div id="case-box"></div>
      <div style="margin-top:.9rem;">
        <button class="btn" id="btn-dl-md">Descargar Informe Markdown</button>
        <button class="btn sec" id="btn-dl-json">Descargar metrics.json</button>
      </div>
    </div>
  </section>

  <section id="t7" class="tab">
    <div class="card">
      <h3>Hoja de ruta docente (16 h — FP Superior / Máster / Formación Ejecutiva)</h3>
      <table>
        <thead><tr><th>Sesión</th><th>Duración</th><th>Foco técnico y pedagógico</th></tr></thead>
        <tbody>
          <tr><td>S1 · Auditoría Medallion</td><td class="num">4 h</td><td>Ingesta UCI #464, alineamiento <code>train.csv</code>/<code>unique_m.csv</code>, duplicados, polimorfos y colisiones <code>C/C60</code>.</td></tr>
          <tr><td>S2 · Escalera de Fugas</td><td class="num">4 h</td><td>Random vs Formula-Dedup vs Chem-System Grouped, CV 5-fold y límites LOFO/OOD.</td></tr>
          <tr><td>S3 · Incertidumbre Conformal</td><td class="num">4 h</td><td>Split vs Locally-Scaled OOF vs Mondrian por familia química (cobertura vs anchura ±K).</td></tr>
          <tr><td>S4 · I+D LN2 &amp; Gobernanza</td><td class="num">4 h</td><td>Platt, Mondrian binario 95%, economía Bayesiana ilustrativa, ledger SHA-256 y defensa oral.</td></tr>
        </tbody>
      </table>
    </div>
    <div class="card">
      <h3>Cita científica y trazabilidad</h3>
      <p id="cite-text" style="font-size:.86rem;"></p>
      <p id="ledger-text" style="font-size:.83rem;font-family:monospace;color:var(--slate);"></p>
    </div>
  </section>
</main>
<footer>Materials Superconductor Conformal Platform v1.0.0 · Autor: Alejandro Montejo de Luna · MIT License · Datos: UCI #464 (CC BY 4.0)</footer>

<script>
const DATA = {data_json};
const M = DATA.metrics;
const S = DATA.serving;
const DS = M.dataset;
const B = M.benchmark;

document.querySelectorAll('#tab-nav button').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#tab-nav button').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('section.tab').forEach(s => s.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
  }});
}});

document.getElementById('hdr-ledger').textContent = `Ledger SHA-256: ${{M.ledger.rows}} eventos (${{M.ledger.valid ? 'OK' : 'FAIL'}})`;

// Tab 1
const ll = B.leakage_ladder;
const cr = B.conformal_regression_90;
const ln2 = B.ln2_screening_77k;
document.getElementById('kpis-main').innerHTML = [
  [DS.total_raw_rows.toLocaleString('es-ES'), 'Registros reales (0 sintéticos)'],
  [DS.unique_formulas.toLocaleString('es-ES'), `Fórmulas únicas · ${{DS.unique_chem_systems}} sistemas`],
  [`${{ll.level3_chemsys_grouped.gbt_81.r2}}`, `R² GBT limpio (${{ll.level3_chemsys_grouped.gbt_81.rmse_k}} K)`],
  [`${{ln2.conformal_95_mondrian.coverage_y1_pct}}%`, 'Cobertura LN2 y=1 Mondrian 95%'],
].map(([v, l]) => `<div class="card" style="margin:0;"><div class="kpi-val">${{v}}</div><div class="kpi-lbl">${{l}}</div></div>`).join('');

document.getElementById('tbl-sql').innerHTML =
  '<thead><tr><th>Aserción SQL</th><th class="num">Valor</th><th>Estado</th></tr></thead><tbody>' +
  M.sql_assertions.map(a => `<tr><td><code>${{a.name}}</code></td><td class="num">${{a.value}}</td><td><span class="${{a.passed ? 'pill-ok' : 'pill-bad'}}">${{a.passed ? 'PASS' : 'FAIL'}}</span></td></tr>`).join('') +
  '</tbody>';

document.getElementById('tbl-poly').innerHTML =
  '<thead><tr><th>Fórmula</th><th>Familia</th><th class="num">n</th><th class="num">Mín (K)</th><th class="num">Máx (K)</th><th class="num">Rango (K)</th></tr></thead><tbody>' +
  DS.top_polymorph_spreads.slice(0, 7).map(p => `<tr><td><code>${{p.material}}</code></td><td>${{p.chemical_family}}</td><td class="num">${{p.n_measurements}}</td><td class="num">${{p.tc_min_k}}</td><td class="num">${{p.tc_max_k}}</td><td class="num"><strong>${{p.tc_spread_k}}</strong></td></tr>`).join('') +
  '</tbody>';

document.getElementById('collisions-note').innerHTML =
  `<strong>Colisiones estequiométricas proporcionales:</strong> ${{DS.proportional_stoich_collisions}} grupos (${{DS.collision_materials_affected}} fórmulas). Ejemplos reales: ` +
  DS.notable_collision_groups.slice(0, 4).map(g => `<code>${{g.join(' = ')}}</code>`).join(' · ');

// Tab 2
document.getElementById('tbl-leak').innerHTML =
  '<thead><tr><th>Nivel</th><th>Overlap Fórmula</th><th>Overlap Sistema</th><th class="num">RMSE (K)</th><th class="num">MAE (K)</th><th class="num">R²</th></tr></thead><tbody>' +
  [
    ['L1 · Raw Random GBT', ll.level1_raw_random_gbt.formula_overlap_pct + '%', ll.level1_raw_random_gbt.chemsys_overlap_pct + '%', ll.level1_raw_random_gbt.rmse_k, ll.level1_raw_random_gbt.mae_k, ll.level1_raw_random_gbt.r2],
    ['L2 · Formula-Dedup Random GBT', '0%', ll.level2_dedup_random_gbt.chemsys_overlap_pct + '%', ll.level2_dedup_random_gbt.rmse_k, ll.level2_dedup_random_gbt.mae_k, ll.level2_dedup_random_gbt.r2],
    ['L3 · Chem-System Ridge-81', '0%', '0%', ll.level3_chemsys_grouped.ridge_81.rmse_k, ll.level3_chemsys_grouped.ridge_81.mae_k, ll.level3_chemsys_grouped.ridge_81.r2],
    ['L3 · Chem-System GBT-Top20', '0%', '0%', ll.level3_chemsys_grouped.gbt_top20.rmse_k, ll.level3_chemsys_grouped.gbt_top20.mae_k, ll.level3_chemsys_grouped.gbt_top20.r2],
    ['L3 · Chem-System GBT-81', '0%', '0%', ll.level3_chemsys_grouped.gbt_81.rmse_k, ll.level3_chemsys_grouped.gbt_81.mae_k, ll.level3_chemsys_grouped.gbt_81.r2],
  ].map(r => `<tr><td>${{r[0]}}</td><td>${{r[1]}}</td><td>${{r[2]}}</td><td class="num">${{r[3]}}</td><td class="num">${{r[4]}}</td><td class="num"><strong>${{r[5]}}</strong></td></tr>`).join('') +
  '</tbody>';

const cv = B.cv_5fold_chemsys;
document.getElementById('cv-note').textContent =
  `5-Fold GroupKFold CV (chem_system): Ridge-81 R² ${{cv.ridge_81.r2_mean}} ± ${{cv.ridge_81.r2_std}} (RMSE ${{cv.ridge_81.rmse_mean_k}} K) · GBT-81 R² ${{cv.gbt_81.r2_mean}} ± ${{cv.gbt_81.r2_std}} (RMSE ${{cv.gbt_81.rmse_mean_k}} K, MAE ${{cv.gbt_81.mae_mean_k}} K).`;

document.getElementById('tbl-lofo').innerHTML =
  '<thead><tr><th>Familia retenida</th><th class="num">n</th><th class="num">Media real (K)</th><th class="num">Ridge RMSE / R²</th><th class="num">GBT RMSE / R²</th><th class="num">OOD AUROC</th><th class="num">Flag @5% FPR</th></tr></thead><tbody>' +
  Object.entries(B.lofo_extrapolation).map(([f, d]) =>
    `<tr><td><strong>${{f}}</strong></td><td class="num">${{d.n_test}}</td><td class="num">${{d.true_mean_k}}</td><td class="num">${{d.ridge.rmse_k}} / ${{d.ridge.r2}}</td><td class="num">${{d.gbt.rmse_k}} / ${{d.gbt.r2}}</td><td class="num">${{d.ood_pca_mahal.auroc}}</td><td class="num">${{d.ood_pca_mahal.flag_rate_at_5pct_fpr}}%</td></tr>`
  ).join('') + '</tbody>';

// Tab 3
const fams = M.equity.by_chemical_family.map(r => r.chemical_family);
const ff = document.getElementById('fam-filter');
fams.forEach(f => {{ const o = document.createElement('option'); o.value = f; o.textContent = f; ff.appendChild(o); }});
function renderConfReg() {{
  const sel = ff.value;
  const rows = fams.filter(f => sel === 'ALL' || f === sel);
  document.getElementById('tbl-conf-reg').innerHTML =
    '<thead><tr><th>Familia</th><th class="num">n_test</th><th class="num">Split (±' + cr.split_constant.q_k + ' K)</th><th class="num">Scaled OOF</th><th class="num">Mondrian Family</th></tr></thead><tbody>' +
    rows.map(f => {{
      const s = cr.split_constant.by_family[f];
      const sc = cr.locally_scaled_oof.by_family[f];
      const mo = cr.mondrian_family.by_family[f];
      return `<tr><td><strong>${{f}}</strong></td><td class="num">${{mo.n_test}}</td><td class="num">${{s.coverage_pct}}% (±${{s.mean_half_width_k}} K)</td><td class="num">${{sc.coverage_pct}}% (±${{sc.mean_half_width_k}} K)</td><td class="num"><strong>${{mo.coverage_pct}}% (±${{mo.mean_half_width_k}} K)</strong></td></tr>`;
    }}).join('') +
    `<tr><td><em>Global</em></td><td class="num"><em>${{ll.level3_chemsys_grouped.n_test}}</em></td><td class="num">${{cr.split_constant.overall_coverage_pct}}% (ancho ${{cr.split_constant.mean_width_k}} K)</td><td class="num">${{cr.locally_scaled_oof.overall_coverage_pct}}% (ancho ${{cr.locally_scaled_oof.mean_width_k}} K)</td><td class="num"><strong>${{cr.mondrian_family.overall_coverage_pct}}% (ancho ${{cr.mondrian_family.mean_width_k}} K)</strong></td></tr></tbody>`;
}}
ff.addEventListener('change', renderConfReg);
renderConfReg();

document.getElementById('tbl-regimes').innerHTML =
  '<thead><tr><th>Régimen Tc</th><th class="num">n_test</th><th class="num">MAE (K)</th><th class="num">Sesgo (K)</th><th class="num">Cob. Split</th><th class="num">Cob. Mondrian</th></tr></thead><tbody>' +
  M.equity.by_tc_regime.map(r => `<tr><td>${{r.regime}}</td><td class="num">${{r.n_test}}</td><td class="num">${{r.mae_k}}</td><td class="num">${{r.bias_k}}</td><td class="num">${{r.split_cov_pct}}%</td><td class="num">${{r.mondrian_cov_pct}}%</td></tr>`).join('') + '</tbody>';
const pf = M.equity.polymorph_uncertainty_floor;
document.getElementById('poly-floor').textContent =
  `Suelo irreducible por polimorfismo: MAE de test = ${{pf.test_mae_k}} K vs dispersión mediana de fórmulas repetidas = ${{pf.repeated_formula_median_spread_k}} K (P90 = ${{pf.repeated_formula_p90_spread_k}} K).`;

// Tab 4
document.getElementById('tbl-ln2').innerHTML =
  '<thead><tr><th>Método / Modelo</th><th class="num">ROC / Cob. y=0</th><th class="num">PR / Cob. y=1</th><th class="num">ECE / HITL DFT</th><th class="num">Vacíos</th></tr></thead><tbody>' +
  `<tr><td>IRLS + Platt</td><td class="num">${{ln2.irls_platt.roc_auc}}</td><td class="num">${{ln2.irls_platt.pr_auc}}</td><td class="num">${{ln2.irls_platt.ece}}</td><td class="num">—</td></tr>` +
  `<tr><td>GBT + Platt</td><td class="num">${{ln2.gbt_platt.roc_auc}}</td><td class="num">${{ln2.gbt_platt.pr_auc}}</td><td class="num">${{ln2.gbt_platt.ece}}</td><td class="num">—</td></tr>` +
  `<tr><td>Conformal Marginal 95%</td><td class="num">${{ln2.conformal_95_marginal.coverage_y0_pct}}%</td><td class="num">${{ln2.conformal_95_marginal.coverage_y1_pct}}%</td><td class="num">${{ln2.conformal_95_marginal.hitl_dft_pct}}%</td><td class="num">${{ln2.conformal_95_marginal.empty_set_pct}}%</td></tr>` +
  `<tr><td><strong>Conformal Mondrian 95%</strong></td><td class="num"><strong>${{ln2.conformal_95_mondrian.coverage_y0_pct}}%</strong></td><td class="num"><strong>${{ln2.conformal_95_mondrian.coverage_y1_pct}}%</strong></td><td class="num">${{ln2.conformal_95_mondrian.hitl_dft_pct}}%</td><td class="num">${{ln2.conformal_95_mondrian.empty_set_pct}}%</td></tr></tbody>`;

const pols = M.economics.policies;
const nTest = M.economics.assumptions.test_candidates;
function renderEco() {{
  const cFn = +document.getElementById('sl-fn').value;
  const cFp = +document.getElementById('sl-fp').value;
  const cDft = +document.getElementById('sl-dft').value;
  document.getElementById('lbl-fn').textContent = cFn;
  document.getElementById('lbl-fp').textContent = cFp;
  document.getElementById('lbl-dft').textContent = cDft;
  document.getElementById('tbl-eco').innerHTML =
    '<thead><tr><th>Política</th><th class="num">Tests lab</th><th class="num">DFT</th><th class="num">FN</th><th class="num">Recall LN2</th><th class="num">Coste / 1k (€)</th></tr></thead><tbody>' +
    Object.values(pols).map(p => {{
      const tot = (p.missed_ln2_fn * cFn + p.lab_tests_run * cFp + p.dft_prescreens * cDft) * 1000 / nTest;
      return `<tr><td><code>${{p.policy}}</code></td><td class="num">${{p.lab_tests_run}}</td><td class="num">${{p.dft_prescreens}}</td><td class="num">${{p.missed_ln2_fn}}</td><td class="num">${{p.ln2_recall_pct}}%</td><td class="num"><strong>€${{tot.toLocaleString('es-ES', {{maximumFractionDigits: 0}})}}</strong></td></tr>`;
    }}).join('') + '</tbody>';
}}
['sl-fn', 'sl-fp', 'sl-dft'].forEach(id => document.getElementById(id).addEventListener('input', renderEco));
renderEco();

// Tab 5: Interactive Simulator (uses exact Ridge & IRLS+Platt coefficients)
const simFam = document.getElementById('sim-fam');
fams.forEach(f => {{ const o = document.createElement('option'); o.value = f; o.textContent = f; simFam.appendChild(o); }});
const keyFeats = M.explainability.permutation_ranking.slice(0, 6).map(d => d.feature);
const fIdxMap = Object.fromEntries(S.feature_names.map((n, i) => [n, i]));
const slidersDiv = document.getElementById('sim-sliders');
keyFeats.forEach(fname => {{
  const i = fIdxMap[fname];
  const mu = S.ridge_reg.mean[i];
  const sd = S.ridge_reg.std[i];
  const lo = +(mu - 2 * sd).toFixed(2);
  const hi = +(mu + 2 * sd).toFixed(2);
  const step = +((hi - lo) / 80).toFixed(3) || 0.1;
  slidersDiv.innerHTML += `<div class="sim-row"><label>${{fname}}: <strong id="sv-${{i}}">${{mu.toFixed(2)}}</strong></label><input type="range" class="sim-sl" data-idx="${{i}}" min="${{lo}}" max="${{hi}}" step="${{step}}" value="${{mu.toFixed(2)}}"></div>`;
}});
function runSim() {{
  const x = S.ridge_reg.mean.slice();
  document.querySelectorAll('.sim-sl').forEach(el => {{
    const i = +el.dataset.idx;
    x[i] = +el.value;
    document.getElementById('sv-' + i).textContent = (+el.value).toFixed(2);
  }});
  let tc = S.ridge_reg.intercept;
  let zln = S.irls_ln2.weights[0];
  for (let i = 0; i < x.length; i++) {{
    tc += ((x[i] - S.ridge_reg.mean[i]) / S.ridge_reg.std[i]) * S.ridge_reg.coef[i];
    zln += ((x[i] - S.irls_ln2.mean[i]) / S.irls_ln2.std[i]) * S.irls_ln2.weights[i + 1];
  }}
  tc = Math.max(0, tc);
  const pRaw = 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, zln))));
  const logitP = Math.log(Math.min(1-1e-6, Math.max(1e-6, pRaw)) / (1 - Math.min(1-1e-6, Math.max(1e-6, pRaw))));
  const pCal = 1 / (1 + Math.exp(-(S.irls_ln2.platt_a * logitP + S.irls_ln2.platt_b)));
  const fam = simFam.value;
  const hw = S.mondrian_90_q_by_family_k[fam] || 20;
  const lo = Math.max(0, tc - hw).toFixed(1);
  const hi = (tc + hw).toFixed(1);
  const in0 = pCal <= S.ln2_mondrian_95.q0;
  const in1 = (1 - pCal) <= S.ln2_mondrian_95.q1;
  let act = 'DFT PRE-SCREEN';
  if (!in0 && in1) act = 'SINTETIZAR (LN2)';
  else if (in0 && !in1) act = 'DESCARTAR (<77K)';
  document.getElementById('sim-output').innerHTML = [
    [`${{tc.toFixed(1)}} K`, 'Estimación Ridge Tc'],
    [`[${{lo}}, ${{hi}}] K`, `Intervalo Mondrian 90% (${{fam}})`],
    [`${{(pCal * 100).toFixed(1)}}%`, 'Probabilidad LN2 ≥77 K'],
    [act, 'Acción Mondrian 95%'],
  ].map(([v, l]) => `<div class="card" style="margin:0;background:#f8fafc;"><div class="kpi-val" style="font-size:1.15rem;">${{v}}</div><div class="kpi-lbl">${{l}}</div></div>`).join('');
}}
document.querySelectorAll('.sim-sl').forEach(el => el.addEventListener('input', runSim));
simFam.addEventListener('change', runSim);
runSim();

// Tab 6
const maxDrop = Math.max(...M.explainability.permutation_ranking.map(d => d.r2_drop), 0.001);
document.getElementById('perm-bars').innerHTML = M.explainability.permutation_ranking.map(d =>
  `<div style="margin-bottom:.45rem;"><div style="display:flex;justify-content:space-between;font-size:.82rem;"><span><code>${{d.feature}}</code></span><strong>ΔR² ${{d.r2_drop.toFixed(4)}}</strong></div><div class="bar-bg"><div class="bar-fill" style="width:${{Math.max(2, d.r2_drop / maxDrop * 100)}}%;"></div></div></div>`
).join('');
const cs = M.explainability.case_study;
document.getElementById('case-box').innerHTML =
  `<p><strong>${{cs.material_id}} — <code>${{cs.material}}</code></strong> (sistema inédito <code>${{cs.chem_system}}</code>, familia <strong>${{cs.chemical_family}}</strong>)</p>` +
  `<p>Tc experimental: <strong>${{cs.true_tc_k}} K</strong> · GBT: <strong>${{cs.pred_tc_gbt_k}} K</strong> · Ridge: <strong>${{cs.pred_tc_ridge_k}} K</strong> · Intervalo Mondrian 90%: <strong>[${{cs.mondrian_90_interval_k[0]}}, ${{cs.mondrian_90_interval_k[1]}}] K</strong> (cubierto: <strong>${{cs.mondrian_90_covered}}</strong>)</p>` +
  `<p>P(LN2 ≥77 K) GBT+Platt: <strong>${{cs.ln2_prob_gbt}}</strong> (decisión ingenua 0.50: <code>${{cs.ln2_naive_050_decision}}</code>) → <strong>Mondrian 95%: <code>${{JSON.stringify(cs.ln2_mondrian_95_set)}}</code></strong></p>`;

function dl(name, content, type) {{
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([content], {{type}}));
  a.download = name; a.click();
}}
document.getElementById('btn-dl-json').addEventListener('click', () => dl('supercon_metrics.json', JSON.stringify(M, null, 2), 'application/json'));
document.getElementById('btn-dl-md').addEventListener('click', () => {{
  const md = `# Auditoría Materials Superconductor v1.0.0\\n\\n- Autor: ${{M.author}}\\n- Raw rows: ${{DS.total_raw_rows}} (0 sintéticos)\\n- GBT chem-system R²: ${{ll.level3_chemsys_grouped.gbt_81.r2}} (${{ll.level3_chemsys_grouped.gbt_81.rmse_k}} K)\\n- LN2 Mondrian 95% y=1: ${{ln2.conformal_95_mondrian.coverage_y1_pct}}%\\n- Caso: ${{cs.material_id}} (${{cs.material}}) Tc=${{cs.true_tc_k}}K -> Mondrian ${{JSON.stringify(cs.ln2_mondrian_95_set)}}\\n`;
  dl('supercon_audit.md', md, 'text/markdown');
}});

// Tab 7
document.getElementById('cite-text').textContent = DS.citation;
document.getElementById('ledger-text').textContent = `raw_sha256=${{DS.raw_sha256}} | ledger_rows=${{M.ledger.rows}} | ledger_valid=${{M.ledger.valid}} | head_hash=${{M.ledger.head_hash}}`;
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
