"""Generate 3 publication-grade 4-panel Matplotlib PNGs (180 dpi, high-contrast)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from supercon_materials_ai.config import AUTHOR, FAMILIES

NAVY = "#0F172A"
SLATE = "#475569"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
RED = "#DC2626"
PURPLE = "#7C3AED"
LIGHT_BG = "#F8FAFC"
GRID = "#E2E8F0"

FAM_SHORT = {
    "Cuprate": "Cuprate",
    "Iron_Based": "Iron-Based",
    "Boride_Carbide": "Boride/Carb.",
    "Niobium_Alloy": "Nb Alloy",
    "Other_Conventional": "Other Conv.",
}
FAM_COLORS = {
    "Cuprate": RED,
    "Iron_Based": AMBER,
    "Boride_Carbide": PURPLE,
    "Niobium_Alloy": TEAL,
    "Other_Conventional": BLUE,
}


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=NAVY, labelsize=8.5)


def _chart_1_leakage_and_lofo(ds: Any, bundle: Any, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180, facecolor="white")
    fig.suptitle(
        "UCI #464 Superconductors (21,263 Real Materials): Leakage, LOFO Collapse & Polymorph Floor",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        f"Source: NIMS SuperCon / Hamidieh 2018 (CC BY 4.0, 0 synthetic rows) · Pure-NumPy · Author: {AUTHOR}",
        ha="center",
        fontsize=9,
        color=SLATE,
    )

    ll = bundle.metrics["leakage_ladder"]
    # Panel A: 3-Level Leakage Ladder
    ax = axes[0, 0]
    _style_ax(ax)
    labels = [
        f"L1 Raw Random\n({ll['level1_raw_random_gbt']['formula_overlap_pct']:.1f}% form.\n{ll['level1_raw_random_gbt']['chemsys_overlap_pct']:.1f}% sys leak)",
        f"L2 Formula-Dedup\n(0% form.\n{ll['level2_dedup_random_gbt']['chemsys_overlap_pct']:.1f}% sys leak)",
        "L3 Chem-System\nGrouped GBT\n(0% leak)",
        "L3 Chem-System\nGrouped Ridge\n(0% leak)",
    ]
    r2s = [
        ll["level1_raw_random_gbt"]["r2"],
        ll["level2_dedup_random_gbt"]["r2"],
        ll["level3_chemsys_grouped"]["gbt_81"]["r2"],
        ll["level3_chemsys_grouped"]["ridge_81"]["r2"],
    ]
    rmses = [
        ll["level1_raw_random_gbt"]["rmse_k"],
        ll["level2_dedup_random_gbt"]["rmse_k"],
        ll["level3_chemsys_grouped"]["gbt_81"]["rmse_k"],
        ll["level3_chemsys_grouped"]["ridge_81"]["rmse_k"],
    ]
    colors = [RED, AMBER, TEAL, BLUE]
    xs = np.arange(len(labels))
    bars = ax.bar(xs, r2s, width=0.58, color=colors, edgecolor="none", zorder=3)
    for b, r2v, rm in zip(bars, r2s, rmses):
        ax.text(
            b.get_x() + b.get_width() / 2,
            r2v + 0.022,
            f"R² {r2v:.3f}\n({rm:.1f} K)",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=NAVY,
        )
    ax.set_ylim(0, 1.09)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Test R² (Critical Temp Tc)", fontsize=9, color=NAVY)
    ax.set_title("A. 3-Level Chemical Leakage Ladder", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel B: Leave-One-Family-Out RMSE & R²
    ax = axes[0, 1]
    _style_ax(ax)
    lofo = bundle.metrics["lofo_extrapolation"]
    f_keys = ["Cuprate", "Iron_Based", "Boride_Carbide", "Niobium_Alloy"]
    x2 = np.arange(len(f_keys))
    w = 0.36
    r_rmse = [lofo[f]["ridge"]["rmse_k"] for f in f_keys]
    g_rmse = [lofo[f]["gbt"]["rmse_k"] for f in f_keys]
    b1 = ax.bar(x2 - w / 2, r_rmse, width=w, color=BLUE, label="Ridge L2", zorder=3)
    b2 = ax.bar(x2 + w / 2, g_rmse, width=w, color=RED, label="HistGBT", zorder=3)
    for b, f in zip(b1, f_keys):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}K\nR² {lofo[f]['ridge']['r2']:.2f}", ha="center", va="bottom", fontsize=6.6, color=NAVY, fontweight="bold")
    for b, f in zip(b2, f_keys):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}K\nR² {lofo[f]['gbt']['r2']:.2f}", ha="center", va="bottom", fontsize=6.6, color=RED, fontweight="bold")
    ax.set_ylim(0, max(max(r_rmse), max(g_rmse)) * 1.24)
    ax.set_xticks(x2)
    ax.set_xticklabels([FAM_SHORT[f] for f in f_keys], fontsize=8.5)
    ax.set_ylabel("Extrapolation RMSE (K)", fontsize=9, color=NAVY)
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.set_title("B. Leave-One-Family-Out (All R² < 0!)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel C: OOD PCA+Mahalanobis AUROC & Flag Rate @ 5% FPR
    ax = axes[1, 0]
    _style_ax(ax)
    aurocs = [lofo[f]["ood_pca_mahal"]["auroc"] * 100.0 for f in f_keys]
    flags = [lofo[f]["ood_pca_mahal"]["flag_rate_at_5pct_fpr"] for f in f_keys]
    b1 = ax.bar(x2 - w / 2, aurocs, width=w, color=PURPLE, label="OOD AUROC (%)", zorder=3)
    b2 = ax.bar(x2 + w / 2, flags, width=w, color=AMBER, label="Flag @ 5% FPR (%)", zorder=3)
    for b in b1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")
    for b in b2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_xticks(x2)
    ax.set_xticklabels([FAM_SHORT[f] for f in f_keys], fontsize=8.5)
    ax.set_ylabel("Percentage (%)", fontsize=9, color=NAVY)
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.set_title("C. OOD PCA+Mahalanobis (Cuprate Win vs Fe Blind Spot)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel D: Top Polymorph / Pressure Spreads
    ax = axes[1, 1]
    ax.set_facecolor("white")
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    polys = ds.audit["top_polymorph_spreads"][:6][::-1]
    py = np.arange(len(polys))
    p_names = [f"{p['material']} (n={p['n_measurements']})" for p in polys]
    p_mins = np.array([p["tc_min_k"] for p in polys])
    p_spans = np.array([p["tc_spread_k"] for p in polys])
    ax.barh(py, p_spans, left=p_mins, height=0.58, color=TEAL, alpha=0.9, zorder=3)
    for y_i, p in zip(py, polys):
        ax.text(
            p["tc_max_k"] + 3.0,
            y_i,
            f"{p['tc_min_k']:.0f}–{p['tc_max_k']:.0f} K (Δ{p['tc_spread_k']:.0f})",
            va="center",
            fontsize=7.3,
            color=NAVY,
            fontweight="bold",
        )
    ax.set_yticks(py)
    ax.set_yticklabels(p_names, fontsize=8)
    ax.set_xlim(0, 265)
    ax.set_xlabel("Experimental Tc Range (K)", fontsize=9, color=NAVY)
    ax.set_title("D. Identical-Formula Spread (Pressure / Doping Missing)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    plt.subplots_adjust(left=0.065, right=0.975, top=0.88, bottom=0.095, wspace=0.26, hspace=0.36)
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)


def _chart_2_conformal_and_ln2(bundle: Any, economics: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180, facecolor="white")
    fig.suptitle(
        "Conformal Uncertainty Intervals (90% Tc) & Liquid-Nitrogen (≥77 K) R&D Screening",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        f"Strict chem_system test set (0% overlap) · Illustrative R&D lab tariffs (NOT real lab pricing) · {AUTHOR}",
        ha="center",
        fontsize=9,
        color=SLATE,
    )

    cr = bundle.metrics["conformal_regression_90"]
    xs = np.arange(len(FAMILIES))
    w = 0.26

    # Panel A: 90% Regression Coverage by Family
    ax = axes[0, 0]
    _style_ax(ax)
    c_sp = [cr["split_constant"]["by_family"][f]["coverage_pct"] for f in FAMILIES]
    c_sc = [cr["locally_scaled_oof"]["by_family"][f]["coverage_pct"] for f in FAMILIES]
    c_mo = [cr["mondrian_family"]["by_family"][f]["coverage_pct"] for f in FAMILIES]
    b1 = ax.bar(xs - w, c_sp, width=w, color="#94A3B8", label="Split Constant", zorder=3)
    b2 = ax.bar(xs, c_sc, width=w, color=AMBER, label="Locally-Scaled OOF", zorder=3)
    b3 = ax.bar(xs + w, c_mo, width=w, color=TEAL, label="Mondrian Family", zorder=3)
    ax.axhline(90.0, color=RED, linestyle="--", linewidth=1.3, zorder=4, label="Target 90%")
    # Put labels safely inside bars when close to 90% dashed line, or above if clearly separated
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            if 85.0 <= h <= 94.5:
                ax.text(b.get_x() + b.get_width() / 2, h - 4.0, f"{h:.0f}", ha="center", va="top", fontsize=6.6, color=NAVY, fontweight="bold", zorder=5)
            else:
                ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=6.6, color=NAVY, fontweight="bold", zorder=5)
    ax.set_ylim(60, 118)
    ax.set_xticks(xs)
    ax.set_xticklabels([FAM_SHORT[f] for f in FAMILIES], fontsize=8)
    ax.set_ylabel("Empirical Coverage (%)", fontsize=9, color=NAVY)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.2, loc="upper center", ncol=4)
    ax.set_title("A. 90% Regression Coverage by Chemical Family", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel B: 90% Mean Half-Width (±K)
    ax = axes[0, 1]
    _style_ax(ax)
    h_sp = [cr["split_constant"]["by_family"][f]["mean_half_width_k"] for f in FAMILIES]
    h_sc = [cr["locally_scaled_oof"]["by_family"][f]["mean_half_width_k"] for f in FAMILIES]
    h_mo = [cr["mondrian_family"]["by_family"][f]["mean_half_width_k"] for f in FAMILIES]
    b1 = ax.bar(xs - w, h_sp, width=w, color="#94A3B8", label="Split Constant", zorder=3)
    b2 = ax.bar(xs, h_sc, width=w, color=AMBER, label="Locally-Scaled OOF", zorder=3)
    b3 = ax.bar(xs + w, h_mo, width=w, color=TEAL, label="Mondrian Family", zorder=3)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.7, f"±{h:.0f}", ha="center", va="bottom", fontsize=6.4, color=NAVY, fontweight="bold")
    ax.set_ylim(0, max(max(h_sp), max(h_sc), max(h_mo)) * 1.24)
    ax.set_xticks(xs)
    ax.set_xticklabels([FAM_SHORT[f] for f in FAMILIES], fontsize=8)
    ax.set_ylabel("Mean Half-Width (±K)", fontsize=9, color=NAVY)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax.set_title("B. Adaptive Interval Tightening (±K per Family)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel C: LN2 (>=77 K) Binary Conformal 95%
    ax = axes[1, 0]
    _style_ax(ax)
    ln2 = bundle.metrics["ln2_screening_77k"]
    m_mar = ln2["conformal_95_marginal"]
    m_mon = ln2["conformal_95_mondrian"]
    cats = ["y=0 (<77 K)\nCoverage", "y=1 (≥77 K)\nCoverage", "Ambiguous\nDFT HITL Rate"]
    xc = np.arange(len(cats))
    wm = 0.34
    v_mar = [m_mar["coverage_y0_pct"], m_mar["coverage_y1_pct"], m_mar["hitl_dft_pct"]]
    v_mon = [m_mon["coverage_y0_pct"], m_mon["coverage_y1_pct"], m_mon["hitl_dft_pct"]]
    bm1 = ax.bar(xc - wm / 2, v_mar, width=wm, color="#94A3B8", label="Marginal 95%", zorder=3)
    bm2 = ax.bar(xc + wm / 2, v_mon, width=wm, color=BLUE, label="Mondrian 95%", zorder=3)
    ax.axhline(95.0, color=RED, linestyle="--", linewidth=1.2, zorder=4, label="Target 95%")
    for b in list(bm1) + list(bm2):
        h = b.get_height()
        if 91.5 <= h <= 98.0:
            ax.text(b.get_x() + b.get_width() / 2, h - 4.5, f"{h:.1f}%", ha="center", va="top", fontsize=7.4, color="white" if b.get_facecolor()[2] > 0.7 else NAVY, fontweight="bold", zorder=5)
        else:
            ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4, color=NAVY, fontweight="bold", zorder=5)
    ax.set_ylim(0, 126)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Percentage (%)", fontsize=9, color=NAVY)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6, loc="upper right", ncol=1)
    ax.set_title(f"C. LN2 ≥77 K Conformal 95% (GBT ROC {ln2['gbt_platt']['roc_auc']:.3f})", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel D: Illustrative R&D Lab Screening Cost (€/1k candidates)
    ax = axes[1, 1]
    ax.set_facecolor("white")
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    order_p = [
        ("synthesize_none", "Skip All"),
        ("synthesize_all", "Synthesize All"),
        ("gbt_050", "GBT @ 0.50"),
        ("cuprate_heuristic", "Cuprate Rule"),
        ("irls_bayes_pstar", "IRLS Bayes p*=0.05"),
        ("gbt_bayes_pstar", "GBT Bayes p*=0.05"),
        ("gbt_mondrian95_hitl", "Mondrian 95%+DFT"),
    ][::-1]
    pols = economics["policies"]
    yp = np.arange(len(order_p))
    costs = [pols[k]["cost_per_1k_eur"] / 1000.0 for k, _ in order_p]
    p_cols = [TEAL if k == "gbt_mondrian95_hitl" else (BLUE if "bayes" in k else (AMBER if "heuristic" in k else "#64748B")) for k, _ in order_p]
    bars = ax.barh(yp, costs, height=0.60, color=p_cols, zorder=3)
    xmax = max(costs) * 1.32
    for b, (k, _) in zip(bars, order_p):
        v = b.get_width()
        rec = pols[k]["ln2_recall_pct"]
        ax.text(v + xmax * 0.015, b.get_y() + b.get_height() / 2, f"€{v:,.1f}k ({rec:.0f}%)", va="center", fontsize=7.2, color=NAVY, fontweight="bold")
    ax.set_xlim(0, xmax)
    ax.set_yticks(yp)
    ax.set_yticklabels([lbl for _, lbl in order_p], fontsize=8)
    ax.set_xlabel("Illustrative R&D Cost (€k / 1,000 candidates)", fontsize=8.8, color=NAVY)
    ax.set_title("D. Illustrative R&D Screening Cost (NOT real pricing)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    plt.subplots_adjust(left=0.065, right=0.975, top=0.88, bottom=0.095, wspace=0.28, hspace=0.36)
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)


def _chart_3_regimes_and_case(ds: Any, bundle: Any, equity: dict[str, Any], explain: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180, facecolor="white")
    fig.suptitle(
        "Predicted vs True Tc, Descriptor Drivers, Regime Errors & Held-Out Case Study",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        f"Unseen chemical systems test set (n={len(ds.idx_test):,}, 0% overlap) · Pure-NumPy HistGBT + Mondrian · {AUTHOR}",
        ha="center",
        fontsize=9,
        color=SLATE,
    )

    y_te = ds.y[ds.idx_test]
    p_te = bundle.y_pred_test
    f_te = ds.families[ds.idx_test]

    # Panel A: Scatter Pred vs True Tc
    ax = axes[0, 0]
    _style_ax(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for fam in FAMILIES:
        m = f_te == fam
        ax.scatter(y_te[m], p_te[m], s=10, alpha=0.45, color=FAM_COLORS[fam], label=FAM_SHORT[fam], zorder=3)
    ax.plot([0, 150], [0, 150], color=NAVY, linestyle="--", linewidth=1.1, zorder=4)
    ax.axvline(77.0, color=RED, linestyle=":", linewidth=1.0, zorder=4)
    ax.axhline(77.0, color=RED, linestyle=":", linewidth=1.0, zorder=4)
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 150)
    ax.set_xlabel("Experimental Tc (K)", fontsize=9, color=NAVY)
    ax.set_ylabel("Predicted Tc (K) — HistGBT", fontsize=9, color=NAVY)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.2, loc="upper left", markerscale=1.8)
    ax.set_title("A. Unseen Chem-System Predictions (77 K LN2 lines)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel B: Top-10 Permutation Importance (ΔR²)
    ax = axes[0, 1]
    ax.set_facecolor("white")
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    top10 = explain["permutation_ranking"][:10][::-1]
    yf = np.arange(len(top10))
    vals = [d["r2_drop"] for d in top10]
    bars = ax.barh(yf, vals, height=0.62, color=BLUE, zorder=3)
    xmax = max(vals) * 1.28
    for b in bars:
        v = b.get_width()
        ax.text(v + xmax * 0.015, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.2, color=NAVY, fontweight="bold")
    ax.set_xlim(0, xmax)
    ax.set_yticks(yf)
    ax.set_yticklabels([d["feature"] for d in top10], fontsize=7.5)
    ax.set_xlabel("Permutation R² Drop (unseen chem_system)", fontsize=8.8, color=NAVY)
    ax.set_title("B. Top-10 Physical Descriptor Drivers", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel C: Error & Mondrian Coverage by Tc Regime
    ax = axes[1, 0]
    _style_ax(ax)
    regs = equity["by_tc_regime"]
    xr = np.arange(len(regs))
    maes = [r["mae_k"] for r in regs]
    covs = [r["mondrian_cov_pct"] for r in regs]
    bars = ax.bar(xr, maes, width=0.55, color=[BLUE, TEAL, AMBER, RED][: len(regs)], zorder=3)
    for b, cov in zip(bars, covs):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f} K\n({cov:.0f}% cov)", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")
    ax.set_ylim(0, max(maes) * 1.32)
    ax.set_xticks(xr)
    ax.set_xticklabels([r["regime"].replace(" (", "\n(") for r in regs], fontsize=7.8)
    ax.set_ylabel("Mean Absolute Error (K)", fontsize=9, color=NAVY)
    ax.set_title("C. Error & Mondrian 90% Coverage by Tc Regime", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel D: Held-Out Case Study Card
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_facecolor(LIGHT_BG)
    cs = explain["case_study"]
    card_text = (
        f"CASE STUDY: {cs['material_id']}  ·  {cs['material']}\n"
        f"Unseen Chem-System: {cs['chem_system']}  ({cs['chemical_family']})\n"
        f"────────────────────────────────────────────────\n"
        f"Experimental Tc (median, n={cs['n_measurements']}):   {cs['true_tc_k']:.2f} K   [LN2 ≥77 K]\n"
        f"HistGBT Point Forecast:              {cs['pred_tc_gbt_k']:.2f} K\n"
        f"Ridge Linear Forecast:               {cs['pred_tc_ridge_k']:.2f} K\n"
        f"Mondrian 90% Interval:               [{cs['mondrian_90_interval_k'][0]:.1f}, {cs['mondrian_90_interval_k'][1]:.1f}] K  "
        f"({'COVERED' if cs['mondrian_90_covered'] else 'MISS'})\n"
        f"────────────────────────────────────────────────\n"
        f"LN2 Probability (GBT+Platt):         {cs['ln2_prob_gbt']:.4f}\n"
        f"Naive 0.50 Threshold Decision:       {cs['ln2_naive_050_decision']}\n"
        f"Mondrian 95% Conformal Set:          {cs['ln2_mondrian_95_set']}\n"
        f"────────────────────────────────────────────────\n"
        f"Top Ridge Additive Drivers (ΔK vs intercept):"
    )
    for c in cs["top_contributions"][:4]:
        sign = "+" if c["ridge_delta_k"] >= 0 else ""
        card_text += f"\n  • {c['feature'][:28]:28s} {sign}{c['ridge_delta_k']:.1f} K"

    ax.text(
        0.04,
        0.92,
        card_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        family="monospace",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.65", facecolor=LIGHT_BG, edgecolor="#CBD5E1", linewidth=1.2),
    )
    ax.set_title("D. Real Unseen-System Rescue Case Study", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    plt.subplots_adjust(left=0.065, right=0.975, top=0.88, bottom=0.095, wspace=0.29, hspace=0.35)
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)


def generate_all_charts(
    ds: Any,
    bundle: Any,
    economics: dict[str, Any],
    equity: dict[str, Any],
    explain: dict[str, Any],
    out_dir: Path,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [
        "supercon_leakage_and_lofo.png",
        "supercon_conformal_and_ln2.png",
        "supercon_regimes_and_case.png",
    ]
    _chart_1_leakage_and_lofo(ds, bundle, out_dir / names[0])
    _chart_2_conformal_and_ln2(bundle, economics, out_dir / names[1])
    _chart_3_regimes_and_case(ds, bundle, equity, explain, out_dir / names[2])
    return names
