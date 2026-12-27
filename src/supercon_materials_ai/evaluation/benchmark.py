"""4-level leakage & LOFO benchmark, 5-fold GroupKFold CV, conformal & LN2 screening."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from supercon_materials_ai.config import FAMILIES, SEED
from supercon_materials_ai.data.loader import SuperconDataset
from supercon_materials_ai.models.conformal_cls import BinaryConformalScreener
from supercon_materials_ai.models.conformal_reg import (
    LocallyScaledConformalReg,
    MondrianFamilyConformalReg,
    SplitConformalReg,
)
from supercon_materials_ai.models.gbt_cls import HistGBTClassifier
from supercon_materials_ai.models.gbt_reg import HistGBTRegressor
from supercon_materials_ai.models.logistic import (
    IRLSLogistic,
    PlattCalibrator,
    binary_brier,
    binary_ece,
    pr_auc_score,
    roc_auc_score,
)
from supercon_materials_ai.models.ood_pca import PCAMahalanobisOOD
from supercon_materials_ai.models.ridge import RidgeRegressor


def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / denom) if denom > 1e-12 else 0.0
    return {
        "rmse_k": round(rmse, 2),
        "mae_k": round(mae, 2),
        "r2": round(r2, 4),
    }


@dataclass
class BenchmarkBundle:
    metrics: dict[str, Any]
    ridge_reg: RidgeRegressor
    gbt_reg: HistGBTRegressor
    sigma_reg: HistGBTRegressor
    irls_ln2: IRLSLogistic
    irls_ln2_platt: PlattCalibrator
    gbt_ln2: HistGBTClassifier
    gbt_ln2_platt: PlattCalibrator
    split_conf: SplitConformalReg
    scaled_conf: LocallyScaledConformalReg
    mondrian_conf: MondrianFamilyConformalReg
    ln2_marginal_conf: BinaryConformalScreener
    ln2_mondrian_conf: BinaryConformalScreener
    ood_full: PCAMahalanobisOOD
    y_pred_test: np.ndarray
    hw_split_test: np.ndarray
    hw_scaled_test: np.ndarray
    hw_mondrian_test: np.ndarray
    p_irls_test: np.ndarray
    p_gbt_test: np.ndarray
    top20_idx: list[int]


def _make_group_folds(groups: np.ndarray, n_folds: int, seed: int = SEED) -> list[np.ndarray]:
    uniq = np.array(sorted(set(str(g) for g in groups)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    fold_sets = [set(uniq[perm[k::n_folds]]) for k in range(n_folds)]
    return [np.array([i for i, g in enumerate(groups) if str(g) in fs], dtype=np.int64) for fs in fold_sets]


def run_benchmark(ds: SuperconDataset) -> BenchmarkBundle:
    rng = np.random.default_rng(SEED)

    # ── LEVEL 1: Naive Raw Row Random Split (21,263 rows, 80/20)
    perm_raw = rng.permutation(len(ds.y_raw))
    cut_r = int(0.80 * len(ds.y_raw))
    tr_r, te_r = perm_raw[:cut_r], perm_raw[cut_r:]
    gbt_l1 = HistGBTRegressor(n_trees=120, lr=0.08, max_depth=3).fit(ds.X_raw[tr_r], ds.y_raw[tr_r])
    p_l1 = gbt_l1.predict(ds.X_raw[te_r])
    tr_mats = set(ds.raw_materials[int(i)] for i in tr_r)
    tr_sys_r = set(str(ds.raw_chem_systems[int(i)]) for i in tr_r)
    l1_formula_leak = 100.0 * sum(1 for i in te_r if ds.raw_materials[int(i)] in tr_mats) / len(te_r)
    l1_sys_leak = 100.0 * sum(1 for i in te_r if str(ds.raw_chem_systems[int(i)]) in tr_sys_r) / len(te_r)

    # ── LEVEL 2: Formula-Dedup Random Split (15,542 formulas, 80/20)
    perm_u = rng.permutation(len(ds.y))
    cut_u = int(0.80 * len(ds.y))
    tr_u, te_u = perm_u[:cut_u], perm_u[cut_u:]
    gbt_l2 = HistGBTRegressor(n_trees=120, lr=0.08, max_depth=3).fit(ds.X[tr_u], ds.y[tr_u])
    p_l2 = gbt_l2.predict(ds.X[te_u])
    tr_sys_u = set(str(ds.chem_systems[int(i)]) for i in tr_u)
    l2_sys_leak = 100.0 * sum(1 for i in te_u if str(ds.chem_systems[int(i)]) in tr_sys_u) / len(te_u)

    # ── LEVEL 3: Strict Family-Stratified Chemical-System Grouped Split (0% overlap)
    X_tr, y_tr, f_tr = ds.X[ds.idx_train], ds.y[ds.idx_train], ds.families[ds.idx_train]
    X_cal, y_cal, f_cal = ds.X[ds.idx_cal], ds.y[ds.idx_cal], ds.families[ds.idx_cal]
    X_te, y_te, f_te = ds.X[ds.idx_test], ds.y[ds.idx_test], ds.families[ds.idx_test]
    sys_tr = ds.chem_systems[ds.idx_train]

    mean_pred_te = np.full(len(y_te), float(y_tr.mean()))
    ridge_reg = RidgeRegressor(lam=15.0).fit(X_tr, y_tr)
    p_ridge_te = ridge_reg.predict(X_te)

    gbt_reg = HistGBTRegressor(n_trees=140, lr=0.08, max_depth=3).fit(X_tr, y_tr)
    p_gbt_cal = gbt_reg.predict(X_cal)
    p_gbt_te = gbt_reg.predict(X_te)

    # Compact parsimony ablation: top-20 descriptors ranked by |Ridge standardized coef|
    top20_idx = sorted(
        np.argsort(-np.abs(ridge_reg.coef_))[:20].tolist()
    )
    gbt_top20 = HistGBTRegressor(n_trees=140, lr=0.08, max_depth=3).fit(X_tr[:, top20_idx], y_tr)
    p_top20_te = gbt_top20.predict(X_te[:, top20_idx])

    # 5-Fold GroupKFold CV by chem_system
    folds = _make_group_folds(ds.chem_systems, n_folds=5, seed=SEED)
    cv_ridge_r2, cv_ridge_rmse, cv_gbt_r2, cv_gbt_rmse, cv_gbt_mae = [], [], [], [], []
    all_idx = np.arange(len(ds.y))
    for k in range(5):
        va = folds[k]
        tr_mask = np.ones(len(ds.y), dtype=bool)
        tr_mask[va] = False
        tr_k = all_idx[tr_mask]
        rm = RidgeRegressor(lam=15.0).fit(ds.X[tr_k], ds.y[tr_k])
        gm = HistGBTRegressor(n_trees=120, lr=0.08, max_depth=3).fit(ds.X[tr_k], ds.y[tr_k])
        mr = reg_metrics(ds.y[va], rm.predict(ds.X[va]))
        mg = reg_metrics(ds.y[va], gm.predict(ds.X[va]))
        cv_ridge_r2.append(mr["r2"])
        cv_ridge_rmse.append(mr["rmse_k"])
        cv_gbt_r2.append(mg["r2"])
        cv_gbt_rmse.append(mg["rmse_k"])
        cv_gbt_mae.append(mg["mae_k"])

    # ── Locally-Scaled OOF Residual Model (2-fold grouped by chem_system inside train!)
    oof_folds = _make_group_folds(sys_tr, n_folds=2, seed=SEED + 1)
    oof_abs_res = np.zeros(len(y_tr), dtype=np.float64)
    all_tr = np.arange(len(y_tr))
    for k in range(2):
        va_local = oof_folds[k]
        tr_mask = np.ones(len(y_tr), dtype=bool)
        tr_mask[va_local] = False
        tr_local = all_tr[tr_mask]
        g_fold = HistGBTRegressor(n_trees=120, lr=0.08, max_depth=3).fit(X_tr[tr_local], y_tr[tr_local])
        oof_abs_res[va_local] = np.abs(y_tr[va_local] - g_fold.predict(X_tr[va_local]))

    sigma_reg = HistGBTRegressor(n_trees=60, lr=0.08, max_depth=2, clip_min=1.0).fit(X_tr, oof_abs_res)
    sig_cal = sigma_reg.predict(X_cal)
    sig_te = sigma_reg.predict(X_te)

    # ── Regression Conformal 90% (Split vs Locally-Scaled OOF vs Mondrian Family)
    split_conf = SplitConformalReg(alpha=0.10).fit(y_cal, p_gbt_cal)
    scaled_conf = LocallyScaledConformalReg(alpha=0.10, floor_k=2.0).fit(y_cal, p_gbt_cal, sig_cal)
    mondrian_conf = MondrianFamilyConformalReg(alpha=0.10).fit(y_cal, p_gbt_cal, f_cal)

    _, _, hw_split_te = split_conf.interval(p_gbt_te)
    _, _, hw_scaled_te = scaled_conf.interval(p_gbt_te, sig_te)
    _, _, hw_mondrian_te = mondrian_conf.interval(p_gbt_te, f_te)

    abs_err_te = np.abs(y_te - p_gbt_te)

    def _summarize_reg_conf(hw: np.ndarray, extra: dict[str, Any]) -> dict[str, Any]:
        by_fam: dict[str, dict[str, float]] = {}
        for fam in FAMILIES:
            m = f_te == fam
            by_fam[fam] = {
                "n_test": int(m.sum()),
                "coverage_pct": round(float(np.mean(abs_err_te[m] <= hw[m])) * 100.0, 2),
                "mean_half_width_k": round(float(hw[m].mean()), 2),
            }
        return {
            **extra,
            "overall_coverage_pct": round(float(np.mean(abs_err_te <= hw)) * 100.0, 2),
            "mean_width_k": round(float(2.0 * hw.mean()), 2),
            "by_family": by_fam,
        }

    reg_conformal_summary = {
        "target_coverage_pct": 90.0,
        "split_constant": _summarize_reg_conf(hw_split_te, {"q_k": round(split_conf.q_, 2)}),
        "locally_scaled_oof": _summarize_reg_conf(hw_scaled_te, {"q_norm": round(scaled_conf.q_norm_, 3)}),
        "mondrian_family": _summarize_reg_conf(
            hw_mondrian_te,
            {"q_by_family_k": {k: round(v, 2) for k, v in mondrian_conf.q_by_family_.items()}},
        ),
    }

    # ── LEVEL 4: Leave-One-Chemical-Family-Out + PCA+Mahalanobis OOD
    lofo_results: dict[str, dict[str, Any]] = {}
    for hold_fam in ["Cuprate", "Iron_Based", "Boride_Carbide", "Niobium_Alloy"]:
        tr_f = np.flatnonzero(ds.families != hold_fam)
        te_f = np.flatnonzero(ds.families == hold_fam)
        rm = RidgeRegressor(lam=25.0).fit(ds.X[tr_f], ds.y[tr_f])
        gm = HistGBTRegressor(n_trees=120, lr=0.08, max_depth=3).fit(ds.X[tr_f], ds.y[tr_f])
        pr = rm.predict(ds.X[te_f])
        pg = gm.predict(ds.X[te_f])

        ood = PCAMahalanobisOOD(n_components=16).fit(ds.X[tr_f])
        in_eval = np.flatnonzero((ds.families != hold_fam) & np.isin(all_idx, ds.idx_test))
        s_in = ood.score(ds.X[in_eval])
        s_ood = ood.score(ds.X[te_f])
        y_ood = np.concatenate([np.zeros(len(s_in), dtype=np.int64), np.ones(len(s_ood), dtype=np.int64)])
        sc_ood = np.concatenate([s_in, s_ood])
        thr95 = float(np.percentile(s_in, 95.0))
        lofo_results[hold_fam] = {
            "n_test": int(len(te_f)),
            "true_mean_k": round(float(ds.y[te_f].mean()), 2),
            "pred_ridge_mean_k": round(float(pr.mean()), 2),
            "pred_gbt_mean_k": round(float(pg.mean()), 2),
            "ridge": reg_metrics(ds.y[te_f], pr),
            "gbt": reg_metrics(ds.y[te_f], pg),
            "ood_pca_mahal": {
                "auroc": round(roc_auc_score(y_ood, sc_ood), 4),
                "flag_rate_at_5pct_fpr": round(float(np.mean(s_ood > thr95)) * 100.0, 2),
                "median_in": round(float(np.median(s_in)), 2),
                "median_ood": round(float(np.median(s_ood)), 2),
            },
        }

    # Full-train OOD model for serving
    ood_full = PCAMahalanobisOOD(n_components=16).fit(X_tr)

    # ── Liquid-Nitrogen (Tc >= 77 K) Binary Screening
    y77_tr = ds.is_ln2[ds.idx_train]
    y77_cal = ds.is_ln2[ds.idx_cal]
    y77_te = ds.is_ln2[ds.idx_test]

    irls_ln2 = IRLSLogistic(lam=20.0).fit(X_tr, y77_tr)
    irls_raw_cal = irls_ln2.predict_proba(X_cal)
    irls_raw_te = irls_ln2.predict_proba(X_te)
    irls_ln2_platt = PlattCalibrator().fit(irls_raw_cal, y77_cal)
    p_irls_ln2_te = irls_ln2_platt.transform(irls_raw_te)

    gbt_ln2 = HistGBTClassifier(n_trees=110, lr=0.08, max_depth=3).fit(X_tr, y77_tr)
    gbt_raw_cal = gbt_ln2.predict_proba(X_cal)
    gbt_raw_te = gbt_ln2.predict_proba(X_te)
    gbt_ln2_platt = PlattCalibrator().fit(gbt_raw_cal, y77_cal)
    p_gbt_ln2_cal = gbt_ln2_platt.transform(gbt_raw_cal)
    p_gbt_ln2_te = gbt_ln2_platt.transform(gbt_raw_te)

    ln2_marginal_conf = BinaryConformalScreener(alpha=0.05, mondrian=False).fit(p_gbt_ln2_cal, y77_cal)
    ln2_mondrian_conf = BinaryConformalScreener(alpha=0.05, mondrian=True).fit(p_gbt_ln2_cal, y77_cal)

    ln2_summary = {
        "threshold_k": 77.0,
        "test_n": int(len(y77_te)),
        "test_positive_count": int(y77_te.sum()),
        "test_positive_rate_pct": round(float(100.0 * y77_te.mean()), 2),
        "irls_platt": {
            "roc_auc": round(roc_auc_score(y77_te, p_irls_ln2_te), 4),
            "pr_auc": round(pr_auc_score(y77_te, p_irls_ln2_te), 4),
            "ece": round(binary_ece(y77_te, p_irls_ln2_te), 4),
            "ece_raw": round(binary_ece(y77_te, irls_raw_te), 4),
            "brier": round(binary_brier(y77_te, p_irls_ln2_te), 4),
        },
        "gbt_platt": {
            "roc_auc": round(roc_auc_score(y77_te, p_gbt_ln2_te), 4),
            "pr_auc": round(pr_auc_score(y77_te, p_gbt_ln2_te), 4),
            "ece": round(binary_ece(y77_te, p_gbt_ln2_te), 4),
            "ece_raw": round(binary_ece(y77_te, gbt_raw_te), 4),
            "brier": round(binary_brier(y77_te, p_gbt_ln2_te), 4),
        },
        "conformal_95_marginal": ln2_marginal_conf.evaluate(p_gbt_ln2_te, y77_te),
        "conformal_95_mondrian": ln2_mondrian_conf.evaluate(p_gbt_ln2_te, y77_te),
    }

    metrics = {
        "leakage_ladder": {
            "level1_raw_random_gbt": {
                "n_train": int(len(tr_r)),
                "n_test": int(len(te_r)),
                "formula_overlap_pct": round(l1_formula_leak, 2),
                "chemsys_overlap_pct": round(l1_sys_leak, 2),
                **reg_metrics(ds.y_raw[te_r], p_l1),
            },
            "level2_dedup_random_gbt": {
                "n_train": int(len(tr_u)),
                "n_test": int(len(te_u)),
                "formula_overlap_pct": 0.0,
                "chemsys_overlap_pct": round(l2_sys_leak, 2),
                **reg_metrics(ds.y[te_u], p_l2),
            },
            "level3_chemsys_grouped": {
                "n_train": int(len(X_tr)),
                "n_cal": int(len(X_cal)),
                "n_test": int(len(X_te)),
                "formula_overlap_pct": 0.0,
                "chemsys_overlap_pct": 0.0,
                "mean_baseline": reg_metrics(y_te, mean_pred_te),
                "ridge_81": reg_metrics(y_te, p_ridge_te),
                "gbt_top20": reg_metrics(y_te, p_top20_te),
                "gbt_81": reg_metrics(y_te, p_gbt_te),
            },
        },
        "cv_5fold_chemsys": {
            "ridge_81": {
                "r2_mean": round(float(np.mean(cv_ridge_r2)), 4),
                "r2_std": round(float(np.std(cv_ridge_r2)), 4),
                "rmse_mean_k": round(float(np.mean(cv_ridge_rmse)), 2),
                "rmse_std_k": round(float(np.std(cv_ridge_rmse)), 2),
            },
            "gbt_81": {
                "r2_mean": round(float(np.mean(cv_gbt_r2)), 4),
                "r2_std": round(float(np.std(cv_gbt_r2)), 4),
                "rmse_mean_k": round(float(np.mean(cv_gbt_rmse)), 2),
                "rmse_std_k": round(float(np.std(cv_gbt_rmse)), 2),
                "mae_mean_k": round(float(np.mean(cv_gbt_mae)), 2),
            },
        },
        "lofo_extrapolation": lofo_results,
        "conformal_regression_90": reg_conformal_summary,
        "ln2_screening_77k": ln2_summary,
    }

    return BenchmarkBundle(
        metrics=metrics,
        ridge_reg=ridge_reg,
        gbt_reg=gbt_reg,
        sigma_reg=sigma_reg,
        irls_ln2=irls_ln2,
        irls_ln2_platt=irls_ln2_platt,
        gbt_ln2=gbt_ln2,
        gbt_ln2_platt=gbt_ln2_platt,
        split_conf=split_conf,
        scaled_conf=scaled_conf,
        mondrian_conf=mondrian_conf,
        ln2_marginal_conf=ln2_marginal_conf,
        ln2_mondrian_conf=ln2_mondrian_conf,
        ood_full=ood_full,
        y_pred_test=p_gbt_te,
        hw_split_test=hw_split_te,
        hw_scaled_test=hw_scaled_te,
        hw_mondrian_test=hw_mondrian_te,
        p_irls_test=p_irls_ln2_te,
        p_gbt_test=p_gbt_ln2_te,
        top20_idx=top20_idx,
    )
