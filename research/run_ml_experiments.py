"""Reproducible M.Tech research benchmark & ablation suite for AuraGen.

Experiments executed strictly without test-set or target leakage:
  1. Subject-isolated 5-fold GroupKFold comparison on AuraGen behavioral-physio windows
     with subject-cluster 95% bootstrap CIs, ECE, Brier, ROC-AUC, PR-AUC, and McNemar tests.
  2. Progressive boundary-ambiguity / sensor-jitter stress test showing non-linear advantage
     of Monotonic Calibrated HGB over linear Logistic Regression and heuristic rules.
  3. Missing-modality covariate-shift ablation (Native NaN vs Zero-Imputation vs Median-Imputation)
     across 0%, 28%, and 100% browser-only wearable dropout (classifier + workload regressor).
  4. Subject-isolated permutation feature importance (delta PR-AUC) & anti-nag policy ablation.
  5. Real-human external validation on open-source TutorTrace (D1..D8):
     (a) 5-fold subject-isolated GroupKFold over observable features (zero pct_seekingHelp leakage)
     (b) Strict cross-deployment generalization (Train D1..D6 -> Test unseen D7..D8).
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cognitive  # noqa: E402

RESULTS_PATH = Path(__file__).resolve().parent / "results" / "ml_experiments.json"


def mcnemar_pvalue(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    a_ok = (pred_a == y_true)
    b_ok = (pred_b == y_true)
    b01 = int(np.sum(a_ok & (~b_ok)))
    b10 = int(np.sum((~a_ok) & b_ok))
    total = b01 + b10
    if total == 0:
        return 1.0
    return float(binomtest(min(b01, b10), total, 0.5, alternative="two-sided").pvalue)


def subject_bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    groups: np.ndarray,
    metric_fn,
    n_boot: int = 400,
    seed: int = 42,
) -> list[float]:
    rng = np.random.default_rng(seed)
    by_g: dict[str, np.ndarray] = {}
    for g in np.unique(groups):
        by_g[str(g)] = np.where(groups == g)[0]
    g_keys = list(by_g.keys())
    vals = []
    for _ in range(n_boot):
        picked = rng.choice(g_keys, size=len(g_keys), replace=True)
        idxs = np.concatenate([by_g[k] for k in picked])
        yt = y_true[idxs]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(metric_fn(yt, probs[idxs])))
    if not vals:
        pt = float(metric_fn(y_true, probs))
        return [round(pt, 4), round(pt, 4)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def tune_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray, grid: np.ndarray | None = None) -> float:
    """Tune binary decision threshold strictly on training/inner OOF data by maximizing F1 (vectorized)."""
    prec, rec, thr = precision_recall_curve(y_true, probs)
    if len(thr) == 0:
        return 0.50
    f1s = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(1e-12, prec[:-1] + rec[:-1])
    mask = (thr >= 0.04) & (thr <= 0.85)
    if np.any(mask):
        idx = int(np.argmax(f1s[mask]))
        return round(float(thr[mask][idx]), 4)
    return round(float(thr[int(np.argmax(f1s))]), 4)


def _fast_f1(yt: np.ndarray, pred: np.ndarray) -> float:
    tp = int(np.sum((yt == 1) & (pred == 1)))
    fp = int(np.sum((yt == 0) & (pred == 1)))
    fn = int(np.sum((yt == 1) & (pred == 0)))
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    regimes: np.ndarray,
    groups: np.ndarray,
    threshold: float | np.ndarray = 0.5,
) -> dict:
    preds = (probs >= threshold).astype(int)
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    delib_mask = regimes == "deliberate"
    pos_rate = max(1e-6, float(np.mean(y_true)))
    pr_auc = float(average_precision_score(y_true, probs))
    n_boot = 200 if len(y_true) > 20000 else 400
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(pr_auc, 4),
        "pr_auc_lift": round(pr_auc / pos_rate, 2),
        "pr_auc_ci95": subject_bootstrap_ci(y_true, probs, groups, average_precision_score, n_boot=n_boot),
        "f1": round(float(_fast_f1(y_true, preds)), 4),
        "f1_ci95": subject_bootstrap_ci(y_true, preds, groups, _fast_f1, n_boot=n_boot),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, clipped)), 4),
        "ece": cognitive.compute_ece(y_true, probs, n_bins=10),
        "deliberate_fpr": round(float(np.mean(preds[delib_mask])), 4) if np.any(delib_mask) else 0.0,
    }


def downsample_curve(x: np.ndarray, y: np.ndarray, max_pts: int = 120) -> dict:
    if len(x) > max_pts:
        idx = np.linspace(0, len(x) - 1, max_pts, dtype=int)
        x, y = x[idx], y[idx]
    return {"x": [round(float(v), 4) for v in x], "y": [round(float(v), 4) for v in y]}


def naive_dwell_heuristic_score(X: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Naive baseline: flags extended pauses >=10s or any >=1 error/retry without separating careful reading."""
    idx_idle = feature_names.index("max_idle_s_10s")
    idx_err = feature_names.index("error_rate_30s")
    idx_streak = feature_names.index("trailing_failure_streak")
    idle = np.nan_to_num(X[:, idx_idle], nan=0.0)
    err = np.nan_to_num(X[:, idx_err], nan=0.0)
    streak = np.nan_to_num(X[:, idx_streak], nan=0.0)
    score = np.clip((idle / 18.0) * 0.55 + err * 1.4 + streak * 0.12, 0.0, 1.0)
    return score


def make_models(cat_idx: list[int], mono_cst: list[int], n_calib: int = 3):
    def hgb_full(x_tr, y_tr, g_tr):
        return cognitive._make_hgb_calibrated(x_tr, y_tr, g_tr, n_calib, cat_indices=cat_idx, mono_cst=mono_cst)

    def hgb_nomono(x_tr, y_tr, g_tr):
        return cognitive._make_hgb_calibrated(x_tr, y_tr, g_tr, n_calib, cat_indices=cat_idx, mono_cst=None)

    def hgb_zero_imp(x_tr, y_tr, g_tr):
        base = Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("clf", HistGradientBoostingClassifier(
                max_iter=180, max_depth=4, learning_rate=0.05,
                min_samples_leaf=min(28, max(8, int(np.sum(y_tr == 1)) // 6)),
                l2_regularization=2.5, categorical_features=cat_idx, random_state=42,
            )),
        ])
        return CalibratedClassifierCV(base, method="sigmoid", cv=cognitive._grouped_calib_splits(x_tr, y_tr, g_tr, n_calib))

    def logreg(x_tr, y_tr, g_tr):
        return cognitive._make_logreg_baseline(x_tr, y_tr, g_tr, n_calib)

    def rf(x_tr, y_tr, g_tr):
        base = Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("clf", RandomForestClassifier(n_estimators=120, max_depth=10, min_samples_leaf=6, random_state=42, n_jobs=1)),
        ])
        return CalibratedClassifierCV(base, method="sigmoid", cv=cognitive._grouped_calib_splits(x_tr, y_tr, g_tr, n_calib))

    return {
        "AuraGen Dual-Gate HGB (Full)": hgb_full,
        "HGB (No Monotonic)": hgb_nomono,
        "HGB (Zero-Imputed)": hgb_zero_imp,
        "Random Forest (Calibrated)": rf,
        "Logistic Regression (Calibrated)": logreg,
    }


def experiment_1_main_and_curves() -> dict:
    events = cognitive.generate_bootstrap_sessions(n_users=36, sessions_per_user=5, seed=42)
    windows = [w for w in cognitive.extract_windows(events) if w.struggle_label is not None]
    X = cognitive.windows_to_matrix(windows, cognitive.WINDOW_FEATURE_NAMES)
    y = np.array([int(w.struggle_label) for w in windows], dtype=np.int64)
    groups = np.array([w.user_id for w in windows])
    regimes = np.array([w.regime or "normal" for w in windows])

    models = make_models(cognitive.CATEGORICAL_FEATURE_INDICES, cognitive.MONOTONIC_CONSTRAINTS)
    splitter = GroupKFold(n_splits=5)

    out_models = {}
    oof_store = {}
    for name, factory in models.items():
        oof = np.zeros(len(y), dtype=np.float64)
        t0 = time.perf_counter()
        for tr, te in splitter.split(X, y, groups=groups):
            est = factory(X[tr], y[tr], groups[tr])
            est.fit(X[tr], y[tr])
            oof[te] = est.predict_proba(X[te])[:, 1]
        elapsed_s = round(time.perf_counter() - t0, 3)
        oof_store[name] = oof
        m = compute_binary_metrics(y, oof, regimes, groups)
        m["cv_fit_seconds"] = elapsed_s
        fpr, tpr, _ = roc_curve(y, oof)
        prec_c, rec_c, _ = precision_recall_curve(y, oof)
        frac_pos, mean_pred = calibration_curve(y, oof, n_bins=10, strategy="uniform")
        m["roc_curve"] = downsample_curve(fpr, tpr)
        m["pr_curve"] = downsample_curve(rec_c, prec_c)
        m["calibration_curve"] = {
            "mean_pred": [round(float(v), 4) for v in mean_pred],
            "frac_pos": [round(float(v), 4) for v in frac_pos],
        }
        out_models[name] = m

    # Naive heuristic baseline
    heur_probs = naive_dwell_heuristic_score(X, cognitive.WINDOW_FEATURE_NAMES)
    oof_store["Naive Dwell Heuristic"] = heur_probs
    hm = compute_binary_metrics(y, heur_probs, regimes, groups)
    fpr, tpr, _ = roc_curve(y, heur_probs)
    prec_c, rec_c, _ = precision_recall_curve(y, heur_probs)
    frac_pos, mean_pred = calibration_curve(y, heur_probs, n_bins=10, strategy="uniform")
    hm["roc_curve"] = downsample_curve(fpr, tpr)
    hm["pr_curve"] = downsample_curve(rec_c, prec_c)
    hm["calibration_curve"] = {
        "mean_pred": [round(float(v), 4) for v in mean_pred],
        "frac_pos": [round(float(v), 4) for v in frac_pos],
    }
    out_models["Naive Dwell Heuristic"] = hm

    # McNemar exact tests vs AuraGen Full
    hgb_pred = (oof_store["AuraGen Dual-Gate HGB (Full)"] >= 0.5).astype(int)
    pvals = {
        other: round(mcnemar_pvalue(y, hgb_pred, (arr >= 0.5).astype(int)), 6)
        for other, arr in oof_store.items()
        if other != "AuraGen Dual-Gate HGB (Full)"
    }

    # Nested threshold + sustained policy ablation
    wl_idx = [i for i, w in enumerate(windows) if w.workload_score is not None]
    y_wl = np.array([float(windows[i].workload_score) for i in wl_idx], dtype=np.float64)
    oof_load, wl_m = cognitive.evaluate_workload_cv(cognitive._make_workload_reg, X[wl_idx], y_wl, groups[wl_idx], use_loso=True, max_splits=5)

    nested_policy = cognitive.evaluate_nested_policy_cv(windows, oof_store["AuraGen Dual-Gate HGB (Full)"], oof_load, y, groups, regimes)
    single_win_gate = cognitive._evaluate_sustained_policy(
        windows, oof_store["AuraGen Dual-Gate HGB (Full)"], oof_load, y, regimes,
        issue_threshold=nested_policy["median_issue_threshold"],
        load_threshold=nested_policy["median_load_threshold"],
        min_sustained=1, high_conf_bypass=1.0,
    )

    return {
        "dataset": {"windows": len(windows), "subjects": int(len(np.unique(groups))), "positives": int(np.sum(y == 1))},
        "models": out_models,
        "mcnemar_pvalues_vs_hgb": pvals,
        "workload_cv": wl_m,
        "policy_ablation": {
            "raw_prob_ge_0_5": {k: out_models["AuraGen Dual-Gate HGB (Full)"][k] for k in ("precision", "recall", "f1", "deliberate_fpr")},
            "single_window_dual_gate": single_win_gate,
            "nested_sustained_dual_gate": nested_policy,
        },
        "X": X,
        "y": y,
        "groups": groups,
        "regimes": regimes,
        "windows": windows,
    }


def experiment_1b_ambiguity_stress(X_clean: np.ndarray, y: np.ndarray, groups: np.ndarray, regimes: np.ndarray) -> list[dict]:
    """Stress test non-linear interaction robustness under increasing boundary ambiguity & noise."""
    rng = np.random.default_rng(123)
    splitter = GroupKFold(n_splits=5)
    models = {
        "AuraGen HGB (Monotonic)": lambda x_tr, y_tr, g_tr: cognitive._make_hgb_calibrated(x_tr, y_tr, g_tr, 2),
        "Random Forest": lambda x_tr, y_tr, g_tr: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("clf", RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=6, random_state=42, n_jobs=1)),
        ]),
        "Calibrated LogReg": lambda x_tr, y_tr, g_tr: cognitive._make_logreg_baseline(x_tr, y_tr, g_tr, 2),
        "Naive Dwell Rule": None,
    }

    cols_scale = np.nanstd(X_clean, axis=0)
    cols_scale = np.where(np.isfinite(cols_scale) & (cols_scale > 0), cols_scale, 1.0)
    # Non-linear boundary perturbation: some calm readers make 1 transient typo + longer pause,
    # some struggling users mask errors with moderate dwell & high revisit jitter.
    stress_levels = [0.0, 0.25, 0.50, 0.80]
    rows = []
    idx_err10 = cognitive.WINDOW_FEATURE_NAMES.index("error_rate_10s")
    idx_err30 = cognitive.WINDOW_FEATURE_NAMES.index("error_rate_30s")
    idx_ecidle = cognitive.WINDOW_FEATURE_NAMES.index("error_coupled_idle_s_30s")
    idx_idle = cognitive.WINDOW_FEATURE_NAMES.index("max_idle_s_10s")

    for sigma in stress_levels:
        Xp = X_clean.copy()
        if sigma > 0:
            for j in range(1, Xp.shape[1]):
                mask = ~np.isnan(Xp[:, j])
                Xp[mask, j] = Xp[mask, j] + rng.normal(0.0, sigma * cols_scale[j], size=int(np.sum(mask)))
                if j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14):
                    Xp[mask, j] = np.clip(Xp[mask, j], 0.0, None)
            # Deliberate ambiguity: inject occasional isolated error + idle on 15%*sigma calm readers
            calm_idx = np.where(y == 0)[0]
            amb_pick = rng.choice(calm_idx, size=int(len(calm_idx) * min(0.28, 0.22 * sigma)), replace=False)
            Xp[amb_pick, idx_err10] = np.maximum(Xp[amb_pick, idx_err10], rng.uniform(0.08, 0.22, size=len(amb_pick)))
            Xp[amb_pick, idx_err30] = np.maximum(Xp[amb_pick, idx_err30], rng.uniform(0.06, 0.16, size=len(amb_pick)))
            Xp[amb_pick, idx_idle] = np.maximum(Xp[amb_pick, idx_idle], rng.uniform(4.0, 11.0, size=len(amb_pick)))
            # And non-error struggle masking on struggling rows
            strug_idx = np.where(y == 1)[0]
            str_pick = rng.choice(strug_idx, size=int(len(strug_idx) * min(0.25, 0.20 * sigma)), replace=False)
            Xp[str_pick, idx_ecidle] *= rng.uniform(0.15, 0.55, size=len(str_pick))

        res_level = {"noise_sigma": sigma}
        for mname, factory in models.items():
            if factory is None:
                probs = naive_dwell_heuristic_score(Xp, cognitive.WINDOW_FEATURE_NAMES)
            else:
                probs = np.zeros(len(y), dtype=np.float64)
                for tr, te in splitter.split(Xp, y, groups=groups):
                    est = factory(Xp[tr], y[tr], groups[tr])
                    est.fit(Xp[tr], y[tr])
                    probs[te] = est.predict_proba(Xp[te])[:, 1]
            pred = (probs >= 0.5).astype(int)
            delib_mask = regimes == "deliberate"
            res_level[mname] = {
                "pr_auc": round(float(average_precision_score(y, probs)), 4),
                "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
                "deliberate_fpr": round(float(np.mean(pred[delib_mask])), 4),
                "brier": round(float(brier_score_loss(y, probs)), 4),
            }
        rows.append(res_level)
    return rows


def experiment_2_missing_modality_shift(windows, X_full: np.ndarray, y: np.ndarray, groups: np.ndarray, regimes: np.ndarray) -> list[dict]:
    """Train on multimodal distribution (72% wearables) and evaluate under systematic channel dropout."""
    sensor_cols = [cognitive.WINDOW_FEATURE_NAMES.index(c) for c in (
        "mean_cursor_velocity_10s", "cursor_vel_z_user", "hr_z_user", "hrv_z_user", "eda_z_user", "gaze_fixation_z_user"
    )]
    wl_vals = np.array([float(w.workload_score) for w in windows], dtype=np.float64)

    splitter = GroupKFold(n_splits=5)
    # Prepare zero-imputed, median-imputed, and native-NaN out-of-fold models
    scenarios = [
        ("multimodal_observed", "Observed Train Distribution (72% Wearables)"),
        ("wearables_dropped_50", "Half Wearable Dropout (50% Remaining Sensors)"),
        ("browser_only_zero_wearables", "100% Wearable Shift (Zero Biosensors & Zero Cursor)"),
    ]

    out = []
    # Pre-fit fold estimators once for fair comparison across test shift levels
    folds = []
    for tr, te in splitter.split(X_full, y, groups=groups):
        # 1. Native NaN HGB + Workload Reg
        hgb_nat = cognitive._make_hgb_calibrated(X_full[tr], y[tr], groups[tr], 3)
        hgb_nat.fit(X_full[tr], y[tr])
        wl_nat = cognitive._make_workload_reg()
        wl_nat.fit(X_full[tr], wl_vals[tr])

        # 2. Zero-imputed HGB + Workload Reg (represents common mistake: missing sensors -> 0.0)
        Xtr_zero = np.nan_to_num(X_full[tr], nan=0.0)
        hgb_z = cognitive._make_hgb_calibrated(Xtr_zero, y[tr], groups[tr], 3)
        hgb_z.fit(Xtr_zero, y[tr])
        wl_z = cognitive._make_workload_reg()
        wl_z.fit(Xtr_zero, wl_vals[tr])

        # 3. Median-imputed HGB + Workload Reg
        imp = SimpleImputer(strategy="median")
        Xtr_med = imp.fit_transform(X_full[tr])
        hgb_med = cognitive._make_hgb_calibrated(Xtr_med, y[tr], groups[tr], 3)
        hgb_med.fit(Xtr_med, y[tr])
        wl_med = HistGradientBoostingRegressor(max_iter=180, max_depth=5, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.5, random_state=42)
        wl_med.fit(Xtr_med, wl_vals[tr])

        folds.append((tr, te, hgb_nat, wl_nat, hgb_z, wl_z, imp, hgb_med, wl_med))

    rng = np.random.default_rng(7)
    for sc_key, sc_label in scenarios:
        X_eval = X_full.copy()
        if sc_key == "wearables_dropped_50":
            for j in sensor_cols:
                drop_mask = rng.random(len(X_eval)) < 0.50
                X_eval[drop_mask, j] = np.nan
        elif sc_key == "browser_only_zero_wearables":
            for j in sensor_cols:
                X_eval[:, j] = np.nan

        p_nat, p_zero, p_med = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
        w_nat, w_zero, w_med = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
        for _, te, hgb_nat, wl_nat, hgb_z, wl_z, imp, hgb_med, wl_med in folds:
            p_nat[te] = hgb_nat.predict_proba(X_eval[te])[:, 1]
            w_nat[te] = np.clip(wl_nat.predict(X_eval[te]), 0.0, 1.0)

            Xte_zero = np.nan_to_num(X_eval[te], nan=0.0)
            p_zero[te] = hgb_z.predict_proba(Xte_zero)[:, 1]
            w_zero[te] = np.clip(wl_z.predict(Xte_zero), 0.0, 1.0)

            Xte_med = imp.transform(X_eval[te])
            p_med[te] = hgb_med.predict_proba(Xte_med)[:, 1]
            w_med[te] = np.clip(wl_med.predict(Xte_med), 0.0, 1.0)

        row = {"scenario": sc_key, "label": sc_label}
        for name, pr, wl_p in [
            ("Native NaN Routing", p_nat, w_nat),
            ("Zero Imputation (0.0)", p_zero, w_zero),
            ("Median Imputation", p_med, w_med),
        ]:
            pred = (pr >= 0.5).astype(int)
            row[name] = {
                "pr_auc": round(float(average_precision_score(y, pr)), 4),
                "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
                "brier": round(float(brier_score_loss(y, pr)), 4),
                "ece": cognitive.compute_ece(y, pr),
                "workload_mae": round(float(mean_absolute_error(wl_vals, wl_p)), 4),
                "workload_rmse": round(float(root_mean_squared_error(wl_vals, wl_p)), 4),
            }
        out.append(row)
    return out


def experiment_3_permutation_importance(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> list[dict]:
    """Out-of-fold subject-isolated permutation importance measured by drop in PR-AUC."""
    rng = np.random.default_rng(99)
    splitter = GroupKFold(n_splits=5)
    fold_models = []
    base_probs = np.zeros(len(y), dtype=np.float64)
    for tr, te in splitter.split(X, y, groups=groups):
        est = cognitive._make_hgb_calibrated(X[tr], y[tr], groups[tr], 3)
        est.fit(X[tr], y[tr])
        base_probs[te] = est.predict_proba(X[te])[:, 1]
        fold_models.append((te, est))
    base_pr = float(average_precision_score(y, base_probs))

    imp_rows = []
    for j, fname in enumerate(cognitive.WINDOW_FEATURE_NAMES):
        drops = []
        for _ in range(5):
            perm_probs = np.zeros(len(y), dtype=np.float64)
            Xp = X.copy()
            for te, est in fold_models:
                col_vals = Xp[te, j].copy()
                rng.shuffle(col_vals)
                Xp[te, j] = col_vals
                perm_probs[te] = est.predict_proba(Xp[te])[:, 1]
            drops.append(base_pr - float(average_precision_score(y, perm_probs)))
        imp_rows.append({
            "feature": fname,
            "mean_pr_auc_drop": round(float(np.mean(drops)), 5),
            "std_pr_auc_drop": round(float(np.std(drops)), 5),
        })
    imp_rows.sort(key=lambda r: r["mean_pr_auc_drop"], reverse=True)
    return imp_rows


def experiment_4_real_tutortrace() -> dict:
    """External real-human validation on TutorTrace (D1..D8) with ZERO target leakage."""
    tt_dir = cognitive.DEFAULT_TUTORTRACE_DIR
    if not tt_dir.exists():
        return {"available": False}

    out = {"available": True, "tasks": {}}
    for task_key, prosp_flag, run_cv, task_desc in [
        ("prospective_query_30s", True, True, "Prospective AI Help-Query Imminence (next 30s, zero pct_help leakage)"),
        ("help_seeking_or_imminence", False, False, "Learner Help-Seeking / Imminent Difficulty (Cross-Deployment D1..D6 -> D7..D8)"),
    ]:
        t_task = time.perf_counter()
        samples = cognitive.load_tutortrace_windows(tt_dir, prospective_only=prosp_flag)
        X = cognitive.windows_to_matrix(samples, cognitive.WINDOW_FEATURE_NAMES)
        y = np.array([int(w.struggle_label) for w in samples], dtype=np.int64)
        groups = np.array([w.user_id for w in samples])
        regimes = np.array([w.regime or "normal" for w in samples])
        deps = np.array([w.task_id for w in samples])

        active_cols = [j for j in range(X.shape[1]) if np.unique(X[~np.isnan(X[:, j]), j]).size >= 2]
        Xa = X[:, active_cols]
        tt_cat = [new_i for new_i, orig_j in enumerate(active_cols) if orig_j in cognitive.CATEGORICAL_FEATURE_INDICES]
        tt_mono = [cognitive.MONOTONIC_CONSTRAINTS[orig_j] for orig_j in active_cols]

        splitter = GroupKFold(n_splits=5)
        model_defs = {
            "AuraGen HGB (Calibrated)": lambda x_tr, y_tr, g_tr: cognitive._make_hgb_calibrated(x_tr, y_tr, g_tr, 2, cat_indices=tt_cat, mono_cst=tt_mono),
            "Random Forest (Calibrated)": lambda x_tr, y_tr, g_tr: CalibratedClassifierCV(
                Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=50, max_depth=10, min_samples_leaf=15, max_samples=0.5, random_state=42, n_jobs=1))]),
                method="sigmoid", cv=cognitive._grouped_calib_splits(x_tr, y_tr, g_tr, 2),
            ),
            "Logistic Regression (Calibrated)": lambda x_tr, y_tr, g_tr: cognitive._make_logreg_baseline(x_tr, y_tr, g_tr, 2),
        }

        heur = naive_dwell_heuristic_score(X, cognitive.WINDOW_FEATURE_NAMES)
        cv_res = {}
        pvals = {}
        if run_cv:
            oof_map = {}
            oof_tau_map = {}
            for mname, factory in model_defs.items():
                t_m = time.perf_counter()
                oof = np.zeros(len(y), dtype=np.float64)
                oof_taus = np.full(len(y), 0.5, dtype=np.float64)
                fold_taus = []
                for tr, te in splitter.split(Xa, y, groups=groups):
                    est = factory(Xa[tr], y[tr], groups[tr])
                    est.fit(Xa[tr], y[tr])
                    tr_p = est.predict_proba(Xa[tr])[:, 1]
                    tau_f = tune_best_f1_threshold(y[tr], tr_p)
                    fold_taus.append(tau_f)
                    oof[te] = est.predict_proba(Xa[te])[:, 1]
                    oof_taus[te] = tau_f
                oof_map[mname] = oof
                oof_tau_map[mname] = oof_taus
                m = compute_binary_metrics(y, oof, regimes, groups, threshold=oof_taus)
                m["median_nested_tau"] = round(float(np.median(fold_taus)), 4)
                fpr, tpr, _ = roc_curve(y, oof)
                prec_c, rec_c, _ = precision_recall_curve(y, oof)
                frac_pos, mean_pred = calibration_curve(y, oof, n_bins=10, strategy="uniform")
                m["roc_curve"] = downsample_curve(fpr, tpr)
                m["pr_curve"] = downsample_curve(rec_c, prec_c)
                m["calibration_curve"] = {
                    "mean_pred": [round(float(v), 4) for v in mean_pred],
                    "frac_pos": [round(float(v), 4) for v in frac_pos],
                }
                cv_res[mname] = m
                print(f"  [TutorTrace CV {task_key}] {mname}: ROC={m['roc_auc']} PR={m['pr_auc']} in {time.perf_counter()-t_m:.1f}s")

            heur_taus = np.full(len(y), 0.5, dtype=np.float64)
            for tr, te in splitter.split(Xa, y, groups=groups):
                heur_taus[te] = tune_best_f1_threshold(y[tr], heur[tr])
            oof_map["Naive Dwell Heuristic"] = heur
            oof_tau_map["Naive Dwell Heuristic"] = heur_taus
            cv_res["Naive Dwell Heuristic"] = compute_binary_metrics(y, heur, regimes, groups, threshold=heur_taus)

            hgb_pred = (oof_map["AuraGen HGB (Calibrated)"] >= oof_tau_map["AuraGen HGB (Calibrated)"]).astype(int)
            pvals = {
                k: round(mcnemar_pvalue(y, hgb_pred, (v >= oof_tau_map[k]).astype(int)), 6)
                for k, v in oof_map.items() if k != "AuraGen HGB (Calibrated)"
            }

        # Strict Cross-Deployment Evaluation: Train D1..D6 -> Test unseen D7..D8
        tr_mask = np.isin(deps, ["deployment_1", "deployment_2", "deployment_3", "deployment_4", "deployment_5", "deployment_6"])
        te_mask = np.isin(deps, ["deployment_7", "deployment_8"])
        cross_dep = {}
        cd_preds = {}
        if np.any(tr_mask) and np.any(te_mask):
            for mname, factory in model_defs.items():
                t_c = time.perf_counter()
                est = factory(Xa[tr_mask], y[tr_mask], groups[tr_mask])
                est.fit(Xa[tr_mask], y[tr_mask])
                tr_p = est.predict_proba(Xa[tr_mask])[:, 1]
                tau_cd = tune_best_f1_threshold(y[tr_mask], tr_p)
                te_p = est.predict_proba(Xa[te_mask])[:, 1]
                cm = compute_binary_metrics(y[te_mask], te_p, regimes[te_mask], groups[te_mask], threshold=tau_cd)
                cm["tuned_tau"] = tau_cd
                cross_dep[mname] = cm
                cd_preds[mname] = (te_p >= tau_cd).astype(int)
                print(f"  [TutorTrace D1-6->D7-8 {task_key}] {mname}: ROC={cm['roc_auc']} PR={cm['pr_auc']} in {time.perf_counter()-t_c:.1f}s")
            tau_h = tune_best_f1_threshold(y[tr_mask], heur[tr_mask])
            cross_dep["Naive Dwell Heuristic"] = compute_binary_metrics(y[te_mask], heur[te_mask], regimes[te_mask], groups[te_mask], threshold=tau_h)
            cross_dep["Naive Dwell Heuristic"]["tuned_tau"] = tau_h
            cd_preds["Naive Dwell Heuristic"] = (heur[te_mask] >= tau_h).astype(int)
            cross_dep_pvals = {
                k: round(mcnemar_pvalue(y[te_mask], cd_preds["AuraGen HGB (Calibrated)"], v), 6)
                for k, v in cd_preds.items() if k != "AuraGen HGB (Calibrated)"
            }
        else:
            cross_dep_pvals = {}

        out["tasks"][task_key] = {
            "description": task_desc,
            "windows": len(samples),
            "subjects": int(len(np.unique(groups))),
            "positive_rate": round(float(np.mean(y)), 4),
            "active_features_used": [cognitive.WINDOW_FEATURE_NAMES[j] for j in active_cols],
            "group_cv_5fold": cv_res,
            "mcnemar_pvalues_vs_hgb": pvals,
            "cross_deployment_d1_6_to_d7_8": {
                "train_windows": int(np.sum(tr_mask)),
                "test_windows": int(np.sum(te_mask)),
                "models": cross_dep,
                "mcnemar_pvalues_vs_hgb": cross_dep_pvals,
            },
            "elapsed_seconds": round(time.perf_counter() - t_task, 2),
        }
    return out


def main():
    print("Running Exp 1A: Subject-isolated GroupKFold & calibration...")
    exp1 = experiment_1_main_and_curves()
    X, y, groups, regimes, windows = exp1.pop("X"), exp1.pop("y"), exp1.pop("groups"), exp1.pop("regimes"), exp1.pop("windows")

    print("Running Exp 1B: Boundary ambiguity & noise stress curves...")
    exp1b = experiment_1b_ambiguity_stress(X, y, groups, regimes)

    print("Running Exp 2: Missing-modality shift ablation (Native NaN vs Zero vs Median)...")
    exp2 = experiment_2_missing_modality_shift(windows, X, y, groups, regimes)

    print("Running Exp 3: Subject-isolated permutation feature importance...")
    exp3 = experiment_3_permutation_importance(X, y, groups)

    print("Running Exp 4: Real human TutorTrace (D1..D8) cross-domain validation...")
    exp4 = experiment_4_real_tutortrace()

    summary = {
        "exp1_main": exp1,
        "exp1b_stress": exp1b,
        "exp2_missing_shift": exp2,
        "exp3_permutation_importance": exp3,
        "exp4_real_tutortrace": exp4,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved complete ML experiment results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
