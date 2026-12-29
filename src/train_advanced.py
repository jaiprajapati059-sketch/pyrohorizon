"""PyroHorizon — Phase 4: Survival Modeling & Comparison (No `sksurv` Required).

Uses pure `lifelines`, `xgboost`, `numpy`, and `scipy` so it runs cleanly on
Windows environments where `sksurv`'s compiled `_coxnet` DLL is blocked by
Application Control policy.

Models trained & tuned on the validation split:
  1. Cox PH Baseline       (`lifelines.CoxPHFitter` with L2 penalizer grid)
  2. Weibull AFT           (`lifelines.WeibullAFTFitter` with penalizer grid)
  3. XGBoost AFT           (`xgboost` with `objective="survival:aft"` & early stopping)

Evaluates Harrell's C-index (`lifelines.utils.concordance_index`), Uno's IPCW
C-index, IPCW horizon Brier scores at [12h, 24h, 48h, 72h], Integrated Brier
Score (IBS), and IPCW time-dependent ROC-AUC using pure NumPy + lifelines
Kaplan-Meier censoring weights.

Saves:
  - models/cox_ph_lifelines.joblib
  - models/weibull_aft_model.joblib
  - models/xgb_aft_model.joblib
  - models/best_model.joblib & models/best_model_meta.json
  - outputs/reports/metrics_log.{json,csv}
  - outputs/reports/phase4_model_comparison.txt
  - outputs/figures/model_comparison_cindex_ibs.png
  - outputs/figures/model_comparison_horizon_auc.png
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullAFTFitter
from lifelines.utils import concordance_index
from scipy.special import expit, ndtr

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Paths, Horizons & Dark-Slate Theme
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
COX_MODEL_PATH = MODELS_DIR / "cox_ph_lifelines.joblib"
WEIBULL_MODEL_PATH = MODELS_DIR / "weibull_aft_model.joblib"
XGB_AFT_MODEL_PATH = MODELS_DIR / "xgb_aft_model.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
BEST_MODEL_META_PATH = MODELS_DIR / "best_model_meta.json"

METRICS_LOG_JSON = REPORTS_DIR / "metrics_log.json"
METRICS_LOG_CSV = REPORTS_DIR / "metrics_log.csv"
REPORT_PATH = REPORTS_DIR / "phase4_model_comparison.txt"

CMP_CINDEX_IBS_PLOT = FIGURES_DIR / "model_comparison_cindex_ibs.png"
CMP_AUC_PLOT = FIGURES_DIR / "model_comparison_horizon_auc.png"

HORIZONS: list[float] = [12.0, 24.0, 48.0, 72.0]
HORIZON_LABELS: list[str] = ["12h", "24h", "48h", "72h"]
NON_FEATURE_NAMES = {"duration", "event"}
DEFAULT_SEED = 42
DURATION_EPS = 1e-3

PENALIZER_GRID = [0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 25.0]
XGB_AFT_GRID = {
    "aft_loss_distribution": ["normal", "logistic"],
    "aft_loss_distribution_scale": [0.5, 0.8, 1.0, 1.5],
}

THEME = {
    "fig_bg": "#0f172a",
    "ax_bg": "#1e293b",
    "grid": "#334155",
    "border": "#475569",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
    "event": "#f97316",
    "censored": "#38bdf8",
    "positive": "#34d399",
    "accent": "#fb7185",
    "highlight": "#facc15",
}

MODEL_PALETTE = {
    "Kaplan-Meier": "#94a3b8",
    "Cox PH": "#38bdf8",
    "Weibull AFT": "#34d399",
    "XGBoost AFT": "#f97316",
}


# ---------------------------------------------------------------------------
# Pure NumPy / lifelines Styling & Metric Helpers (Zero `sksurv` Dependency)
# ---------------------------------------------------------------------------


def apply_dark_slate_style(fig: plt.Figure, ax: plt.Axes) -> None:
    fig.patch.set_facecolor(THEME["fig_bg"])
    ax.set_facecolor(THEME["ax_bg"])
    ax.tick_params(colors=THEME["text"], labelsize=9)
    ax.xaxis.label.set_color(THEME["text"])
    ax.yaxis.label.set_color(THEME["text"])
    ax.title.set_color(THEME["text"])
    for spine in ax.spines.values():
        spine.set_color(THEME["border"])
    ax.grid(color=THEME["grid"], linestyle="--", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def _safe_float(val: Any) -> Optional[float]:
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))  # noqa: NPY201


def check_monotonicity(threat_probs: np.ndarray, atol: float = 1e-6) -> dict[str, Any]:
    arr = np.asarray(threat_probs, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return {"is_monotone": True, "max_violation": 0.0, "n_violating_rows": 0}
    diffs = np.diff(arr, axis=1)
    violations = diffs < -atol
    return {
        "is_monotone": bool(not np.any(violations)),
        "max_violation": float(np.max(np.maximum(-diffs, 0.0))),
        "n_violating_rows": int(np.any(violations, axis=1).sum()),
    }


def fit_censoring_km(train_dur: np.ndarray, train_evt: np.ndarray) -> KaplanMeierFitter:
    """Fit censoring survival function G(t) = P(C > t) on train split."""
    km_c = KaplanMeierFitter()
    km_c.fit(durations=train_dur, event_observed=1 - train_evt.astype(int))
    return km_c


def eval_censoring_prob(km_c: KaplanMeierFitter, times: np.ndarray, floor: float = 0.05) -> np.ndarray:
    t_arr = np.asarray(times, dtype=float)
    sf = km_c.survival_function_
    idx = sf.index.to_numpy(dtype=float)
    vals = sf.iloc[:, 0].to_numpy(dtype=float)
    pos = np.clip(np.searchsorted(idx, t_arr, side="right") - 1, -1, len(vals) - 1)
    out = np.where(pos < 0, 1.0, vals[np.maximum(pos, 0)])
    return np.clip(out, floor, 1.0)


def ipcw_c_index(
    train_dur: np.ndarray,
    train_evt: np.ndarray,
    eval_dur: np.ndarray,
    eval_evt: np.ndarray,
    risk_scores: np.ndarray,
    tau: float,
) -> Optional[float]:
    """Uno's IPCW concordance index truncated at `tau` using KM censoring weights."""
    km_c = fit_censoring_km(train_dur, train_evt)
    g_t = eval_censoring_prob(km_c, eval_dur, floor=0.05)
    w_i = 1.0 / (g_t ** 2)

    dur = np.asarray(eval_dur, dtype=float)
    evt = np.asarray(eval_evt, dtype=int)
    risk = np.asarray(risk_scores, dtype=float)

    num = 0.0
    den = 0.0
    event_indices = np.where((evt == 1) & (dur <= tau))[0]
    for i in event_indices:
        comp = dur > dur[i]
        if not comp.any():
            continue
        diff = risk[i] - risk[comp]
        conc = np.where(diff > 1e-12, 1.0, np.where(np.abs(diff) <= 1e-12, 0.5, 0.0))
        num += float(w_i[i] * conc.sum())
        den += float(w_i[i] * comp.sum())

    if den <= 0.0:
        return None
    return _safe_float(num / den)


def ipcw_brier_at_time(
    km_c: KaplanMeierFitter,
    eval_dur: np.ndarray,
    eval_evt: np.ndarray,
    surv_prob_t: np.ndarray,
    t: float,
) -> Optional[float]:
    """Graf et al. (1999) IPCW Brier score at horizon `t`."""
    dur = np.asarray(eval_dur, dtype=float)
    evt = np.asarray(eval_evt, dtype=int)
    s_t = np.clip(np.asarray(surv_prob_t, dtype=float), 0.0, 1.0)

    is_case = (evt == 1) & (dur <= t)
    is_ctrl = dur > t

    g_ti = eval_censoring_prob(km_c, dur, floor=0.05)
    g_t = float(eval_censoring_prob(km_c, np.array([t]), floor=0.05)[0])

    loss = np.zeros(len(dur), dtype=float)
    loss[is_case] = ((0.0 - s_t[is_case]) ** 2) / g_ti[is_case]
    loss[is_ctrl] = ((1.0 - s_t[is_ctrl]) ** 2) / g_t
    return _safe_float(np.mean(loss))


def ipcw_td_auc_at_time(
    km_c: KaplanMeierFitter,
    eval_dur: np.ndarray,
    eval_evt: np.ndarray,
    threat_prob_t: np.ndarray,
    t: float,
) -> Optional[float]:
    """Cumulative/dynamic IPCW time-dependent ROC-AUC at horizon `t`."""
    dur = np.asarray(eval_dur, dtype=float)
    evt = np.asarray(eval_evt, dtype=int)
    score = np.asarray(threat_prob_t, dtype=float)

    cases = np.where((evt == 1) & (dur <= t))[0]
    ctrls = np.where(dur > t)[0]
    if len(cases) == 0 or len(ctrls) == 0:
        return None

    w_cases = 1.0 / eval_censoring_prob(km_c, dur[cases], floor=0.05)
    num = 0.0
    den = float(w_cases.sum() * len(ctrls))
    for w, ci in zip(w_cases, cases):
        diff = score[ci] - score[ctrls]
        conc = np.where(diff > 1e-12, 1.0, np.where(np.abs(diff) <= 1e-12, 0.5, 0.0))
        num += float(w * conc.sum())

    if den <= 0.0:
        return None
    return _safe_float(num / den)


def evaluate_survival_predictions(
    train_dur: np.ndarray,
    train_evt: np.ndarray,
    eval_dur: np.ndarray,
    eval_evt: np.ndarray,
    surv_horizons: np.ndarray,
    risk_scores: np.ndarray,
    grid_times: np.ndarray,
    surv_grid: np.ndarray,
    model_name: str,
    split_name: str,
) -> dict[str, Any]:
    """Compute standardized survival metrics using pure NumPy + lifelines."""
    km_c = fit_censoring_km(train_dur, train_evt)
    threat_h = np.clip(1.0 - np.asarray(surv_horizons, dtype=float), 0.0, 1.0)
    mono = check_monotonicity(threat_h)

    notes: list[str] = []
    max_train_t = float(np.max(train_dur))
    max_eval_t = float(np.max(eval_dur))
    min_eval_t = float(np.min(eval_dur))
    upper_support = min(max_train_t, max_eval_t)

    # 1. Harrell's C-index (lifelines expects higher predicted_scores = LONGER survival)
    try:
        c_harrell = _safe_float(concordance_index(eval_dur, -np.asarray(risk_scores, dtype=float), eval_evt))
    except Exception as exc:
        c_harrell = None
        notes.append(f"Harrell C-index failed: {exc}")

    # 2. IPCW C-index (Uno)
    tau = float(min(max(HORIZONS), max_train_t - 1e-4))
    c_ipcw = ipcw_c_index(train_dur, train_evt, eval_dur, eval_evt, risk_scores, tau=tau)
    if tau < max(HORIZONS) - 1e-3:
        notes.append(f"IPCW C-index truncated to tau={tau:.2f}h (train max={max_train_t:.2f}h).")

    # 3. Horizon Brier Scores & Time-Dependent ROC-AUC
    brier_by_h: dict[str, Optional[float]] = {}
    auc_by_h: dict[str, Optional[float]] = {}
    valid_aucs: list[float] = []

    for j, (h, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        if min_eval_t < h < upper_support:
            brier_by_h[label] = ipcw_brier_at_time(km_c, eval_dur, eval_evt, surv_horizons[:, j], h)
            a_val = ipcw_td_auc_at_time(km_c, eval_dur, eval_evt, threat_h[:, j], h)
            auc_by_h[label] = a_val
            if a_val is not None:
                valid_aucs.append(a_val)
        else:
            brier_by_h[label] = None
            auc_by_h[label] = None

    mean_auc = _safe_float(np.mean(valid_aucs)) if valid_aucs else None

    # 4. Integrated Brier Score (IBS) over [12, min(72, upper_support)]
    ibs_lo = max(12.0, min_eval_t + 1e-3)
    ibs_hi = min(72.0, upper_support - 1e-3)
    ibs_val: Optional[float] = None
    if ibs_hi > ibs_lo:
        mask = (grid_times >= ibs_lo) & (grid_times <= ibs_hi)
        t_sub = grid_times[mask]
        s_sub = surv_grid[:, mask]
        if len(t_sub) >= 2:
            bs_vals = [ipcw_brier_at_time(km_c, eval_dur, eval_evt, s_sub[:, k], float(t_sub[k])) for k in range(len(t_sub))]
            clean = [(t, b) for t, b in zip(t_sub, bs_vals) if b is not None]
            if len(clean) >= 2:
                xs = np.array([c[0] for c in clean], dtype=float)
                ys = np.array([c[1] for c in clean], dtype=float)
                ibs_val = _safe_float(_trapz(ys, xs) / (xs[-1] - xs[0]))

    return {
        "model_name": model_name,
        "split": split_name,
        "n_samples": int(len(eval_dur)),
        "n_events": int(np.sum(eval_evt == 1)),
        "censoring_rate": _safe_float(1.0 - float(np.mean(eval_evt))),
        "c_index": c_harrell,
        "c_index_ipcw": c_ipcw,
        "ibs_12_72": ibs_val,
        "mean_auc": mean_auc,
        "brier": brier_by_h,
        "auc": auc_by_h,
        "monotonicity": mono,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Survival Curve Predictors
# ---------------------------------------------------------------------------


def aft_survival_probs(mu: np.ndarray, times: np.ndarray | list[float], distribution: str, scale: float) -> np.ndarray:
    """Convert XGBoost AFT log-location predictions mu=log(T_hat) to S(t|x)."""
    mu_arr = np.asarray(mu, dtype=float).reshape(-1, 1)
    t_arr = np.maximum(np.asarray(times, dtype=float).reshape(1, -1), 1e-12)
    z = (np.log(t_arr) - mu_arr) / max(float(scale), 1e-6)
    d = distribution.lower()
    if d == "normal":
        surv = 1.0 - ndtr(z)
    elif d == "logistic":
        surv = expit(-z)
    else:
        surv = np.exp(-np.exp(np.clip(z, -40.0, 20.0)))
    return np.clip(surv, 0.0, 1.0)


def _predict_lifelines_surv_matrix(model: Any, X_df: pd.DataFrame, times: np.ndarray) -> np.ndarray:
    sf = model.predict_survival_function(X_df, times=times)
    return np.clip(sf.to_numpy(dtype=float).T, 0.0, 1.0)


def _make_aft_dmatrix(X: np.ndarray, duration: np.ndarray, event: np.ndarray) -> xgb.DMatrix:
    dur = np.maximum(np.asarray(duration, dtype=float), DURATION_EPS)
    evt = np.asarray(event, dtype=int)
    dmat = xgb.DMatrix(X)
    dmat.set_float_info("label_lower_bound", dur)
    dmat.set_float_info("label_upper_bound", np.where(evt == 1, dur, np.inf))
    return dmat


# ---------------------------------------------------------------------------
# Model Training & Validation Tuning
# ---------------------------------------------------------------------------


def tune_cox_ph_lifelines(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    grid_times: np.ndarray,
) -> tuple[CoxPHFitter, dict[str, Any], list[dict[str, Any]]]:
    tr_data = train_df[feature_cols].copy()
    tr_data["duration"] = np.maximum(train_df["duration"].to_numpy(dtype=float), DURATION_EPS)
    tr_data["event"] = train_df["event"].to_numpy(dtype=int)

    X_val_df = val_df[feature_cols].copy()
    tr_dur, tr_evt = tr_data["duration"].to_numpy(), tr_data["event"].to_numpy()
    va_dur = np.maximum(val_df["duration"].to_numpy(dtype=float), DURATION_EPS)
    va_evt = val_df["event"].to_numpy(dtype=int)

    best_model = None
    best_params: dict[str, Any] = {}
    best_key = (-1.0, -float("inf"))
    log: list[dict[str, Any]] = []

    for pen in PENALIZER_GRID:
        try:
            cph = CoxPHFitter(penalizer=pen, l1_ratio=0.0)
            cph.fit(tr_data, duration_col="duration", event_col="event")
            s_h = _predict_lifelines_surv_matrix(cph, X_val_df, np.asarray(HORIZONS, dtype=float))
            s_g = _predict_lifelines_surv_matrix(cph, X_val_df, grid_times)
            risk = np.asarray(cph.predict_log_partial_hazard(X_val_df), dtype=float)
            m = evaluate_survival_predictions(tr_dur, tr_evt, va_dur, va_evt, s_h, risk, grid_times, s_g, "Cox PH", "val")
            c_idx = m["c_index"] if m["c_index"] is not None else -1.0
            ibs = m["ibs_12_72"] if m["ibs_12_72"] is not None else float("inf")
            log.append({"penalizer": pen, "val_c_index": m["c_index"], "val_ipcw_c": m["c_index_ipcw"], "val_ibs": m["ibs_12_72"], "status": "ok"})
            if (c_idx, -ibs) > best_key:
                best_key = (c_idx, -ibs)
                best_model = cph
                best_params = {"penalizer": pen, "l1_ratio": 0.0}
        except Exception as exc:
            log.append({"penalizer": pen, "val_c_index": None, "val_ipcw_c": None, "val_ibs": None, "status": f"failed: {exc}"})

    if best_model is None:
        raise RuntimeError("All lifelines CoxPHFitter candidates failed.")
    return best_model, best_params, log


def tune_weibull_aft_lifelines(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    grid_times: np.ndarray,
) -> tuple[WeibullAFTFitter, dict[str, Any], list[dict[str, Any]]]:
    tr_data = train_df[feature_cols].copy()
    tr_data["duration"] = np.maximum(train_df["duration"].to_numpy(dtype=float), DURATION_EPS)
    tr_data["event"] = train_df["event"].to_numpy(dtype=int)

    X_val_df = val_df[feature_cols].copy()
    tr_dur, tr_evt = tr_data["duration"].to_numpy(), tr_data["event"].to_numpy()
    va_dur = np.maximum(val_df["duration"].to_numpy(dtype=float), DURATION_EPS)
    va_evt = val_df["event"].to_numpy(dtype=int)

    best_model = None
    best_params: dict[str, Any] = {}
    best_key = (-1.0, -float("inf"))
    log: list[dict[str, Any]] = []

    for pen in PENALIZER_GRID:
        try:
            aft = WeibullAFTFitter(penalizer=pen, l1_ratio=0.0)
            aft.fit(tr_data, duration_col="duration", event_col="event")
            s_h = _predict_lifelines_surv_matrix(aft, X_val_df, np.asarray(HORIZONS, dtype=float))
            s_g = _predict_lifelines_surv_matrix(aft, X_val_df, grid_times)
            # Higher predicted median survival -> lower risk
            risk = -np.asarray(aft.predict_median(X_val_df), dtype=float)
            risk = np.where(np.isfinite(risk), risk, np.nanmedian(risk[np.isfinite(risk)]) if np.any(np.isfinite(risk)) else 0.0)
            m = evaluate_survival_predictions(tr_dur, tr_evt, va_dur, va_evt, s_h, risk, grid_times, s_g, "Weibull AFT", "val")
            c_idx = m["c_index"] if m["c_index"] is not None else -1.0
            ibs = m["ibs_12_72"] if m["ibs_12_72"] is not None else float("inf")
            log.append({"penalizer": pen, "val_c_index": m["c_index"], "val_ipcw_c": m["c_index_ipcw"], "val_ibs": m["ibs_12_72"], "status": "ok"})
            if (c_idx, -ibs) > best_key:
                best_key = (c_idx, -ibs)
                best_model = aft
                best_params = {"penalizer": pen, "l1_ratio": 0.0}
        except Exception as exc:
            log.append({"penalizer": pen, "val_c_index": None, "val_ipcw_c": None, "val_ibs": None, "status": f"failed: {exc}"})

    if best_model is None:
        raise RuntimeError("All lifelines WeibullAFTFitter candidates failed.")
    return best_model, best_params, log


def tune_xgb_aft(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    grid_times: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> tuple[xgb.Booster, dict[str, Any], list[dict[str, Any]]]:
    X_tr = train_df[feature_cols].to_numpy(dtype=float)
    X_va = val_df[feature_cols].to_numpy(dtype=float)
    tr_dur = np.maximum(train_df["duration"].to_numpy(dtype=float), DURATION_EPS)
    tr_evt = train_df["event"].to_numpy(dtype=int)
    va_dur = np.maximum(val_df["duration"].to_numpy(dtype=float), DURATION_EPS)
    va_evt = val_df["event"].to_numpy(dtype=int)

    dtrain = _make_aft_dmatrix(X_tr, tr_dur, tr_evt)
    dval = _make_aft_dmatrix(X_va, va_dur, va_evt)

    best_model = None
    best_params: dict[str, Any] = {}
    best_key = (-1.0, -float("inf"))
    log: list[dict[str, Any]] = []

    for dist, scale in itertools.product(XGB_AFT_GRID["aft_loss_distribution"], XGB_AFT_GRID["aft_loss_distribution_scale"]):
        params = {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "tree_method": "hist",
            "aft_loss_distribution": dist,
            "aft_loss_distribution_scale": scale,
            "learning_rate": 0.05,
            "max_depth": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "min_child_weight": 5,
            "reg_lambda": 3.0,
            "reg_alpha": 0.5,
            "seed": seed,
        }
        bst = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=600,
            evals=[(dtrain, "train"), (dval, "val")],
            early_stopping_rounds=40,
            verbose_eval=False,
        )
        best_iter = int(getattr(bst, "best_iteration", bst.num_boosted_rounds() - 1))
        va_mu = bst.predict(dval, output_margin=True, iteration_range=(0, best_iter + 1))
        s_h = aft_survival_probs(va_mu, HORIZONS, distribution=dist, scale=scale)
        s_g = aft_survival_probs(va_mu, grid_times, distribution=dist, scale=scale)
        m = evaluate_survival_predictions(tr_dur, tr_evt, va_dur, va_evt, s_h, -va_mu, grid_times, s_g, "XGBoost AFT", "val")
        c_idx = m["c_index"] if m["c_index"] is not None else -1.0
        ibs = m["ibs_12_72"] if m["ibs_12_72"] is not None else float("inf")
        out_p = {"aft_loss_distribution": dist, "aft_loss_distribution_scale": scale, "best_iteration": best_iter}
        log.append({**out_p, "val_c_index": m["c_index"], "val_ipcw_c": m["c_index_ipcw"], "val_ibs": m["ibs_12_72"], "status": "ok"})
        if (c_idx, -ibs) > best_key:
            best_key = (c_idx, -ibs)
            best_model = bst
            best_params = out_p

    if best_model is None:
        raise RuntimeError("All XGBoost AFT candidates failed.")
    return best_model, best_params, log


# ---------------------------------------------------------------------------
# Metrics Logging, Selection & Dark-Slate Comparison Charts
# ---------------------------------------------------------------------------


def _flatten_record(r: dict[str, Any]) -> dict[str, Any]:
    flat = {
        "model_name": r["model_name"],
        "split": r["split"],
        "n_samples": r["n_samples"],
        "n_events": r["n_events"],
        "censoring_rate": r["censoring_rate"],
        "c_index": r["c_index"],
        "c_index_ipcw": r["c_index_ipcw"],
        "ibs_12_72": r["ibs_12_72"],
        "mean_auc": r["mean_auc"],
        "is_monotone": r.get("monotonicity", {}).get("is_monotone", True),
    }
    for lbl in HORIZON_LABELS:
        flat[f"brier_{lbl}"] = r.get("brier", {}).get(lbl)
        flat[f"auc_{lbl}"] = r.get("auc", {}).get(lbl)
    return flat


def upsert_metrics_log(record: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if METRICS_LOG_JSON.exists():
        try:
            loaded = json.loads(METRICS_LOG_JSON.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except json.JSONDecodeError:
            existing = []
    key = (record["model_name"], record["split"])
    updated = [r for r in existing if (r.get("model_name"), r.get("split")) != key]
    updated.append(record)
    METRICS_LOG_JSON.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    pd.DataFrame([_flatten_record(r) for r in updated]).to_csv(METRICS_LOG_CSV, index=False)


def load_metrics_log() -> list[dict[str, Any]]:
    if not METRICS_LOG_JSON.exists():
        return []
    try:
        loaded = json.loads(METRICS_LOG_JSON.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, list) else []
    except json.JSONDecodeError:
        return []


def select_best_model(records: list[dict[str, Any]], candidates: list[str]) -> tuple[str, dict[str, Any]]:
    val_map = {r["model_name"]: r for r in records if r.get("split") == "val" and r.get("model_name") in candidates}
    names = list(val_map.keys())
    ibs_vals = [val_map[n]["ibs_12_72"] if val_map[n]["ibs_12_72"] is not None else float("inf") for n in names]
    ipcw_vals = [val_map[n]["c_index_ipcw"] if val_map[n]["c_index_ipcw"] is not None else -1.0 for n in names]

    ibs_rank = pd.Series(ibs_vals, index=names).rank(ascending=True, method="average")
    ipcw_rank = pd.Series(ipcw_vals, index=names).rank(ascending=False, method="average")
    combined = (ibs_rank + ipcw_rank) / 2.0

    def key_fn(n: str) -> tuple[float, float, float]:
        r = val_map[n]
        return (
            float(combined[n]),
            float(r["ibs_12_72"] if r["ibs_12_72"] is not None else float("inf")),
            -float(r["c_index"] if r["c_index"] is not None else -1.0),
        )

    winner = min(names, key=key_fn)
    return winner, {
        "rule": "Lowest average rank of (val IBS ascending, val IPCW C-index descending); tie-break lowest val IBS then highest val C-index.",
        "val_ibs": val_map[winner].get("ibs_12_72"),
        "val_c_index_ipcw": val_map[winner].get("c_index_ipcw"),
        "val_c_index": val_map[winner].get("c_index"),
        "val_mean_auc": val_map[winner].get("mean_auc"),
    }


def _ordered_records(records: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    order = ["Kaplan-Meier", "Cox PH", "Weibull AFT", "XGBoost AFT"]
    by_name = {r["model_name"]: r for r in records if r.get("split") == split}
    out = [by_name[n] for n in order if n in by_name]
    for name, rec in by_name.items():
        if name not in order:
            out.append(rec)
    return out


def format_metrics_table(records: list[dict[str, Any]]) -> str:
    header = (
        f"{'Model':<16s} | {'Split':<5s} | {'C-idx':>6s} | {'IPCW-C':>6s} | "
        f"{'IBS':>6s} | {'mAUC':>6s} | {'B@12':>6s} | {'B@24':>6s} | "
        f"{'B@48':>6s} | {'B@72':>6s} | {'Mono':>4s}"
    )
    lines = [header, "-" * len(header)]

    def f4(v: Optional[float]) -> str:
        return f"{v:.4f}" if v is not None else "   n/a"

    for r in records:
        b = r.get("brier", {})
        mono = "OK" if r.get("monotonicity", {}).get("is_monotone", True) else "FAIL"
        lines.append(
            f"{r['model_name']:<16s} | {r['split']:<5s} | "
            f"{f4(r.get('c_index')):>6s} | {f4(r.get('c_index_ipcw')):>6s} | "
            f"{f4(r.get('ibs_12_72')):>6s} | {f4(r.get('mean_auc')):>6s} | "
            f"{f4(b.get('12h')):>6s} | {f4(b.get('24h')):>6s} | "
            f"{f4(b.get('48h')):>6s} | {f4(b.get('72h')):>6s} | {mono:>4s}"
        )
    return "\n".join(lines)


def plot_cindex_ibs_comparison(all_records: list[dict[str, Any]], out_path: Path = CMP_CINDEX_IBS_PLOT) -> Path:
    records = _ordered_records(all_records, "test")
    names = [r["model_name"] for r in records]
    c_h = [r.get("c_index") or 0.0 for r in records]
    c_ipcw = [r.get("c_index_ipcw") or 0.0 for r in records]
    ibs_vals = [r.get("ibs_12_72") or 0.0 for r in records]
    colors = [MODEL_PALETTE.get(n, THEME["censored"]) for n in names]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.4))
    fig.patch.set_facecolor(THEME["fig_bg"])
    fig.suptitle("PyroHorizon — Model Comparison on TEST Split (Higher C-index / Lower IBS)", fontsize=13.5, fontweight="bold", color=THEME["text"], y=0.98)

    apply_dark_slate_style(fig, ax1)
    x = np.arange(len(names))
    w = 0.36
    b1 = ax1.bar(x - w / 2, c_h, width=w, color=THEME["event"], edgecolor="#0f172a", label="Harrell's C-index")
    b2 = ax1.bar(x + w / 2, c_ipcw, width=w, color=THEME["censored"], edgecolor="#0f172a", label="IPCW C-index")
    ax1.axhline(0.5, color=THEME["muted"], linestyle="--", linewidth=1.0, label="Random (0.50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=12, ha="right")
    ax1.set_ylim(0.0, min(1.06, max(max(c_h + c_ipcw, default=0.8) + 0.14, 0.78)))
    ax1.set_ylabel("Concordance Index (higher is better)", fontsize=9.5)
    ax1.set_title("Discrimination: C-index", fontsize=11, fontweight="bold", pad=8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, color=THEME["text"])
    leg1 = ax1.legend(loc="lower right", fontsize=8, facecolor=THEME["fig_bg"], edgecolor=THEME["border"])
    for t in leg1.get_texts():
        t.set_color(THEME["text"])

    apply_dark_slate_style(fig, ax2)
    b3 = ax2.bar(x, ibs_vals, color=colors, edgecolor="#0f172a", width=0.55, alpha=0.92)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=12, ha="right")
    ax2.set_ylim(0.0, max(max(ibs_vals, default=0.25) * 1.28, 0.15))
    ax2.set_ylabel("Integrated Brier Score (lower is better)", fontsize=9.5)
    ax2.set_title("Calibration & Accuracy: IBS [12–67h]", fontsize=11, fontweight="bold", pad=8)
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=THEME["text"])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)
    return out_path


def plot_horizon_auc_comparison(all_records: list[dict[str, Any]], out_path: Path = CMP_AUC_PLOT) -> Path:
    records = _ordered_records(all_records, "test")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    apply_dark_slate_style(fig, ax)

    for rec in records:
        name = rec["model_name"]
        auc_map = rec.get("auc", {})
        xs = [h for h, lbl in zip(HORIZONS, HORIZON_LABELS) if auc_map.get(lbl) is not None]
        ys = [auc_map[lbl] for lbl in HORIZON_LABELS if auc_map.get(lbl) is not None]
        if not ys:
            continue
        color = MODEL_PALETTE.get(name, THEME["text"])
        ls = "--" if name == "Kaplan-Meier" else "-"
        ax.plot(xs, ys, marker="o", linewidth=2.3, markersize=7.5, linestyle=ls, color=color, label=name)
        for x_pt, y_pt in zip(xs, ys):
            ax.annotate(f"{y_pt:.2f}", (x_pt, y_pt), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7.5, color=color)

    ax.axhline(0.5, color=THEME["muted"], linestyle=":", linewidth=1.1, label="Random (0.50)")
    ax.set_xticks(HORIZONS)
    ax.set_xticklabels(HORIZON_LABELS)
    ax.set_ylim(0.35, 1.05)
    ax.set_xlabel("Forecast Horizon (Hours Post-Ignition)", fontsize=10)
    ax.set_ylabel("Time-Dependent IPCW ROC-AUC", fontsize=10)
    ax.set_title("PyroHorizon — Time-Dependent ROC-AUC Across Horizons (TEST Split)", fontsize=13, fontweight="bold", pad=12)
    leg = ax.legend(loc="lower left", facecolor=THEME["fig_bg"], edgecolor=THEME["border"], fontsize=9)
    for t in leg.get_texts():
        t.set_color(THEME["text"])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def _find_split(stem: str) -> Optional[Path]:
    for ext in (".parquet", ".csv"):
        p = DATA_PROCESSED_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _read_split(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)


def extract_feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c not in NON_FEATURE_NAMES
        and c.lower() not in {"id", "fire_id", "incident_id", "event_id", "record_id"}
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="PyroHorizon Phase 4 (lifelines + XGBoost AFT, no sksurv).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    tr_p, va_p, te_p = _find_split("train"), _find_split("val"), _find_split("test")
    if not (tr_p and va_p and te_p):
        print(f"[PyroHorizon Phase 4] Processed splits missing in {DATA_PROCESSED_DIR}. Run src/features.py first.")
        return 0

    train_df, val_df, test_df = _read_split(tr_p), _read_split(va_p), _read_split(te_p)
    _ = joblib.load(PREPROCESSOR_PATH) if PREPROCESSOR_PATH.exists() else None
    feature_cols = extract_feature_columns(train_df)

    tr_dur = np.maximum(train_df["duration"].to_numpy(dtype=float), DURATION_EPS)
    tr_evt = train_df["event"].to_numpy(dtype=int)
    grid_times = np.linspace(12.0, min(72.0, float(tr_dur.max())), 61)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    tuning_logs: dict[str, list[dict[str, Any]]] = {}
    best_params_map: dict[str, dict[str, Any]] = {}
    saved_bundles: dict[str, Path] = {}

    print(f"[PyroHorizon Phase 4] Loaded train={len(train_df)}, val={len(val_df)}, test={len(test_df)} | features={len(feature_cols)}")

    # 1. Cox PH (lifelines)
    print("[PyroHorizon Phase 4] Tuning Model 1: Cox PH (lifelines.CoxPHFitter)...")
    cox_model, cox_params, cox_log = tune_cox_ph_lifelines(train_df, val_df, feature_cols, grid_times)
    tuning_logs["Cox PH"] = cox_log
    best_params_map["Cox PH"] = cox_params
    joblib.dump(
        {"model": cox_model, "model_type": "lifelines_cox_ph", "params": cox_params, "feature_cols": feature_cols, "horizons": HORIZONS},
        COX_MODEL_PATH,
    )
    saved_bundles["Cox PH"] = COX_MODEL_PATH

    for split_name, df_s in [("val", val_df), ("test", test_df)]:
        X_s = df_s[feature_cols]
        dur_s = np.maximum(df_s["duration"].to_numpy(dtype=float), DURATION_EPS)
        evt_s = df_s["event"].to_numpy(dtype=int)
        s_h = _predict_lifelines_surv_matrix(cox_model, X_s, np.asarray(HORIZONS, dtype=float))
        s_g = _predict_lifelines_surv_matrix(cox_model, X_s, grid_times)
        risk = np.asarray(cox_model.predict_log_partial_hazard(X_s), dtype=float)
        upsert_metrics_log(evaluate_survival_predictions(tr_dur, tr_evt, dur_s, evt_s, s_h, risk, grid_times, s_g, "Cox PH", split_name))

    # 2. Weibull AFT (lifelines)
    print("[PyroHorizon Phase 4] Tuning Model 2: Weibull AFT (lifelines.WeibullAFTFitter)...")
    weib_model, weib_params, weib_log = tune_weibull_aft_lifelines(train_df, val_df, feature_cols, grid_times)
    tuning_logs["Weibull AFT"] = weib_log
    best_params_map["Weibull AFT"] = weib_params
    joblib.dump(
        {"model": weib_model, "model_type": "lifelines_weibull_aft", "params": weib_params, "feature_cols": feature_cols, "horizons": HORIZONS},
        WEIBULL_MODEL_PATH,
    )
    saved_bundles["Weibull AFT"] = WEIBULL_MODEL_PATH

    for split_name, df_s in [("val", val_df), ("test", test_df)]:
        X_s = df_s[feature_cols]
        dur_s = np.maximum(df_s["duration"].to_numpy(dtype=float), DURATION_EPS)
        evt_s = df_s["event"].to_numpy(dtype=int)
        s_h = _predict_lifelines_surv_matrix(weib_model, X_s, np.asarray(HORIZONS, dtype=float))
        s_g = _predict_lifelines_surv_matrix(weib_model, X_s, grid_times)
        risk = -np.asarray(weib_model.predict_median(X_s), dtype=float)
        risk = np.where(np.isfinite(risk), risk, np.nanmedian(risk[np.isfinite(risk)]) if np.any(np.isfinite(risk)) else 0.0)
        upsert_metrics_log(evaluate_survival_predictions(tr_dur, tr_evt, dur_s, evt_s, s_h, risk, grid_times, s_g, "Weibull AFT", split_name))

    # 3. XGBoost AFT (objective="survival:aft")
    print("[PyroHorizon Phase 4] Tuning Model 3: XGBoost AFT (survival:aft)...")
    xgb_model, xgb_params, xgb_log = tune_xgb_aft(train_df, val_df, feature_cols, grid_times, seed=args.seed)
    tuning_logs["XGBoost AFT"] = xgb_log
    best_params_map["XGBoost AFT"] = xgb_params
    joblib.dump(
        {"model": xgb_model, "model_type": "xgb_aft", "params": xgb_params, "feature_cols": feature_cols, "horizons": HORIZONS},
        XGB_AFT_MODEL_PATH,
    )
    saved_bundles["XGBoost AFT"] = XGB_AFT_MODEL_PATH

    dist = xgb_params["aft_loss_distribution"]
    scale = xgb_params["aft_loss_distribution_scale"]
    best_iter = xgb_params["best_iteration"]

    for split_name, df_s in [("val", val_df), ("test", test_df)]:
        X_s = df_s[feature_cols].to_numpy(dtype=float)
        dur_s = np.maximum(df_s["duration"].to_numpy(dtype=float), DURATION_EPS)
        evt_s = df_s["event"].to_numpy(dtype=int)
        dmat = _make_aft_dmatrix(X_s, dur_s, evt_s)
        mu = xgb_model.predict(dmat, output_margin=True, iteration_range=(0, best_iter + 1))
        s_h = aft_survival_probs(mu, HORIZONS, distribution=dist, scale=scale)
        s_g = aft_survival_probs(mu, grid_times, distribution=dist, scale=scale)
        upsert_metrics_log(evaluate_survival_predictions(tr_dur, tr_evt, dur_s, evt_s, s_h, -mu, grid_times, s_g, "XGBoost AFT", split_name))

    # 4. Select Winner Strictly on Validation & Save Best Model + Metadata
    all_records = load_metrics_log()
    winner_name, rationale = select_best_model(all_records, list(saved_bundles.keys()))
    shutil.copy2(saved_bundles[winner_name], BEST_MODEL_PATH)

    model_type_map = {
        "Cox PH": "lifelines_cox_ph",
        "Weibull AFT": "lifelines_weibull_aft",
        "XGBoost AFT": "xgb_aft",
    }
    meta = {
        "winner_name": winner_name,
        "model_type": model_type_map[winner_name],
        "source_model_path": str(saved_bundles[winner_name].relative_to(PROJECT_ROOT)),
        "best_model_path": str(BEST_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "horizons_hours": HORIZONS,
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "best_params": best_params_map[winner_name],
        "selection_rationale": rationale,
        "val_metrics": next((r for r in all_records if r["model_name"] == winner_name and r["split"] == "val"), None),
        "test_metrics": next((r for r in all_records if r["model_name"] == winner_name and r["split"] == "test"), None),
        "selected_at": datetime.now().isoformat(timespec="seconds"),
    }
    BEST_MODEL_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 5. Comparison Figures & Report
    plot_cindex_ibs_comparison(all_records, CMP_CINDEX_IBS_PLOT)
    plot_horizon_auc_comparison(all_records, CMP_AUC_PLOT)

    test_board = _ordered_records(all_records, "test")
    val_board = _ordered_records(all_records, "val")
    report_lines = [
        "=" * 94,
        "PyroHorizon — Phase 4: Survival Modeling & Comparison Report (lifelines + XGBoost AFT)",
        "=" * 94,
        f"Generated at  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Winner model  : {winner_name} ({model_type_map[winner_name]})",
        f"Selection rule: {rationale['rule']}",
        f"Best params   : {best_params_map[winner_name]}",
        "",
        "-" * 94,
        "TEST SPLIT LEADERBOARD",
        "-" * 94,
        format_metrics_table(test_board),
        "",
        "-" * 94,
        "VALIDATION SPLIT LEADERBOARD",
        "-" * 94,
        format_metrics_table(val_board),
        "",
        "-" * 94,
        "TIME-DEPENDENT ROC-AUC (TEST SPLIT)",
        "-" * 94,
    ]
    for r in test_board:
        a = r.get("auc", {})
        parts = [f"{lbl}={a[lbl]:.4f}" if a.get(lbl) is not None else f"{lbl}=n/a" for lbl in HORIZON_LABELS]
        report_lines.append(f"  {r['model_name']:<16s}: " + " | ".join(parts))
    report_lines.append("")
    report_lines.append("=" * 94)
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n=== TEST SPLIT LEADERBOARD ===")
    print(format_metrics_table(test_board))
    print("\n=== VALIDATION SPLIT LEADERBOARD ===")
    print(format_metrics_table(val_board))
    print(f"\n[PyroHorizon Phase 4] WINNER (by val IBS + IPCW C-idx): {winner_name}")
    print(f"[PyroHorizon Phase 4] Saved: models/{BEST_MODEL_PATH.name}, models/{BEST_MODEL_META_PATH.name}")
    print(f"[PyroHorizon Phase 4] Plots: outputs/figures/{CMP_CINDEX_IBS_PLOT.name}, outputs/figures/{CMP_AUC_PLOT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
