"""PyroHorizon — Phase 5: Calibration, Monotonicity, Interpretability & Sample Curves
(Zero `sksurv` Dependency — uses `lifelines`, `xgboost`, `shap`, and pure NumPy).

Loads processed splits (`data/processed/`), winning model bundle
(`models/best_model.joblib`, `models/best_model_meta.json`), and
`models/preprocessor.joblib`.

Saves:
  - models/calibrator.joblib
  - outputs/figures/calibration_before_after.png
  - outputs/figures/feature_importance_top15.png
  - outputs/figures/sample_fire_risk_curves.png
  - outputs/reports/phase5_calibration_and_shap.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index
from scipy.special import expit, ndtr
from sklearn.isotonic import IsotonicRegression


# ---------------------------------------------------------------------------
# Paths, Horizons & Dark-Slate Theme
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
BEST_MODEL_META_PATH = MODELS_DIR / "best_model_meta.json"
CALIBRATOR_PATH = MODELS_DIR / "calibrator.joblib"

CALIB_PLOT_PATH = FIGURES_DIR / "calibration_before_after.png"
IMPORTANCE_PLOT_PATH = FIGURES_DIR / "feature_importance_top15.png"
SAMPLE_CURVES_PLOT_PATH = FIGURES_DIR / "sample_fire_risk_curves.png"
REPORT_PATH = REPORTS_DIR / "phase5_calibration_and_shap.txt"

HORIZONS: list[float] = [12.0, 24.0, 48.0, 72.0]
HORIZON_LABELS: list[str] = ["12h", "24h", "48h", "72h"]
DEFAULT_SEED = 42
DURATION_EPS = 1e-3
T_GRID = np.linspace(0.0, 72.0, 145)

THEME = {
    "fig_bg": "#0f172a",
    "ax_bg": "#1e293b",
    "grid": "#334155",
    "border": "#475569",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
    "event": "#f97316",
    "censored": "#38bdf8",
    "highlight": "#facc15",
}


# ---------------------------------------------------------------------------
# Pure NumPy / lifelines Survival Math Helpers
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


def _find_split(stem: str) -> Optional[Path]:
    for ext in (".parquet", ".csv"):
        p = DATA_PROCESSED_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _read_split(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)


def _clean_feature_name(raw: str) -> str:
    return raw.replace("num__", "").replace("cat__", "")


def _detect_id_col(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        if c.lower() in {"id", "fire_id", "incident_id", "event_id", "record_id"}:
            return c
    return None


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


def enforce_monotonicity(threat_probs: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(np.clip(np.asarray(threat_probs, dtype=float), 0.0, 1.0), axis=1)


def fit_censoring_km(train_dur: np.ndarray, train_evt: np.ndarray) -> KaplanMeierFitter:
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


def ipcw_brier_at_horizon(
    km_c: KaplanMeierFitter,
    max_train_t: float,
    eval_dur: np.ndarray,
    eval_evt: np.ndarray,
    threat_col: np.ndarray,
    horizon: float,
) -> Optional[float]:
    min_t = float(np.min(eval_dur))
    max_support = min(max_train_t, float(np.max(eval_dur)))
    if not (min_t < horizon < max_support):
        return None
    s_t = np.clip(1.0 - np.asarray(threat_col, dtype=float), 0.0, 1.0)
    is_case = (eval_evt == 1) & (eval_dur <= horizon)
    is_ctrl = eval_dur > horizon
    g_ti = eval_censoring_prob(km_c, eval_dur, floor=0.05)
    g_t = float(eval_censoring_prob(km_c, np.array([horizon]), floor=0.05)[0])

    loss = np.zeros(len(eval_dur), dtype=float)
    loss[is_case] = ((0.0 - s_t[is_case]) ** 2) / g_ti[is_case]
    loss[is_ctrl] = ((1.0 - s_t[is_ctrl]) ** 2) / g_t
    val = float(np.mean(loss))
    return None if (np.isnan(val) or np.isinf(val)) else val


def _aft_survival_matrix(mu: np.ndarray, times: np.ndarray, dist: str, scale: float) -> np.ndarray:
    mu_arr = np.asarray(mu, dtype=float).reshape(-1, 1)
    t_arr = np.maximum(np.asarray(times, dtype=float).reshape(1, -1), 1e-6)
    z = (np.log(t_arr) - mu_arr) / max(float(scale), 1e-6)
    d = dist.lower()
    if d == "normal":
        surv = 1.0 - ndtr(z)
    elif d == "logistic":
        surv = expit(-z)
    else:
        surv = np.exp(-np.exp(np.clip(z, -40.0, 20.0)))
    return np.clip(surv, 0.0, 1.0)


def predict_survival_and_risk(
    model_bundle: dict[str, Any],
    X_df: pd.DataFrame,
    times: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (S(t) matrix, risk_scores where higher = shorter survival)."""
    model = model_bundle["model"]
    model_type = model_bundle.get("model_type", "unknown")
    params = model_bundle.get("params", {})
    t_arr = np.asarray(times, dtype=float)

    if model_type == "xgb_aft":
        import xgboost as xgb

        dmat = xgb.DMatrix(X_df.to_numpy(dtype=float))
        best_iter = params.get("best_iteration")
        if best_iter is not None:
            mu = model.predict(dmat, output_margin=True, iteration_range=(0, int(best_iter) + 1))
        else:
            mu = model.predict(dmat, output_margin=True)
        dist = params.get("aft_loss_distribution", "normal")
        scale = float(params.get("aft_loss_distribution_scale", 1.0))
        return _aft_survival_matrix(mu, t_arr, dist, scale), -np.asarray(mu, dtype=float)

    if model_type == "lifelines_cox_ph":
        sf = model.predict_survival_function(X_df, times=t_arr)
        surv = np.clip(sf.to_numpy(dtype=float).T, 0.0, 1.0)
        risk = np.asarray(model.predict_log_partial_hazard(X_df), dtype=float)
        return surv, risk

    if model_type == "lifelines_weibull_aft":
        sf = model.predict_survival_function(X_df, times=t_arr)
        surv = np.clip(sf.to_numpy(dtype=float).T, 0.0, 1.0)
        risk = -np.asarray(model.predict_median(X_df), dtype=float)
        finite = np.isfinite(risk)
        fill = float(np.median(risk[finite])) if finite.any() else 0.0
        return surv, np.where(finite, risk, fill)

    raise ValueError(f"Unsupported model_type in best_model.joblib: '{model_type}'")


# ---------------------------------------------------------------------------
# Step 2: Horizon-Specific Isotonic Calibration & Monotonicity
# ---------------------------------------------------------------------------


def apply_calibrator_bundle(bundle: dict[str, Any], raw_threat: np.ndarray) -> np.ndarray:
    out = np.asarray(raw_threat, dtype=float).copy()
    for j, label in enumerate(HORIZON_LABELS):
        reg = bundle.get(label)
        if reg is not None and hasattr(reg, "predict"):
            out[:, j] = np.asarray(reg.predict(np.clip(raw_threat[:, j], 0.0, 1.0)), dtype=float)
    return enforce_monotonicity(out)


def fit_horizon_calibrators(
    km_c: KaplanMeierFitter,
    max_train_t: float,
    val_dur: np.ndarray,
    val_evt: np.ndarray,
    raw_val_threat: np.ndarray,
    raw_test_threat: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, list[dict[str, Any]]]:
    bundle: dict[str, Any] = {
        "mode": "identity",
        "per_horizon_mode": {},
        "val_brier_before": {},
        "val_brier_after": {},
        "test_brier_before": {},
        "test_brier_after": {},
    }
    fitted_any = False

    for j, (h, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        raw_bs = ipcw_brier_at_horizon(km_c, max_train_t, val_dur, val_evt, raw_val_threat[:, j], h)
        bundle["val_brier_before"][label] = raw_bs
        if raw_bs is None:
            bundle[label] = None
            bundle["per_horizon_mode"][label] = "identity (beyond follow-up support)"
            continue

        is_case = (val_evt == 1) & (val_dur <= h)
        is_ctrl = val_dur > h
        known = is_case | is_ctrl
        y_bin = is_case[known].astype(float)
        if len(y_bin) < 10 or len(np.unique(y_bin)) < 2 or float(np.std(raw_val_threat[known, j])) < 1e-8:
            bundle[label] = None
            bundle["per_horizon_mode"][label] = "identity (insufficient variance)"
            continue

        t_eval = np.where(is_case[known], val_dur[known], h)
        weights = 1.0 / eval_censoring_prob(km_c, t_eval, floor=0.05)

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_val_threat[known, j], y_bin, sample_weight=weights)
        cal_col = np.asarray(iso.predict(raw_val_threat[:, j]), dtype=float)
        cal_bs = ipcw_brier_at_horizon(km_c, max_train_t, val_dur, val_evt, cal_col, h)

        if cal_bs is not None and cal_bs < raw_bs - 1e-6:
            bundle[label] = iso
            bundle["per_horizon_mode"][label] = "isotonic"
            fitted_any = True
        else:
            bundle[label] = None
            bundle["per_horizon_mode"][label] = "identity (uncalibrated <= isotonic)"

    cal_val = apply_calibrator_bundle(bundle, raw_val_threat)
    cal_test = apply_calibrator_bundle(bundle, raw_test_threat)

    # Safety rollback if monotonicity adjustment degrades average val Brier
    diffs = []
    for j, (h, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        b0 = ipcw_brier_at_horizon(km_c, max_train_t, val_dur, val_evt, raw_val_threat[:, j], h)
        b1 = ipcw_brier_at_horizon(km_c, max_train_t, val_dur, val_evt, cal_val[:, j], h)
        if b0 is not None and b1 is not None:
            diffs.append(b1 - b0)
    if fitted_any and diffs and float(np.mean(diffs)) > 1e-6:
        for lbl in HORIZON_LABELS:
            bundle[lbl] = None
            bundle["per_horizon_mode"][lbl] = "identity (reverted after monotonicity)"
        cal_val = enforce_monotonicity(raw_val_threat)
        cal_test = enforce_monotonicity(raw_test_threat)

    n_iso = sum(1 for lbl in HORIZON_LABELS if bundle.get(lbl) is not None)
    bundle["mode"] = "identity" if n_iso == 0 else ("isotonic" if n_iso == len(HORIZON_LABELS) else "hybrid")

    summary_rows: list[dict[str, Any]] = []
    for j, (h, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        vb_b = ipcw_brier_at_horizon(km_c, max_train_t, val_dur, val_evt, raw_val_threat[:, j], h)
        vb_a = ipcw_brier_at_horizon(km_c, max_train_t, val_dur, val_evt, cal_val[:, j], h)
        bundle["val_brier_after"][label] = vb_a
        summary_rows.append(
            {
                "horizon": label,
                "mode": bundle["per_horizon_mode"][label],
                "val_brier_before": vb_b,
                "val_brier_after": vb_a,
                "test_brier_before": None,
                "test_brier_after": None,
            }
        )
    return bundle, cal_val, cal_test, summary_rows


def _km_bins(durations: np.ndarray, events: np.ndarray, preds: np.ndarray, horizon: float, n_bins: int = 4) -> list[dict[str, float]]:
    if np.std(preds) < 1e-10:
        km = KaplanMeierFitter().fit(durations, events)
        return [{"pred_mean": float(np.mean(preds)), "obs_km": float(np.clip(1.0 - km.predict(horizon), 0.0, 1.0)), "n": len(preds)}]
    edges = np.unique(np.quantile(preds, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        km = KaplanMeierFitter().fit(durations, events)
        return [{"pred_mean": float(np.mean(preds)), "obs_km": float(np.clip(1.0 - km.predict(horizon), 0.0, 1.0)), "n": len(preds)}]
    bin_ids = np.clip(np.digitize(preds, edges[1:-1], right=True), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if not mask.any():
            continue
        km = KaplanMeierFitter().fit(durations[mask], events[mask])
        rows.append(
            {
                "pred_mean": float(np.mean(preds[mask])),
                "obs_km": float(np.clip(1.0 - km.predict(horizon), 0.0, 1.0)),
                "n": int(mask.sum()),
            }
        )
    return rows


def plot_calibration_before_after(
    test_dur: np.ndarray,
    test_evt: np.ndarray,
    raw_test: np.ndarray,
    cal_test: np.ndarray,
    summary_rows: list[dict[str, Any]],
    model_name: str,
    out_path: Path = CALIB_PLOT_PATH,
) -> Path:
    n_bins = max(2, min(4, len(test_dur) // 8))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.8))
    fig.patch.set_facecolor(THEME["fig_bg"])
    fig.suptitle(f"PyroHorizon — Calibration Before vs. After ({model_name} | TEST Split)", fontsize=13.5, fontweight="bold", color=THEME["text"], y=0.98)

    for j, (ax, h, label) in enumerate(zip(axes.flat, HORIZONS, HORIZON_LABELS)):
        apply_dark_slate_style(fig, ax)
        ax.plot([0, 1], [0, 1], linestyle="--", color=THEME["muted"], linewidth=1.2, label="Ideal (y = x)")

        pre_bins = _km_bins(test_dur, test_evt, raw_test[:, j], h, n_bins=n_bins)
        post_bins = _km_bins(test_dur, test_evt, cal_test[:, j], h, n_bins=n_bins)
        ax.plot([b["pred_mean"] for b in pre_bins], [b["obs_km"] for b in pre_bins], marker="s", linestyle="--", color=THEME["censored"], linewidth=1.9, markersize=6.2, label="Before Calibration")
        ax.plot([b["pred_mean"] for b in post_bins], [b["obs_km"] for b in post_bins], marker="o", linestyle="-", color=THEME["event"], linewidth=2.0, markersize=6.5, label="After Calibration")

        r = summary_rows[j]
        if r["test_brier_before"] is not None and r["test_brier_after"] is not None:
            sub = f"{label}  |  Brier: {r['test_brier_before']:.4f} → {r['test_brier_after']:.4f}"
        else:
            sub = f"{label}  |  Beyond follow-up support (identity)"
        ax.set_title(sub, fontsize=10.3, fontweight="bold", pad=8)
        ax.set_xlabel("Mean Predicted Threat Probability F(t)", fontsize=9)
        ax.set_ylabel("Observed KM Threat Rate", fontsize=9)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        leg = ax.legend(loc="upper left", fontsize=8, facecolor=THEME["fig_bg"], edgecolor=THEME["border"])
        for t in leg.get_texts():
            t.set_color(THEME["text"])

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Step 3: SHAP / Coefficient / Permutation Feature Importance
# ---------------------------------------------------------------------------


def compute_feature_importance(
    model_bundle: dict[str, Any],
    X_val_df: pd.DataFrame,
    val_dur: np.ndarray,
    val_evt: np.ndarray,
    feature_cols: list[str],
    seed: int = DEFAULT_SEED,
    n_repeats: int = 12,
) -> tuple[pd.DataFrame, str]:
    model = model_bundle["model"]
    model_type = model_bundle.get("model_type", "unknown")
    clean_names = [_clean_feature_name(c) for c in feature_cols]

    # 1. SHAP TreeExplainer for XGBoost AFT
    if model_type == "xgb_aft":
        try:
            import shap

            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_val_df.to_numpy(dtype=float))
            arr = np.asarray(sv, dtype=float)
            imp = np.mean(np.abs(arr), axis=0)
            return (
                pd.DataFrame({"feature": clean_names, "importance": imp}).sort_values("importance", ascending=False).reset_index(drop=True),
                "SHAP TreeExplainer (mean |SHAP|)",
            )
        except Exception:
            pass

    # 2. Permutation importance using validation lifelines concordance_index
    rng = np.random.default_rng(seed)
    _, base_risk = predict_survival_and_risk(model_bundle, X_val_df, HORIZONS)
    base_c = float(concordance_index(val_dur, -base_risk, val_evt))

    drops_mean = np.zeros(len(feature_cols), dtype=float)
    for j, col in enumerate(feature_cols):
        vals = X_val_df[col].to_numpy(copy=True)
        trial = []
        Xp = X_val_df.copy()
        for _ in range(n_repeats):
            Xp[col] = rng.permutation(vals)
            _, pr = predict_survival_and_risk(model_bundle, Xp, HORIZONS)
            trial.append(base_c - float(concordance_index(val_dur, -pr, val_evt)))
        drops_mean[j] = float(np.mean(trial))

    # If model is linear (Cox PH / Weibull AFT) and perm ties near zero, report exact standardized |coef|
    if model_type in {"lifelines_cox_ph", "lifelines_weibull_aft"} and float(np.max(np.abs(drops_mean))) < 1e-4:
        params = model.params_
        if isinstance(params.index, pd.MultiIndex):
            coefs = np.array([float(params.get(("lambda_", c), 0.0)) for c in feature_cols], dtype=float)
        else:
            coefs = np.array([float(params.get(c, 0.0)) for c in feature_cols], dtype=float)
        stds = np.std(X_val_df.to_numpy(dtype=float), axis=0)
        imp = np.abs(coefs) * np.where(stds > 1e-12, stds, 1.0)
        return (
            pd.DataFrame({"feature": clean_names, "importance": imp}).sort_values("importance", ascending=False).reset_index(drop=True),
            "Standardized |coef| effect",
        )

    return (
        pd.DataFrame({"feature": clean_names, "importance": drops_mean}).sort_values("importance", ascending=False).reset_index(drop=True),
        f"Permutation Importance (val ΔC-index, {n_repeats} repeats; base C={base_c:.4f})",
    )


def plot_top_feature_importance(imp_df: pd.DataFrame, method_label: str, model_name: str, out_path: Path = IMPORTANCE_PLOT_PATH, top_n: int = 15) -> pd.DataFrame:
    top_df = imp_df.head(top_n).copy()
    plot_df = top_df.iloc[::-1]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.4, max(5.2, 0.36 * len(plot_df) + 1.8)))
    apply_dark_slate_style(fig, ax)

    colors = [THEME["event"] if v >= 0 else THEME["censored"] for v in plot_df["importance"]]
    bars = ax.barh(plot_df["feature"], plot_df["importance"], color=colors, edgecolor="#0f172a", linewidth=0.6, alpha=0.92)
    x_span = max(float(plot_df["importance"].max()) - min(0.0, float(plot_df["importance"].min())), 1e-4)
    for bar, val in zip(bars, plot_df["importance"]):
        offset = x_span * 0.015 if val >= 0 else -x_span * 0.015
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", ha=ha, fontsize=8, color=THEME["text"])

    ax.axvline(0.0, color=THEME["muted"], linewidth=0.9)
    ax.set_xlabel(f"Importance  —  {method_label}", fontsize=9.5)
    ax.set_title(f"PyroHorizon — Top {len(plot_df)} Early-Window (0–5h) Drivers ({model_name})", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)
    return top_df


# ---------------------------------------------------------------------------
# Step 4: Representative Sample Fire Curves (Hero Visual)
# ---------------------------------------------------------------------------


def _select_rep_indices(scores_72h: np.ndarray) -> dict[str, int]:
    targets = {"Low-Risk": 10, "Moderate-Risk": 50, "High-Risk": 90}
    chosen: dict[str, int] = {}
    used: set[int] = set()
    for lbl, pct in targets.items():
        q = float(np.percentile(scores_72h, pct))
        order = np.argsort(np.abs(scores_72h - q))
        idx = int(next((i for i in order if int(i) not in used), order[0]))
        chosen[lbl] = idx
        used.add(idx)
    return chosen


def _calibrated_curve(raw_curve: np.ndarray, raw_h: np.ndarray, cal_h: np.ndarray) -> np.ndarray:
    anchors_x = np.array([0.0] + HORIZONS, dtype=float)
    deltas = np.concatenate([[0.0], np.asarray(cal_h, dtype=float) - np.asarray(raw_h, dtype=float)])
    return np.maximum.accumulate(np.clip(raw_curve + np.interp(T_GRID, anchors_x, deltas), 0.0, 1.0))


def plot_sample_fire_curves(
    model_bundle: dict[str, Any],
    test_df: pd.DataFrame,
    feature_cols: list[str],
    raw_test: np.ndarray,
    cal_test: np.ndarray,
    model_name: str,
    out_path: Path = SAMPLE_CURVES_PLOT_PATH,
) -> list[dict[str, Any]]:
    rep = _select_rep_indices(cal_test[:, -1])
    id_col = _detect_id_col(test_df)
    palette = {"Low-Risk": "#34d399", "Moderate-Risk": "#facc15", "High-Risk": "#fb7185"}

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    apply_dark_slate_style(fig, ax)

    ax.axvspan(0.0, 5.0, color=THEME["censored"], alpha=0.11, label="0–5h Observation Window")
    for h, h_lbl in zip(HORIZONS, HORIZON_LABELS):
        ax.axvline(h, color=THEME["highlight"], linestyle="--", linewidth=1.1, alpha=0.55)
        ax.text(h, 99.0, h_lbl, color=THEME["highlight"], fontsize=8.5, fontweight="bold", ha="center", va="top")

    summaries: list[dict[str, Any]] = []
    for tier, idx in rep.items():
        s_dense, _ = predict_survival_and_risk(model_bundle, test_df[feature_cols].iloc[[idx]], T_GRID)
        raw_c = np.maximum.accumulate(np.clip(1.0 - s_dense[0], 0.0, 1.0))
        curve = _calibrated_curve(raw_c, raw_test[idx], cal_test[idx])
        hp = cal_test[idx]
        color = palette[tier]
        fire_id = str(test_df[id_col].iloc[idx]) if id_col else f"test_{idx}"

        ax.plot(T_GRID, curve * 100.0, color=color, linewidth=2.6, label=f"{tier} ({fire_id}) — 72h: {hp[-1]*100:.1f}%")
        ax.scatter(HORIZONS, hp * 100.0, color=color, edgecolor=THEME["fig_bg"], s=66, linewidth=1.1, zorder=5)

        for j, h in enumerate(HORIZONS):
            offset = 4.0 if tier != "Moderate-Risk" else -5.8
            y_pos = float(np.clip(hp[j] * 100.0 + offset, 2.5, 94.0))
            ax.text(h, y_pos, f"{hp[j]*100:.1f}%", color=color, fontsize=7.6, fontweight="bold", ha="center")

        summaries.append(
            {
                "tier": tier,
                "fire_id": fire_id,
                "observed_duration_h": float(test_df["duration"].iloc[idx]),
                "observed_event": int(test_df["event"].iloc[idx]),
                "forecast": {hl: float(hp[j]) for j, hl in enumerate(HORIZON_LABELS)},
            }
        )

    ax.set_xlim(0.0, 72.5)
    ax.set_ylim(0.0, 102.0)
    ax.set_xticks([0, 5, 12, 24, 36, 48, 60, 72])
    ax.set_xlabel("Hours Post-Ignition", fontsize=10.5)
    ax.set_ylabel("Calibrated Cumulative Threat Probability F(t) (%)", fontsize=10.5)
    ax.set_title(f"PyroHorizon — Sample Individual Fire Threat Curves ({model_name} | TEST Split)", fontsize=13, fontweight="bold", pad=12)
    leg = ax.legend(loc="upper left", facecolor=THEME["fig_bg"], edgecolor=THEME["border"], fontsize=8.8)
    for t in leg.get_texts():
        t.set_color(THEME["text"])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)
    return summaries


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def _fmt_bs(val: Optional[float]) -> str:
    return f"{val:.4f}" if val is not None else "   n/a"


def main() -> int:
    parser = argparse.ArgumentParser(description="PyroHorizon Phase 5 (lifelines + XGBoost + SHAP, no sksurv).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    tr_p, va_p, te_p = _find_split("train"), _find_split("val"), _find_split("test")
    missing = []
    if not (tr_p and va_p and te_p):
        missing.append("data/processed/{train,val,test}.{parquet|csv}")
    if not BEST_MODEL_PATH.exists():
        missing.append("models/best_model.joblib")
    if not BEST_MODEL_META_PATH.exists():
        missing.append("models/best_model_meta.json")
    if missing:
        print("[PyroHorizon Phase 5] Missing: " + ", ".join(missing) + ". Run src/train_advanced.py first.")
        return 0

    train_df, val_df, test_df = _read_split(tr_p), _read_split(va_p), _read_split(te_p)
    _ = joblib.load(PREPROCESSOR_PATH) if PREPROCESSOR_PATH.exists() else None
    model_bundle = joblib.load(BEST_MODEL_PATH)
    meta = json.loads(BEST_MODEL_META_PATH.read_text(encoding="utf-8"))

    model_name = str(meta.get("winner_name", model_bundle.get("model_type", "Best Model")))
    feature_cols = list(model_bundle.get("feature_cols", meta.get("feature_cols", [])))

    tr_dur = np.maximum(train_df["duration"].to_numpy(dtype=float), DURATION_EPS)
    tr_evt = train_df["event"].to_numpy(dtype=int)
    va_dur = np.maximum(val_df["duration"].to_numpy(dtype=float), DURATION_EPS)
    va_evt = val_df["event"].to_numpy(dtype=int)
    te_dur = np.maximum(test_df["duration"].to_numpy(dtype=float), DURATION_EPS)
    te_evt = test_df["event"].to_numpy(dtype=int)

    km_c = fit_censoring_km(tr_dur, tr_evt)
    max_train_t = float(np.max(tr_dur))

    raw_val_s, _ = predict_survival_and_risk(model_bundle, val_df[feature_cols], HORIZONS)
    raw_test_s, _ = predict_survival_and_risk(model_bundle, test_df[feature_cols], HORIZONS)
    raw_val_f = np.clip(1.0 - raw_val_s, 0.0, 1.0)
    raw_test_f = np.clip(1.0 - raw_test_s, 0.0, 1.0)
    mono_raw = check_monotonicity(raw_test_f)

    cal_bundle, cal_val_f, cal_test_f, summary_rows = fit_horizon_calibrators(
        km_c, max_train_t, va_dur, va_evt, raw_val_f, raw_test_f
    )
    for j, (h, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        tb_b = ipcw_brier_at_horizon(km_c, max_train_t, te_dur, te_evt, raw_test_f[:, j], h)
        tb_a = ipcw_brier_at_horizon(km_c, max_train_t, te_dur, te_evt, cal_test_f[:, j], h)
        cal_bundle["test_brier_before"][label] = tb_b
        cal_bundle["test_brier_after"][label] = tb_a
        summary_rows[j]["test_brier_before"] = tb_b
        summary_rows[j]["test_brier_after"] = tb_a

    mono_cal = check_monotonicity(cal_test_f)
    assert mono_cal["is_monotone"], "Monotonicity enforcement failed!"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(cal_bundle, CALIBRATOR_PATH)

    plot_calibration_before_after(te_dur, te_evt, raw_test_f, cal_test_f, summary_rows, model_name, CALIB_PLOT_PATH)

    imp_df, method_label = compute_feature_importance(model_bundle, val_df[feature_cols], va_dur, va_evt, feature_cols, seed=args.seed)
    top_df = plot_top_feature_importance(imp_df, method_label, model_name, IMPORTANCE_PLOT_PATH, top_n=15)

    samples = plot_sample_fire_curves(model_bundle, test_df, feature_cols, raw_test_f, cal_test_f, model_name, SAMPLE_CURVES_PLOT_PATH)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "=" * 86,
        "PyroHorizon — Phase 5: Calibration, Monotonicity & Explainability Report",
        "=" * 86,
        f"Generated at           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Winning model          : {model_name}",
        f"Calibrator bundle mode : {cal_bundle['mode']} ({CALIBRATOR_PATH.name})",
        f"Importance method      : {method_label}",
        f"Monotonicity check     : raw_ok={mono_raw['is_monotone']} -> post_ok={mono_cal['is_monotone']}",
        "",
        "-" * 86,
        "1. BEFORE vs. AFTER BRIER SCORES (VALIDATION & TEST)",
        "-" * 86,
        f"  {'Horizon':>7s} | {'Val Pre':>8s} | {'Val Post':>8s} | {'Test Pre':>8s} | {'Test Post':>9s} | Mode",
        "  " + "-" * 78,
    ]
    for r in summary_rows:
        lines.append(
            f"  {r['horizon']:>7s} | {_fmt_bs(r['val_brier_before']):>8s} | "
            f"{_fmt_bs(r['val_brier_after']):>8s} | {_fmt_bs(r['test_brier_before']):>8s} | "
            f"{_fmt_bs(r['test_brier_after']):>9s} | {r['mode']}"
        )
    lines.extend(["", "-" * 86, "2. TOP 15 EARLY-WINDOW (0–5h) DRIVING FEATURES", "-" * 86])
    for idx, row in top_df.iterrows():
        lines.append(f"  {idx + 1:>2d}. {row['feature']:<42s} | importance={row['importance']:.5f}")
    lines.extend(["", "-" * 86, "3. SAMPLE INDIVIDUAL FIRE FORECASTS (TEST SPLIT)", "-" * 86])
    for s in samples:
        fc = s["forecast"]
        outcome = f"event=1 @ {s['observed_duration_h']:.1f}h" if s["observed_event"] == 1 else f"censored @ {s['observed_duration_h']:.1f}h"
        lines.append(
            f"  {s['tier']:<13s} ({s['fire_id']}) | "
            f"12h={fc['12h']*100:5.1f}% | 24h={fc['24h']*100:5.1f}% | "
            f"48h={fc['48h']*100:5.1f}% | 72h={fc['72h']*100:5.1f}% | actual: {outcome}"
        )
    lines.append("=" * 86)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[PyroHorizon Phase 5] Winning model: {model_name} | Calibrator mode: {cal_bundle['mode']} | Monotonicity OK: {mono_cal['is_monotone']}")
    print("Before / After Brier Scores (TEST):")
    for r in summary_rows:
        print(f"  {r['horizon']}: {_fmt_bs(r['test_brier_before'])} -> {_fmt_bs(r['test_brier_after'])}  [{r['mode']}]")
    print(f"\nTop 5 Features ({method_label}):")
    for idx, row in top_df.head(5).iterrows():
        print(f"  {idx + 1}. {row['feature']} ({row['importance']:.5f})")
    print("\nSample Fire Forecasts (TEST split):")
    for s in samples:
        fc = s["forecast"]
        print(f"  {s['tier']:<13s} ({s['fire_id']}): 12h={fc['12h']*100:.1f}%, 24h={fc['24h']*100:.1f}%, 48h={fc['48h']*100:.1f}%, 72h={fc['72h']*100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
