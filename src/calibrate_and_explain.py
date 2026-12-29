"""PyroHorizon — Phase 5: Probability Calibration, Monotonicity Enforcement,
Model Interpretability (SHAP / Permutation Importance), and Sample Fire Curves.

Loads processed splits (`data/processed/`), the winning model bundle
(`models/best_model.joblib`, `models/best_model_meta.json`), and
`models/preprocessor.joblib`.

Steps:
  1. Extract raw F(t) = 1 - S(t) at [12h, 24h, 48h, 72h] on val & test.
  2. Fit per-horizon IsotonicRegression(out_of_bounds='clip') on validation ONLY
     where IPCW Brier score improves; otherwise keep 'identity'.
  3. Enforce strict monotonicity F(12) <= F(24) <= F(48) <= F(72) and [0, 1] clip.
  4. Save `models/calibrator.joblib` and `outputs/figures/calibration_before_after.png`.
  5. Compute top-15 feature importances (SHAP TreeExplainer / fallback to
     validation C-index permutation importance) -> `feature_importance_top15.png`.
  6. Plot Low (~p10), Moderate (~p50), and High (~p90) risk test fires from 0–72h
     -> `outputs/figures/sample_fire_risk_curves.png`.
  7. Write plain-text report to `outputs/reports/phase5_calibration_and_shap.txt`.

Usage:
    python src/calibrate_and_explain.py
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
from scipy.special import expit, ndtr
from sklearn.isotonic import IsotonicRegression

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate import (  # noqa: E402
    FIGURES_DIR,
    HORIZONS,
    HORIZON_LABELS,
    PROJECT_ROOT,
    REPORTS_DIR,
    THEME,
    apply_dark_slate_style,
    check_monotonicity,
    compute_calibration_bins,
    eval_step_functions_at_times,
    make_survival_struct,
    survival_to_threat_probs,
)


# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------

DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
BEST_MODEL_META_PATH = MODELS_DIR / "best_model_meta.json"
CALIBRATOR_PATH = MODELS_DIR / "calibrator.joblib"

CALIB_PLOT_PATH = FIGURES_DIR / "calibration_before_after.png"
IMPORTANCE_PLOT_PATH = FIGURES_DIR / "feature_importance_top15.png"
SAMPLE_CURVES_PLOT_PATH = FIGURES_DIR / "sample_fire_risk_curves.png"
REPORT_PATH = REPORTS_DIR / "phase5_calibration_and_shap.txt"

DEFAULT_SEED = 42
T_GRID = np.linspace(0.0, 72.0, 145)


# ---------------------------------------------------------------------------
# Data & Artifact Loading
# ---------------------------------------------------------------------------


def _find_split_file(processed_dir: Path, stem: str) -> Optional[Path]:
    for ext in (".parquet", ".csv"):
        p = processed_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def print_missing_artifacts_notice(missing: list[str]) -> None:
    print(
        f"""
========================================================================
PyroHorizon — Phase 5 Calibration & Explainability: Artifacts Missing
========================================================================
Missing required input(s):
"""
        + "\n".join(f"  - {item}" for item in missing)
        + "\n\n"
        + """Next steps to generate the winning model first:
  1. Ensure Phase 1–2 processed splits exist (data/processed/train,val,test)
  2. Run Phase 3 baselines (Cox PH & Kaplan-Meier):
         python src/train_baselines.py
  3. Run Phase 4 advanced suite (RSF, GBSA, XGBoost AFT -> best_model.joblib):
         python src/train_advanced.py
  4. Re-run Phase 5 calibration & explainability:
         python src/calibrate_and_explain.py
========================================================================
""".strip("\n")
    )


def _clean_feature_name(raw: str) -> str:
    return raw.replace("num__", "").replace("cat__", "")


def _detect_id_col(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        if c.lower() in {"id", "fire_id", "incident_id", "event_id", "record_id"}:
            return c
    return None


# ---------------------------------------------------------------------------
# Unified Model Prediction Wrapper (sksurv & XGBoost AFT)
# ---------------------------------------------------------------------------


def _aft_survival_matrix(mu: np.ndarray, times: np.ndarray, dist: str, scale: float) -> np.ndarray:
    mu_arr = np.asarray(mu, dtype=float).reshape(-1, 1)
    t_arr = np.maximum(np.asarray(times, dtype=float).reshape(1, -1), 1e-6)
    z = (np.log(t_arr) - mu_arr) / max(float(scale), 1e-6)
    d = dist.lower()
    if d == "normal":
        surv = 1.0 - ndtr(z)
    elif d == "logistic":
        surv = expit(-z)
    elif d == "extreme":
        surv = np.exp(-np.exp(np.clip(z, -40.0, 20.0)))
    else:
        raise ValueError(f"Unsupported AFT distribution: '{dist}'")
    return np.clip(surv, 0.0, 1.0)


def predict_survival_and_risk(
    model_bundle: dict[str, Any],
    X: np.ndarray,
    times: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (S(t) matrix shape (n, len(times)), risk_scores shape (n,)).

    Higher risk_score always means higher hazard / shorter time to threat.
    """
    model = model_bundle["model"]
    model_type = model_bundle.get("model_type", "unknown")
    params = model_bundle.get("params", {})
    t_arr = np.asarray(times, dtype=float)

    if model_type == "xgb_aft":
        import xgboost as xgb

        dmat = xgb.DMatrix(X)
        best_iter = params.get("best_iteration")
        if best_iter is not None:
            mu = model.predict(dmat, output_margin=True, iteration_range=(0, int(best_iter) + 1))
        else:
            mu = model.predict(dmat, output_margin=True)
        dist = params.get("aft_loss_distribution", "normal")
        scale = float(params.get("aft_loss_distribution_scale", 1.0))
        surv = _aft_survival_matrix(mu, t_arr, dist, scale)
        risk = -np.asarray(mu, dtype=float)
    else:
        funcs = model.predict_survival_function(X)
        surv = np.clip(eval_step_functions_at_times(funcs, t_arr), 0.0, 1.0)
        risk = np.asarray(model.predict(X), dtype=float)

    return surv, risk


# ---------------------------------------------------------------------------
# Step 2: Per-Horizon Calibration & Strict Monotonicity
# ---------------------------------------------------------------------------


def enforce_monotonicity(threat_probs: np.ndarray) -> np.ndarray:
    """Clip to [0, 1] and enforce F(t_1) <= F(t_2) <= ... <= F(t_k) row-wise."""
    clipped = np.clip(np.asarray(threat_probs, dtype=float), 0.0, 1.0)
    return np.maximum.accumulate(clipped, axis=1)


def _compute_single_horizon_brier(
    y_train: np.ndarray,
    y_eval: np.ndarray,
    threat_col: np.ndarray,
    horizon: float,
) -> Optional[float]:
    """Compute IPCW Brier score at a single horizon (returns None if out of support)."""
    from sksurv.metrics import brier_score

    min_t = float(y_eval["duration"].min())
    max_support = min(float(y_train["duration"].max()), float(y_eval["duration"].max()))
    if not (min_t < horizon < max_support):
        return None
    surv_col = np.clip(1.0 - np.asarray(threat_col, dtype=float).reshape(-1, 1), 0.0, 1.0)
    try:
        _, bs = brier_score(y_train, y_eval, surv_col, [horizon])
        val = float(bs[0])
        return None if (np.isnan(val) or np.isinf(val)) else val
    except Exception:
        return None


def _compute_ipcw_weights_for_horizon(
    y_train: np.ndarray,
    durations_val: np.ndarray,
    events_val: np.ndarray,
    horizon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (known_mask, binary_y, ipcw_weights) for fitting isotonic regression at `horizon`."""
    is_event_by_h = (events_val == 1) & (durations_val <= horizon)
    is_alive_past_h = durations_val > horizon
    known_mask = is_event_by_h | is_alive_past_h
    y_bin = is_event_by_h[known_mask].astype(float)
    weights = np.ones(int(known_mask.sum()), dtype=float)

    try:
        from sksurv.nonparametric import CensoringDistributionEstimator

        cde = CensoringDistributionEstimator().fit(y_train)
        t_eval = np.where(is_event_by_h[known_mask], durations_val[known_mask], horizon)
        g_vals = np.clip(cde.predict_proba(t_eval), 0.05, 1.0)
        weights = 1.0 / g_vals
    except Exception:
        pass

    return known_mask, y_bin, weights


def apply_calibrator_bundle(calibrator_bundle: dict[str, Any], raw_threat: np.ndarray) -> np.ndarray:
    """Apply saved calibrator bundle per horizon and enforce strict monotonicity."""
    out = np.asarray(raw_threat, dtype=float).copy()
    for j, label in enumerate(HORIZON_LABELS):
        reg = calibrator_bundle.get(label)
        if reg is not None and hasattr(reg, "predict"):
            out[:, j] = np.asarray(reg.predict(np.clip(raw_threat[:, j], 0.0, 1.0)), dtype=float)
    return enforce_monotonicity(out)


def fit_horizon_calibrators(
    y_train: np.ndarray,
    y_val: np.ndarray,
    raw_val_threat: np.ndarray,
    raw_test_threat: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Fit per-horizon IsotonicRegression on validation ONLY when it lowers Brier score."""
    dur_val = y_val["duration"].astype(float)
    evt_val = y_val["event"].astype(int)

    calibrator_bundle: dict[str, Any] = {
        "mode": "identity",
        "per_horizon_mode": {},
        "val_brier_before": {},
        "val_brier_after": {},
        "test_brier_before": {},
        "test_brier_after": {},
    }
    fitted_any = False
    candidate_regs: dict[str, Optional[IsotonicRegression]] = {}

    for j, (h, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        raw_bs_val = _compute_single_horizon_brier(y_train, y_val, raw_val_threat[:, j], h)
        calibrator_bundle["val_brier_before"][label] = raw_bs_val

        if raw_bs_val is None:
            candidate_regs[label] = None
            calibrator_bundle[label] = None
            calibrator_bundle["per_horizon_mode"][label] = "identity (horizon beyond follow-up support)"
            continue

        known_mask, y_bin, weights = _compute_ipcw_weights_for_horizon(y_train, dur_val, evt_val, h)
        if len(y_bin) < 12 or len(np.unique(y_bin)) < 2 or np.std(raw_val_threat[known_mask, j]) < 1e-8:
            candidate_regs[label] = None
            calibrator_bundle[label] = None
            calibrator_bundle["per_horizon_mode"][label] = "identity (insufficient known-status variance)"
            continue

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_val_threat[known_mask, j], y_bin, sample_weight=weights)
        cal_val_col = np.asarray(iso.predict(raw_val_threat[:, j]), dtype=float)
        cal_bs_val = _compute_single_horizon_brier(y_train, y_val, cal_val_col, h)

        if cal_bs_val is not None and cal_bs_val < raw_bs_val - 1e-6:
            candidate_regs[label] = iso
            calibrator_bundle[label] = iso
            calibrator_bundle["per_horizon_mode"][label] = "isotonic"
            fitted_any = True
        else:
            candidate_regs[label] = None
            calibrator_bundle[label] = None
            calibrator_bundle["per_horizon_mode"][label] = "identity (uncalibrated <= isotonic Brier)"

    # Apply + enforce strict monotonicity on val & test
    cal_val_threat = apply_calibrator_bundle(calibrator_bundle, raw_val_threat)
    cal_test_threat = apply_calibrator_bundle(calibrator_bundle, raw_test_threat)

    # Re-verify post-monotonicity validation Brier; revert entire bundle if worse on average
    summary_rows: list[dict[str, Any]] = []
    val_diffs: list[float] = []
    for j, (h, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        vb_before = _compute_single_horizon_brier(y_train, y_val, raw_val_threat[:, j], h)
        vb_after = _compute_single_horizon_brier(y_train, y_val, cal_val_threat[:, j], h)
        if vb_before is not None and vb_after is not None:
            val_diffs.append(vb_after - vb_before)

    if fitted_any and val_diffs and float(np.mean(val_diffs)) > 1e-6:
        # Safety rollback if monotonicity clipping offset local isotonic gains
        for label in HORIZON_LABELS:
            calibrator_bundle[label] = None
            calibrator_bundle["per_horizon_mode"][label] = "identity (reverted after monotonicity check)"
        fitted_any = False
        cal_val_threat = enforce_monotonicity(raw_val_threat)
        cal_test_threat = enforce_monotonicity(raw_test_threat)

    n_iso = sum(1 for lbl in HORIZON_LABELS if calibrator_bundle.get(lbl) is not None)
    if n_iso == 0:
        calibrator_bundle["mode"] = "identity"
    elif n_iso == len(HORIZON_LABELS):
        calibrator_bundle["mode"] = "isotonic"
    else:
        calibrator_bundle["mode"] = "hybrid"

    # Populate final before/after Brier tables on validation (test filled in caller)
    for j, (h, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        vb_b = _compute_single_horizon_brier(y_train, y_val, raw_val_threat[:, j], h)
        vb_a = _compute_single_horizon_brier(y_train, y_val, cal_val_threat[:, j], h)
        calibrator_bundle["val_brier_before"][label] = vb_b
        calibrator_bundle["val_brier_after"][label] = vb_a
        summary_rows.append(
            {
                "horizon": label,
                "mode": calibrator_bundle["per_horizon_mode"][label],
                "val_brier_before": vb_b,
                "val_brier_after": vb_a,
                "test_brier_before": None,
                "test_brier_after": None,
            }
        )

    return calibrator_bundle, cal_val_threat, cal_test_threat, summary_rows


def plot_calibration_before_after(
    test_df: pd.DataFrame,
    raw_test_threat: np.ndarray,
    cal_test_threat: np.ndarray,
    summary_rows: list[dict[str, Any]],
    model_name: str,
    out_path: Path = CALIB_PLOT_PATH,
) -> Path:
    """Save 2x2 dark-slate calibration plot comparing Before vs. After Calibration."""
    n_bins = max(2, min(5, len(test_df) // 8))
    calib_raw = compute_calibration_bins(test_df["duration"], test_df["event"], raw_test_threat, n_bins=n_bins)
    calib_cal = compute_calibration_bins(test_df["duration"], test_df["event"], cal_test_threat, n_bins=n_bins)
    row_by_h = {r["horizon"]: r for r in summary_rows}

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.8))
    fig.patch.set_facecolor(THEME["fig_bg"])
    fig.suptitle(
        f"PyroHorizon — Calibration Before vs. After ({model_name} | TEST Split)",
        fontsize=13.5, fontweight="bold", color=THEME["text"], y=0.98,
    )

    for ax, label in zip(axes.flat, HORIZON_LABELS):
        apply_dark_slate_style(fig, ax)
        ax.plot([0, 1], [0, 1], linestyle="--", color=THEME["muted"], linewidth=1.2, label="Ideal (y = x)")

        for series_name, cdata, color, marker, ls in [
            ("Before", calib_raw.get(label, []), THEME["censored"], "s", "--"),
            ("After", calib_cal.get(label, []), THEME["event"], "o", "-"),
        ]:
            if not cdata:
                continue
            xs = [b["pred_mean"] for b in cdata]
            ys = [b["obs_km"] for b in cdata]
            ax.plot(xs, ys, marker=marker, linestyle=ls, color=color, linewidth=1.9, markersize=6.2, label=series_name)

        rinfo = row_by_h.get(label, {})
        b_pre = rinfo.get("test_brier_before")
        b_post = rinfo.get("test_brier_after")
        if b_pre is not None and b_post is not None:
            subtitle = f"{label}  |  Brier: {b_pre:.4f} → {b_post:.4f}"
        else:
            subtitle = f"{label}  |  Brier: out of support"

        ax.set_title(subtitle, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Mean Predicted Threat F(t)", fontsize=9)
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
# Step 3: Interpretability — SHAP / Permutation Feature Importance
# ---------------------------------------------------------------------------


def _c_index_score(y_eval: np.ndarray, risk_scores: np.ndarray) -> float:
    from sksurv.metrics import concordance_index_censored

    return float(concordance_index_censored(y_eval["event"].astype(bool), y_eval["duration"].astype(float), risk_scores)[0])


def compute_feature_importance(
    model_bundle: dict[str, Any],
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    seed: int = DEFAULT_SEED,
    n_repeats: int = 10,
) -> tuple[pd.DataFrame, str]:
    """Compute global feature importance via SHAP (preferred) or C-index permutation fallback."""
    model = model_bundle["model"]
    model_type = model_bundle.get("model_type", "unknown")
    clean_names = [_clean_feature_name(c) for c in feature_names]

    # 1. Try SHAP TreeExplainer for XGBoost AFT (and tree-based models when supported)
    if model_type in {"xgb_aft", "gbsa", "rsf"}:
        try:
            import shap

            explainer = shap.TreeExplainer(model)
            X_sample = X_val if len(X_val) <= 300 else X_val[:300]
            shap_vals = explainer.shap_values(X_sample)
            arr = np.asarray(shap_vals, dtype=float)
            if arr.ndim == 3:
                arr = arr.mean(axis=2)
            mean_abs = np.mean(np.abs(arr), axis=0)
            # Track direction sign correlation with predictions for intuitive interpretation
            signed_mean = np.mean(arr, axis=0)
            imp_df = pd.DataFrame(
                {"feature": clean_names, "importance": mean_abs, "direction": signed_mean}
            ).sort_values("importance", ascending=False).reset_index(drop=True)
            return imp_df, "SHAP TreeExplainer (mean |SHAP|)"
        except Exception:
            pass

    # 2. Exact standardized coefficient magnitude for Cox PH
    if model_type == "cox_ph" and hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_, dtype=float)
        stds = np.std(X_val, axis=0)
        imp = np.abs(coefs) * np.where(stds > 1e-12, stds, 1.0)
        imp_df = pd.DataFrame(
            {"feature": clean_names, "importance": imp, "direction": coefs}
        ).sort_values("importance", ascending=False).reset_index(drop=True)
        return imp_df, "Cox PH standardized |coef| (std-scaled hazard effect)"

    # 3. Robust fallback: Permutation Importance using validation Harrell's C-index
    rng = np.random.default_rng(seed)
    _, base_risk = predict_survival_and_risk(model_bundle, X_val, HORIZONS)
    base_c = _c_index_score(y_val, base_risk)

    importances = np.zeros(X_val.shape[1], dtype=float)
    stds_out = np.zeros(X_val.shape[1], dtype=float)
    for j in range(X_val.shape[1]):
        drops = []
        X_perm = X_val.copy()
        orig_col = X_val[:, j].copy()
        for _ in range(n_repeats):
            X_perm[:, j] = rng.permutation(orig_col)
            _, perm_risk = predict_survival_and_risk(model_bundle, X_perm, HORIZONS)
            drops.append(base_c - _c_index_score(y_val, perm_risk))
        importances[j] = float(np.mean(drops))
        stds_out[j] = float(np.std(drops))

    imp_df = pd.DataFrame(
        {"feature": clean_names, "importance": importances, "std": stds_out}
    ).sort_values("importance", ascending=False).reset_index(drop=True)
    return imp_df, f"Permutation Importance (val ΔC-index, {n_repeats} repeats; base C={base_c:.4f})"


def plot_top_feature_importance(
    imp_df: pd.DataFrame,
    method_label: str,
    model_name: str,
    out_path: Path = IMPORTANCE_PLOT_PATH,
    top_n: int = 15,
) -> pd.DataFrame:
    """Save horizontal dark-slate bar chart of top 15 early-window fire signals."""
    top_df = imp_df.head(top_n).copy()
    plot_df = top_df.iloc[::-1]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.2, max(5.2, 0.36 * len(plot_df) + 1.8)))
    apply_dark_slate_style(fig, ax)

    colors = [THEME["event"] if v >= 0 else THEME["censored"] for v in plot_df["importance"]]
    bars = ax.barh(plot_df["feature"], plot_df["importance"], color=colors, edgecolor="#0f172a", linewidth=0.6, alpha=0.92)
    x_span = max(float(plot_df["importance"].max()) - min(0.0, float(plot_df["importance"].min())), 1e-4)
    for bar, val in zip(bars, plot_df["importance"]):
        offset = x_span * 0.015 if val >= 0 else -x_span * 0.015
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", ha=ha, fontsize=8, color=THEME["text"])

    ax.axvline(0.0, color=THEME["muted"], linewidth=0.9)
    ax.set_xlabel(f"Importance Score  —  {method_label}", fontsize=9.5)
    ax.set_title(
        f"PyroHorizon — Top {len(plot_df)} Early-Window (0–5h) Drivers ({model_name})",
        fontsize=12.5, fontweight="bold", pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)
    return top_df


# ---------------------------------------------------------------------------
# Step 4: Representative Sample Fire Risk Curves (Portfolio Hero Visual)
# ---------------------------------------------------------------------------


def _select_representative_indices(scores_72h: np.ndarray) -> dict[str, int]:
    """Select ~10th, ~50th, and ~90th percentile fires by calibrated 72h threat."""
    targets = {"Low-Risk": 10, "Moderate-Risk": 50, "High-Risk": 90}
    chosen: dict[str, int] = {}
    used: set[int] = set()
    for label, pct in targets.items():
        q = float(np.percentile(scores_72h, pct))
        order = np.argsort(np.abs(scores_72h - q))
        idx = int(next((i for i in order if int(i) not in used), order[0]))
        chosen[label] = idx
        used.add(idx)
    return chosen


def _build_calibrated_display_curve(
    raw_curve_t: np.ndarray,
    raw_h_probs: np.ndarray,
    cal_h_probs: np.ndarray,
) -> np.ndarray:
    """Adjust continuous 0–72h curve to pass cleanly through calibrated horizon points."""
    anchors_x = np.array([0.0] + HORIZONS, dtype=float)
    deltas = np.concatenate([[0.0], np.asarray(cal_h_probs, dtype=float) - np.asarray(raw_h_probs, dtype=float)])
    shift = np.interp(T_GRID, anchors_x, deltas)
    adjusted = np.clip(raw_curve_t + shift, 0.0, 1.0)
    return np.maximum.accumulate(adjusted)


def plot_sample_fire_curves(
    model_bundle: dict[str, Any],
    X_test: np.ndarray,
    test_df: pd.DataFrame,
    raw_test_threat: np.ndarray,
    cal_test_threat: np.ndarray,
    model_name: str,
    out_path: Path = SAMPLE_CURVES_PLOT_PATH,
) -> list[dict[str, Any]]:
    """Plot Low (~p10), Moderate (~p50), and High (~p90) risk fires from 0 to 72h."""
    rep_map = _select_representative_indices(cal_test_threat[:, -1])
    id_col = _detect_id_col(test_df)

    palette = {
        "Low-Risk": "#34d399",
        "Moderate-Risk": "#facc15",
        "High-Risk": "#fb7185",
    }

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    apply_dark_slate_style(fig, ax)

    # Shaded 0–5h observation window
    ax.axvspan(0.0, 5.0, color=THEME["censored"], alpha=0.11, label="0–5h Observation Window")
    for h, h_lbl in zip(HORIZONS, HORIZON_LABELS):
        ax.axvline(h, color=THEME["highlight"], linestyle="--", linewidth=1.1, alpha=0.55)
        ax.text(h, 99.0, h_lbl, color=THEME["highlight"], fontsize=8.5, fontweight="bold", ha="center", va="top")

    sample_summaries: list[dict[str, Any]] = []
    for risk_label, idx in rep_map.items():
        surv_dense, _ = predict_survival_and_risk(model_bundle, X_test[idx : idx + 1], T_GRID)
        raw_curve = np.maximum.accumulate(np.clip(1.0 - surv_dense[0], 0.0, 1.0))
        curve_cal = _build_calibrated_display_curve(raw_curve, raw_test_threat[idx], cal_test_threat[idx])

        color = palette[risk_label]
        fire_id = str(test_df[id_col].iloc[idx]) if id_col else f"test_row_{idx}"
        h_probs = cal_test_threat[idx]
        lbl = f"{risk_label} ({fire_id}) — 72h: {h_probs[-1] * 100:.1f}%"
        ax.plot(T_GRID, curve_cal * 100.0, color=color, linewidth=2.5, label=lbl)
        ax.scatter(HORIZONS, h_probs * 100.0, color=color, edgecolor=THEME["fig_bg"], s=65, linewidth=1.1, zorder=5)

        for j, h in enumerate(HORIZONS):
            offset = 3.8 if risk_label != "Moderate-Risk" else -5.8
            y_pos = float(np.clip(h_probs[j] * 100.0 + offset, 2.5, 94.0))
            ax.text(h, y_pos, f"{h_probs[j] * 100:.1f}%", color=color, fontsize=7.6, fontweight="bold", ha="center")

        sample_summaries.append(
            {
                "tier": risk_label,
                "fire_id": fire_id,
                "observed_duration_h": float(test_df["duration"].iloc[idx]),
                "observed_event": int(test_df["event"].iloc[idx]),
                "forecast": {hl: float(h_probs[j]) for j, hl in enumerate(HORIZON_LABELS)},
            }
        )

    ax.set_xlim(0.0, 72.5)
    ax.set_ylim(0.0, 102.0)
    ax.set_xticks([0, 5, 12, 24, 36, 48, 60, 72])
    ax.set_xlabel("Hours Post-Ignition", fontsize=10.5)
    ax.set_ylabel("Calibrated Cumulative Threat Probability F(t) (%)", fontsize=10.5)
    ax.set_title(
        f"PyroHorizon — Sample Individual Fire Threat Curves ({model_name} | TEST Split)",
        fontsize=13, fontweight="bold", pad=12,
    )
    leg = ax.legend(loc="upper left", facecolor=THEME["fig_bg"], edgecolor=THEME["border"], fontsize=8.8)
    for t in leg.get_texts():
        t.set_color(THEME["text"])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)
    return sample_summaries


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------


def _fmt_bs(val: Optional[float]) -> str:
    return f"{val:.4f}" if val is not None else "   n/a"


def build_phase5_report(
    model_name: str,
    cal_mode: str,
    summary_rows: list[dict[str, Any]],
    mono_raw: dict[str, Any],
    mono_cal: dict[str, Any],
    method_label: str,
    top_df: pd.DataFrame,
    sample_summaries: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("=" * 86)
    lines.append("PyroHorizon — Phase 5: Calibration, Monotonicity & Explainability Report")
    lines.append("=" * 86)
    lines.append(f"Generated at           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Winning model          : {model_name}")
    lines.append(f"Calibrator bundle mode : {cal_mode} ({CALIBRATOR_PATH.name})")
    lines.append(f"Importance method      : {method_label}")
    lines.append(
        f"Monotonicity check     : raw_ok={mono_raw['is_monotone']} (viol={mono_raw['n_violating_rows']}) "
        f"-> post_ok={mono_cal['is_monotone']} (max_drop={mono_cal['max_violation']:.6f})"
    )
    lines.append("")

    lines.append("-" * 86)
    lines.append("1. BEFORE vs. AFTER BRIER SCORES (VALIDATION & TEST)")
    lines.append("-" * 86)
    lines.append(f"  {'Horizon':>7s} | {'Val Pre':>8s} | {'Val Post':>8s} | {'Test Pre':>8s} | {'Test Post':>9s} | Mode")
    lines.append("  " + "-" * 78)
    for r in summary_rows:
        lines.append(
            f"  {r['horizon']:>7s} | {_fmt_bs(r['val_brier_before']):>8s} | "
            f"{_fmt_bs(r['val_brier_after']):>8s} | {_fmt_bs(r['test_brier_before']):>8s} | "
            f"{_fmt_bs(r['test_brier_after']):>9s} | {r['mode']}"
        )
    lines.append("")

    lines.append("-" * 86)
    lines.append("2. TOP 15 EARLY-WINDOW (0–5h) DRIVING FEATURES")
    lines.append("-" * 86)
    for idx, row in top_df.iterrows():
        lines.append(f"  {idx + 1:>2d}. {row['feature']:<42s} | importance={row['importance']:.5f}")
    lines.append("")

    lines.append("-" * 86)
    lines.append("3. SAMPLE INDIVIDUAL FIRE FORECASTS (TEST SPLIT)")
    lines.append("-" * 86)
    for s in sample_summaries:
        fc = s["forecast"]
        outcome = f"event=1 @ {s['observed_duration_h']:.1f}h" if s["observed_event"] == 1 else f"censored @ {s['observed_duration_h']:.1f}h"
        lines.append(
            f"  {s['tier']:<13s} ({s['fire_id']}) | "
            f"12h={fc['12h']*100:5.1f}% | 24h={fc['24h']*100:5.1f}% | "
            f"48h={fc['48h']*100:5.1f}% | 72h={fc['72h']*100:5.1f}% | actual: {outcome}"
        )
    lines.append("")

    lines.append("-" * 86)
    lines.append("4. SAVED ARTIFACTS")
    lines.append("-" * 86)
    lines.append(f"  - models/{CALIBRATOR_PATH.name}")
    lines.append(f"  - outputs/figures/{CALIB_PLOT_PATH.name}")
    lines.append(f"  - outputs/figures/{IMPORTANCE_PLOT_PATH.name}")
    lines.append(f"  - outputs/figures/{SAMPLE_CURVES_PLOT_PATH.name}")
    lines.append("=" * 86)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyroHorizon Phase 5: Calibration & Explainability.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    train_p = _find_split_file(DATA_PROCESSED_DIR, "train")
    val_p = _find_split_file(DATA_PROCESSED_DIR, "val")
    test_p = _find_split_file(DATA_PROCESSED_DIR, "test")

    missing = []
    if not (train_p and val_p and test_p):
        missing.append("data/processed/{train,val,test}.{parquet|csv}")
    if not BEST_MODEL_PATH.exists():
        missing.append("models/best_model.joblib")
    if not BEST_MODEL_META_PATH.exists():
        missing.append("models/best_model_meta.json")
    if missing:
        print_missing_artifacts_notice(missing)
        return 0

    train_df = _read_table(train_p)
    val_df = _read_table(val_p)
    test_df = _read_table(test_p)
    _ = joblib.load(PREPROCESSOR_PATH) if PREPROCESSOR_PATH.exists() else None
    model_bundle = joblib.load(BEST_MODEL_PATH)
    meta = json.loads(BEST_MODEL_META_PATH.read_text(encoding="utf-8"))

    model_name = str(meta.get("winner_name", model_bundle.get("model_type", "Best Model")))
    feature_cols = list(model_bundle.get("feature_cols", meta.get("feature_cols", [])))
    if not feature_cols:
        raise ValueError("No feature_cols found in best_model.joblib or best_model_meta.json.")

    X_val = val_df[feature_cols].to_numpy(dtype=float)
    X_test = test_df[feature_cols].to_numpy(dtype=float)
    y_train = make_survival_struct(train_df["event"], train_df["duration"])
    y_val = make_survival_struct(val_df["event"], val_df["duration"])
    y_test = make_survival_struct(test_df["event"], test_df["duration"])

    print(f"[PyroHorizon Phase 5] Loaded winning model: {model_name} ({len(feature_cols)} features)")

    # 1. Raw horizon probabilities F(t) = 1 - S(t)
    raw_val_surv, _ = predict_survival_and_risk(model_bundle, X_val, HORIZONS)
    raw_test_surv, _ = predict_survival_and_risk(model_bundle, X_test, HORIZONS)
    raw_val_threat = survival_to_threat_probs(raw_val_surv, clip=True)
    raw_test_threat = survival_to_threat_probs(raw_test_surv, clip=True)
    mono_raw = check_monotonicity(raw_test_threat)

    # 2. Fit per-horizon isotonic calibrators strictly on validation & enforce monotonicity
    calibrator_bundle, cal_val_threat, cal_test_threat, summary_rows = fit_horizon_calibrators(
        y_train=y_train,
        y_val=y_val,
        raw_val_threat=raw_val_threat,
        raw_test_threat=raw_test_threat,
    )

    # Fill test split before/after Brier scores
    for j, (h, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        tb_b = _compute_single_horizon_brier(y_train, y_test, raw_test_threat[:, j], h)
        tb_a = _compute_single_horizon_brier(y_train, y_test, cal_test_threat[:, j], h)
        calibrator_bundle["test_brier_before"][label] = tb_b
        calibrator_bundle["test_brier_after"][label] = tb_a
        summary_rows[j]["test_brier_before"] = tb_b
        summary_rows[j]["test_brier_after"] = tb_a

    mono_cal = check_monotonicity(cal_test_threat)
    assert mono_cal["is_monotone"], f"Monotonicity check failed after enforcement: {mono_cal}"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrator_bundle, CALIBRATOR_PATH)

    plot_calibration_before_after(test_df, raw_test_threat, cal_test_threat, summary_rows, model_name, CALIB_PLOT_PATH)

    # 3. Feature importance (SHAP / Cox coef / Permutation C-index fallback)
    imp_df, method_label = compute_feature_importance(model_bundle, X_val, y_val, feature_cols, seed=args.seed)
    top_df = plot_top_feature_importance(imp_df, method_label, model_name, IMPORTANCE_PLOT_PATH, top_n=15)

    # 4. Sample representative fire curves (Low ~p10, Moderate ~p50, High ~p90)
    sample_summaries = plot_sample_fire_curves(
        model_bundle=model_bundle,
        X_test=X_test,
        test_df=test_df,
        raw_test_threat=raw_test_threat,
        cal_test_threat=cal_test_threat,
        model_name=model_name,
        out_path=SAMPLE_CURVES_PLOT_PATH,
    )

    # 5. Save report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_text = build_phase5_report(
        model_name=model_name,
        cal_mode=calibrator_bundle["mode"],
        summary_rows=summary_rows,
        mono_raw=mono_raw,
        mono_cal=mono_cal,
        method_label=method_label,
        top_df=top_df,
        sample_summaries=sample_summaries,
    )
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    # Concise stdout summary
    print(f"\nCalibrator mode: {calibrator_bundle['mode']} | Monotonicity OK: {mono_cal['is_monotone']}")
    print("Before / After Brier Scores (TEST):")
    for r in summary_rows:
        print(f"  {r['horizon']}: {_fmt_bs(r['test_brier_before'])} -> {_fmt_bs(r['test_brier_after'])}  [{r['mode']}]")

    print(f"\nTop 5 Early-Window Features ({method_label}):")
    for idx, row in top_df.head(5).iterrows():
        print(f"  {idx + 1}. {row['feature']} ({row['importance']:.5f})")

    print("\nSample Fire Forecasts (TEST split):")
    for s in sample_summaries:
        fc = s["forecast"]
        print(
            f"  {s['tier']:<13s} ({s['fire_id']}): "
            f"12h={fc['12h']*100:.1f}%, 24h={fc['24h']*100:.1f}%, "
            f"48h={fc['48h']*100:.1f}%, 72h={fc['72h']*100:.1f}%"
        )

    print(f"\n[PyroHorizon Phase 5] Saved calibrator : models/{CALIBRATOR_PATH.name}")
    print(f"[PyroHorizon Phase 5] Saved report     : outputs/reports/{REPORT_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
