"""PyroHorizon — Phase 3: Baseline Survival Models (Kaplan-Meier & Cox PH).

Loads processed splits from `data/processed/` and the fitted preprocessor from
`models/preprocessor.joblib`, trains:
  1. Kaplan-Meier non-parametric population baseline (`lifelines`)
  2. Cox Proportional Hazards with L2 regularization (`scikit-survival`),
     tuned over `alpha` on the validation split

Evaluates both models on validation and test splits via `src/evaluate.py`, logs
results to `outputs/reports/metrics_log.{json,csv}`, and saves dark-slate plots
plus `outputs/reports/phase3_baseline_report.txt`.

Usage:
    python src/train_baselines.py
"""

from __future__ import annotations

import argparse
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate import (  # noqa: E402
    FIGURES_DIR,
    HORIZONS,
    HORIZON_LABELS,
    METRICS_LOG_CSV,
    METRICS_LOG_JSON,
    PROJECT_ROOT,
    REPORTS_DIR,
    THEME,
    apply_dark_slate_style,
    compute_calibration_bins,
    compute_survival_metrics,
    eval_step_functions_at_times,
    format_metrics_table,
    log_metrics,
    make_survival_struct,
    plot_calibration_2x2,
    survival_to_threat_probs,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
COX_MODEL_PATH = MODELS_DIR / "cox_ph_baseline.joblib"
REPORT_PATH = REPORTS_DIR / "phase3_baseline_report.txt"

KM_PLOT_PATH = FIGURES_DIR / "kaplan_meier_baseline.png"
COX_HR_PLOT_PATH = FIGURES_DIR / "cox_ph_hazard_ratios.png"

DEFAULT_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]
NON_FEATURE_NAMES = {"duration", "event"}


# ---------------------------------------------------------------------------
# Data Loading & Graceful Readiness Checks
# ---------------------------------------------------------------------------


def _find_split_file(processed_dir: Path, stem: str) -> Optional[Path]:
    for ext in (".parquet", ".csv"):
        candidate = processed_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def print_missing_processed_data_notice() -> None:
    print(
        f"""
========================================================================
PyroHorizon — Phase 3 Baselines: Processed Data Not Found
========================================================================
Expected processed splits (train/val/test .parquet or .csv) inside:
    {DATA_PROCESSED_DIR}

Next step:
  1. Place the WiDS Global Datathon 2026 dataset inside data/raw/
  2. Run Phase 1 EDA:
         python src/eda.py
  3. Run Phase 2 feature engineering & splitting:
         python src/features.py
  4. Re-run Phase 3 baseline training:
         python src/train_baselines.py
========================================================================
""".strip("\n")
    )


def load_splits_and_preprocessor() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Any]:
    train_p = _find_split_file(DATA_PROCESSED_DIR, "train")
    val_p = _find_split_file(DATA_PROCESSED_DIR, "val")
    test_p = _find_split_file(DATA_PROCESSED_DIR, "test")
    if not (train_p and val_p and test_p):
        raise FileNotFoundError("Missing one or more processed split files (train/val/test).")

    train_df = _read_table(train_p)
    val_df = _read_table(val_p)
    test_df = _read_table(test_p)

    preprocessor = joblib.load(PREPROCESSOR_PATH) if PREPROCESSOR_PATH.exists() else None
    return train_df, val_df, test_df, preprocessor


def extract_feature_columns(df: pd.DataFrame) -> list[str]:
    """Identify numeric model feature columns (excluding target & ID metadata)."""
    cols = []
    for c in df.columns:
        if c in NON_FEATURE_NAMES:
            continue
        if c.lower() in {"id", "fire_id", "incident_id", "event_id", "record_id"}:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def clean_feature_name(raw_name: str) -> str:
    """Shorten ColumnTransformer prefixes (`num__`, `cat__`) for readable charts."""
    return raw_name.replace("num__", "").replace("cat__", "")


# ---------------------------------------------------------------------------
# Baseline 1: Kaplan-Meier (`lifelines`)
# ---------------------------------------------------------------------------


def _build_km_step_function(kmf: Any):
    """Wrap fitted KaplanMeierFitter as a callable step-function object matching sksurv."""
    timeline = kmf.survival_function_.index.to_numpy(dtype=float)
    surv_vals = kmf.survival_function_.iloc[:, 0].to_numpy(dtype=float)

    class _KMStep:
        def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
            self.x = x
            self.y = y

        def __call__(self, t: float) -> float:
            idx = int(np.searchsorted(self.x, t, side="right")) - 1
            if idx < 0:
                return 1.0
            return float(self.y[min(idx, len(self.y) - 1)])

    return _KMStep(timeline, surv_vals)


def fit_and_plot_kaplan_meier(
    train_df: pd.DataFrame,
    plot_path: Path = KM_PLOT_PATH,
) -> tuple[Any, list[dict[str, float]]]:
    """Fit Kaplan-Meier on train split, extract horizon CIs, and save dark-slate curve."""
    from lifelines import KaplanMeierFitter

    kmf = KaplanMeierFitter()
    kmf.fit(
        durations=train_df["duration"].to_numpy(dtype=float),
        event_observed=train_df["event"].to_numpy(dtype=int),
        label="Kaplan-Meier (Train Split)",
    )

    ci_df = kmf.confidence_interval_survival_function_
    horizon_summary: list[dict[str, float]] = []
    for h in HORIZONS:
        s_hat = float(np.clip(kmf.predict(h), 0.0, 1.0))
        idx = int(ci_df.index.get_indexer([h], method="pad")[0])
        if idx >= 0:
            s_lo = float(np.clip(ci_df.iloc[idx, 0], 0.0, 1.0))
            s_hi = float(np.clip(ci_df.iloc[idx, 1], 0.0, 1.0))
        else:
            s_lo, s_hi = s_hat, s_hat
        horizon_summary.append(
            {
                "horizon_h": h,
                "survival_prob": s_hat,
                "threat_prob": 1.0 - s_hat,
                "threat_ci_low": 1.0 - s_hi,
                "threat_ci_high": 1.0 - s_lo,
            }
        )

    # Dark-slate survival curve plot with 95% CI and 12/24/48/72h lines
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    apply_dark_slate_style(fig, ax)

    t = kmf.survival_function_.index.to_numpy(dtype=float)
    s = kmf.survival_function_.iloc[:, 0].to_numpy(dtype=float)
    s_lo_arr = ci_df.iloc[:, 0].to_numpy(dtype=float)
    s_hi_arr = ci_df.iloc[:, 1].to_numpy(dtype=float)

    ax.step(t, s, where="post", color=THEME["censored"], linewidth=2.2, label="Survival S(t) — No Zone Threat")
    ax.fill_between(t, s_lo_arr, s_hi_arr, step="post", color=THEME["censored"], alpha=0.22, label="95% Confidence Interval")

    for row in horizon_summary:
        h = row["horizon_h"]
        ax.axvline(h, color=THEME["highlight"], linestyle="--", linewidth=1.2, alpha=0.85)
        ax.scatter([h], [row["survival_prob"]], color=THEME["event"], s=42, zorder=5)
        ax.text(
            h + 0.8,
            min(row["survival_prob"] + 0.04, 0.96),
            f"{int(h)}h\nF={row['threat_prob']*100:.1f}%",
            color=THEME["highlight"], fontsize=8, fontweight="bold", va="bottom",
        )

    ax.set_xlim(0, max(float(t.max()) if len(t) else 72.0, 76.0))
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("Time Since Ignition (Hours)", fontsize=10)
    ax.set_ylabel("Survival Probability S(t)", fontsize=10)
    ax.set_title("PyroHorizon — Kaplan-Meier Baseline Survival Curve (Train)", fontsize=13, fontweight="bold", pad=12)
    leg = ax.legend(loc="lower left", facecolor=THEME["fig_bg"], edgecolor=THEME["border"], fontsize=9)
    for text in leg.get_texts():
        text.set_color(THEME["text"])

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)

    return kmf, horizon_summary


# ---------------------------------------------------------------------------
# Baseline 2: Cox Proportional Hazards (`scikit-survival`)
# ---------------------------------------------------------------------------


def tune_cox_ph(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    alphas: list[float],
) -> tuple[Any, float, list[str], list[str], list[dict[str, Any]]]:
    """Grid-search L2 penalty `alpha` on validation C-index (tie-breaker: lower IBS)."""
    from sksurv.linear_model import CoxPHSurvivalAnalysis

    # Drop zero-variance columns in train to avoid singular information matrices
    stds = X_train.std(axis=0, ddof=0)
    active_cols = [c for c in X_train.columns if float(stds[c]) > 1e-12]
    dropped_const = [c for c in X_train.columns if c not in active_cols]
    if not active_cols:
        raise ValueError("All feature columns have zero variance on training split!")

    X_tr_mat = X_train[active_cols].to_numpy(dtype=float)
    X_va_mat = X_val[active_cols].to_numpy(dtype=float)

    search_log: list[dict[str, Any]] = []
    best_model: Any = None
    best_alpha: Optional[float] = None
    best_key: tuple[float, float] = (-1.0, -float("inf"))

    for alpha in alphas:
        try:
            model = CoxPHSurvivalAnalysis(alpha=alpha, ties="breslow", n_iter=200)
            model.fit(X_tr_mat, y_train)
            va_funcs = model.predict_survival_function(X_va_mat)
            va_surv = eval_step_functions_at_times(va_funcs, HORIZONS)
            va_risk = model.predict(X_va_mat)
            metrics = compute_survival_metrics(
                y_train=y_train,
                y_eval=y_val,
                surv_probs=va_surv,
                risk_scores=va_risk,
                surv_funcs=va_funcs,
                model_name="Cox PH",
                split_name="val",
            )
            c_idx = metrics["c_index"] if metrics["c_index"] is not None else -1.0
            ibs = metrics["ibs_12_72"] if metrics["ibs_12_72"] is not None else float("inf")
            search_log.append(
                {
                    "alpha": alpha,
                    "val_c_index": metrics["c_index"],
                    "val_c_index_ipcw": metrics["c_index_ipcw"],
                    "val_ibs": metrics["ibs_12_72"],
                    "val_mean_auc": metrics["mean_auc"],
                    "status": "ok",
                }
            )
            key = (c_idx, -ibs)
            if key > best_key:
                best_key = key
                best_model = model
                best_alpha = alpha
        except Exception as exc:
            search_log.append(
                {
                    "alpha": alpha,
                    "val_c_index": None,
                    "val_c_index_ipcw": None,
                    "val_ibs": None,
                    "val_mean_auc": None,
                    "status": f"failed: {exc}",
                }
            )

    if best_model is None or best_alpha is None:
        raise RuntimeError("All Cox PH grid-search candidates failed to converge.")

    return best_model, best_alpha, active_cols, dropped_const, search_log


def plot_cox_hazard_ratios(
    model: Any,
    feature_names: list[str],
    out_path: Path = COX_HR_PLOT_PATH,
    top_n: int = 15,
) -> pd.DataFrame:
    """Plot top N features by |coef| as hazard ratios exp(coef) on a dark-slate chart."""
    coefs = np.asarray(model.coef_, dtype=float)
    hr_df = pd.DataFrame(
        {
            "feature": [clean_feature_name(c) for c in feature_names],
            "coef": coefs,
            "hazard_ratio": np.exp(np.clip(coefs, -20.0, 20.0)),
            "abs_coef": np.abs(coefs),
        }
    )
    top_df = hr_df.sort_values("abs_coef", ascending=False).head(top_n).sort_values("hazard_ratio", ascending=True)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.2, max(5.2, 0.36 * len(top_df) + 1.8)))
    apply_dark_slate_style(fig, ax)

    colors = [THEME["event"] if hr >= 1.0 else THEME["censored"] for hr in top_df["hazard_ratio"]]
    bars = ax.barh(top_df["feature"], top_df["hazard_ratio"], color=colors, edgecolor="#0f172a", linewidth=0.6, alpha=0.92)
    ax.axvline(1.0, color=THEME["highlight"], linestyle="--", linewidth=1.3, label="Neutral Hazard (HR = 1.0)")

    x_max = max(float(top_df["hazard_ratio"].max()) * 1.18, 1.4)
    ax.set_xlim(0.0, x_max)
    for bar, (_, row) in zip(bars, top_df.iterrows()):
        ax.text(
            bar.get_width() + x_max * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"HR={row['hazard_ratio']:.2f}",
            va="center", fontsize=8.2, color=THEME["text"],
        )

    ax.set_xlabel("Hazard Ratio exp(coef)  [>1: Faster Threat | <1: Delayed Threat]", fontsize=10)
    ax.set_title(
        f"PyroHorizon — Cox PH Top {len(top_df)} Feature Hazard Ratios (L2 alpha={model.alpha})",
        fontsize=12.5, fontweight="bold", pad=12,
    )
    leg = ax.legend(loc="lower right", facecolor=THEME["fig_bg"], edgecolor=THEME["border"], fontsize=8.5)
    for t in leg.get_texts():
        t.set_color(THEME["text"])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)
    return top_df.sort_values("abs_coef", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------


def build_phase3_report(
    km_horizons: list[dict[str, float]],
    cox_alpha: float,
    cox_search_log: list[dict[str, Any]],
    dropped_const_cols: list[str],
    top_hr_df: pd.DataFrame,
    metric_records: list[dict[str, Any]],
    preprocessor_loaded: bool,
) -> str:
    lines: list[str] = []
    lines.append("=" * 84)
    lines.append("PyroHorizon — Phase 3: Baseline Survival Models Report (KM & Cox PH)")
    lines.append("=" * 84)
    lines.append(f"Generated at           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Preprocessor loaded    : {preprocessor_loaded} ({PREPROCESSOR_PATH.name})")
    lines.append(f"Target horizons (h)    : {HORIZONS}")
    lines.append("")

    lines.append("-" * 84)
    lines.append("1. BASELINE 1 — KAPLAN-MEIER POPULATION THREAT PROBABILITIES (TRAIN FIT)")
    lines.append("-" * 84)
    lines.append(f"  {'Horizon':>8s} | {'S(t)':>8s} | {'F(t)=1-S(t)':>12s} | {'95% CI Low':>10s} | {'95% CI High':>11s}")
    lines.append("  " + "-" * 60)
    for row in km_horizons:
        lines.append(
            f"  {int(row['horizon_h']):>7d}h | {row['survival_prob']:>8.4f} | "
            f"{row['threat_prob']:>12.4f} | {row['threat_ci_low']:>10.4f} | {row['threat_ci_high']:>11.4f}"
        )
    lines.append("")

    lines.append("-" * 84)
    lines.append("2. BASELINE 2 — COX PROPORTIONAL HAZARDS L2 ALPHA GRID SEARCH (VAL SPLIT)")
    lines.append("-" * 84)
    lines.append(f"  {'Alpha':>8s} | {'Val C-idx':>9s} | {'Val IPCW-C':>10s} | {'Val IBS':>8s} | {'Val mAUC':>8s} | Status")
    lines.append("  " + "-" * 72)
    for row in cox_search_log:
        c = f"{row['val_c_index']:.4f}" if row["val_c_index"] is not None else "n/a"
        ci = f"{row['val_c_index_ipcw']:.4f}" if row["val_c_index_ipcw"] is not None else "n/a"
        ib = f"{row['val_ibs']:.4f}" if row["val_ibs"] is not None else "n/a"
        ma = f"{row['val_mean_auc']:.4f}" if row["val_mean_auc"] is not None else "n/a"
        marker = " <-- BEST" if row["alpha"] == cox_alpha and row["status"] == "ok" else ""
        lines.append(f"  {row['alpha']:>8.3g} | {c:>9s} | {ci:>10s} | {ib:>8s} | {ma:>8s} | {row['status']}{marker}")
    if dropped_const_cols:
        lines.append(f"  Dropped zero-variance train cols ({len(dropped_const_cols)}): {dropped_const_cols}")
    lines.append("")

    lines.append("-" * 84)
    lines.append("3. SIDE-BY-SIDE VALIDATION & TEST METRICS TABLE")
    lines.append("-" * 84)
    lines.append(format_metrics_table(metric_records))
    lines.append("")

    # Time-dependent AUC breakdown
    lines.append("  Time-Dependent ROC-AUC by Horizon:")
    for r in metric_records:
        a = r.get("auc", {})
        parts = [f"{lbl}={a[lbl]:.4f}" if a.get(lbl) is not None else f"{lbl}=n/a" for lbl in HORIZON_LABELS]
        lines.append(f"    {r['model_name']:<16s} [{r['split']:<4s}]: " + " | ".join(parts))
    lines.append("")

    lines.append("-" * 84)
    lines.append("4. TOP 15 COX PH HAZARD RATIOS (exp(coef))")
    lines.append("-" * 84)
    for _, row in top_hr_df.iterrows():
        direction = "Risk +" if row["hazard_ratio"] >= 1.0 else "Protect"
        lines.append(
            f"  {row['feature']:<36s} | coef={row['coef']:>+8.4f} | HR={row['hazard_ratio']:>7.3f} [{direction}]"
        )
    lines.append("")

    lines.append("-" * 84)
    lines.append("5. SAVED ARTIFACTS")
    lines.append("-" * 84)
    lines.append(f"  - models/{COX_MODEL_PATH.name}")
    lines.append(f"  - outputs/figures/{KM_PLOT_PATH.name}")
    lines.append(f"  - outputs/figures/{COX_HR_PLOT_PATH.name}")
    lines.append("  - outputs/figures/baseline_calibration_kaplan_meier.png")
    lines.append("  - outputs/figures/baseline_calibration_cox_ph.png")
    lines.append(f"  - outputs/reports/{METRICS_LOG_JSON.name}")
    lines.append(f"  - outputs/reports/{METRICS_LOG_CSV.name}")
    lines.append("=" * 84)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyroHorizon Phase 3: Train KM & Cox PH survival baselines.")
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=DEFAULT_ALPHAS,
        help="L2 regularization grid for CoxPHSurvivalAnalysis.",
    )
    return parser.parse_args()


def _check_dependencies() -> bool:
    missing = []
    for pkg in ("lifelines", "sksurv"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append("scikit-survival" if pkg == "sksurv" else pkg)
    if missing:
        print(
            "[PyroHorizon Phase 3] Missing required package(s): "
            + ", ".join(missing)
            + "\nInstall them via: pip install "
            + " ".join(missing)
        )
        return False
    return True


def main() -> int:
    args = parse_args()

    # Check data availability first so missing-data notice is always clean
    if not (
        _find_split_file(DATA_PROCESSED_DIR, "train")
        and _find_split_file(DATA_PROCESSED_DIR, "val")
        and _find_split_file(DATA_PROCESSED_DIR, "test")
    ):
        print_missing_processed_data_notice()
        return 0

    if not _check_dependencies():
        return 1

    train_df, val_df, test_df, preprocessor = load_splits_and_preprocessor()
    feature_cols = extract_feature_columns(train_df)
    if not feature_cols:
        raise ValueError("No numeric feature columns found in processed splits!")

    y_train = make_survival_struct(train_df["event"], train_df["duration"])
    y_val = make_survival_struct(val_df["event"], val_df["duration"])
    y_test = make_survival_struct(test_df["event"], test_df["duration"])

    print(
        f"[PyroHorizon Phase 3] Loaded splits: train={len(train_df):,}, val={len(val_df):,}, "
        f"test={len(test_df):,} | features={len(feature_cols)}"
    )

    # 1. Baseline 1: Kaplan-Meier
    kmf, km_horizons = fit_and_plot_kaplan_meier(train_df, KM_PLOT_PATH)
    km_step = _build_km_step_function(kmf)
    km_surv_vec = np.array([row["survival_prob"] for row in km_horizons], dtype=float)

    metric_records: list[dict[str, Any]] = []
    for split_name, split_df, y_split in [("val", val_df, y_val), ("test", test_df, y_test)]:
        km_surv_mat = np.tile(km_surv_vec, (len(split_df), 1))
        km_funcs = [km_step] * len(split_df)
        km_metrics = compute_survival_metrics(
            y_train=y_train,
            y_eval=y_split,
            surv_probs=km_surv_mat,
            risk_scores=np.zeros(len(split_df), dtype=float),
            surv_funcs=km_funcs,
            model_name="Kaplan-Meier",
            split_name=split_name,
        )
        log_metrics(km_metrics)
        metric_records.append(km_metrics)
        if split_name == "test":
            km_calib = compute_calibration_bins(
                split_df["duration"],
                split_df["event"],
                survival_to_threat_probs(km_surv_mat),
            )
            plot_calibration_2x2(km_calib, "Kaplan-Meier", split_name="test", metrics=km_metrics)

    # 2. Baseline 2: Cox Proportional Hazards (L2 alpha grid search on Val)
    best_cox, best_alpha, active_cols, dropped_const, search_log = tune_cox_ph(
        X_train=train_df[feature_cols],
        y_train=y_train,
        X_val=val_df[feature_cols],
        y_val=y_val,
        alphas=args.alphas,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_cox,
            "alpha": best_alpha,
            "feature_cols": active_cols,
            "dropped_constant_cols": dropped_const,
            "horizons": HORIZONS,
        },
        COX_MODEL_PATH,
    )

    for split_name, split_df, y_split in [("val", val_df, y_val), ("test", test_df, y_test)]:
        X_mat = split_df[active_cols].to_numpy(dtype=float)
        cox_funcs = best_cox.predict_survival_function(X_mat)
        cox_surv = eval_step_functions_at_times(cox_funcs, HORIZONS)
        cox_risk = best_cox.predict(X_mat)
        cox_metrics = compute_survival_metrics(
            y_train=y_train,
            y_eval=y_split,
            surv_probs=cox_surv,
            risk_scores=cox_risk,
            surv_funcs=cox_funcs,
            model_name="Cox PH",
            split_name=split_name,
        )
        log_metrics(cox_metrics)
        metric_records.append(cox_metrics)
        if split_name == "test":
            cox_calib = compute_calibration_bins(
                split_df["duration"],
                split_df["event"],
                survival_to_threat_probs(cox_surv),
            )
            plot_calibration_2x2(cox_calib, "Cox PH", split_name="test", metrics=cox_metrics)

    top_hr_df = plot_cox_hazard_ratios(best_cox, active_cols, COX_HR_PLOT_PATH, top_n=15)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_text = build_phase3_report(
        km_horizons=km_horizons,
        cox_alpha=best_alpha,
        cox_search_log=search_log,
        dropped_const_cols=dropped_const,
        top_hr_df=top_hr_df,
        metric_records=metric_records,
        preprocessor_loaded=preprocessor is not None,
    )
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print("\n" + format_metrics_table(metric_records) + "\n")
    print(f"[PyroHorizon Phase 3] Best Cox PH alpha : {best_alpha}")
    print(f"[PyroHorizon Phase 3] Saved model       : models/{COX_MODEL_PATH.name}")
    print(f"[PyroHorizon Phase 3] Metrics log       : outputs/reports/{METRICS_LOG_JSON.name} / {METRICS_LOG_CSV.name}")
    print(f"[PyroHorizon Phase 3] Baseline report   : outputs/reports/{REPORT_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
