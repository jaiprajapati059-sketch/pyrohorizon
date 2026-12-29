"""PyroHorizon — Phase 4: Advanced Survival Modeling & Model Comparison.

Loads processed splits from `data/processed/`, evaluates Phase 3 baselines from
`outputs/reports/metrics_log.json`, and tunes/evaluates three non-linear
survival models using `src/evaluate.py`:
  - Model A: Random Survival Forest (`sksurv.ensemble.RandomSurvivalForest`)
  - Model B: Gradient Boosted Survival Analysis (`sksurv.ensemble.GradientBoostingSurvivalAnalysis`)
  - Model C: XGBoost Accelerated Failure Time (`objective="survival:aft"`)

Saves each model to `models/`, appends all validation & test metrics to
`outputs/reports/metrics_log.{json,csv}`, selects the best model strictly on
validation metrics (lowest IBS + highest IPCW C-index), copies it to
`models/best_model.joblib` with `models/best_model_meta.json`, and generates
comparison figures and `outputs/reports/phase4_model_comparison.txt`.

Usage:
    python src/train_advanced.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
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
    slugify,
    survival_to_threat_probs,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"

RSF_MODEL_PATH = MODELS_DIR / "rsf_model.joblib"
GBSA_MODEL_PATH = MODELS_DIR / "gbsa_model.joblib"
XGB_AFT_MODEL_PATH = MODELS_DIR / "xgb_aft_model.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
BEST_MODEL_META_PATH = MODELS_DIR / "best_model_meta.json"

CMP_CINDEX_IBS_PLOT = FIGURES_DIR / "model_comparison_cindex_ibs.png"
CMP_AUC_PLOT = FIGURES_DIR / "model_comparison_horizon_auc.png"
REPORT_PATH = REPORTS_DIR / "phase4_model_comparison.txt"

NON_FEATURE_NAMES = {"duration", "event"}
DEFAULT_SEED = 42

RSF_GRID = {
    "n_estimators": [100, 200],
    "min_samples_split": [10, 20],
    "min_samples_leaf": [5, 15],
}
GBSA_GRID = {
    "n_estimators": [100, 200],
    "learning_rate": [0.03, 0.1],
    "max_depth": [3, 5],
}
XGB_AFT_GRID = {
    "aft_loss_distribution": ["normal", "logistic"],
    "aft_loss_distribution_scale": [0.5, 1.0, 1.5],
}

MODEL_PALETTE = {
    "Kaplan-Meier": "#94a3b8",
    "Cox PH": "#38bdf8",
    "RSF": "#34d399",
    "GBSA": "#facc15",
    "XGBoost AFT": "#f97316",
}


# ---------------------------------------------------------------------------
# Data Loading & Readiness Checks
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


def print_missing_processed_data_notice() -> None:
    print(
        f"""
========================================================================
PyroHorizon — Phase 4 Advanced Models: Processed Data Not Found
========================================================================
Expected processed splits (train/val/test .parquet or .csv) inside:
    {DATA_PROCESSED_DIR}

Next step:
  1. Place the WiDS Global Datathon 2026 dataset inside data/raw/
  2. Run Phase 1 EDA:               python src/eda.py
  3. Run Phase 2 feature pipeline:  python src/features.py
  4. Run Phase 3 baselines:         python src/train_baselines.py
  5. Re-run Phase 4 advanced suite: python src/train_advanced.py
========================================================================
""".strip("\n")
    )


def _check_dependencies() -> bool:
    missing = []
    for mod, pkg in [("sksurv", "scikit-survival"), ("xgboost", "xgboost")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(
            "[PyroHorizon Phase 4] Missing required package(s): "
            + ", ".join(missing)
            + "\nInstall them via: pip install "
            + " ".join(missing)
        )
        return False
    return True


def extract_feature_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if c in NON_FEATURE_NAMES:
            continue
        if c.lower() in {"id", "fire_id", "incident_id", "event_id", "record_id"}:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def load_existing_metrics_log(path: Path = METRICS_LOG_JSON) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


# ---------------------------------------------------------------------------
# XGBoost AFT Survival Distribution Helpers (Pure NumPy + SciPy)
# ---------------------------------------------------------------------------


def aft_survival_probs(
    mu: np.ndarray,
    times: np.ndarray | list[float],
    distribution: str = "normal",
    scale: float = 1.0,
) -> np.ndarray:
    """Convert XGBoost AFT log-location predictions mu=log(T_hat) to S(t|x).

    Formulation: log(T) = mu(x) + sigma * Z, with sigma = scale > 0.
      - 'normal'  : S(t) = 1 - Phi((log(t) - mu) / sigma)
      - 'logistic': S(t) = sigmoid(-(log(t) - mu) / sigma)
      - 'extreme' : S(t) = exp(-exp((log(t) - mu) / sigma))
    Returns array of shape (n_samples, len(times)), guaranteed monotone non-increasing in t.
    """
    if scale <= 0:
        raise ValueError(f"AFT scale must be > 0, got {scale}")
    mu_arr = np.asarray(mu, dtype=float).reshape(-1, 1)
    t_arr = np.maximum(np.asarray(times, dtype=float).reshape(1, -1), 1e-12)
    z = (np.log(t_arr) - mu_arr) / float(scale)

    dist = distribution.lower()
    if dist == "normal":
        surv = 1.0 - ndtr(z)
    elif dist == "logistic":
        surv = expit(-z)
    elif dist == "extreme":
        z_clip = np.clip(z, -40.0, 20.0)
        surv = np.exp(-np.exp(z_clip))
    else:
        raise ValueError(f"Unsupported aft_loss_distribution: '{distribution}'")

    return np.clip(surv, 0.0, 1.0)


class _AFTStepCurve:
    """Lightweight StepFunction-compatible wrapper around an AFT survival curve."""

    def __init__(self, grid_times: np.ndarray, surv_values: np.ndarray) -> None:
        self.x = grid_times
        self.y = surv_values

    def __call__(self, t: float) -> float:
        idx = int(np.searchsorted(self.x, t, side="right")) - 1
        if idx < 0:
            return 1.0
        return float(self.y[min(idx, len(self.y) - 1)])


def build_aft_step_curves(
    mu: np.ndarray,
    distribution: str,
    scale: float,
    t_max: float = 120.0,
    n_grid: int = 120,
) -> list[_AFTStepCurve]:
    """Create dense AFT survival curve objects for accurate Integrated Brier Score."""
    grid = np.linspace(0.5, max(float(t_max), max(HORIZONS)), n_grid)
    mat = aft_survival_probs(mu, grid, distribution=distribution, scale=scale)
    return [_AFTStepCurve(grid, mat[i]) for i in range(len(mu))]


def _make_aft_dmatrix(X: np.ndarray, duration: np.ndarray, event: np.ndarray):
    import xgboost as xgb

    dur = np.asarray(duration, dtype=float)
    evt = np.asarray(event, dtype=int)
    lower = dur.copy()
    upper = np.where(evt == 1, dur, np.inf)
    dmat = xgb.DMatrix(X)
    dmat.set_float_info("label_lower_bound", lower)
    dmat.set_float_info("label_upper_bound", upper)
    return dmat


# ---------------------------------------------------------------------------
# Model A: Random Survival Forest
# ---------------------------------------------------------------------------


def tune_rsf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    from sksurv.ensemble import RandomSurvivalForest

    best_model: Any = None
    best_params: dict[str, Any] = {}
    best_key: tuple[float, float] = (-1.0, -float("inf"))
    log: list[dict[str, Any]] = []

    combos = list(
        itertools.product(
            RSF_GRID["n_estimators"],
            RSF_GRID["min_samples_split"],
            RSF_GRID["min_samples_leaf"],
        )
    )
    for n_est, min_split, min_leaf in combos:
        params = {
            "n_estimators": n_est,
            "min_samples_split": min_split,
            "min_samples_leaf": min_leaf,
        }
        model = RandomSurvivalForest(
            n_estimators=n_est,
            min_samples_split=min_split,
            min_samples_leaf=min_leaf,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        )
        model.fit(X_train, y_train)
        va_funcs = model.predict_survival_function(X_val)
        va_surv = eval_step_functions_at_times(va_funcs, HORIZONS)
        va_risk = model.predict(X_val)
        metrics = compute_survival_metrics(
            y_train, y_val, va_surv, risk_scores=va_risk, surv_funcs=va_funcs,
            model_name="RSF", split_name="val",
        )
        c_idx = metrics["c_index"] if metrics["c_index"] is not None else -1.0
        ibs = metrics["ibs_12_72"] if metrics["ibs_12_72"] is not None else float("inf")
        log.append({**params, "val_c_index": metrics["c_index"], "val_ipcw_c": metrics["c_index_ipcw"], "val_ibs": metrics["ibs_12_72"]})
        if (c_idx, -ibs) > best_key:
            best_key = (c_idx, -ibs)
            best_model = model
            best_params = params

    return best_model, best_params, log


# ---------------------------------------------------------------------------
# Model B: Gradient Boosted Survival Analysis
# ---------------------------------------------------------------------------


def tune_gbsa(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis

    best_model: Any = None
    best_params: dict[str, Any] = {}
    best_key: tuple[float, float] = (-1.0, -float("inf"))
    log: list[dict[str, Any]] = []

    combos = list(
        itertools.product(
            GBSA_GRID["n_estimators"],
            GBSA_GRID["learning_rate"],
            GBSA_GRID["max_depth"],
        )
    )
    for n_est, lr, depth in combos:
        params = {
            "n_estimators": n_est,
            "learning_rate": lr,
            "max_depth": depth,
            "subsample": 0.8,
        }
        model = GradientBoostingSurvivalAnalysis(
            n_estimators=n_est,
            learning_rate=lr,
            max_depth=depth,
            subsample=0.8,
            random_state=seed,
        )
        model.fit(X_train, y_train)
        va_funcs = model.predict_survival_function(X_val)
        va_surv = eval_step_functions_at_times(va_funcs, HORIZONS)
        va_risk = model.predict(X_val)
        metrics = compute_survival_metrics(
            y_train, y_val, va_surv, risk_scores=va_risk, surv_funcs=va_funcs,
            model_name="GBSA", split_name="val",
        )
        c_idx = metrics["c_index"] if metrics["c_index"] is not None else -1.0
        ibs = metrics["ibs_12_72"] if metrics["ibs_12_72"] is not None else float("inf")
        log.append({**params, "val_c_index": metrics["c_index"], "val_ipcw_c": metrics["c_index_ipcw"], "val_ibs": metrics["ibs_12_72"]})
        if (c_idx, -ibs) > best_key:
            best_key = (c_idx, -ibs)
            best_model = model
            best_params = params

    return best_model, best_params, log


# ---------------------------------------------------------------------------
# Model C: XGBoost Accelerated Failure Time (survival:aft)
# ---------------------------------------------------------------------------


def tune_xgb_aft(
    X_train: np.ndarray,
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_val: np.ndarray,
    val_df: pd.DataFrame,
    y_val: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    import xgboost as xgb

    dtrain = _make_aft_dmatrix(X_train, train_df["duration"], train_df["event"])
    dval = _make_aft_dmatrix(X_val, val_df["duration"], val_df["event"])
    t_max = float(max(train_df["duration"].max(), val_df["duration"].max(), max(HORIZONS)))

    best_model: Any = None
    best_params: dict[str, Any] = {}
    best_key: tuple[float, float] = (-1.0, -float("inf"))
    log: list[dict[str, Any]] = []

    combos = list(
        itertools.product(
            XGB_AFT_GRID["aft_loss_distribution"],
            XGB_AFT_GRID["aft_loss_distribution_scale"],
        )
    )
    for dist, scale in combos:
        xgb_params = {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "tree_method": "hist",
            "aft_loss_distribution": dist,
            "aft_loss_distribution_scale": scale,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "reg_lambda": 2.0,
            "seed": seed,
        }
        bst = xgb.train(
            params=xgb_params,
            dtrain=dtrain,
            num_boost_round=800,
            evals=[(dtrain, "train"), (dval, "val")],
            early_stopping_rounds=40,
            verbose_eval=False,
        )
        best_iter = int(getattr(bst, "best_iteration", bst.num_boosted_rounds() - 1))
        va_mu = bst.predict(dval, output_margin=True, iteration_range=(0, best_iter + 1))
        va_surv = aft_survival_probs(va_mu, HORIZONS, distribution=dist, scale=scale)
        va_curves = build_aft_step_curves(va_mu, dist, scale, t_max=t_max)
        # Higher mu => longer survival time => LOWER risk score!
        metrics = compute_survival_metrics(
            y_train, y_val, va_surv, risk_scores=-va_mu, surv_funcs=va_curves,
            model_name="XGBoost AFT", split_name="val",
        )
        c_idx = metrics["c_index"] if metrics["c_index"] is not None else -1.0
        ibs = metrics["ibs_12_72"] if metrics["ibs_12_72"] is not None else float("inf")
        params_out = {
            "aft_loss_distribution": dist,
            "aft_loss_distribution_scale": scale,
            "best_iteration": best_iter,
        }
        log.append({
            **params_out,
            "val_c_index": metrics["c_index"],
            "val_ipcw_c": metrics["c_index_ipcw"],
            "val_ibs": metrics["ibs_12_72"],
        })
        # Balance IBS (calibration) and C-index (ranking)
        if (c_idx, -ibs) > best_key:
            best_key = (c_idx, -ibs)
            best_model = bst
            best_params = params_out

    return best_model, best_params, log


# ---------------------------------------------------------------------------
# Best Model Selection (STRICTLY on Validation Split)
# ---------------------------------------------------------------------------


def select_best_model(all_records: list[dict[str, Any]], candidate_names: list[str]) -> tuple[str, dict[str, Any]]:
    """Select best candidate strictly by validation lowest IBS + highest IPCW C-index."""
    val_map = {
        r["model_name"]: r
        for r in all_records
        if r.get("split") == "val" and r.get("model_name") in candidate_names
    }
    if not val_map:
        raise ValueError("No validation records found for candidate model selection.")

    names = list(val_map.keys())
    ibs_vals = [val_map[n].get("ibs_12_72") if val_map[n].get("ibs_12_72") is not None else float("inf") for n in names]
    ipcw_vals = [val_map[n].get("c_index_ipcw") if val_map[n].get("c_index_ipcw") is not None else -1.0 for n in names]

    ibs_ranks = pd.Series(ibs_vals, index=names).rank(ascending=True, method="average")
    ipcw_ranks = pd.Series(ipcw_vals, index=names).rank(ascending=False, method="average")
    combined_rank = (ibs_ranks + ipcw_ranks) / 2.0

    def tie_key(name: str) -> tuple[float, float, float]:
        r = val_map[name]
        ibs = r.get("ibs_12_72") if r.get("ibs_12_72") is not None else float("inf")
        c_idx = r.get("c_index") if r.get("c_index") is not None else -1.0
        return (float(combined_rank[name]), float(ibs), -float(c_idx))

    winner = min(names, key=tie_key)
    rationale = {
        "rule": "Lowest average rank of (val IBS ascending, val IPCW C-index descending); tie-break lowest val IBS then highest val C-index.",
        "val_ibs": val_map[winner].get("ibs_12_72"),
        "val_c_index_ipcw": val_map[winner].get("c_index_ipcw"),
        "val_c_index": val_map[winner].get("c_index"),
        "val_mean_auc": val_map[winner].get("mean_auc"),
    }
    return winner, rationale


# ---------------------------------------------------------------------------
# Dark-Slate Comparison Figures
# ---------------------------------------------------------------------------


def _ordered_test_records(all_records: list[dict[str, Any]], split_name: str = "test") -> list[dict[str, Any]]:
    order = ["Kaplan-Meier", "Cox PH", "RSF", "GBSA", "XGBoost AFT"]
    by_name = {r["model_name"]: r for r in all_records if r.get("split") == split_name}
    ordered = [by_name[n] for n in order if n in by_name]
    for name, rec in by_name.items():
        if name not in order:
            ordered.append(rec)
    return ordered


def plot_cindex_ibs_comparison(all_records: list[dict[str, Any]], out_path: Path = CMP_CINDEX_IBS_PLOT) -> Path:
    """Side-by-side dark-slate bar chart comparing models on Test C-index & IBS."""
    records = [r for r in _ordered_test_records(all_records, "test") if r["model_name"] != "Kaplan-Meier"]
    if not records:
        records = _ordered_test_records(all_records, "test")

    names = [r["model_name"] for r in records]
    c_harrell = [r.get("c_index") or 0.0 for r in records]
    c_ipcw = [r.get("c_index_ipcw") or 0.0 for r in records]
    ibs_vals = [r.get("ibs_12_72") or 0.0 for r in records]
    colors = [MODEL_PALETTE.get(n, THEME["censored"]) for n in names]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.4))
    fig.patch.set_facecolor(THEME["fig_bg"])
    fig.suptitle("PyroHorizon — Model Comparison on TEST Split (Higher C-index / Lower IBS)", fontsize=13.5, fontweight="bold", color=THEME["text"], y=0.98)

    # Left: C-index (Harrell vs IPCW)
    apply_dark_slate_style(fig, ax1)
    x = np.arange(len(names))
    w = 0.36
    b1 = ax1.bar(x - w / 2, c_harrell, width=w, color=THEME["event"], edgecolor="#0f172a", label="Harrell's C-index")
    b2 = ax1.bar(x + w / 2, c_ipcw, width=w, color=THEME["censored"], edgecolor="#0f172a", label="IPCW C-index")
    ax1.axhline(0.5, color=THEME["muted"], linestyle="--", linewidth=1.0, label="Random (0.50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha="right")
    ax1.set_ylim(0.0, min(1.05, max(max(c_harrell + c_ipcw, default=0.8) + 0.12, 0.75)))
    ax1.set_ylabel("Concordance Index (higher is better)", fontsize=9.5)
    ax1.set_title("Discrimination: C-index", fontsize=11, fontweight="bold", pad=8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, color=THEME["text"])
    leg1 = ax1.legend(loc="lower right", fontsize=8, facecolor=THEME["fig_bg"], edgecolor=THEME["border"])
    for t in leg1.get_texts():
        t.set_color(THEME["text"])

    # Right: Integrated Brier Score
    apply_dark_slate_style(fig, ax2)
    x2 = np.arange(len(names))
    b3 = ax2.bar(x2, ibs_vals, color=colors, edgecolor="#0f172a", width=0.55, alpha=0.92)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(names, rotation=15, ha="right")
    ax2.set_ylim(0.0, max(max(ibs_vals, default=0.25) * 1.28, 0.15))
    ax2.set_ylabel("Integrated Brier Score [12–72h] (lower is better)", fontsize=9.5)
    ax2.set_title("Calibration & Accuracy: IBS", fontsize=11, fontweight="bold", pad=8)
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=THEME["text"])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)
    return out_path


def plot_horizon_auc_comparison(all_records: list[dict[str, Any]], out_path: Path = CMP_AUC_PLOT) -> Path:
    """Line plot comparing Time-Dependent ROC-AUC across 12h, 24h, 48h, and 72h."""
    records = _ordered_test_records(all_records, "test")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    apply_dark_slate_style(fig, ax)

    for rec in records:
        name = rec["model_name"]
        auc_map = rec.get("auc", {})
        ys = [auc_map.get(lbl) for lbl in HORIZON_LABELS]
        xs_plot = [h for h, y in zip(HORIZONS, ys) if y is not None]
        ys_plot = [y for y in ys if y is not None]
        if not ys_plot:
            continue
        color = MODEL_PALETTE.get(name, THEME["text"])
        ls = "--" if name == "Kaplan-Meier" else "-"
        ax.plot(xs_plot, ys_plot, marker="o", linewidth=2.2, markersize=7, linestyle=ls, color=color, label=name)

    ax.axhline(0.5, color=THEME["muted"], linestyle=":", linewidth=1.1, label="Random (0.50)")
    ax.set_xticks(HORIZONS)
    ax.set_xticklabels(HORIZON_LABELS)
    ax.set_ylim(0.35, 1.02)
    ax.set_xlabel("Forecast Horizon (Hours Post-Ignition)", fontsize=10)
    ax.set_ylabel("Time-Dependent ROC-AUC", fontsize=10)
    ax.set_title("PyroHorizon — Time-Dependent ROC-AUC Across Horizons (TEST Split)", fontsize=13, fontweight="bold", pad=12)
    leg = ax.legend(loc="lower left", facecolor=THEME["fig_bg"], edgecolor=THEME["border"], fontsize=9)
    for t in leg.get_texts():
        t.set_color(THEME["text"])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------


def build_phase4_report(
    all_records: list[dict[str, Any]],
    winner_name: str,
    winner_rationale: dict[str, Any],
    tuning_logs: dict[str, list[dict[str, Any]]],
    best_params: dict[str, dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("=" * 98)
    lines.append("PyroHorizon — Phase 4: Advanced Survival Modeling & Leaderboard Report")
    lines.append("=" * 98)
    lines.append(f"Generated at  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Winner model  : {winner_name}")
    lines.append(f"Selection rule: {winner_rationale['rule']}")
    lines.append(
        f"Winner (VAL)  : IBS={winner_rationale['val_ibs']} | "
        f"IPCW C-idx={winner_rationale['val_c_index_ipcw']} | "
        f"C-idx={winner_rationale['val_c_index']} | "
        f"mAUC={winner_rationale['val_mean_auc']}"
    )
    lines.append("")

    # Test leaderboard then Val leaderboard
    for split_label in ("test", "val"):
        split_recs = _ordered_test_records(all_records, split_label)
        if not split_recs:
            continue
        lines.append("-" * 98)
        lines.append(f"LEADERBOARD — {split_label.upper()} SPLIT")
        lines.append("-" * 98)
        lines.append(format_metrics_table(split_recs))
        lines.append("")
        lines.append(f"  Time-Dependent ROC-AUC ({split_label.upper()}):")
        for r in split_recs:
            a = r.get("auc", {})
            parts = [f"{lbl}={a[lbl]:.4f}" if a.get(lbl) is not None else f"{lbl}=n/a" for lbl in HORIZON_LABELS]
            lines.append(f"    {r['model_name']:<16s}: " + " | ".join(parts))
        lines.append("")

    # Tuning summary
    lines.append("-" * 98)
    lines.append("VALIDATION TUNING SUMMARIES")
    lines.append("-" * 98)
    for model_name, rows in tuning_logs.items():
        lines.append(f"\n[{model_name}] Best params: {best_params[model_name]}")
        for row in rows:
            lines.append("  " + " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    lines.append("")

    lines.append("-" * 98)
    lines.append("SAVED ARTIFACTS")
    lines.append("-" * 98)
    lines.append(f"  - models/{RSF_MODEL_PATH.name}")
    lines.append(f"  - models/{GBSA_MODEL_PATH.name}")
    lines.append(f"  - models/{XGB_AFT_MODEL_PATH.name}")
    lines.append(f"  - models/{BEST_MODEL_PATH.name}")
    lines.append(f"  - models/{BEST_MODEL_META_PATH.name}")
    lines.append(f"  - outputs/figures/{CMP_CINDEX_IBS_PLOT.name}")
    lines.append(f"  - outputs/figures/{CMP_AUC_PLOT.name}")
    lines.append(f"  - outputs/reports/{METRICS_LOG_JSON.name} / {METRICS_LOG_CSV.name}")
    lines.append("=" * 98)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyroHorizon Phase 4: Train RSF, GBSA & XGBoost AFT.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    train_p = _find_split_file(DATA_PROCESSED_DIR, "train")
    val_p = _find_split_file(DATA_PROCESSED_DIR, "val")
    test_p = _find_split_file(DATA_PROCESSED_DIR, "test")
    if not (train_p and val_p and test_p):
        print_missing_processed_data_notice()
        return 0

    if not _check_dependencies():
        return 1

    train_df = _read_table(train_p)
    val_df = _read_table(val_p)
    test_df = _read_table(test_p)
    _ = joblib.load(PREPROCESSOR_PATH) if PREPROCESSOR_PATH.exists() else None

    feature_cols = extract_feature_columns(train_df)
    X_train = train_df[feature_cols].to_numpy(dtype=float)
    X_val = val_df[feature_cols].to_numpy(dtype=float)
    X_test = test_df[feature_cols].to_numpy(dtype=float)

    y_train = make_survival_struct(train_df["event"], train_df["duration"])
    y_val = make_survival_struct(val_df["event"], val_df["duration"])
    y_test = make_survival_struct(test_df["event"], test_df["duration"])

    print(
        f"[PyroHorizon Phase 4] Loaded train={len(train_df):,}, val={len(val_df):,}, "
        f"test={len(test_df):,} | features={len(feature_cols)}"
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tuning_logs: dict[str, list[dict[str, Any]]] = {}
    best_params_map: dict[str, dict[str, Any]] = {}
    saved_bundles: dict[str, Path] = {}

    # ------------------------------------------------------------------
    # Model A: Random Survival Forest
    # ------------------------------------------------------------------
    print("[PyroHorizon Phase 4] Tuning Model A: Random Survival Forest...")
    rsf_model, rsf_params, rsf_log = tune_rsf(X_train, y_train, X_val, y_val, seed=args.seed)
    tuning_logs["RSF"] = rsf_log
    best_params_map["RSF"] = rsf_params
    joblib.dump(
        {"model": rsf_model, "model_type": "rsf", "params": rsf_params, "feature_cols": feature_cols, "horizons": HORIZONS},
        RSF_MODEL_PATH,
    )
    saved_bundles["RSF"] = RSF_MODEL_PATH

    for split_name, df_s, X_s, y_s in [("val", val_df, X_val, y_val), ("test", test_df, X_test, y_test)]:
        funcs = rsf_model.predict_survival_function(X_s)
        surv = eval_step_functions_at_times(funcs, HORIZONS)
        risk = rsf_model.predict(X_s)
        m = compute_survival_metrics(y_train, y_s, surv, risk_scores=risk, surv_funcs=funcs, model_name="RSF", split_name=split_name)
        log_metrics(m)
        if split_name == "test":
            calib = compute_calibration_bins(df_s["duration"], df_s["event"], survival_to_threat_probs(surv))
            plot_calibration_2x2(calib, "RSF", "test", metrics=m, out_path=FIGURES_DIR / f"calibration_{slugify('RSF')}.png")

    # ------------------------------------------------------------------
    # Model B: Gradient Boosted Survival Analysis
    # ------------------------------------------------------------------
    print("[PyroHorizon Phase 4] Tuning Model B: Gradient Boosted Survival Analysis...")
    gbsa_model, gbsa_params, gbsa_log = tune_gbsa(X_train, y_train, X_val, y_val, seed=args.seed)
    tuning_logs["GBSA"] = gbsa_log
    best_params_map["GBSA"] = gbsa_params
    joblib.dump(
        {"model": gbsa_model, "model_type": "gbsa", "params": gbsa_params, "feature_cols": feature_cols, "horizons": HORIZONS},
        GBSA_MODEL_PATH,
    )
    saved_bundles["GBSA"] = GBSA_MODEL_PATH

    for split_name, df_s, X_s, y_s in [("val", val_df, X_val, y_val), ("test", test_df, X_test, y_test)]:
        funcs = gbsa_model.predict_survival_function(X_s)
        surv = eval_step_functions_at_times(funcs, HORIZONS)
        risk = gbsa_model.predict(X_s)
        m = compute_survival_metrics(y_train, y_s, surv, risk_scores=risk, surv_funcs=funcs, model_name="GBSA", split_name=split_name)
        log_metrics(m)
        if split_name == "test":
            calib = compute_calibration_bins(df_s["duration"], df_s["event"], survival_to_threat_probs(surv))
            plot_calibration_2x2(calib, "GBSA", "test", metrics=m, out_path=FIGURES_DIR / f"calibration_{slugify('GBSA')}.png")

    # ------------------------------------------------------------------
    # Model C: XGBoost Accelerated Failure Time
    # ------------------------------------------------------------------
    print("[PyroHorizon Phase 4] Tuning Model C: XGBoost AFT (survival:aft)...")
    xgb_model, xgb_params, xgb_log = tune_xgb_aft(X_train, train_df, y_train, X_val, val_df, y_val, seed=args.seed)
    tuning_logs["XGBoost AFT"] = xgb_log
    best_params_map["XGBoost AFT"] = xgb_params
    joblib.dump(
        {"model": xgb_model, "model_type": "xgb_aft", "params": xgb_params, "feature_cols": feature_cols, "horizons": HORIZONS},
        XGB_AFT_MODEL_PATH,
    )
    saved_bundles["XGBoost AFT"] = XGB_AFT_MODEL_PATH

    t_max = float(max(train_df["duration"].max(), val_df["duration"].max(), test_df["duration"].max(), max(HORIZONS)))
    dist = xgb_params["aft_loss_distribution"]
    scale = xgb_params["aft_loss_distribution_scale"]
    best_iter = xgb_params["best_iteration"]

    for split_name, df_s, X_s, y_s in [("val", val_df, X_val, y_val), ("test", test_df, X_test, y_test)]:
        dmat = _make_aft_dmatrix(X_s, df_s["duration"], df_s["event"])
        mu = xgb_model.predict(dmat, output_margin=True, iteration_range=(0, best_iter + 1))
        surv = aft_survival_probs(mu, HORIZONS, distribution=dist, scale=scale)
        curves = build_aft_step_curves(mu, dist, scale, t_max=t_max)
        m = compute_survival_metrics(
            y_train, y_s, surv, risk_scores=-mu, surv_funcs=curves,
            model_name="XGBoost AFT", split_name=split_name,
        )
        log_metrics(m)
        if split_name == "test":
            calib = compute_calibration_bins(df_s["duration"], df_s["event"], survival_to_threat_probs(surv))
            plot_calibration_2x2(
                calib, "XGBoost AFT", "test", metrics=m,
                out_path=FIGURES_DIR / f"calibration_{slugify('XGBoost AFT')}.png",
            )

    # ------------------------------------------------------------------
    # Leaderboard, Winner Selection & Comparison Plots
    # ------------------------------------------------------------------
    all_records = load_existing_metrics_log(METRICS_LOG_JSON)

    # Include Cox PH from Phase 3 in winner selection if present
    cox_path = MODELS_DIR / "cox_ph_baseline.joblib"
    if cox_path.exists():
        saved_bundles["Cox PH"] = cox_path
    candidates = [n for n in ("Cox PH", "RSF", "GBSA", "XGBoost AFT") if n in saved_bundles]

    winner_name, rationale = select_best_model(all_records, candidate_names=candidates)
    shutil.copy2(saved_bundles[winner_name], BEST_MODEL_PATH)

    winner_test_rec = next((r for r in all_records if r["model_name"] == winner_name and r["split"] == "test"), None)
    winner_val_rec = next((r for r in all_records if r["model_name"] == winner_name and r["split"] == "val"), None)
    model_type_map = {"Cox PH": "cox_ph", "RSF": "rsf", "GBSA": "gbsa", "XGBoost AFT": "xgb_aft"}
    meta = {
        "winner_name": winner_name,
        "model_type": model_type_map.get(winner_name, slugify(winner_name)),
        "source_model_path": str(saved_bundles[winner_name].relative_to(PROJECT_ROOT)),
        "best_model_path": str(BEST_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "horizons_hours": HORIZONS,
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "best_params": best_params_map.get(winner_name, {}),
        "selection_rationale": rationale,
        "val_metrics": winner_val_rec,
        "test_metrics": winner_test_rec,
        "selected_at": datetime.now().isoformat(timespec="seconds"),
    }
    BEST_MODEL_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    plot_cindex_ibs_comparison(all_records, CMP_CINDEX_IBS_PLOT)
    plot_horizon_auc_comparison(all_records, CMP_AUC_PLOT)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_text = build_phase4_report(all_records, winner_name, rationale, tuning_logs, best_params_map)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    test_board = _ordered_test_records(all_records, "test")
    print("\n=== TEST SPLIT LEADERBOARD ===")
    print(format_metrics_table(test_board))
    print(f"\n[PyroHorizon Phase 4] WINNER (by val IBS + IPCW C-idx): {winner_name}")
    print(f"[PyroHorizon Phase 4] Saved best model : models/{BEST_MODEL_PATH.name}")
    print(f"[PyroHorizon Phase 4] Metadata JSON    : models/{BEST_MODEL_META_PATH.name}")
    print(f"[PyroHorizon Phase 4] Comparison report: outputs/reports/{REPORT_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
