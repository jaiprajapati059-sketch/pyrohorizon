"""PyroHorizon — Reusable Survival Evaluation Harness (Phase 3+).

Provides standardized, leak-free evaluation utilities shared across Phase 3
baselines (Kaplan-Meier, Cox PH) and Phase 4 survival models:
  - Survival-to-threat conversion: F(t) = 1 - S(t) with monotonicity audit
  - Harrell's C-index & IPCW C-index (scikit-survival)
  - Horizon Brier scores (12h, 24h, 48h, 72h) & Integrated Brier Score (IBS)
  - Time-dependent ROC-AUC (cumulative_dynamic_auc) + mean AUC
  - Quantile-binned Kaplan-Meier calibration curves (2x2 dark-slate plot)
  - Persistent JSON & CSV metrics log (`outputs/reports/metrics_log.{json,csv}`)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants & Shared Dark-Slate Theme
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
METRICS_LOG_JSON = REPORTS_DIR / "metrics_log.json"
METRICS_LOG_CSV = REPORTS_DIR / "metrics_log.csv"

HORIZONS: list[float] = [12.0, 24.0, 48.0, 72.0]
HORIZON_LABELS: list[str] = ["12h", "24h", "48h", "72h"]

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


# ---------------------------------------------------------------------------
# Core Helpers
# ---------------------------------------------------------------------------


def slugify(name: str) -> str:
    """Convert a display model name into a filesystem-safe lowercase slug."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def apply_dark_slate_style(fig: plt.Figure, ax: plt.Axes) -> None:
    """Apply consistent PyroHorizon dark-slate styling to a figure axis."""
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


def make_survival_struct(event: np.ndarray | pd.Series, duration: np.ndarray | pd.Series) -> np.ndarray:
    """Create scikit-survival structured array with dtype=[('event', bool), ('duration', float)]."""
    evt_arr = np.asarray(event, dtype=bool)
    dur_arr = np.asarray(duration, dtype=float)
    y = np.empty(len(evt_arr), dtype=[("event", bool), ("duration", float)])
    y["event"] = evt_arr
    y["duration"] = dur_arr
    return y


def eval_step_functions_at_times(
    surv_funcs: Iterable[Any],
    times: np.ndarray | list[float],
) -> np.ndarray:
    """Safely evaluate scikit-survival StepFunction objects at arbitrary times."""
    t_arr = np.asarray(times, dtype=float)
    rows: list[np.ndarray] = []
    for fn in surv_funcs:
        x = np.asarray(fn.x, dtype=float)
        y = np.asarray(fn.y, dtype=float)
        vals = np.empty(len(t_arr), dtype=float)
        for j, t in enumerate(t_arr):
            if t < x[0]:
                vals[j] = 1.0
            elif t >= x[-1]:
                vals[j] = float(y[-1])
            else:
                vals[j] = float(fn(t))
        rows.append(vals)
    return np.vstack(rows)


def survival_to_threat_probs(surv_probs: np.ndarray, clip: bool = True) -> np.ndarray:
    """Convert survival probabilities S(t) into cumulative threat probabilities F(t) = 1 - S(t)."""
    threat = 1.0 - np.asarray(surv_probs, dtype=float)
    if clip:
        threat = np.clip(threat, 0.0, 1.0)
    return threat


def check_monotonicity(threat_probs: np.ndarray, atol: float = 1e-6) -> dict[str, Any]:
    """Verify cumulative threat probabilities satisfy F(t_1) <= F(t_2) <= ... <= F(t_k)."""
    arr = np.asarray(threat_probs, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return {"is_monotone": True, "max_violation": 0.0, "n_violating_rows": 0}
    diffs = np.diff(arr, axis=1)
    violations = diffs < -atol
    max_violation = float(np.max(np.maximum(-diffs, 0.0)))
    n_violating = int(np.any(violations, axis=1).sum())
    return {
        "is_monotone": bool(n_violating == 0),
        "max_violation": max_violation,
        "n_violating_rows": n_violating,
    }


def _safe_float(val: Any) -> Optional[float]:
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Survival Metrics Computation (scikit-survival)
# ---------------------------------------------------------------------------


def _require_sksurv_metrics():
    try:
        from sksurv.metrics import (
            brier_score,
            concordance_index_censored,
            concordance_index_ipcw,
            cumulative_dynamic_auc,
            integrated_brier_score,
        )
    except ImportError as exc:
        raise ImportError(
            "`scikit-survival` is required to compute survival metrics. "
            "Install it via: pip install scikit-survival"
        ) from exc
    return (
        brier_score,
        concordance_index_censored,
        concordance_index_ipcw,
        cumulative_dynamic_auc,
        integrated_brier_score,
    )


def compute_survival_metrics(
    y_train: np.ndarray,
    y_eval: np.ndarray,
    surv_probs: np.ndarray,
    risk_scores: Optional[np.ndarray] = None,
    surv_funcs: Optional[Iterable[Any]] = None,
    horizons: list[float] = HORIZONS,
    model_name: str = "model",
    split_name: str = "test",
) -> dict[str, Any]:
    """Compute standardized survival metrics at target horizons on an evaluation split.

    Args:
        y_train:    Structured array (event, duration) for training split (IPCW weights).
        y_eval:     Structured array (event, duration) for validation or test split.
        surv_probs: Array of shape (n_eval, len(horizons)) with S(t) at each horizon.
        risk_scores: Optional 1D array (n_eval,) where higher = higher risk / shorter survival.
        surv_funcs: Optional iterable of StepFunction objects for dense IBS over [min(H), max(H)].
        horizons:   Forecast horizons in hours (default [12, 24, 48, 72]).
        model_name: Identifier stored in metrics log.
        split_name: Split label ('val' or 'test').
    """
    (
        brier_score,
        concordance_index_censored,
        concordance_index_ipcw,
        cumulative_dynamic_auc,
        integrated_brier_score,
    ) = _require_sksurv_metrics()

    h_arr = np.asarray(horizons, dtype=float)
    surv_arr = np.clip(np.asarray(surv_probs, dtype=float), 0.0, 1.0)
    threat_arr = survival_to_threat_probs(surv_arr, clip=True)

    mono = check_monotonicity(threat_arr)
    notes: list[str] = []
    if not mono["is_monotone"]:
        notes.append(
            f"WARNING: Non-monotonic F(t) in {mono['n_violating_rows']} row(s) "
            f"(max drop={mono['max_violation']:.6f})."
        )

    if risk_scores is None:
        scores = threat_arr.mean(axis=1)
    else:
        scores = np.asarray(risk_scores, dtype=float)

    evt_eval = y_eval["event"].astype(bool)
    dur_eval = y_eval["duration"].astype(float)
    max_train_t = float(y_train["duration"].max())
    max_eval_t = float(dur_eval.max())
    min_eval_t = float(dur_eval.min())
    upper_support = min(max_train_t, max_eval_t)

    # 1. Harrell's Concordance Index
    try:
        c_harrell = _safe_float(concordance_index_censored(evt_eval, dur_eval, scores)[0])
    except Exception as exc:
        c_harrell = None
        notes.append(f"Harrell C-index unavailable: {exc}")

    # 2. IPCW Concordance Index (tau <= max(horizons) and strictly < max_train_t)
    tau = float(min(max(h_arr), max_train_t - 1e-6))
    try:
        c_ipcw = _safe_float(concordance_index_ipcw(y_train, y_eval, scores, tau=tau)[0])
        if tau < max(h_arr) - 1e-3:
            notes.append(f"IPCW C-index truncated to tau={tau:.2f}h (train max={max_train_t:.2f}h).")
    except Exception as exc:
        c_ipcw = None
        notes.append(f"IPCW C-index unavailable: {exc}")

    # Valid horizons strictly inside evaluation & train follow-up support
    valid_mask = (h_arr > min_eval_t) & (h_arr < upper_support)
    valid_idx = np.where(valid_mask)[0]
    valid_h = h_arr[valid_idx]

    # 3. Brier Score at each horizon
    brier_by_h: dict[str, Optional[float]] = {f"{int(h)}h": None for h in h_arr}
    if len(valid_h) > 0:
        try:
            times_bs, bs_vals = brier_score(y_train, y_eval, surv_arr[:, valid_idx], valid_h)
            for t_val, b_val in zip(times_bs, bs_vals):
                brier_by_h[f"{int(round(t_val))}h"] = _safe_float(b_val)
        except Exception as exc:
            notes.append(f"Brier score failed: {exc}")
    else:
        notes.append("No target horizons lie strictly inside follow-up support for Brier score.")

    # 4. Integrated Brier Score (IBS) over [12, 72]h (clipped strictly inside support)
    ibs_val: Optional[float] = None
    ibs_lo = max(float(min(h_arr)), min_eval_t + 1e-4)
    ibs_hi = min(float(max(h_arr)), upper_support - 1e-4)
    if ibs_hi > ibs_lo:
        try:
            if surv_funcs is not None:
                ibs_grid = np.linspace(ibs_lo, ibs_hi, 61)
                surv_grid = np.clip(eval_step_functions_at_times(surv_funcs, ibs_grid), 0.0, 1.0)
                ibs_val = _safe_float(integrated_brier_score(y_train, y_eval, surv_grid, ibs_grid))
            elif len(valid_h) >= 2:
                ibs_val = _safe_float(integrated_brier_score(y_train, y_eval, surv_arr[:, valid_idx], valid_h))
                notes.append("IBS approximated on discrete target horizons (no StepFunctions provided).")
        except Exception as exc:
            notes.append(f"IBS failed: {exc}")

    # 5. Time-dependent ROC-AUC (cumulative_dynamic_auc)
    auc_by_h: dict[str, Optional[float]] = {f"{int(h)}h": None for h in h_arr}
    mean_auc: Optional[float] = None
    if len(valid_h) > 0:
        # Use 2D time-varying threat probabilities if non-constant; else 1D scores
        use_2d = bool(np.nanstd(threat_arr[:, valid_idx]) > 1e-12)
        est = threat_arr[:, valid_idx] if use_2d else scores
        try:
            aucs, m_auc = cumulative_dynamic_auc(y_train, y_eval, est, valid_h)
            for h_val, a_val in zip(valid_h, aucs):
                auc_by_h[f"{int(round(h_val))}h"] = _safe_float(a_val)
            mean_auc = _safe_float(m_auc)
        except Exception:
            # Compute per-horizon safely so one sparse horizon doesn't drop all others
            good_aucs = []
            for idx_pos, h_val in zip(valid_idx, valid_h):
                try:
                    a_arr, _ = cumulative_dynamic_auc(y_train, y_eval, threat_arr[:, idx_pos], [h_val])
                    val = _safe_float(a_arr[0])
                    auc_by_h[f"{int(round(h_val))}h"] = val
                    if val is not None:
                        good_aucs.append(val)
                except Exception as inner_exc:
                    notes.append(f"AUC@{int(h_val)}h unavailable: {inner_exc}")
            mean_auc = _safe_float(np.mean(good_aucs)) if good_aucs else None

    result: dict[str, Any] = {
        "model_name": model_name,
        "split": split_name,
        "n_samples": int(len(y_eval)),
        "n_events": int(evt_eval.sum()),
        "censoring_rate": _safe_float(1.0 - evt_eval.mean()),
        "c_index": c_harrell,
        "c_index_ipcw": c_ipcw,
        "ibs_12_72": ibs_val,
        "mean_auc": mean_auc,
        "brier": brier_by_h,
        "auc": auc_by_h,
        "monotonicity": mono,
        "notes": notes,
    }
    return result


# ---------------------------------------------------------------------------
# Calibration Diagnostics (Kaplan-Meier Observed vs. Predicted)
# ---------------------------------------------------------------------------


def _km_observed_risk(durations: np.ndarray, events: np.ndarray, horizon: float) -> tuple[float, Optional[float], Optional[float]]:
    """Estimate observed cumulative threat 1 - S_KM(horizon) with optional 95% CI."""
    if len(durations) == 0:
        return float("nan"), None, None
    try:
        from lifelines import KaplanMeierFitter

        kmf = KaplanMeierFitter()
        kmf.fit(durations=durations, event_observed=events)
        s_val = float(kmf.predict(horizon))
        ci = kmf.confidence_interval_survival_function_
        idx = ci.index.get_indexer([horizon], method="pad")[0]
        if idx < 0:
            return 1.0 - s_val, None, None
        s_lo = float(ci.iloc[idx, 0])
        s_hi = float(ci.iloc[idx, 1])
        return float(np.clip(1.0 - s_val, 0.0, 1.0)), float(np.clip(1.0 - s_hi, 0.0, 1.0)), float(np.clip(1.0 - s_lo, 0.0, 1.0))
    except ImportError:
        # Pure-NumPy product-limit Kaplan-Meier fallback
        order = np.argsort(durations)
        t_s = durations[order]
        e_s = events[order].astype(bool)
        unique_t = np.unique(t_s[(t_s <= horizon) & e_s])
        surv = 1.0
        for ut in unique_t:
            n_at_risk = float(np.sum(t_s >= ut))
            d_i = float(np.sum((t_s == ut) & e_s))
            if n_at_risk > 0:
                surv *= 1.0 - (d_i / n_at_risk)
        return float(np.clip(1.0 - surv, 0.0, 1.0)), None, None


def compute_calibration_bins(
    durations: np.ndarray | pd.Series,
    events: np.ndarray | pd.Series,
    pred_threat_probs: np.ndarray,
    horizons: list[float] = HORIZONS,
    n_bins: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Compute quantile-binned predicted vs. KM-observed threat probabilities."""
    dur = np.asarray(durations, dtype=float)
    evt = np.asarray(events, dtype=int)
    preds = np.asarray(pred_threat_probs, dtype=float)

    output: dict[str, list[dict[str, Any]]] = {}
    for j, h in enumerate(horizons):
        p = preds[:, j]
        label = f"{int(h)}h"
        bins_out: list[dict[str, Any]] = []

        if np.nanstd(p) <= 1e-12:
            # Constant baseline (e.g., Kaplan-Meier population curve): single bin
            obs, lo, hi = _km_observed_risk(dur, evt, h)
            bins_out.append(
                {
                    "bin": 0,
                    "n": int(len(p)),
                    "pred_mean": float(np.nanmean(p)),
                    "obs_km": obs,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
            output[label] = bins_out
            continue

        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(p, quantiles))
        if len(edges) < 2:
            obs, lo, hi = _km_observed_risk(dur, evt, h)
            bins_out.append({"bin": 0, "n": int(len(p)), "pred_mean": float(np.mean(p)), "obs_km": obs, "ci_low": lo, "ci_high": hi})
            output[label] = bins_out
            continue

        bin_ids = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
        for b in range(len(edges) - 1):
            mask = bin_ids == b
            if not mask.any():
                continue
            obs, lo, hi = _km_observed_risk(dur[mask], evt[mask], h)
            bins_out.append(
                {
                    "bin": int(b),
                    "n": int(mask.sum()),
                    "pred_mean": float(np.mean(p[mask])),
                    "obs_km": obs,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
        output[label] = bins_out
    return output


def plot_calibration_2x2(
    calib_data: dict[str, list[dict[str, Any]]],
    model_name: str,
    split_name: str = "test",
    metrics: Optional[dict[str, Any]] = None,
    out_path: Optional[Path] = None,
) -> Path:
    """Save a 2x2 dark-slate calibration plot across 12h, 24h, 48h, and 72h."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if out_path is None:
        out_path = FIGURES_DIR / f"baseline_calibration_{slugify(model_name)}.png"

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8))
    fig.patch.set_facecolor(THEME["fig_bg"])
    fig.suptitle(
        f"PyroHorizon — Calibration ({model_name} | {split_name.upper()} Split)",
        fontsize=14, fontweight="bold", color=THEME["text"], y=0.98,
    )

    for ax, label in zip(axes.flat, HORIZON_LABELS):
        apply_dark_slate_style(fig, ax)
        ax.plot([0, 1], [0, 1], linestyle="--", color=THEME["muted"], linewidth=1.2, label="Perfect Calibration")

        bins = calib_data.get(label, [])
        if bins:
            xs = np.array([b["pred_mean"] for b in bins], dtype=float)
            ys = np.array([b["obs_km"] for b in bins], dtype=float)
            ns = np.array([b["n"] for b in bins], dtype=float)
            lo = np.array([b["ci_low"] if b["ci_low"] is not None else b["obs_km"] for b in bins], dtype=float)
            hi = np.array([b["ci_high"] if b["ci_high"] is not None else b["obs_km"] for b in bins], dtype=float)
            yerr = np.vstack([np.maximum(ys - lo, 0.0), np.maximum(hi - ys, 0.0)])

            ax.errorbar(
                xs, ys, yerr=yerr, fmt="o-", color=THEME["event"], ecolor=THEME["censored"],
                elinewidth=1.2, capsize=3, markersize=6, linewidth=1.6, label="Observed (KM) vs. Pred",
            )
            for x, y, n in zip(xs, ys, ns):
                ax.annotate(f"n={int(n)}", (x, y), textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=7.5, color=THEME["muted"])

        subtitle = f"Horizon {label}"
        if metrics is not None:
            b_val = metrics.get("brier", {}).get(label)
            a_val = metrics.get("auc", {}).get(label)
            parts = []
            if b_val is not None:
                parts.append(f"Brier={b_val:.3f}")
            if a_val is not None:
                parts.append(f"AUC={a_val:.3f}")
            if parts:
                subtitle += "  |  " + "  ".join(parts)

        ax.set_title(subtitle, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Mean Predicted Threat Probability F(t)", fontsize=9)
        ax.set_ylabel("Observed KM Threat Rate", fontsize=9)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        leg = ax.legend(loc="upper left", fontsize=7.5, facecolor=THEME["fig_bg"], edgecolor=THEME["border"])
        for t in leg.get_texts():
            t.set_color(THEME["text"])

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Persistent Metrics Log (JSON + CSV) & Reporting Table
# ---------------------------------------------------------------------------


def _flatten_metric_record(record: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {
        "model_name": record["model_name"],
        "split": record["split"],
        "n_samples": record["n_samples"],
        "n_events": record["n_events"],
        "censoring_rate": record["censoring_rate"],
        "c_index": record["c_index"],
        "c_index_ipcw": record["c_index_ipcw"],
        "ibs_12_72": record["ibs_12_72"],
        "mean_auc": record["mean_auc"],
        "is_monotone": record.get("monotonicity", {}).get("is_monotone", True),
    }
    for label in HORIZON_LABELS:
        flat[f"brier_{label}"] = record.get("brier", {}).get(label)
        flat[f"auc_{label}"] = record.get("auc", {}).get(label)
    return flat


def log_metrics(
    record: dict[str, Any],
    json_path: Path = METRICS_LOG_JSON,
    csv_path: Path = METRICS_LOG_CSV,
) -> None:
    """Upsert (model_name, split) metrics into metrics_log.json and metrics_log.csv."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    existing: list[dict[str, Any]] = []
    if json_path.exists():
        try:
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except json.JSONDecodeError:
            existing = []

    key = (record["model_name"], record["split"])
    updated = [r for r in existing if (r.get("model_name"), r.get("split")) != key]
    updated.append(record)

    json_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    pd.DataFrame([_flatten_metric_record(r) for r in updated]).to_csv(csv_path, index=False)


def _fmt_num(val: Optional[float], decimals: int = 4) -> str:
    return f"{val:.{decimals}f}" if val is not None else "   n/a"


def format_metrics_table(records: list[dict[str, Any]]) -> str:
    """Format a concise side-by-side comparison table across models and splits."""
    header = (
        f"{'Model':<18s} | {'Split':<5s} | {'C-idx':>6s} | {'IPCW-C':>6s} | "
        f"{'IBS':>6s} | {'mAUC':>6s} | {'B@12':>6s} | {'B@24':>6s} | "
        f"{'B@48':>6s} | {'B@72':>6s} | {'Mono':>4s}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in records:
        b = r.get("brier", {})
        mono_str = "OK" if r.get("monotonicity", {}).get("is_monotone", True) else "FAIL"
        lines.append(
            f"{r['model_name']:<18s} | {r['split']:<5s} | "
            f"{_fmt_num(r.get('c_index'), 4):>6s} | {_fmt_num(r.get('c_index_ipcw'), 4):>6s} | "
            f"{_fmt_num(r.get('ibs_12_72'), 4):>6s} | {_fmt_num(r.get('mean_auc'), 4):>6s} | "
            f"{_fmt_num(b.get('12h'), 4):>6s} | {_fmt_num(b.get('24h'), 4):>6s} | "
            f"{_fmt_num(b.get('48h'), 4):>6s} | {_fmt_num(b.get('72h'), 4):>6s} | {mono_str:>4s}"
        )
    return "\n".join(lines)
