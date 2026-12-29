"""PyroHorizon — Dark-Slate Interactive Survival Analysis Dashboard (Phase 6).

Predicts calibrated probabilities that a wildfire threatens an evacuation zone
within 12, 24, 48, and 72 hours using ONLY the first 5 hours post-ignition.

Launch:
    streamlit run app.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.special import expit, ndtr


# ---------------------------------------------------------------------------
# Paths & Theme Constants (matching Matplotlib figures)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
BEST_MODEL_META_PATH = MODELS_DIR / "best_model_meta.json"
CALIBRATOR_PATH = MODELS_DIR / "calibrator.joblib"
METRICS_LOG_PATH = REPORTS_DIR / "metrics_log.json"

HORIZONS = [12.0, 24.0, 48.0, 72.0]
HORIZON_LABELS = ["12h", "24h", "48h", "72h"]

THEME = {
    "bg": "#0f172a",
    "card": "#1e293b",
    "grid": "#334155",
    "border": "#475569",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
    "accent": "#f97316",
    "cyan": "#38bdf8",
    "amber": "#facc15",
    "emerald": "#34d399",
    "crimson": "#fb7185",
}

RISK_BADGES = [
    (0.20, "Low", "#34d399", "rgba(52, 211, 153, 0.14)"),
    (0.45, "Elevated", "#facc15", "rgba(250, 204, 21, 0.14)"),
    (0.70, "High", "#f97316", "rgba(249, 115, 22, 0.16)"),
    (1.01, "Critical", "#fb7185", "rgba(251, 113, 133, 0.18)"),
]

# Illustrative 0–5h domain defaults & presets used in Demo Preview Mode
# (or when best_model_meta.json does not expose raw physical feature ranges).
DEMO_FEATURES: list[dict[str, Any]] = [
    {"key": "wind_speed_mean", "label": "Wind Speed (km/h)", "min": 0.0, "max": 80.0, "step": 1.0, "low": 8.0, "mod": 24.0, "high": 54.0},
    {"key": "humidity_mean", "label": "Relative Humidity (%)", "min": 5.0, "max": 100.0, "step": 1.0, "low": 62.0, "mod": 32.0, "high": 12.0},
    {"key": "temp_mean", "label": "Air Temperature (°C)", "min": 5.0, "max": 50.0, "step": 0.5, "low": 20.0, "mod": 31.0, "high": 41.0},
    {"key": "area_growth_rate_0_5h", "label": "Area Growth Rate 0–5h (ha/h)", "min": 0.0, "max": 60.0, "step": 0.5, "low": 0.8, "mod": 6.5, "high": 28.0},
    {"key": "dist_to_zone", "label": "Distance to Evac Zone (km)", "min": 0.5, "max": 40.0, "step": 0.5, "low": 22.0, "mod": 10.5, "high": 3.2},
    {"key": "slope", "label": "Terrain Slope (deg)", "min": 0.0, "max": 45.0, "step": 1.0, "low": 5.0, "mod": 16.0, "high": 31.0},
    {"key": "frp_mean", "label": "Mean Fire Radiative Power (MW)", "min": 5.0, "max": 400.0, "step": 5.0, "low": 25.0, "mod": 110.0, "high": 295.0},
    {"key": "vpd_mean", "label": "Vapor Pressure Deficit (kPa)", "min": 0.2, "max": 8.0, "step": 0.1, "low": 1.0, "mod": 2.9, "high": 5.8},
]

PRESET_KEY_MAP = {
    "Low-Risk": "low",
    "Moderate-Risk": "mod",
    "High-Risk": "high",
}


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------


def inject_dark_slate_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {THEME["bg"]};
            color: {THEME["text"]};
        }}
        [data-testid="stSidebar"] {{
            background-color: {THEME["card"]};
            border-right: 1px solid {THEME["grid"]};
        }}
        h1, h2, h3, h4, p, label, span {{
            color: {THEME["text"]};
        }}
        .ph-header {{
            padding: 0.4rem 0 0.8rem 0;
            border-bottom: 1px solid {THEME["grid"]};
            margin-bottom: 1.1rem;
        }}
        .ph-title {{
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {THEME["text"]};
            margin: 0;
        }}
        .ph-subtitle {{
            font-size: 0.95rem;
            color: {THEME["muted"]};
            margin-top: 0.25rem;
        }}
        .ph-banner {{
            background-color: rgba(250, 204, 21, 0.08);
            border: 1px solid rgba(250, 204, 21, 0.35);
            border-radius: 10px;
            padding: 0.7rem 1rem;
            margin-bottom: 1rem;
            color: #fef08a;
            font-size: 0.88rem;
        }}
        .ph-live-banner {{
            background-color: rgba(52, 211, 153, 0.09);
            border: 1px solid rgba(52, 211, 153, 0.35);
            border-radius: 10px;
            padding: 0.55rem 1rem;
            margin-bottom: 1rem;
            color: #a7f3d0;
            font-size: 0.86rem;
        }}
        .ph-kpi-card {{
            background-color: {THEME["card"]};
            border: 1px solid {THEME["grid"]};
            border-radius: 12px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
        }}
        .ph-kpi-horizon {{
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {THEME["muted"]};
            font-weight: 600;
        }}
        .ph-kpi-value {{
            font-size: 2rem;
            font-weight: 700;
            margin: 0.25rem 0 0.4rem 0;
            color: {THEME["text"]};
        }}
        .ph-badge {{
            display: inline-block;
            padding: 0.16rem 0.6rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }}
        .ph-bar-bg {{
            width: 100%;
            height: 5px;
            border-radius: 999px;
            background-color: {THEME["grid"]};
            margin-top: 0.65rem;
            overflow: hidden;
        }}
        .ph-bar-fill {{
            height: 100%;
            border-radius: 999px;
        }}
        .ph-placeholder-box {{
            background-color: {THEME["card"]};
            border: 1px dashed {THEME["border"]};
            border-radius: 10px;
            padding: 1.25rem;
            color: {THEME["muted"]};
            font-size: 0.88rem;
            text-align: center;
            margin: 0.5rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_risk_badge(prob: float) -> tuple[str, str, str]:
    """Return (label, text_color, bg_color) for a threat probability in [0, 1]."""
    p = float(np.clip(prob, 0.0, 1.0))
    for cutoff, label, fg, bg in RISK_BADGES:
        if p < cutoff:
            return label, fg, bg
    return "Critical", "#fb7185", "rgba(251, 113, 133, 0.18)"


# ---------------------------------------------------------------------------
# Artifact Loading
# ---------------------------------------------------------------------------


@st.cache_resource
def load_artifacts() -> dict[str, Any]:
    """Load trained pipeline artifacts if present; never raise on missing files."""
    bundle: dict[str, Any] = {
        "preprocessor": None,
        "model_bundle": None,
        "meta": None,
        "calibrator": None,
        "live_mode": False,
        "missing": [],
    }

    if PREPROCESSOR_PATH.exists():
        try:
            bundle["preprocessor"] = joblib.load(PREPROCESSOR_PATH)
        except Exception as exc:
            bundle["missing"].append(f"preprocessor.joblib ({exc})")
    else:
        bundle["missing"].append("models/preprocessor.joblib")

    if BEST_MODEL_PATH.exists():
        try:
            bundle["model_bundle"] = joblib.load(BEST_MODEL_PATH)
        except Exception as exc:
            bundle["missing"].append(f"best_model.joblib ({exc})")
    else:
        bundle["missing"].append("models/best_model.joblib")

    if BEST_MODEL_META_PATH.exists():
        try:
            bundle["meta"] = json.loads(BEST_MODEL_META_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            bundle["missing"].append(f"best_model_meta.json ({exc})")
    else:
        bundle["missing"].append("models/best_model_meta.json")

    if CALIBRATOR_PATH.exists():
        try:
            bundle["calibrator"] = joblib.load(CALIBRATOR_PATH)
        except Exception:
            bundle["calibrator"] = None

    bundle["live_mode"] = bundle["model_bundle"] is not None and bundle["meta"] is not None
    return bundle


def load_metrics_table() -> Optional[pd.DataFrame]:
    """Load `outputs/reports/metrics_log.json` as a clean leaderboard DataFrame."""
    if not METRICS_LOG_PATH.exists():
        return None
    try:
        records = json.loads(METRICS_LOG_PATH.read_text(encoding="utf-8"))
        if not isinstance(records, list) or not records:
            return None
    except json.JSONDecodeError:
        return None

    rows = []
    for r in records:
        b = r.get("brier", {}) or {}
        a = r.get("auc", {}) or {}
        rows.append(
            {
                "Model": r.get("model_name"),
                "Split": str(r.get("split", "")).upper(),
                "C-index": r.get("c_index"),
                "IPCW C-idx": r.get("c_index_ipcw"),
                "IBS [12–72h]": r.get("ibs_12_72"),
                "Mean AUC": r.get("mean_auc"),
                "Brier@12h": b.get("12h"),
                "Brier@24h": b.get("24h"),
                "Brier@48h": b.get("48h"),
                "Brier@72h": b.get("72h"),
                "AUC@12h": a.get("12h"),
                "AUC@24h": a.get("24h"),
                "AUC@48h": a.get("48h"),
                "AUC@72h": a.get("72h"),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Prediction Helpers (Live Artifacts + Graceful Demo Preview)
# ---------------------------------------------------------------------------


def _aft_survival_curve(mu: float, t_grid: np.ndarray, dist: str, scale: float) -> np.ndarray:
    t_safe = np.maximum(t_grid, 1e-6)
    z = (np.log(t_safe) - mu) / max(float(scale), 1e-6)
    d = dist.lower()
    if d == "normal":
        return np.clip(1.0 - ndtr(z), 0.0, 1.0)
    if d == "logistic":
        return np.clip(expit(-z), 0.0, 1.0)
    return np.clip(np.exp(-np.exp(np.clip(z, -40.0, 20.0))), 0.0, 1.0)


def _apply_calibrator(calibrator: Any, horizon_probs: np.ndarray) -> np.ndarray:
    """Apply optional per-horizon isotonic calibrator bundle cleanly."""
    if calibrator is None:
        return horizon_probs
    out = horizon_probs.copy()
    try:
        if isinstance(calibrator, dict):
            for idx, (h, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
                reg = calibrator.get(label) or calibrator.get(h) or calibrator.get(int(h))
                if reg is not None and hasattr(reg, "predict"):
                    out[idx] = float(reg.predict([horizon_probs[idx]])[0])
        elif hasattr(calibrator, "predict"):
            pred = np.asarray(calibrator.predict(horizon_probs.reshape(1, -1)), dtype=float).ravel()
            if len(pred) == len(HORIZONS):
                out = pred
    except Exception:
        return horizon_probs
    return np.maximum.accumulate(np.clip(out, 0.0, 1.0))


def _predict_live(
    artifacts: dict[str, Any],
    feature_inputs: dict[str, float],
    t_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Run inference using saved best_model.joblib (xgb_aft, lifelines_*, or sksurv)."""
    model_bundle = artifacts["model_bundle"]
    meta = artifacts["meta"]
    calibrator = artifacts.get("calibrator")

    if isinstance(model_bundle, dict):
        model = model_bundle["model"]
        model_type = model_bundle.get("model_type", meta.get("model_type", "unknown"))
        feature_cols = model_bundle.get("feature_cols", meta.get("feature_cols", list(feature_inputs.keys())))
        params = model_bundle.get("params", {})
    else:
        model = model_bundle
        model_type = meta.get("model_type", "unknown")
        feature_cols = meta.get("feature_cols", list(feature_inputs.keys()))
        params = meta.get("best_params", {})

    # Build standardized 1-row feature vector (unlisted features default to 0.0 = train mean)
    row_vals = [[float(feature_inputs.get(c, 0.0)) for c in feature_cols]]
    row = np.array(row_vals, dtype=float)
    row_df = pd.DataFrame(row_vals, columns=feature_cols)

    if model_type == "xgb_aft":
        import xgboost as xgb

        dmat = xgb.DMatrix(row)
        best_iter = params.get("best_iteration")
        if best_iter is not None:
            mu = float(model.predict(dmat, output_margin=True, iteration_range=(0, int(best_iter) + 1))[0])
        else:
            mu = float(model.predict(dmat, output_margin=True)[0])
        dist = params.get("aft_loss_distribution", "normal")
        scale = float(params.get("aft_loss_distribution_scale", 1.0))
        surv_curve = _aft_survival_curve(mu, t_grid, dist, scale)
        surv_h = _aft_survival_curve(mu, np.asarray(HORIZONS, dtype=float), dist, scale)
    elif model_type in {"lifelines_cox_ph", "lifelines_weibull_aft"}:
        sf_curve = model.predict_survival_function(row_df, times=t_grid)
        sf_h = model.predict_survival_function(row_df, times=np.asarray(HORIZONS, dtype=float))
        surv_curve = np.clip(sf_curve.iloc[:, 0].to_numpy(dtype=float), 0.0, 1.0)
        surv_h = np.clip(sf_h.iloc[:, 0].to_numpy(dtype=float), 0.0, 1.0)
    else:
        fn = model.predict_survival_function(row)[0]
        x = np.asarray(fn.x, dtype=float)
        y = np.asarray(fn.y, dtype=float)

        def eval_fn(arr: np.ndarray) -> np.ndarray:
            vals = np.empty(len(arr), dtype=float)
            for i, t in enumerate(arr):
                if t < x[0]:
                    vals[i] = 1.0
                elif t >= x[-1]:
                    vals[i] = float(y[-1])
                else:
                    vals[i] = float(fn(t))
            return np.clip(vals, 0.0, 1.0)

        surv_curve = eval_fn(t_grid)
        surv_h = eval_fn(np.asarray(HORIZONS, dtype=float))

    threat_curve = np.maximum.accumulate(np.clip(1.0 - surv_curve, 0.0, 1.0))
    threat_h = np.maximum.accumulate(np.clip(1.0 - surv_h, 0.0, 1.0))

    if calibrator is not None:
        threat_h = _apply_calibrator(calibrator, threat_h)
        # Keep displayed 0–72h curve passing smoothly through calibrated horizon points
        anchors_x = np.array([0.0] + HORIZONS, dtype=float)
        raw_h_ref = np.maximum.accumulate(np.clip(1.0 - surv_h, 0.0, 1.0))
        deltas = np.concatenate([[0.0], threat_h - raw_h_ref])
        threat_curve = np.maximum.accumulate(np.clip(threat_curve + np.interp(t_grid, anchors_x, deltas), 0.0, 1.0))
        cal_mode = calibrator.get("mode", "isotonic") if isinstance(calibrator, dict) else "isotonic"
        status = f"Live Model: {meta.get('winner_name', model_type)} (Calibration: {cal_mode})"
    else:
        status = f"Live Model: {meta.get('winner_name', model_type)} (Uncalibrated)"

    return threat_curve, threat_h, status


def _predict_demo_preview(feature_inputs: dict[str, float], t_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Smooth illustrative Weibull survival curve used strictly in Demo Preview Mode."""
    wind = feature_inputs.get("wind_speed_mean", 24.0) / 80.0
    dryness = 1.0 - (feature_inputs.get("humidity_mean", 32.0) / 100.0)
    temp = np.clip((feature_inputs.get("temp_mean", 31.0) - 5.0) / 45.0, 0.0, 1.0)
    growth = np.clip(feature_inputs.get("area_growth_rate_0_5h", 6.5) / 60.0, 0.0, 1.0)
    proximity = 1.0 - np.clip(feature_inputs.get("dist_to_zone", 10.5) / 40.0, 0.0, 1.0)
    slope = np.clip(feature_inputs.get("slope", 16.0) / 45.0, 0.0, 1.0)
    frp = np.clip(feature_inputs.get("frp_mean", 110.0) / 400.0, 0.0, 1.0)
    vpd = np.clip(feature_inputs.get("vpd_mean", 2.9) / 8.0, 0.0, 1.0)

    risk_index = (
        0.22 * wind
        + 0.14 * dryness
        + 0.08 * temp
        + 0.18 * growth
        + 0.20 * proximity
        + 0.06 * slope
        + 0.06 * frp
        + 0.06 * vpd
    )
    # Map risk index [0, 1] -> Weibull scale parameter lambda (hours)
    scale_h = float(210.0 * math.exp(-3.1 * risk_index) + 12.0)
    shape_k = 1.25

    threat_curve = 1.0 - np.exp(-((np.maximum(t_grid, 0.0) / scale_h) ** shape_k))
    threat_h = 1.0 - np.exp(-((np.asarray(HORIZONS, dtype=float) / scale_h) ** shape_k))
    threat_curve = np.clip(threat_curve, 0.0, 1.0)
    threat_h = np.maximum.accumulate(np.clip(threat_h, 0.0, 1.0))
    return threat_curve, threat_h, "DEMO PREVIEW (Illustrative Curve — Train Models for Live Forecasts)"


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------


def _clean_label(raw_name: str) -> str:
    return raw_name.replace("num__", "").replace("cat__", "").replace("_", " ").title()


def render_sidebar(artifacts: dict[str, Any]) -> tuple[dict[str, float], str]:
    """Render preset selector and 0–5h early-window fire signal sliders."""
    st.sidebar.markdown("### First 5 Hours Post-Ignition")
    st.sidebar.caption("Only signals observable within `[0, 5h]` after ignition are permitted.")

    preset = st.sidebar.selectbox(
        "Load Preset",
        options=["Moderate-Risk", "Low-Risk", "High-Risk"],
        index=0,
        help="Quickly populate sample early-stage fire profiles.",
    )
    p_key = PRESET_KEY_MAP[preset]
    values: dict[str, float] = {}

    if artifacts["live_mode"]:
        meta = artifacts["meta"]
        feat_cols = list(meta.get("feature_cols", []))
        priority_cols = [
            "num__dist_min_ci_0_5h",
            "num__inv_dist_to_zone_risk",
            "num__alignment_abs",
            "num__dt_first_last_0_5h",
            "num__num_perimeters_0_5h",
            "num__area_first_ha",
            "num__log1p_area_first",
            "num__closing_speed_m_per_h",
            "num__shape_compactness_index",
            "num__area_growth_rate_ha_per_h",
        ]
        top_cols = [c for c in priority_cols if c in feat_cols]
        for c in feat_cols:
            if len(top_cols) >= 10:
                break
            if c not in top_cols:
                top_cols.append(c)
        # Note: higher distance = lower risk; invert sign for distance-like cols on presets
        preset_z = {"low": -1.0, "mod": 0.0, "high": 1.2}[p_key]

        st.sidebar.markdown("---")
        st.sidebar.caption(
            f"Showing top {len(top_cols)} of {len(feat_cols)} standardized features "
            "(z-score units; unlisted features default to train mean `0.0`)."
        )
        for col in top_cols:
            default_val = -preset_z if "dist_min" in col else preset_z
            values[col] = float(
                st.sidebar.slider(
                    label=_clean_label(col),
                    min_value=-3.0,
                    max_value=3.0,
                    value=float(default_val),
                    step=0.1,
                    key=f"live_{preset}_{col}",
                )
            )
    else:
        st.sidebar.markdown("---")
        for cfg in DEMO_FEATURES:
            values[cfg["key"]] = float(
                st.sidebar.slider(
                    label=cfg["label"],
                    min_value=float(cfg["min"]),
                    max_value=float(cfg["max"]),
                    value=float(cfg[p_key]),
                    step=float(cfg["step"]),
                    key=f"demo_{preset}_{cfg['key']}",
                )
            )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "**Forecast Target:** Probability a wildfire threatens an evacuation zone "
        "within 12h, 24h, 48h, or 72h."
    )
    return values, preset


# ---------------------------------------------------------------------------
# Main Dashboard Visuals
# ---------------------------------------------------------------------------


def render_kpi_cards(horizon_probs: np.ndarray) -> None:
    cols = st.columns(4)
    for col, label, prob in zip(cols, HORIZON_LABELS, horizon_probs):
        p = float(np.clip(prob, 0.0, 1.0))
        badge_text, fg, bg = get_risk_badge(p)
        with col:
            st.markdown(
                f"""
                <div class="ph-kpi-card">
                    <div class="ph-kpi-horizon">Within {label}</div>
                    <div class="ph-kpi-value">{p * 100:.1f}%</div>
                    <span class="ph-badge" style="color:{fg}; background:{bg}; border:1px solid {fg}44;">
                        {badge_text} Risk
                    </span>
                    <div class="ph-bar-bg">
                        <div class="ph-bar-fill" style="width:{p * 100:.1f}%; background:{fg};"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_threat_curve(t_grid: np.ndarray, f_grid: np.ndarray, horizon_probs: np.ndarray, status_label: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    fig.patch.set_facecolor(THEME["bg"])
    ax.set_facecolor(THEME["card"])

    ax.plot(t_grid, f_grid * 100.0, color=THEME["accent"], linewidth=2.6, label="Cumulative Threat F(t) = 1 - S(t)")
    ax.fill_between(t_grid, 0.0, f_grid * 100.0, color=THEME["accent"], alpha=0.14)

    # Vertical dashed horizon lines & markers
    for h, label, p in zip(HORIZONS, HORIZON_LABELS, horizon_probs):
        _, fg, _ = get_risk_badge(float(p))
        ax.axvline(h, color=THEME["amber"], linestyle="--", linewidth=1.1, alpha=0.75)
        ax.scatter([h], [p * 100.0], color=fg, edgecolor=THEME["bg"], s=75, linewidth=1.2, zorder=5)
        y_off = 5.5 if p < 0.85 else -11.0
        ax.text(
            h,
            float(np.clip(p * 100.0 + y_off, 4.0, 96.0)),
            f"{label}\n{p * 100:.1f}%",
            color=THEME["text"],
            fontsize=8.3,
            fontweight="bold",
            ha="center",
        )

    ax.set_xlim(0.0, 72.0)
    ax.set_ylim(0.0, 102.0)
    ax.set_xticks([0, 5, 12, 24, 36, 48, 60, 72])
    ax.axvspan(0, 5, color=THEME["cyan"], alpha=0.10, label="Observation Window (0–5h)")
    ax.set_xlabel("Hours Since Ignition", color=THEME["text"], fontsize=10)
    ax.set_ylabel("Cumulative Threat Probability (%)", color=THEME["text"], fontsize=10)
    ax.set_title(f"Cumulative Evacuation-Zone Threat Curve (0–72h)  •  {status_label}", color=THEME["text"], fontsize=11.5, fontweight="bold", pad=10)
    ax.tick_params(colors=THEME["text"], labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(THEME["border"])
    ax.grid(color=THEME["grid"], linestyle="--", linewidth=0.6, alpha=0.75)
    leg = ax.legend(loc="upper left", facecolor=THEME["bg"], edgecolor=THEME["border"], fontsize=8.5)
    for t in leg.get_texts():
        t.set_color(THEME["text"])
    fig.tight_layout()
    return fig


def _render_figure_or_notice(filename: str, caption: str, phase_hint: str) -> None:
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.markdown(
            f"""
            <div class="ph-placeholder-box">
                <strong>{filename}</strong> not generated yet.<br/>
                Run <code>{phase_hint}</code> to populate this chart.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# App Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="PyroHorizon — Wildfire Survival Forecast",
        page_icon="🔥",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dark_slate_css()

    artifacts = load_artifacts()
    st.markdown(
        """
        <div class="ph-header">
            <h1 class="ph-title">PyroHorizon</h1>
            <div class="ph-subtitle">
                Multi-Horizon Wildfire Evacuation-Zone Threat Forecasting (12h / 24h / 48h / 72h)
                using strictly the first <strong>5 hours</strong> post-ignition &bull; WiDS Global Datathon 2026
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if artifacts["live_mode"]:
        winner = artifacts["meta"].get("winner_name", "Best Model")
        cal_note = "calibrated via isotonic regression" if artifacts["calibrator"] is not None else "uncalibrated (Phase 5 calibrator not found)"
        st.markdown(
            f'<div class="ph-live-banner"><strong>LIVE INFERENCE MODE</strong> &mdash; Loaded winning survival model: <strong>{winner}</strong> ({cal_note}).</div>',
            unsafe_allow_html=True,
        )
    else:
        missing_str = ", ".join(artifacts["missing"])
        st.markdown(
            f'<div class="ph-banner"><strong>DEMO PREVIEW MODE</strong> &mdash; Trained artifacts not yet found ({missing_str}). '
            'Displaying an illustrative 0&ndash;72h Weibull survival curve driven by the sidebar sliders. '
            'Drop WiDS Global Datathon 2026 data into <code>data/raw/</code> and run Phases 1&ndash;5 to switch automatically to live predictions.</div>',
            unsafe_allow_html=True,
        )

    feature_inputs, preset = render_sidebar(artifacts)
    t_grid = np.linspace(0.0, 72.0, 145)

    if artifacts["live_mode"]:
        f_grid, horizon_probs, status_label = _predict_live(artifacts, feature_inputs, t_grid)
    else:
        f_grid, horizon_probs, status_label = _predict_demo_preview(feature_inputs, t_grid)

    st.markdown(f"#### Evacuation-Zone Threat Probabilities &nbsp;<span style='color:{THEME['muted']}; font-size:0.86rem; font-weight:400;'>Preset: {preset}</span>", unsafe_allow_html=True)
    render_kpi_cards(horizon_probs)

    st.markdown("")
    fig = render_threat_curve(t_grid, f_grid, horizon_probs, status_label)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("---")
    tab_compare, tab_explain = st.tabs(["Model Comparison", "Calibration & Explainability"])

    with tab_compare:
        st.markdown("#### Evaluation Leaderboard (Harrell's C-index, IPCW C-index, IBS & Time-Dependent AUC)")
        metrics_df = load_metrics_table()
        if metrics_df is not None:
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        else:
            st.markdown(
                """
                <div class="ph-placeholder-box">
                    <strong>outputs/reports/metrics_log.json</strong> not found yet.<br/>
                    Run <code>python src/train_baselines.py</code> and <code>python src/train_advanced.py</code> to populate the live leaderboard.
                </div>
                """,
                unsafe_allow_html=True,
            )

        c1, c2 = st.columns(2)
        with c1:
            _render_figure_or_notice(
                "model_comparison_cindex_ibs.png",
                "Test-split C-index (Harrell & IPCW) and Integrated Brier Score [12–72h]",
                "python src/train_advanced.py",
            )
        with c2:
            _render_figure_or_notice(
                "model_comparison_horizon_auc.png",
                "Time-Dependent ROC-AUC across 12h, 24h, 48h, and 72h horizons",
                "python src/train_advanced.py",
            )

    with tab_explain:
        st.markdown("#### Probability Calibration & SHAP Feature Attribution")
        st.caption(
            "Note: Max follow-up duration is 66.99h (72h is beyond IPCW Brier/AUC support). "
            "On the 33-fire validation split, isotonic calibration improved 48h test Brier (0.0269 → 0.0025) "
            "while slightly overfitting 12h (0.0979 → 0.1382) and 24h (0.0866 → 0.1039)."
        )
        _render_figure_or_notice(
            "calibration_before_after.png",
            "Reliability curve comparison before and after isotonic calibration",
            "python src/calibrate_and_explain.py",
        )
        c3, c4 = st.columns(2)
        with c3:
            _render_figure_or_notice(
                "feature_importance_top15.png",
                "Top 15 early-window (0–5h) drivers of evacuation-zone threat",
                "python src/calibrate_and_explain.py",
            )
        with c4:
            _render_figure_or_notice(
                "sample_fire_risk_curves.png",
                "Individual predicted 0–72h risk trajectories for sample fires",
                "python src/calibrate_and_explain.py",
            )


if __name__ == "__main__":
    main()
