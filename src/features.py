"""PyroHorizon — Phase 2: Survival Target Formatting, 0–5h Feature Engineering,
and Leak-Free Data Splitting.

Loads raw WiDS Global Datathon 2026 wildfire data from `data/raw/`, enforces the
strict 5-hour post-ignition observation cutoff, formats survival targets as
`(duration, event)`, engineers early-window (0–5h) domain features, performs a
leak-free stratified (and grouped when repeated fire IDs exist) 70/15/15 split,
fits preprocessing strictly on the training split, and saves processed datasets,
the fitted preprocessor, and a detailed Phase 2 feature report.

Usage:
    python src/features.py
    python src/features.py --file data/raw/train.csv \\
        --duration-col time_to_hit_hours --event-col event --id-col fire_id
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Reuse Phase 1 discovery, loading, target audit, and leakage audit helpers
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eda import (  # noqa: E402
    DATA_RAW_DIR,
    HORIZONS_HOURS,
    OBSERVATION_WINDOW_HOURS,
    PROJECT_ROOT,
    REPORTS_DIR,
    _display_path,
    audit_leakage,
    audit_survival_targets,
    detect_id_columns,
    find_raw_data_files,
    load_dataset,
    select_primary_file,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
REPORT_PATH = REPORTS_DIR / "phase2_feature_report.txt"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
DEFAULT_RANDOM_SEED = 42
EPS = 1e-6


# ---------------------------------------------------------------------------
# Placeholder Notice (when dataset is not yet present)
# ---------------------------------------------------------------------------


def print_missing_data_notice(raw_dir: Path) -> None:
    """Print clear instructions when no raw dataset is found in data/raw/."""
    rel_raw = _display_path(raw_dir)
    print(
        f"""
========================================================================
PyroHorizon — Phase 2 Feature Pipeline: No Dataset Found
========================================================================
No CSV or Parquet files were detected in:
    {rel_raw}/  ({raw_dir})

Next step to run Phase 2 feature engineering:
  1. Place the WiDS Global Datathon 2026 dataset files into:
         {raw_dir}
  2. Run Phase 1 EDA first to confirm schema & leakage flags:
         python src/eda.py
  3. Run Phase 2 feature engineering & leak-free splitting:
         python src/features.py

Optional overrides:
    python src/features.py --file data/raw/<filename> \\
        --duration-col <time_to_event_col> \\
        --event-col <event_indicator_col> \\
        --id-col <fire_id_col> \\
        --time-col <elapsed_hour_col> \\
        --extra-drop col1 col2
========================================================================
""".strip("\n")
    )


# ---------------------------------------------------------------------------
# Helper Utilities
# ---------------------------------------------------------------------------


def _has_parquet_engine() -> bool:
    return (
        importlib.util.find_spec("pyarrow") is not None
        or importlib.util.find_spec("fastparquet") is not None
    )


def _find_col(columns: list[str], patterns: list[str], exclude: Optional[set[str]] = None) -> Optional[str]:
    """Return the first column matching any regex pattern (case-insensitive)."""
    excl = exclude or set()
    for pattern in patterns:
        rx = re.compile(pattern, re.IGNORECASE)
        for col in columns:
            if col not in excl and rx.search(col):
                return col
    return None


def _compute_linear_slope(t: np.ndarray, y: np.ndarray) -> float:
    """Compute OLS linear slope of y vs. t, returning NaN if insufficient data."""
    mask = np.isfinite(t) & np.isfinite(y)
    t_v = t[mask]
    y_v = y[mask]
    if len(t_v) < 2:
        return float("nan")
    t_centered = t_v - t_v.mean()
    denom = float(np.dot(t_centered, t_centered))
    if denom <= EPS:
        return float("nan")
    return float(np.dot(t_centered, y_v - y_v.mean()) / denom)


def _safe_divide(num: pd.Series, den: pd.Series, eps: float = 1.0) -> pd.Series:
    """Elementwise division protected against zero/negative denominators."""
    den_safe = den.where(den.abs() > eps, np.nan)
    return num / den_safe


# ---------------------------------------------------------------------------
# Step 1: Target Formatting & Leakage Dropping
# ---------------------------------------------------------------------------


def format_survival_target(
    df: pd.DataFrame,
    duration_override: Optional[str] = None,
    event_override: Optional[str] = None,
    clip_zero_eps: Optional[float] = None,
) -> tuple[pd.DataFrame, str, str, dict[str, int]]:
    """Standardize target columns to numeric positive `duration` and binary `event`."""
    audit = audit_survival_targets(df, duration_override, event_override)
    if audit.duration_col is None or audit.event_col is None:
        raise ValueError(
            "Could not auto-detect both duration and event columns. "
            f"Detected duration={audit.duration_col}, event={audit.event_col}. "
            "Re-run with --duration-col and --event-col."
        )

    out = df.copy()
    stats = {"rows_initial": len(out), "dropped_na_target": 0, "dropped_non_positive": 0, "clipped_zero": 0}

    out["__duration__"] = pd.to_numeric(audit.duration_hours, errors="coerce")
    out["__event__"] = pd.to_numeric(audit.event_binary, errors="coerce")

    na_mask = out["__duration__"].isna() | out["__event__"].isna()
    stats["dropped_na_target"] = int(na_mask.sum())
    out = out.loc[~na_mask].copy()

    # Validate binary event coding
    event_vals = set(out["__event__"].unique().tolist())
    if not event_vals.issubset({0.0, 1.0}):
        raise ValueError(f"Event column '{audit.event_col}' contains non-binary values: {sorted(event_vals)}")
    out["__event__"] = out["__event__"].astype(int)

    # Handle duration <= 0
    neg_mask = out["__duration__"] < 0
    zero_mask = out["__duration__"] == 0
    if clip_zero_eps is not None and clip_zero_eps > 0:
        stats["clipped_zero"] = int(zero_mask.sum())
        out.loc[zero_mask, "__duration__"] = float(clip_zero_eps)
        stats["dropped_non_positive"] = int(neg_mask.sum())
        out = out.loc[~neg_mask].copy()
    else:
        non_pos = out["__duration__"] <= 0
        stats["dropped_non_positive"] = int(non_pos.sum())
        out = out.loc[~non_pos].copy()

    out["__duration__"] = out["__duration__"].astype(float)
    return out, audit.duration_col, audit.event_col, stats


def drop_leakage_columns(
    df: pd.DataFrame,
    raw_duration_col: str,
    raw_event_col: str,
    extra_drop: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, list[dict[str, str]], list[dict[str, str]]]:
    """Drop HIGH-risk leakage columns, datetime columns, targets, and user overrides.

    Returns:
        filtered_df: DataFrame with leaked/target columns removed (preserving __duration__, __event__).
        dropped_log: List of {column, severity, reason} dicts for every dropped column.
        review_log:  List of REVIEW columns retained for transparency.
    """
    findings = audit_leakage(df, raw_duration_col, raw_event_col)
    dropped_log: list[dict[str, str]] = []
    review_log: list[dict[str, str]] = []
    cols_to_drop: set[str] = set()

    extra_set = set(extra_drop or [])

    for item in findings:
        col = item["column"]
        if col in {"__duration__", "__event__"}:
            continue
        sev = item["severity"]
        if sev in {"TARGET", "HIGH"}:
            cols_to_drop.add(col)
            dropped_log.append(item)
        elif col in df.columns and pd.api.types.is_datetime64_any_dtype(df[col]):
            cols_to_drop.add(col)
            dropped_log.append(
                {
                    "column": col,
                    "severity": "REVIEW->DROP",
                    "reason": "Raw datetime column excluded from model features after cutoff audit.",
                }
            )
        else:
            review_log.append(item)

    for col in sorted(extra_set):
        if col in df.columns and col not in {"__duration__", "__event__"} and col not in cols_to_drop:
            cols_to_drop.add(col)
            dropped_log.append(
                {
                    "column": col,
                    "severity": "MANUAL",
                    "reason": "Explicitly excluded via --extra-drop.",
                }
            )

    kept = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors="ignore").copy()
    return kept, dropped_log, review_log


# ---------------------------------------------------------------------------
# Step 2: Enforce 0–5h Window & Aggregate Panel/Time-Series Data (if present)
# ---------------------------------------------------------------------------


def detect_observation_time_column(df: pd.DataFrame, override: Optional[str] = None) -> Optional[str]:
    """Detect within-fire elapsed time column in hours (e.g., hours_since_ignition)."""
    if override:
        if override not in df.columns:
            raise ValueError(f"Specified --time-col '{override}' not found in dataset.")
        return override
    patterns = [
        r"hours?_?since_?ign",
        r"elapsed_?(h|hr|hrs|hour|hours)$",
        r"^obs_?(h|hr|hour)$",
        r"^t_?(h|hr|hour)$",
        r"^hour$",
        r"^time_step$",
        r"^step$",
    ]
    for col in df.columns:
        if col in {"__duration__", "__event__"}:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if any(re.search(p, col, re.IGNORECASE) for p in patterns):
            return col
    return None


def enforce_window_and_aggregate(
    df: pd.DataFrame,
    group_col: Optional[str],
    time_col: Optional[str],
    aggregate_panel: bool = True,
) -> tuple[pd.DataFrame, dict[str, object], list[str]]:
    """Enforce t <= 5h cutoff and aggregate 0–5h time-series per fire when applicable."""
    info: dict[str, object] = {
        "is_panel": False,
        "time_col": time_col,
        "rows_dropped_post_5h": 0,
        "rows_dropped_pre_0h": 0,
        "n_unique_groups": None,
        "conflicting_target_groups": 0,
    }
    notes: list[str] = []

    work = df.drop_duplicates().copy()

    # Enforce strict [0, 5] hour cutoff whenever an elapsed time column is present
    if time_col is not None and time_col in work.columns:
        t_vals = pd.to_numeric(work[time_col], errors="coerce")
        pre_mask = t_vals < 0
        post_mask = t_vals > OBSERVATION_WINDOW_HOURS
        info["rows_dropped_pre_0h"] = int(pre_mask.sum())
        info["rows_dropped_post_5h"] = int(post_mask.sum())
        work = work.loc[~(pre_mask | post_mask)].copy()
        if info["rows_dropped_post_5h"] > 0:
            notes.append(
                f"Filtered out {info['rows_dropped_post_5h']:,} row(s) with {time_col} > {OBSERVATION_WINDOW_HOURS}h."
            )

    if group_col is None or group_col not in work.columns:
        return work, info, notes

    n_unique = int(work[group_col].nunique(dropna=True))
    info["n_unique_groups"] = n_unique
    has_repeated_ids = n_unique < len(work)
    info["is_panel"] = has_repeated_ids

    if not has_repeated_ids or not aggregate_panel:
        return work, info, notes

    # Sort chronologically inside each fire when time column exists
    if time_col is not None and time_col in work.columns:
        work = work.sort_values([group_col, time_col], kind="mergesort")
    else:
        work = work.sort_values([group_col], kind="mergesort")

    # Check target consistency within each fire
    target_nuniq = work.groupby(group_col)[["__duration__", "__event__"]].nunique()
    conflicts = int(((target_nuniq["__duration__"] > 1) | (target_nuniq["__event__"] > 1)).sum())
    info["conflicting_target_groups"] = conflicts
    if conflicts > 0:
        notes.append(
            f"WARNING: {conflicts:,} group(s) in '{group_col}' have conflicting (duration, event) values; taking first."
        )

    feature_cols = [c for c in work.columns if c not in {group_col, "__duration__", "__event__", time_col}]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(work[c]) and not pd.api.types.is_bool_dtype(work[c])]
    cat_cols = [c for c in feature_cols if c not in numeric_cols]

    # Identify dynamic vs static columns inside the 0–5h window
    agg_rows: list[dict[str, object]] = []
    varying_num_cols: set[str] = set()
    for col in numeric_cols:
        max_nuniq = int(work.groupby(group_col)[col].nunique(dropna=True).max()) if len(work) else 0
        if max_nuniq > 1:
            varying_num_cols.add(col)

    static_num_cols = [c for c in numeric_cols if c not in varying_num_cols]

    for gid, grp in work.groupby(group_col, sort=True):
        row: dict[str, object] = {
            group_col: gid,
            "__duration__": grp["__duration__"].iloc[0],
            "__event__": grp["__event__"].iloc[0],
            "obs_count_0_5h": int(len(grp)),
        }
        t_arr = (
            pd.to_numeric(grp[time_col], errors="coerce").to_numpy(dtype=float)
            if time_col is not None and time_col in grp.columns
            else np.arange(len(grp), dtype=float)
        )

        # Static numeric features
        for col in static_num_cols:
            non_null = grp[col].dropna()
            row[col] = float(non_null.iloc[0]) if len(non_null) else np.nan

        # Dynamic 0–5h numeric features: min, max, mean, std, last (at t=5h), linear slope
        for col in sorted(varying_num_cols):
            vals = pd.to_numeric(grp[col], errors="coerce").to_numpy(dtype=float)
            valid = vals[np.isfinite(vals)]
            if len(valid) == 0:
                row[f"{col}_min"] = np.nan
                row[f"{col}_max"] = np.nan
                row[f"{col}_mean"] = np.nan
                row[f"{col}_std"] = np.nan
                row[f"{col}_last_5h"] = np.nan
                row[f"{col}_slope_5h"] = np.nan
            else:
                row[f"{col}_min"] = float(np.min(valid))
                row[f"{col}_max"] = float(np.max(valid))
                row[f"{col}_mean"] = float(np.mean(valid))
                row[f"{col}_std"] = float(np.std(valid, ddof=1)) if len(valid) >= 2 else 0.0
                row[f"{col}_last_5h"] = float(valid[-1])
                row[f"{col}_slope_5h"] = _compute_linear_slope(t_arr, vals)

        # Categorical features: last non-null value within [0, 5h]
        for col in cat_cols:
            non_null = grp[col].dropna()
            row[col] = non_null.iloc[-1] if len(non_null) else np.nan

        agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows)
    notes.append(
        f"Aggregated {len(work):,} panel rows into {len(agg_df):,} unique fires "
        f"({len(varying_num_cols)} dynamic numeric features expanded to min/max/mean/std/last_5h/slope_5h)."
    )
    return agg_df, info, notes


# ---------------------------------------------------------------------------
# Step 3: Domain Feature Engineering (0–5h Early Window)
# ---------------------------------------------------------------------------


def engineer_domain_features(df: pd.DataFrame, exclude_cols: set[str]) -> tuple[pd.DataFrame, list[str]]:
    """Engineer early-window (0–5h) fire spread, weather, and terrain features."""
    out = df.copy()
    engineered: list[str] = []
    cols = [c for c in out.columns if c not in exclude_cols]
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(out[c]) and not pd.api.types.is_bool_dtype(out[c])]

    def add_feature(name: str, values: pd.Series, description: str) -> None:
        if name in out.columns:
            return
        cleaned = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
        if cleaned.notna().any():
            out[name] = cleaned
            engineered.append(f"{name} = {description}")

    # 1. Spread / growth dynamics
    area_0 = _find_col(num_cols, [r"area.*(_0h|_t0|_initial|_init|_min)$", r"^(initial|init)_?area"])
    area_5 = _find_col(num_cols, [r"area.*(_5h|_t5|_last_5h|_last|_max)$", r"^area_?(last|5h)$"])
    area_mean = _find_col(num_cols, [r"area.*_mean$"])
    area_gen = _find_col(num_cols, [r"(^|_)area($|_ha|_km2|_acres|_m2)"])

    perim_0 = _find_col(num_cols, [r"perim.*(_0h|_t0|_initial|_init|_min)$"])
    perim_5 = _find_col(num_cols, [r"perim.*(_5h|_t5|_last_5h|_last|_max)$"])
    perim_gen = _find_col(num_cols, [r"(^|_)perim(eter)?($|_)"])

    if area_0 and area_5 and area_0 != area_5:
        add_feature(
            "area_growth_rate_0_5h",
            (out[area_5] - out[area_0]) / float(OBSERVATION_WINDOW_HOURS),
            f"({area_5} - {area_0}) / {OBSERVATION_WINDOW_HOURS}h",
        )
        add_feature(
            "area_expansion_ratio_0_5h",
            _safe_divide(out[area_5], out[area_0], eps=0.01),
            f"{area_5} / {area_0}",
        )
        if area_mean and area_mean not in {area_0, area_5}:
            add_feature(
                "area_growth_accel_0_5h",
                (out[area_5] - out[area_mean]) - (out[area_mean] - out[area_0]),
                f"({area_5} - {area_mean}) - ({area_mean} - {area_0})",
            )

    if perim_0 and perim_5 and perim_0 != perim_5:
        add_feature(
            "perimeter_growth_rate_0_5h",
            (out[perim_5] - out[perim_0]) / float(OBSERVATION_WINDOW_HOURS),
            f"({perim_5} - {perim_0}) / {OBSERVATION_WINDOW_HOURS}h",
        )

    area_ref = area_5 or area_gen
    perim_ref = perim_5 or perim_gen
    if area_ref and perim_ref:
        add_feature(
            "shape_compactness_index",
            _safe_divide(out[perim_ref], np.sqrt(out[area_ref].clip(lower=0.0) + EPS), eps=EPS),
            f"{perim_ref} / sqrt({area_ref})",
        )

    frp_col = _find_col(num_cols, [r"(frp|intensity|radiative).*(mean|last_5h|max|$)"])
    if frp_col and area_ref:
        add_feature(
            "early_intensity_per_area",
            _safe_divide(out[frp_col], out[area_ref], eps=0.01),
            f"{frp_col} / {area_ref}",
        )

    # 2. Weather & alignment interactions
    wind_speed = _find_col(num_cols, [r"wind_?(speed|spd|vel).*(mean|last_5h|max|$)"])
    wind_dir = _find_col(num_cols, [r"wind_?(dir|direction|deg|angle|bearing).*(mean|last_5h|$)"])
    target_bearing = _find_col(num_cols, [r"(zone|evac|target|fire_to_zone)_?(bearing|dir|angle|azimuth)"])
    temp_col = _find_col(num_cols, [r"(temp|temperature|t2m).*(mean|last_5h|max|$)"])
    rh_col = _find_col(num_cols, [r"(humidity|rh|rel_?hum).*(mean|last_5h|min|$)"])
    vpd_col = _find_col(num_cols, [r"\bvpd\b.*(mean|last_5h|max|$)"])

    if wind_dir:
        rad = np.deg2rad(out[wind_dir])
        add_feature("wind_dir_sin", np.sin(rad), f"sin(rad({wind_dir}))")
        add_feature("wind_dir_cos", np.cos(rad), f"cos(rad({wind_dir}))")
        if wind_speed:
            if target_bearing:
                align = np.cos(np.deg2rad(out[wind_dir] - out[target_bearing]))
                add_feature(
                    "wind_alignment_force",
                    out[wind_speed] * align,
                    f"{wind_speed} * cos(rad({wind_dir} - {target_bearing}))",
                )
            else:
                add_feature("wind_u_component", out[wind_speed] * np.sin(rad), f"{wind_speed} * sin(rad({wind_dir}))")
                add_feature("wind_v_component", out[wind_speed] * np.cos(rad), f"{wind_speed} * cos(rad({wind_dir}))")

    if temp_col and rh_col:
        add_feature(
            "dryness_temp_rh_ratio",
            _safe_divide(out[temp_col], out[rh_col].clip(lower=0.0) + 1.0, eps=EPS),
            f"{temp_col} / ({rh_col} + 1)",
        )

    if vpd_col and wind_speed:
        add_feature(
            "wind_vpd_fire_weather_idx",
            out[wind_speed] * out[vpd_col],
            f"{wind_speed} * {vpd_col}",
        )

    # 3. Topography & distance-to-zone risk interactions
    slope_col = _find_col(num_cols, [r"slope"])
    elev_col = _find_col(num_cols, [r"(elev|elevation|alt|altitude)"])
    dist_col = _find_col(num_cols, [r"(dist|distance).*(zone|evac|pop|town|nearest|target|$)"])

    if slope_col and wind_speed:
        add_feature(
            "wind_slope_synergy",
            out[wind_speed] * out[slope_col],
            f"{wind_speed} * {slope_col}",
        )
    if slope_col and elev_col:
        add_feature(
            "slope_elevation_ratio",
            _safe_divide(out[slope_col], out[elev_col].clip(lower=0.0) + 1.0, eps=EPS),
            f"{slope_col} / ({elev_col} + 1)",
        )
    if dist_col:
        add_feature(
            "inv_dist_to_zone_risk",
            1.0 / (out[dist_col].clip(lower=0.0) + 1.0),
            f"1 / ({dist_col} + 1)",
        )
        if "area_growth_rate_0_5h" in out.columns:
            growth_pos = out["area_growth_rate_0_5h"].clip(lower=0.0)
            add_feature(
                "growth_over_distance_proxy",
                growth_pos / (out[dist_col].clip(lower=0.0) + 1.0),
                f"max(area_growth_rate_0_5h, 0) / ({dist_col} + 1)",
            )

    return out, engineered


# ---------------------------------------------------------------------------
# Step 4: Leak-Free Stratified (and Grouped) 70 / 15 / 15 Split
# ---------------------------------------------------------------------------


def _build_strata_labels(duration: pd.Series, event: pd.Series) -> tuple[pd.Series, str]:
    """Create composite event + horizon bucket strata, falling back to event-only."""
    horizon_bins = [-np.inf, 12.0, 24.0, 48.0, 72.0, np.inf]
    horizon_labels = ["<=12h", "12-24h", "24-48h", "48-72h", ">72h"]
    buckets = pd.cut(duration, bins=horizon_bins, labels=horizon_labels).astype(str)
    composite = np.where(event == 1, "E1_" + buckets, "E0_censored")
    strata = pd.Series(composite, index=duration.index)
    min_count = int(strata.value_counts().min())
    if min_count >= 6:
        return strata, "event + horizon bucket"
    event_only = event.astype(int)
    if int(event_only.value_counts().min()) >= 6:
        return event_only, "event-only (horizon buckets too sparse)"
    return pd.Series(np.zeros(len(event), dtype=int), index=duration.index), "none (rare class)"


def _grouped_stratified_split(
    groups: pd.Series,
    strata: pd.Series,
    test_size: float,
    seed: int,
    n_trials: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the GroupShuffleSplit trial best matching global strata proportions."""
    target_dist = strata.value_counts(normalize=True)
    gss = GroupShuffleSplit(n_splits=n_trials, test_size=test_size, random_state=seed)
    best_score = float("inf")
    best_pair: Optional[tuple[np.ndarray, np.ndarray]] = None

    for tr_idx, te_idx in gss.split(np.zeros(len(groups)), strata, groups=groups):
        te_dist = strata.iloc[te_idx].value_counts(normalize=True).reindex(target_dist.index, fill_value=0.0)
        score = float(np.abs(te_dist - target_dist).sum())
        if score < best_score:
            best_score = score
            best_pair = (tr_idx, te_idx)

    assert best_pair is not None
    return best_pair


def split_dataset(
    df: pd.DataFrame,
    group_col: Optional[str],
    seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Split DataFrame into 70% train / 15% val / 15% test without leakage."""
    strata, strata_desc = _build_strata_labels(df["__duration__"], df["__event__"])
    use_group = (
        group_col is not None
        and group_col in df.columns
        and df[group_col].nunique(dropna=True) < len(df)
    )

    temp_ratio = VAL_RATIO + TEST_RATIO  # 0.30

    if use_group:
        groups = df[group_col].astype(str)
        tr_idx, tmp_idx = _grouped_stratified_split(groups, strata, test_size=temp_ratio, seed=seed)
        train_df = df.iloc[tr_idx].copy()
        temp_df = df.iloc[tmp_idx].copy()

        tmp_strata = strata.iloc[tmp_idx]
        tmp_groups = groups.iloc[tmp_idx]
        va_rel, te_rel = _grouped_stratified_split(tmp_groups, tmp_strata, test_size=0.5, seed=seed + 1)
        val_df = temp_df.iloc[va_rel].copy()
        test_df = temp_df.iloc[te_rel].copy()
        strategy = f"GroupShuffleSplit on '{group_col}' (best strata match: {strata_desc})"

        # Strict group-disjointness assertion
        g_tr = set(train_df[group_col].astype(str))
        g_va = set(val_df[group_col].astype(str))
        g_te = set(test_df[group_col].astype(str))
        assert not (g_tr & g_va or g_tr & g_te or g_va & g_te), "Group leakage detected across splits!"
    else:
        strat_arg = strata if strata.nunique() > 1 else None
        train_df, temp_df, _, temp_strata = train_test_split(
            df,
            strata,
            test_size=temp_ratio,
            random_state=seed,
            stratify=strat_arg,
        )
        # Re-check stratification safety for temp split
        temp_strat_arg = temp_strata if (temp_strata.nunique() > 1 and int(temp_strata.value_counts().min()) >= 2) else None
        val_df, test_df = train_test_split(
            temp_df,
            test_size=0.5,
            random_state=seed + 1,
            stratify=temp_strat_arg,
        )
        strategy = f"Stratified train_test_split ({strata_desc})"

    # Verify index disjointness
    assert len(train_df) + len(val_df) + len(test_df) == len(df), "Split sizes do not sum to dataset length!"
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True), strategy


# ---------------------------------------------------------------------------
# Step 5: Leak-Free Preprocessing Pipeline (Fit on Train ONLY)
# ---------------------------------------------------------------------------


def _make_ohe() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2 fallback
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_and_fit_preprocessor(
    X_train: pd.DataFrame,
) -> tuple[ColumnTransformer, list[str], list[str], list[str]]:
    """Build and fit ColumnTransformer strictly on X_train."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in X_train.columns:
        series = X_train[col]
        if series.dropna().empty:
            # Drop completely empty train columns before fitting scaler/encoder
            continue
        if pd.api.types.is_bool_dtype(series):
            categorical_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    transformers = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("encoder", _make_ohe()),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    if not transformers:
        raise ValueError("No valid feature columns remain after leakage filtering!")

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    preprocessor.fit(X_train)

    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    return preprocessor, numeric_cols, categorical_cols, feature_names


def _prepare_categorical_cast(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    """Cast categorical columns consistently to object strings preserving NaN."""
    out = df.copy()
    for col in cat_cols:
        out[col] = out[col].where(out[col].notna(), np.nan).map(
            lambda v: np.nan if pd.isna(v) else str(v)
        )
    return out


def transform_split(
    preprocessor: ColumnTransformer,
    raw_split: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
    out_feature_names: list[str],
    id_col: Optional[str],
) -> pd.DataFrame:
    """Transform one split using train-fitted preprocessor and attach targets."""
    X_raw = _prepare_categorical_cast(raw_split[feature_cols], cat_cols)
    X_mat = preprocessor.transform(X_raw)
    if np.isnan(X_mat).any() or np.isinf(X_mat).any():
        raise ValueError("Processed feature matrix contains NaN or Inf values after preprocessing!")

    processed = pd.DataFrame(X_mat, columns=out_feature_names)
    processed["duration"] = raw_split["__duration__"].to_numpy(dtype=float)
    processed["event"] = raw_split["__event__"].to_numpy(dtype=int)
    if id_col is not None and id_col in raw_split.columns:
        processed.insert(0, id_col, raw_split[id_col].to_numpy())
    return processed


# ---------------------------------------------------------------------------
# Step 6: Save Splits, Preprocessor & Report
# ---------------------------------------------------------------------------


def save_split_file(df: pd.DataFrame, stem: str, out_dir: Path, use_parquet: bool) -> Path:
    """Save split DataFrame as Parquet when engine is available, else CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if use_parquet:
        path = out_dir / f"{stem}.parquet"
        df.to_parquet(path, index=False)
    else:
        path = out_dir / f"{stem}.csv"
        df.to_csv(path, index=False)
    return path


def _summarize_split(name: str, df: pd.DataFrame) -> list[str]:
    n = len(df)
    n_evt = int((df["event"] == 1).sum())
    n_cen = int((df["event"] == 0).sum())
    cen_rate = (n_cen / max(n, 1)) * 100.0
    h_parts = []
    for h in HORIZONS_HOURS:
        cnt = int(((df["event"] == 1) & (df["duration"] <= h)).sum())
        h_parts.append(f"{h}h={cnt:,} ({(cnt / max(n, 1)) * 100:.1f}%)")
    return [
        f"  {name:<6s} | shape={df.shape[0]:,} x {df.shape[1]:,} | "
        f"events={n_evt:,} | censored={n_cen:,} ({cen_rate:.2f}%)",
        f"           horizons: " + " | ".join(h_parts),
    ]


def build_phase2_report(
    primary_file: Path,
    raw_duration_col: str,
    raw_event_col: str,
    id_col: Optional[str],
    target_stats: dict[str, int],
    panel_info: dict[str, object],
    panel_notes: list[str],
    dropped_log: list[dict[str, str]],
    review_log: list[dict[str, str]],
    engineered_features: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    transformed_feature_names: list[str],
    split_strategy: str,
    splits: dict[str, pd.DataFrame],
    saved_files: list[Path],
    file_format: str,
) -> str:
    """Format the full Phase 2 feature engineering & split summary report."""
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("PyroHorizon — Phase 2: Feature Engineering & Leak-Free Split Report")
    lines.append("=" * 78)
    lines.append(f"Generated at           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Raw dataset            : {_display_path(primary_file)}")
    lines.append(f"Observation cutoff     : [0, {OBSERVATION_WINDOW_HOURS}] hours post-ignition")
    lines.append(f"Target duration col    : {raw_duration_col} -> 'duration' (hours, > 0)")
    lines.append(f"Target event col       : {raw_event_col} -> 'event' (1=threatened, 0=censored)")
    lines.append(f"Fire/record ID col     : {id_col or 'NONE'}")
    lines.append(f"Saved split format     : {file_format}")
    lines.append("")

    # Target filtering summary
    lines.append("-" * 78)
    lines.append("1. TARGET FORMATTING & WINDOW ENFORCEMENT")
    lines.append("-" * 78)
    lines.append(f"Initial raw rows          : {target_stats['rows_initial']:,}")
    lines.append(f"Dropped (NaN target)      : {target_stats['dropped_na_target']:,}")
    lines.append(f"Dropped (duration <= 0)   : {target_stats['dropped_non_positive']:,}")
    if target_stats["clipped_zero"] > 0:
        lines.append(f"Clipped (duration == 0)   : {target_stats['clipped_zero']:,}")
    lines.append(f"Time-series panel detected: {panel_info['is_panel']} (time_col={panel_info['time_col']})")
    lines.append(f"Dropped post-5h obs rows  : {panel_info['rows_dropped_post_5h']:,}")
    lines.append(f"Dropped pre-0h obs rows   : {panel_info['rows_dropped_pre_0h']:,}")
    for note in panel_notes:
        lines.append(f"  * {note}")
    lines.append("")

    # Dropped leakage columns
    lines.append("-" * 78)
    lines.append("2. DROPPED LEAKAGE & TARGET COLUMNS")
    lines.append("-" * 78)
    if dropped_log:
        for item in dropped_log:
            lines.append(f"  [{item['severity']:<12s}] {item['column']:<34s} — {item['reason']}")
    else:
        lines.append("  None dropped.")
    if review_log:
        lines.append("")
        lines.append("  Retained REVIEW columns (verify strictly observed within [0, 5h]):")
        for item in review_log:
            lines.append(f"    [REVIEW] {item['column']:<34s} — {item['reason']}")
    lines.append("")

    # Engineered features
    lines.append("-" * 78)
    lines.append("3. ENGINEERED 0–5H DOMAIN FEATURES")
    lines.append("-" * 78)
    if engineered_features:
        for feat in engineered_features:
            lines.append(f"  + {feat}")
    else:
        lines.append("  No conditional domain interaction columns triggered (raw columns unavailable).")
    lines.append("")

    # Final model feature matrix summary
    lines.append("-" * 78)
    lines.append("4. FINAL PREPROCESSED FEATURE LIST")
    lines.append("-" * 78)
    lines.append(f"Raw numeric inputs     : {len(numeric_cols)}")
    lines.append(f"Raw categorical inputs : {len(categorical_cols)}")
    lines.append(f"Transformed X features : {len(transformed_feature_names)}")
    lines.append("Preprocessing (fit STRICTLY on Train split):")
    lines.append("  - Numeric    : SimpleImputer(median) -> StandardScaler()")
    lines.append("  - Categorical: SimpleImputer(constant='missing') -> OneHotEncoder(handle_unknown='ignore')")
    lines.append("")
    for idx, fname in enumerate(transformed_feature_names, start=1):
        lines.append(f"  {idx:>3d}. {fname}")
    lines.append("")

    # Split audit
    lines.append("-" * 78)
    lines.append("5. TRAIN / VALIDATION / TEST SPLIT SUMMARY (70 / 15 / 15)")
    lines.append("-" * 78)
    lines.append(f"Split strategy: {split_strategy}")
    lines.append("")
    for name in ("Train", "Val", "Test"):
        lines.extend(_summarize_split(name, splits[name]))
    lines.append("")

    # Saved artifacts
    lines.append("-" * 78)
    lines.append("6. SAVED ARTIFACTS")
    lines.append("-" * 78)
    for path in saved_files:
        lines.append(f"  - {_display_path(path)}")
    lines.append("")
    lines.append("=" * 78)
    lines.append("END OF PHASE 2 REPORT — Ready for Phase 3 survival modeling.")
    lines.append("=" * 78)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PyroHorizon Phase 2: Survival target formatting, 0–5h feature engineering & splitting."
    )
    parser.add_argument("--file", type=str, default=None, help="Raw CSV/Parquet path (optional).")
    parser.add_argument("--duration-col", type=str, default=None, help="Explicit duration column name.")
    parser.add_argument("--event-col", type=str, default=None, help="Explicit binary event indicator column.")
    parser.add_argument("--id-col", type=str, default=None, help="Explicit fire/incident ID column.")
    parser.add_argument("--time-col", type=str, default=None, help="Explicit elapsed-hour observation column.")
    parser.add_argument("--extra-drop", nargs="*", default=[], help="Additional leakage columns to drop.")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Random seed for splitting.")
    parser.add_argument(
        "--clip-zero-eps",
        type=float,
        default=None,
        help="If set (e.g., 0.001), clip exact 0-hour durations to this value instead of dropping them.",
    )
    parser.add_argument(
        "--keep-panel",
        action="store_true",
        help="Do not aggregate repeated fire IDs; split using GroupShuffleSplit instead.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    all_files = find_raw_data_files(DATA_RAW_DIR)

    if not all_files and not args.file:
        print_missing_data_notice(DATA_RAW_DIR)
        return 0

    primary_file = select_primary_file(all_files, args.file)
    print(f"[PyroHorizon Phase 2] Loading: {_display_path(primary_file)}")
    raw_df = load_dataset(primary_file)

    # 1. Detect ID column before dropping anything
    id_candidates = detect_id_columns(raw_df, args.id_col)
    id_col = id_candidates[0] if id_candidates else None

    # 2. Format survival targets (duration > 0, binary event)
    df_target, raw_dur_col, raw_evt_col, target_stats = format_survival_target(
        raw_df,
        duration_override=args.duration_col,
        event_override=args.event_col,
        clip_zero_eps=args.clip_zero_eps,
    )

    # 3. Drop leakage / target / raw datetime columns
    df_clean, dropped_log, review_log = drop_leakage_columns(
        df_target,
        raw_duration_col=raw_dur_col,
        raw_event_col=raw_evt_col,
        extra_drop=args.extra_drop,
    )

    # 4. Enforce strict 0–5h observation window & aggregate time-series per fire (if applicable)
    time_col = detect_observation_time_column(df_clean, args.time_col)
    df_window, panel_info, panel_notes = enforce_window_and_aggregate(
        df_clean,
        group_col=id_col,
        time_col=time_col,
        aggregate_panel=not args.keep_panel,
    )

    # 5. Engineer domain 0–5h features
    exclude_from_fe = {"__duration__", "__event__"}
    if id_col is not None:
        exclude_from_fe.add(id_col)
    if time_col is not None and time_col in df_window.columns:
        exclude_from_fe.add(time_col)

    df_feat, engineered_features = engineer_domain_features(df_window, exclude_cols=exclude_from_fe)

    # Drop ID column(s) from model feature matrix X (keep only primary id_col as split metadata)
    id_cols_to_exclude = set(id_candidates) | {"__duration__", "__event__"}
    feature_cols = [c for c in df_feat.columns if c not in id_cols_to_exclude]

    # 6. Leak-free 70 / 15 / 15 split
    train_raw, val_raw, test_raw, split_strategy = split_dataset(df_feat, group_col=id_col, seed=args.seed)

    # 7. Fit preprocessing pipeline STRICTLY on X_train
    # Identify categorical columns consistently before fitting
    cat_cols_pre = [
        c
        for c in feature_cols
        if not train_raw[c].dropna().empty
        and (pd.api.types.is_bool_dtype(train_raw[c]) or not pd.api.types.is_numeric_dtype(train_raw[c]))
    ]
    X_train_fit = _prepare_categorical_cast(train_raw[feature_cols], cat_cols_pre)
    preprocessor, numeric_cols, categorical_cols, out_feature_names = build_and_fit_preprocessor(X_train_fit)

    # 8. Transform all splits using train-fitted preprocessor
    train_proc = transform_split(preprocessor, train_raw, feature_cols, categorical_cols, out_feature_names, id_col)
    val_proc = transform_split(preprocessor, val_raw, feature_cols, categorical_cols, out_feature_names, id_col)
    test_proc = transform_split(preprocessor, test_raw, feature_cols, categorical_cols, out_feature_names, id_col)

    # 9. Save processed splits, fitted preprocessor, and report
    use_parquet = _has_parquet_engine()
    file_format = "parquet" if use_parquet else "csv (parquet engine pyarrow/fastparquet not installed)"

    train_path = save_split_file(train_proc, "train", DATA_PROCESSED_DIR, use_parquet)
    val_path = save_split_file(val_proc, "val", DATA_PROCESSED_DIR, use_parquet)
    test_path = save_split_file(test_proc, "test", DATA_PROCESSED_DIR, use_parquet)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    splits_map = {"Train": train_proc, "Val": val_proc, "Test": test_proc}
    saved_files = [train_path, val_path, test_path, PREPROCESSOR_PATH, REPORT_PATH]
    report_text = build_phase2_report(
        primary_file=primary_file,
        raw_duration_col=raw_dur_col,
        raw_event_col=raw_evt_col,
        id_col=id_col,
        target_stats=target_stats,
        panel_info=panel_info,
        panel_notes=panel_notes,
        dropped_log=dropped_log,
        review_log=review_log,
        engineered_features=engineered_features,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        transformed_feature_names=out_feature_names,
        split_strategy=split_strategy,
        splits=splits_map,
        saved_files=saved_files,
        file_format=file_format,
    )
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    # Concise stdout summary
    print(f"[PyroHorizon Phase 2] Split strategy : {split_strategy}")
    print(f"[PyroHorizon Phase 2] Dropped cols   : {len(dropped_log)} | Engineered: {len(engineered_features)} | Final X features: {len(out_feature_names)}")
    for split_name, split_df in splits_map.items():
        cen_pct = (split_df["event"] == 0).mean() * 100.0
        print(f"  - {split_name:<5s}: {split_df.shape[0]:,} rows x {split_df.shape[1]:,} cols | censoring rate = {cen_pct:.2f}%")
    print(f"[PyroHorizon Phase 2] Format         : {file_format}")
    print(f"[PyroHorizon Phase 2] Preprocessor   : {_display_path(PREPROCESSOR_PATH)}")
    print(f"[PyroHorizon Phase 2] Report         : {_display_path(REPORT_PATH)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
