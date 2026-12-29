"""PyroHorizon — Phase 1: Data Inspection, Leakage Audit, and EDA.

Loads raw WiDS Global Datathon 2026 wildfire data (CSV or Parquet) from
`data/raw/`, writes a comprehensive text audit to
`outputs/reports/eda_summary.txt`, and generates dark-slate diagnostic plots in
`outputs/figures/`.

Usage:
    python src/eda.py
    python src/eda.py --file data/raw/train.csv --duration-col time_to_hit_hours --event-col event
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_PATH = REPORTS_DIR / "eda_summary.txt"

SUPPORTED_EXTENSIONS = {".csv", ".parquet", ".pq"}
HORIZONS_HOURS = [12, 24, 48, 72]
OBSERVATION_WINDOW_HOURS = 5

# Dark-slate plotting palette ("PyroHorizon")
THEME = {
    "fig_bg": "#0f172a",
    "ax_bg": "#1e293b",
    "grid": "#334155",
    "border": "#475569",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
    "event": "#f97316",       # fiery orange
    "censored": "#38bdf8",    # cool slate-cyan
    "accent": "#fb7185",      # coral/crimson for warnings & refs
    "highlight": "#facc15",   # amber for reference lines
    "missing": "#f43f5e",     # rose for missingness bars
}


# ---------------------------------------------------------------------------
# Data Discovery & Loading
# ---------------------------------------------------------------------------


def _display_path(path: Path) -> str:
    """Return path relative to PROJECT_ROOT when inside workspace, else full path."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _is_datetime_candidate(series: pd.Series) -> bool:
    """Return True only for datetime or string/object columns safe for to_datetime."""
    return (
        pd.api.types.is_datetime64_any_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    )


def find_raw_data_files(raw_dir: Path) -> list[Path]:
    """Return sorted CSV/Parquet files discovered inside `raw_dir`."""
    if not raw_dir.exists():
        return []
    files = [
        p
        for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files)


def select_primary_file(files: list[Path], override: Optional[str]) -> Path:
    """Choose the primary dataset file (prefer train split when multiple exist)."""
    if override:
        candidate = Path(override)
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        if not candidate.exists():
            raise FileNotFoundError(f"Specified file not found: {candidate}")
        return candidate

    def rank(path: Path) -> tuple[int, str]:
        name = path.stem.lower()
        if "train" in name:
            return (0, name)
        if "sample" in name or "submission" in name:
            return (3, name)
        if "test" in name:
            return (2, name)
        return (1, name)

    return sorted(files, key=rank)[0]


def load_dataset(path: Path) -> pd.DataFrame:
    """Load a CSV or Parquet file into a DataFrame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(path, low_memory=False)
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="latin-1", low_memory=False)
    if suffix in {".parquet", ".pq"}:
        try:
            return pd.read_parquet(path)
        except ImportError as exc:
            raise ImportError(
                "Parquet support requires `pyarrow` or `fastparquet`. "
                "Install one via `pip install pyarrow`."
            ) from exc
    raise ValueError(f"Unsupported file format: {path.suffix}")


def print_missing_data_instructions(raw_dir: Path) -> None:
    """Print clear setup instructions when no raw dataset is found."""
    rel_raw = raw_dir.relative_to(PROJECT_ROOT)
    message = f"""
========================================================================
PyroHorizon — Phase 1 EDA Check: No Dataset Found
========================================================================
No CSV or Parquet files were detected in:
    {rel_raw}/  ({raw_dir})

Next step to run Phase 1 EDA:
  1. Download the WiDS Global Datathon 2026 dataset files (e.g., train.csv,
     test.csv, or .parquet equivalents).
  2. Drop them directly into:
         {raw_dir}
  3. Re-run:
         python src/eda.py

Optional overrides if auto-detection picks the wrong file or columns:
    python src/eda.py --file data/raw/<filename> \\
        --duration-col <time_to_event_col> \\
        --event-col <event_indicator_col> \\
        --id-col <fire_id_col>
========================================================================
""".strip("\n")
    print(message)


# ---------------------------------------------------------------------------
# Schema, Missingness, Duplicates, and IDs
# ---------------------------------------------------------------------------


def build_schema_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build a per-column schema, cardinality, and missingness summary."""
    n_rows = max(len(df), 1)
    records = []
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        non_null = int(series.notna().sum())
        nunique = int(series.nunique(dropna=True))
        records.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "non_null": non_null,
                "missing": missing,
                "missing_pct": (missing / n_rows) * 100.0,
                "nunique": nunique,
            }
        )
    return pd.DataFrame(records)


def detect_id_columns(df: pd.DataFrame, override: Optional[str] = None) -> list[str]:
    """Identify likely record/fire identifier columns."""
    if override:
        if override not in df.columns:
            raise ValueError(f"Specified --id-col '{override}' not found in dataset.")
        return [override]

    id_pattern = re.compile(
        r"(^id$|_id$|^uid$|^uuid$|fire_?id|event_?id|incident_?id|record_?id|sample_?id)",
        re.IGNORECASE,
    )
    candidates = [col for col in df.columns if id_pattern.search(col)]
    return candidates


def format_duplicates_and_ids(df: pd.DataFrame, id_cols: list[str]) -> list[str]:
    """Summarize exact duplicate rows and unique counts for candidate ID columns."""
    lines: list[str] = []
    n_rows = len(df)
    dup_rows = int(df.duplicated().sum())
    dup_pct = (dup_rows / max(n_rows, 1)) * 100.0
    lines.append(f"Total rows             : {n_rows:,}")
    lines.append(f"Exact duplicate rows   : {dup_rows:,} ({dup_pct:.2f}%)")

    if not id_cols:
        lines.append("Candidate ID columns   : None detected automatically.")
        return lines

    lines.append("Candidate ID columns   :")
    for col in id_cols:
        series = df[col]
        n_unique = int(series.nunique(dropna=True))
        n_null = int(series.isna().sum())
        n_dups = int(series.duplicated(keep=False).sum()) if n_unique < len(series) else 0
        structure = (
            "1 row per ID (cross-sectional)"
            if n_unique == (len(series) - n_null)
            else f"Repeated IDs detected ({n_rows / max(n_unique, 1):.2f} rows/ID avg — verify panel/time-series structure)"
        )
        lines.append(
            f"  - {col:<28s} unique={n_unique:,}  nulls={n_null:,}  "
            f"rows_in_dup_ids={n_dups:,}  [{structure}]"
        )
    return lines


# ---------------------------------------------------------------------------
# Target & Survival Structure Audit
# ---------------------------------------------------------------------------


@dataclass
class SurvivalAudit:
    duration_col: Optional[str]
    event_col: Optional[str]
    duration_unit: str
    duration_hours: Optional[pd.Series]
    event_binary: Optional[pd.Series]
    duration_candidates: list[str]
    event_candidates: list[str]
    notes: list[str]


def _score_duration_column(col: str, series: pd.Series) -> int:
    name = col.lower()
    if not pd.api.types.is_numeric_dtype(series):
        return 0
    score = 0
    if any(k in name for k in ("time_to_hit", "time_to_event", "t_event", "time_to_threat", "time_to_evac")):
        score += 10
    elif any(k in name for k in ("duration", "survival_time", "tte", "elapsed_to", "hours_to")):
        score += 7
    elif re.search(r"(^|_)(time|hours|days|mins|minutes)(_|$)", name):
        # Avoid pure clock/timestamp/hour-of-day columns
        if any(bad in name for bad in ("ignition", "start", "hour_of_day", "timestamp", "created", "obs_hour", "window")):
            return 0
        score += 3
    if any(u in name for u in ("hour", "_hr", "_h$", "day", "min", "sec")):
        score += 1
    non_null = series.dropna()
    if len(non_null) == 0:
        return 0
    if (non_null < 0).any():
        score = max(score - 2, 0)
    return score


def _is_binary_like(series: pd.Series) -> bool:
    vals = set(series.dropna().unique().tolist())
    if not vals or len(vals) > 2:
        return False
    allowed = {0, 1, 0.0, 1.0, True, False, "0", "1", "true", "false", "yes", "no"}
    return all((v.lower() if isinstance(v, str) else v) in allowed for v in vals)


def _score_event_column(col: str, series: pd.Series) -> int:
    if not _is_binary_like(series):
        return 0
    name = col.lower()
    score = 0
    if name in {"event", "evac_event", "hit", "is_hit", "target", "status", "censored", "is_censored"}:
        score += 10
    elif any(k in name for k in ("event", "threat", "evac", "hit_", "_hit", "occurred", "reached", "censor", "observed")):
        score += 7
    elif any(k in name for k in ("target", "label", "flag", "status", "outcome")):
        score += 4
    return score


def _infer_duration_unit(col_name: str, series: pd.Series) -> tuple[str, float]:
    """Infer unit label and multiplier to convert duration values to hours."""
    name = col_name.lower()
    if re.search(r"(hour|_hr|_hrs|_h$)", name):
        return "hours", 1.0
    if re.search(r"(minute|_min|_mins)", name):
        return "minutes (converted to hours)", 1.0 / 60.0
    if re.search(r"(second|_sec|_secs)", name):
        return "seconds (converted to hours)", 1.0 / 3600.0
    if re.search(r"(day|_days|_d$)", name):
        return "days (converted to hours)", 24.0
    median_val = float(series.dropna().median()) if series.notna().any() else 0.0
    if median_val > 5000:
        return "unknown (likely minutes/seconds — assumed hours; verify!)", 1.0
    return "unknown (assumed hours; verify units!)", 1.0


def _coerce_event_binary(col_name: str, series: pd.Series) -> tuple[pd.Series, list[str]]:
    """Convert binary-like event indicator to 1=event, 0=censored."""
    notes: list[str] = []
    mapping = {
        0: 0, 1: 1, 0.0: 0, 1.0: 1, False: 0, True: 1,
        "0": 0, "1": 1, "false": 0, "true": 1, "no": 0, "yes": 1,
    }
    coerced = series.map(lambda v: mapping.get(v.lower() if isinstance(v, str) else v, np.nan))
    coerced = pd.to_numeric(coerced, errors="coerce")
    if "censor" in col_name.lower():
        notes.append(
            f"Column '{col_name}' name implies censoring indicator; inverted (1 - value) "
            "so 1=event and 0=censored. Verify coding!"
        )
        coerced = 1.0 - coerced
    return coerced, notes


def audit_survival_targets(
    df: pd.DataFrame,
    duration_override: Optional[str] = None,
    event_override: Optional[str] = None,
) -> SurvivalAudit:
    """Detect duration/event columns and prepare survival audit arrays."""
    notes: list[str] = []

    dur_scores = sorted(
        ((c, _score_duration_column(c, df[c])) for c in df.columns),
        key=lambda x: x[1],
        reverse=True,
    )
    evt_scores = sorted(
        ((c, _score_event_column(c, df[c])) for c in df.columns),
        key=lambda x: x[1],
        reverse=True,
    )
    dur_candidates = [c for c, s in dur_scores if s > 0]
    evt_candidates = [c for c, s in evt_scores if s > 0]

    if duration_override:
        if duration_override not in df.columns:
            raise ValueError(f"Specified --duration-col '{duration_override}' not found.")
        duration_col = duration_override
    else:
        duration_col = dur_candidates[0] if dur_candidates else None

    if event_override:
        if event_override not in df.columns:
            raise ValueError(f"Specified --event-col '{event_override}' not found.")
        event_col = event_override
    else:
        event_col = next((c for c in evt_candidates if c != duration_col), None)

    duration_unit = "n/a"
    duration_hours: Optional[pd.Series] = None
    event_binary: Optional[pd.Series] = None

    if duration_col is not None:
        raw_dur = pd.to_numeric(df[duration_col], errors="coerce")
        duration_unit, factor = _infer_duration_unit(duration_col, raw_dur)
        duration_hours = raw_dur * factor
        if (raw_dur.dropna() < 0).any():
            notes.append(f"WARNING: Negative values detected in duration column '{duration_col}'.")
        if (raw_dur.dropna() == 0).any():
            n_zero = int((raw_dur == 0).sum())
            notes.append(f"INFO: {n_zero:,} rows have duration == 0 (check immediate/pre-ignition events).")

    if event_col is not None:
        event_binary, evt_notes = _coerce_event_binary(event_col, df[event_col])
        notes.extend(evt_notes)

    if duration_col is None:
        notes.append("Could not auto-detect a duration (time-to-event) column. Re-run with --duration-col.")
    if event_col is None:
        notes.append("Could not auto-detect a binary event indicator column. Re-run with --event-col.")

    return SurvivalAudit(
        duration_col=duration_col,
        event_col=event_col,
        duration_unit=duration_unit,
        duration_hours=duration_hours,
        event_binary=event_binary,
        duration_candidates=dur_candidates[:5],
        event_candidates=evt_candidates[:5],
        notes=notes,
    )


def format_survival_audit(audit: SurvivalAudit) -> list[str]:
    """Format survival structure statistics, censoring rate, and horizon counts."""
    lines: list[str] = []
    lines.append(f"Detected duration column : {audit.duration_col or 'NONE'}")
    lines.append(f"Duration candidates      : {audit.duration_candidates or 'none'}")
    lines.append(f"Detected event column    : {audit.event_col or 'NONE'}")
    lines.append(f"Event candidates         : {audit.event_candidates or 'none'}")
    lines.append(f"Duration unit inference  : {audit.duration_unit}")

    for note in audit.notes:
        lines.append(f"  * {note}")

    if audit.event_binary is None:
        return lines

    evt_valid = audit.event_binary.dropna()
    n_total = len(evt_valid)
    n_events = int((evt_valid == 1).sum())
    n_censored = int((evt_valid == 0).sum())
    censor_rate = (n_censored / max(n_total, 1)) * 100.0
    event_rate = (n_events / max(n_total, 1)) * 100.0

    lines.append("")
    lines.append(f"Valid target rows        : {n_total:,}")
    lines.append(f"Events (event=1)         : {n_events:,} ({event_rate:.2f}%)")
    lines.append(f"Censored (event=0)       : {n_censored:,} ({censor_rate:.2f}%)")

    if audit.duration_hours is None:
        return lines

    pair = pd.DataFrame({"t": audit.duration_hours, "e": audit.event_binary}).dropna()
    lines.append(f"Complete (t, e) pairs    : {len(pair):,}")

    # Quantiles split by event vs. censored
    quantiles = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    lines.append("")
    lines.append("Duration distribution (hours):")
    for label, sub in [("All", pair["t"]), ("Events (e=1)", pair.loc[pair["e"] == 1, "t"]), ("Censored (e=0)", pair.loc[pair["e"] == 0, "t"])]:
        if len(sub) == 0:
            lines.append(f"  {label:<16s}: no rows")
            continue
        qs = sub.quantile(quantiles)
        lines.append(
            f"  {label:<16s}: n={len(sub):,} | min={qs[0.0]:.2f} | p10={qs[0.1]:.2f} | "
            f"p25={qs[0.25]:.2f} | med={qs[0.5]:.2f} | p75={qs[0.75]:.2f} | "
            f"p90={qs[0.9]:.2f} | p95={qs[0.95]:.2f} | max={qs[1.0]:.2f}"
        )

    # Check if any events occurred inside the 5h observation window itself
    n_pre_window = int(((pair["e"] == 1) & (pair["t"] <= OBSERVATION_WINDOW_HOURS)).sum())
    if n_pre_window > 0:
        lines.append("")
        lines.append(
            f"  [!] OBSERVATION-WINDOW NOTE: {n_pre_window:,} events have time <= "
            f"{OBSERVATION_WINDOW_HOURS}h. Verify landmarking/inclusion rules before modeling!"
        )

    # Horizon breakdown (12h, 24h, 48h, 72h)
    lines.append("")
    lines.append("Cumulative horizon breakdown:")
    lines.append(
        f"  {'Horizon':>8s} | {'Events <= H':>11s} | {'% Total':>8s} | "
        f"{'Censored <= H':>13s} | {'At Risk > H':>11s}"
    )
    lines.append("  " + "-" * 63)
    denom = max(len(pair), 1)
    for h in HORIZONS_HOURS:
        ev_h = int(((pair["e"] == 1) & (pair["t"] <= h)).sum())
        cen_h = int(((pair["e"] == 0) & (pair["t"] <= h)).sum())
        at_risk = int((pair["t"] > h).sum())
        lines.append(
            f"  {h:>7d}h | {ev_h:>11,} | {(ev_h / denom) * 100:>7.2f}% | "
            f"{cen_h:>13,} | {at_risk:>11,}"
        )

    return lines


# ---------------------------------------------------------------------------
# Strict 5-Hour Window / Data Leakage Audit
# ---------------------------------------------------------------------------

HIGH_RISK_PATTERNS: list[tuple[str, str]] = [
    (r"(final|ultimate|total)_?(area|acres|hectares|size|burn|burned|perimeter|spread)", "Final/total fire size outcome"),
    (r"(burned|burnt)_?(area|acres|hectares|total)", "Burned area (often post-hoc outcome)"),
    (r"(contain|containment|control|extinguish|out_time|resolved|closed|end_time|end_date)", "Containment / fire-end information"),
    (r"(total|fire|incident|full|overall)_?(duration|lifetime|hours|days)", "Total fire duration"),
    (r"(max|peak)_?(size|area|acres|spread|frp|intensity|perimeter|growth)", "Max/peak aggregate over full fire lifetime (check if capped at 5h!)"),
    (r"(future|forecast|post_|after_|next_|subsequent|downstream)", "Potential future / post-window information"),
    (r"(evac|threat|hit|arrival|impact)_?(time|hour|date|ts|timestamp|order|zone_hit)", "Target-adjacent timing / evacuation outcome"),
    (r"(damage|destroyed|structures_lost|fatality|fatalities|cost|suppression_cost)", "Post-incident impact/damage metric"),
]

MEDIUM_RISK_PATTERNS: list[tuple[str, str]] = [
    (r"(weather|wind|temp|humidity|rh|precip|rain|vpd|fuel|ndvi|drought).*(mean|max|min|sum|avg|std)", "Weather/environmental aggregate — verify computed strictly on [0, 5h]"),
    (r"(date|time|ts|timestamp|updated|modified|reported)", "Timestamp column — verify <= ignition + 5h before using"),
    (r"(spread|growth|area|perimeter|rate|frp).*(mean|avg|sum|std|delta|slope)", "Dynamic fire aggregate — verify computed strictly on [0, 5h]"),
]

POST_5H_TOKEN_REGEX = re.compile(
    r"(?:^|[_\-\s])(?:t\+?|hr?|hour|lag|lead|window|cum|spread|dist|area|growth)?\s*"
    r"(\d+)\s*(?:h|hr|hrs|hour|hours)(?:$|[_\-\s])",
    re.IGNORECASE,
)


def audit_leakage(
    df: pd.DataFrame,
    duration_col: Optional[str],
    event_col: Optional[str],
) -> list[dict[str, str]]:
    """Flag columns that may leak post-5-hour or target information."""
    findings: list[dict[str, str]] = []
    target_cols = {c for c in (duration_col, event_col) if c is not None}

    for col in df.columns:
        if col in target_cols:
            findings.append(
                {
                    "column": col,
                    "severity": "TARGET",
                    "reason": "Survival target column — exclude from model features X.",
                }
            )
            continue

        low = col.lower()
        matched_high = False
        for pattern, reason in HIGH_RISK_PATTERNS:
            if re.search(pattern, low):
                findings.append({"column": col, "severity": "HIGH", "reason": reason})
                matched_high = True
                break
        if matched_high:
            continue

        # Check explicit hour markers > 5h (e.g., wind_12h, area_24h, h6, hour_8)
        hour_hits = [int(m.group(1)) for m in POST_5H_TOKEN_REGEX.finditer(low)]
        post_5h = [h for h in hour_hits if h > OBSERVATION_WINDOW_HOURS]
        if post_5h:
            findings.append(
                {
                    "column": col,
                    "severity": "HIGH",
                    "reason": f"Name references hour marker(s) {post_5h}h > {OBSERVATION_WINDOW_HOURS}h observation window.",
                }
            )
            continue

        # Check datetime / timestamp columns that could carry post-5h info
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            findings.append(
                {
                    "column": col,
                    "severity": "REVIEW",
                    "reason": "Datetime column — verify all timestamps are <= ignition + 5h.",
                }
            )
            continue

        for pattern, reason in MEDIUM_RISK_PATTERNS:
            if re.search(pattern, low):
                findings.append({"column": col, "severity": "REVIEW", "reason": reason})
                break

    # Check if any timestamp columns span > 5h relative to an ignition column
    ignition_cols = [
        c for c in df.columns
        if ("ignition" in c.lower() or "start_time" in c.lower()) and _is_datetime_candidate(df[c])
    ]
    if ignition_cols:
        ign_col = ignition_cols[0]
        ign_dt = pd.to_datetime(df[ign_col], errors="coerce")
        if ign_dt.notna().any():
            for col in df.columns:
                if col == ign_col or col in target_cols or not _is_datetime_candidate(df[col]):
                    continue
                if any(k in col.lower() for k in ("time", "date", "ts")):
                    other_dt = pd.to_datetime(df[col], errors="coerce")
                    if other_dt.notna().any():
                        diff_hours = (other_dt - ign_dt).dt.total_seconds() / 3600.0
                        pct_over = float((diff_hours.dropna() > OBSERVATION_WINDOW_HOURS).mean() * 100.0)
                        if pct_over > 0:
                            findings.append(
                                {
                                    "column": col,
                                    "severity": "HIGH",
                                    "reason": (
                                        f"{pct_over:.1f}% of rows are > {OBSERVATION_WINDOW_HOURS}h after "
                                        f"'{ign_col}' (max delta={diff_hours.max():.1f}h)."
                                    ),
                                }
                            )

    severity_order = {"TARGET": 0, "HIGH": 1, "REVIEW": 2}
    findings.sort(key=lambda r: (severity_order.get(r["severity"], 9), r["column"]))
    return findings


def format_leakage_audit(findings: list[dict[str, str]]) -> list[str]:
    """Render leakage findings cleanly for the EDA text report."""
    lines: list[str] = []
    if not findings:
        lines.append("No suspicious post-5h or outcome-leakage columns detected by heuristics.")
        lines.append("Manual domain review of every feature's collection window is still required!")
        return lines

    counts = {}
    for item in findings:
        counts[item["severity"]] = counts.get(item["severity"], 0) + 1
    lines.append(
        f"Flagged columns: {len(findings)} total "
        f"(TARGET={counts.get('TARGET', 0)}, HIGH={counts.get('HIGH', 0)}, REVIEW={counts.get('REVIEW', 0)})"
    )
    lines.append("Rule: Features MUST be strictly observed within [0, 5] hours after ignition.")
    lines.append("")
    for item in findings:
        lines.append(f"  [{item['severity']:<6s}] {item['column']:<34s} — {item['reason']}")
    return lines


# ---------------------------------------------------------------------------
# Dark-Slate Diagnostic Plots
# ---------------------------------------------------------------------------


def _apply_dark_slate_style(fig: plt.Figure, ax: plt.Axes) -> None:
    """Apply cohesive dark-slate theme to a matplotlib figure and axis."""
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


def plot_missingness(schema_df: pd.DataFrame, out_path: Path, top_n: int = 25) -> None:
    """Save horizontal bar chart of top missing features."""
    missing_df = schema_df[schema_df["missing"] > 0].sort_values("missing_pct", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(10, max(5, min(9, 0.35 * max(len(missing_df), 4) + 2))))
    _apply_dark_slate_style(fig, ax)

    if missing_df.empty:
        ax.text(
            0.5, 0.5,
            "No missing values detected in dataset",
            ha="center", va="center", fontsize=13, color=THEME["censored"],
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("PyroHorizon — Missing Feature Audit (Top Missing Features)", fontsize=13, fontweight="bold", pad=12)
    else:
        plot_df = missing_df.sort_values("missing_pct", ascending=True)
        bars = ax.barh(plot_df["column"], plot_df["missing_pct"], color=THEME["missing"], alpha=0.9, edgecolor="#fda4af", linewidth=0.4)
        ax.set_xlabel("Missing Values (%)", fontsize=10)
        ax.set_title(
            f"PyroHorizon — Top {len(plot_df)} Features with Missing Values",
            fontsize=13, fontweight="bold", pad=12,
        )
        x_max = max(float(plot_df["missing_pct"].max()) * 1.18, 5.0)
        ax.set_xlim(0, x_max)
        for bar, (_, row) in zip(bars, plot_df.iterrows()):
            ax.text(
                bar.get_width() + x_max * 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{row['missing_pct']:.1f}% ({int(row['missing']):,})",
                va="center", fontsize=8, color=THEME["text"],
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)


def plot_time_to_event_distribution(audit: SurvivalAudit, out_path: Path) -> None:
    """Save histogram of time-to-event split by censored vs. event with horizon lines."""
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    _apply_dark_slate_style(fig, ax)

    if audit.duration_hours is None or audit.event_binary is None:
        ax.text(
            0.5, 0.5,
            "Duration or event column not detected.\nRe-run with --duration-col and --event-col.",
            ha="center", va="center", fontsize=12, color=THEME["muted"],
            transform=ax.transAxes,
        )
        ax.set_title("PyroHorizon — Time-to-Event Distribution", fontsize=13, fontweight="bold", pad=12)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
        plt.close(fig)
        return

    pair = pd.DataFrame({"t": audit.duration_hours, "e": audit.event_binary}).dropna()
    events = pair.loc[pair["e"] == 1, "t"]
    censored = pair.loc[pair["e"] == 0, "t"]

    upper = float(pair["t"].max()) if len(pair) else 72.0
    bins = np.linspace(0, max(upper, 72.0), 40)

    ax.hist(
        censored, bins=bins, alpha=0.65, color=THEME["censored"],
        edgecolor="#0f172a", linewidth=0.5, label=f"Censored (n={len(censored):,})",
    )
    ax.hist(
        events, bins=bins, alpha=0.75, color=THEME["event"],
        edgecolor="#0f172a", linewidth=0.5, label=f"Event: Threatens Zone (n={len(events):,})",
    )

    # Vertical reference lines at 12h, 24h, 48h, 72h
    y_top = ax.get_ylim()[1]
    for h in HORIZONS_HOURS:
        ax.axvline(h, color=THEME["highlight"], linestyle="--", linewidth=1.25, alpha=0.9)
        ax.text(
            h, y_top * 0.96, f" {h}h", color=THEME["highlight"],
            fontsize=8.5, fontweight="bold", va="top", ha="left",
        )

    ax.set_xlabel("Time to Event / Censoring (Hours)", fontsize=10)
    ax.set_ylabel("Number of Wildfires", fontsize=10)
    ax.set_title(
        "PyroHorizon — Time-to-Event Distribution (Event vs. Censored)",
        fontsize=13, fontweight="bold", pad=12,
    )
    legend = ax.legend(facecolor=THEME["fig_bg"], edgecolor=THEME["border"], fontsize=9, loc="upper right")
    for text in legend.get_texts():
        text.set_color(THEME["text"])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)


def plot_horizon_breakdown(audit: SurvivalAudit, out_path: Path) -> None:
    """Save bar chart of cumulative event counts at 12h, 24h, 48h, 72h vs. censored."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    _apply_dark_slate_style(fig, ax)

    if audit.duration_hours is None or audit.event_binary is None:
        ax.text(
            0.5, 0.5,
            "Duration or event column not detected.\nRe-run with --duration-col and --event-col.",
            ha="center", va="center", fontsize=12, color=THEME["muted"],
            transform=ax.transAxes,
        )
        ax.set_title("PyroHorizon — Cumulative Horizon Breakdown", fontsize=13, fontweight="bold", pad=12)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
        plt.close(fig)
        return

    pair = pd.DataFrame({"t": audit.duration_hours, "e": audit.event_binary}).dropna()
    total = max(len(pair), 1)
    n_censored_all = int((pair["e"] == 0).sum())

    labels = [f"<= {h}h" for h in HORIZONS_HOURS] + ["Censored\n(No Hit Observed)"]
    counts = [int(((pair["e"] == 1) & (pair["t"] <= h)).sum()) for h in HORIZONS_HOURS] + [n_censored_all]
    colors = [THEME["event"]] * len(HORIZONS_HOURS) + [THEME["censored"]]

    bars = ax.bar(labels, counts, color=colors, edgecolor="#0f172a", linewidth=0.8, width=0.62, alpha=0.9)
    y_max = max(max(counts) * 1.18, 10)
    ax.set_ylim(0, y_max)

    for bar, count in zip(bars, counts):
        pct = (count / total) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + y_max * 0.02,
            f"{count:,}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=9, fontweight="bold", color=THEME["text"],
        )

    ax.set_ylabel("Number of Wildfires", fontsize=10)
    ax.set_title(
        f"PyroHorizon — Cumulative Events by Horizon vs. Censored (n={len(pair):,})",
        fontsize=13, fontweight="bold", pad=12,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=THEME["fig_bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report Generation & CLI
# ---------------------------------------------------------------------------


def build_report_text(
    primary_file: Path,
    all_files: list[Path],
    df: pd.DataFrame,
    schema_df: pd.DataFrame,
    id_cols: list[str],
    audit: SurvivalAudit,
    leakage_findings: list[dict[str, str]],
) -> str:
    """Assemble the complete plain-text EDA & audit report."""
    lines: list[str] = []
    mem_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)

    lines.append("=" * 76)
    lines.append("PyroHorizon — Phase 1 EDA, Survival Structure & Leakage Audit Report")
    lines.append("=" * 76)
    lines.append(f"Generated at           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Primary dataset        : {_display_path(primary_file)}")
    lines.append(f"All discovered files   : {[_display_path(p) for p in all_files]}")
    lines.append(f"Dataset shape          : {df.shape[0]:,} rows x {df.shape[1]:,} columns")
    lines.append(f"Memory usage           : {mem_mb:.2f} MB")
    lines.append(f"Observation window     : First {OBSERVATION_WINDOW_HOURS} hours post-ignition")
    lines.append(f"Forecast horizons      : {HORIZONS_HOURS} hours")
    lines.append("")

    # Section 1: Schema & Missingness
    lines.append("-" * 76)
    lines.append("1. SCHEMA, DTYPES & MISSING VALUES")
    lines.append("-" * 76)
    total_missing_cols = int((schema_df["missing"] > 0).sum())
    lines.append(f"Columns with any missing values: {total_missing_cols} / {len(schema_df)}")
    lines.append("")
    lines.append(
        f"  {'Column':<34s} | {'Dtype':<12s} | {'Missing':>9s} | {'Miss %':>7s} | {'Unique':>9s}"
    )
    lines.append("  " + "-" * 82)
    for _, row in schema_df.sort_values(["missing_pct", "column"], ascending=[False, True]).iterrows():
        lines.append(
            f"  {str(row['column']):<34s} | {str(row['dtype']):<12s} | "
            f"{int(row['missing']):>9,} | {row['missing_pct']:>6.2f}% | {int(row['nunique']):>9,}"
        )
    lines.append("")

    # Section 2: Duplicates & IDs
    lines.append("-" * 76)
    lines.append("2. DUPLICATE ROWS & UNIQUE ID / FIRE ID CHECK")
    lines.append("-" * 76)
    lines.extend(format_duplicates_and_ids(df, id_cols))
    lines.append("")

    # Section 3: Survival Structure Audit
    lines.append("-" * 76)
    lines.append("3. TARGET & SURVIVAL STRUCTURE AUDIT")
    lines.append("-" * 76)
    lines.extend(format_survival_audit(audit))
    lines.append("")

    # Section 4: 5-Hour Window & Leakage Audit
    lines.append("-" * 76)
    lines.append("4. STRICT 5-HOUR WINDOW / DATA LEAKAGE AUDIT")
    lines.append("-" * 76)
    lines.extend(format_leakage_audit(leakage_findings))
    lines.append("")

    # Section 5: Saved Artifacts
    lines.append("-" * 76)
    lines.append("5. GENERATED DIAGNOSTIC PLOTS")
    lines.append("-" * 76)
    lines.append("  - outputs/figures/missingness.png")
    lines.append("  - outputs/figures/time_to_event_distribution.png")
    lines.append("  - outputs/figures/horizon_breakdown.png")
    lines.append("")
    lines.append("=" * 76)
    lines.append("END OF REPORT — Review leakage flags & column units before modeling.")
    lines.append("=" * 76)
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PyroHorizon Phase 1 EDA, survival target audit, and leakage check."
    )
    parser.add_argument("--file", type=str, default=None, help="Path to raw CSV/Parquet file (optional).")
    parser.add_argument("--duration-col", type=str, default=None, help="Explicit duration (time-to-event) column.")
    parser.add_argument("--event-col", type=str, default=None, help="Explicit binary event indicator column.")
    parser.add_argument("--id-col", type=str, default=None, help="Explicit fire/record ID column.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    all_files = find_raw_data_files(DATA_RAW_DIR)

    if not all_files and not args.file:
        print_missing_data_instructions(DATA_RAW_DIR)
        return 0

    primary_file = select_primary_file(all_files, args.file)
    print(f"[PyroHorizon EDA] Loading: {_display_path(primary_file)}")
    df = load_dataset(primary_file)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    schema_df = build_schema_table(df)
    id_cols = detect_id_columns(df, args.id_col)
    audit = audit_survival_targets(df, args.duration_col, args.event_col)
    leakage_findings = audit_leakage(df, audit.duration_col, audit.event_col)

    # Save diagnostic plots
    plot_missingness(schema_df, FIGURES_DIR / "missingness.png")
    plot_time_to_event_distribution(audit, FIGURES_DIR / "time_to_event_distribution.png")
    plot_horizon_breakdown(audit, FIGURES_DIR / "horizon_breakdown.png")

    # Save summary report
    report_text = build_report_text(
        primary_file=primary_file,
        all_files=all_files if all_files else [primary_file],
        df=df,
        schema_df=schema_df,
        id_cols=id_cols,
        audit=audit,
        leakage_findings=leakage_findings,
    )
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(f"[PyroHorizon EDA] Shape: {df.shape[0]:,} rows x {df.shape[1]:,} cols")
    print(f"[PyroHorizon EDA] Duration col: {audit.duration_col} | Event col: {audit.event_col}")
    print(f"[PyroHorizon EDA] Leakage flags: {len(leakage_findings)}")
    print(f"[PyroHorizon EDA] Report saved to: {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    print("[PyroHorizon EDA] Plots saved to: outputs/figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
