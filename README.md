# PyroHorizon — Multi-Horizon Wildfire Threat Survival Analysis

Survival analysis project trained on the **WiDS Global Datathon 2026** dataset to forecast the probability that a wildfire threatens an evacuation zone within **12, 24, 48, and 72 hours**, using **only the first 5 hours** of observations after ignition.

## Live Dashboard Preview

![PyroHorizon Streamlit Dashboard](outputs/figures/<img width="1916" height="906" alt="e43ded27-64e2-426a-8ce2-d0658aef06d6" src="https://github.com/user-attachments/assets/40e2e0ff-828c-4d2b-bcda-b7ef03248413" />)

### Cumulative Evacuation-Zone Threat Curve (0–72h)

![Cumulative Evacuation-Zone Threat Curve](outputs/figures/<img width="1502" height="580" alt="08dc8bb8-d2fb-4dfe-b71f-6c5ca97d1474" src="https://github.com/user-attachments/assets/67b16ab0-5444-4a0c-ab42-7f082e0fda40" />)

---

## Problem Statement

Emergency managers rarely have complete information when deciding whether to issue evacuation warnings. Standard binary classification ("will the fire reach a zone?") breaks down on wildfire data for three reasons:

1. **Right-Censoring:** Many wildfires are extinguished or leave the observation window without ever threatening an evacuation zone. Dropping censored fires discards critical signal; treating them as "safe negatives" biases risk estimates downward.
2. **Multi-Horizon Urgency:** Knowing *when* a fire threatens a zone matters as much as *whether* it does. Survival analysis produces a coherent, monotone cumulative threat curve $F(t) = 1 - S(t)$ simultaneously across **12h, 24h, 48h, and 72h**.
3. **Strict Early-Signal Constraint (0–5h Cutoff):** Models are restricted strictly to features observed within the first 5 hours post-ignition. Post-hoc outcomes (final burned area, containment time, total duration, future weather) are explicitly audited and excluded before splitting or modeling.

---

## Architecture & Pipeline

| Phase | Module | Responsibility |
| :--- | :--- | :--- |
| **Phase 1 — EDA & Leakage Audit** | `src/eda.py` | Schema/missingness inspection, duplicate & fire-ID checks, censoring rate, 12h/24h/48h/72h event counts, strict 5-hour leakage audit, and dark-slate diagnostic plots. |
| **Phase 2 — Features & Splitting** | `src/features.py` | Target formatting (`duration > 0`, binary `event`), leakage removal, 0–5h time-series aggregation (`min`, `max`, `mean`, `std`, `last_5h`, `slope_5h`), spread/weather/terrain interactions, stratified/grouped 70/15/15 split, and train-only `ColumnTransformer` preprocessing. |
| **Phase 3 — Evaluation & Baselines** | `src/evaluate.py`, `src/train_baselines.py` | Shared evaluation harness (Harrell's C-index, IPCW C-index, horizon Brier scores, IBS `[12–72h]`, time-dependent ROC-AUC, KM calibration plots, `metrics_log.{json,csv}`), plus **Kaplan-Meier** (`lifelines`) and L2-regularized **Cox PH** (`scikit-survival`). |
| **Phase 4 — Advanced Survival Suite** | `src/train_advanced.py` | Validation-tuned **Random Survival Forest (RSF)**, **Gradient Boosted Survival Analysis (GBSA)**, and **XGBoost AFT** (`objective="survival:aft"`), automatic validation-based winner selection (`models/best_model.joblib` + `models/best_model_meta.json`), and model comparison charts. |
| **Phase 5 — Calibration & SHAP** | *(Planned)* | Post-hoc isotonic probability calibration (`models/calibrator.joblib`), `calibration_before_after.png`, top-15 SHAP feature importance (`feature_importance_top15.png`), and sample fire risk trajectories (`sample_fire_risk_curves.png`). |
| **Phase 6 — Interactive Dashboard** | `app.py` | Dark-slate Streamlit dashboard with preset fire scenarios, 0–5h sidebar sliders, 4 horizon KPI cards with risk badges, smooth 0–72h cumulative threat curve, and technical comparison/explainability tabs (includes automatic Demo Preview Mode before models are trained). |

---

## Results Table

> **Status:** Pending dataset execution. `outputs/reports/metrics_log.json` has not been generated yet because the WiDS Global Datathon 2026 raw files have not been placed in `data/raw/`. No placeholder or synthetic numbers are reported here — populate this table directly from `outputs/reports/metrics_log.json` after running Phases 1–4.

| Model | Split | C-index | IPCW C-idx | IBS [12–72h] | Mean AUC | Brier@12h | Brier@24h | Brier@48h | Brier@72h |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Kaplan-Meier | Test | — | — | — | — | — | — | — | — |
| Cox PH (L2) | Test | — | — | — | — | — | — | — | — |
| Random Survival Forest | Test | — | — | — | — | — | — | — | — |
| GBSA | Test | — | — | — | — | — | — | — | — |
| XGBoost AFT | Test | — | — | — | — | — | — | — | — |

---

## Key Figures

`outputs/figures/` is currently empty until the dataset is added and the scripts are executed. Running Phases 1–4 (and Phase 5 once added) generates these dark-slate figures at the following paths:

| Phase | Expected Path | Description |
| :---: | :--- | :--- |
| Phase 1 | `outputs/figures/missingness.png` | Top missing features audit |
| Phase 1 | `outputs/figures/time_to_event_distribution.png` | Event vs. censored histogram with 12h/24h/48h/72h markers |
| Phase 1 | `outputs/figures/horizon_breakdown.png` | Cumulative event counts across target horizons vs. censored |
| Phase 3 | `outputs/figures/kaplan_meier_baseline.png` | Train-split KM survival curve with 95% CI |
| Phase 3 | `outputs/figures/cox_ph_hazard_ratios.png` | Top 15 Cox PH hazard ratios `exp(coef)` |
| Phase 3 | `outputs/figures/baseline_calibration_kaplan_meier.png` | 2×2 calibration check (Kaplan-Meier) |
| Phase 3 | `outputs/figures/baseline_calibration_cox_ph.png` | 2×2 calibration check (Cox PH) |
| Phase 4 | `outputs/figures/model_comparison_cindex_ibs.png` | Side-by-side Test C-index & IBS comparison |
| Phase 4 | `outputs/figures/model_comparison_horizon_auc.png` | Time-dependent ROC-AUC across 12h, 24h, 48h, and 72h |
| Phase 4 | `outputs/figures/calibration_rsf.png`, `calibration_gbsa.png`, `calibration_xgboost_aft.png` | 2×2 calibration diagnostics for each advanced model |
| Phase 5 | `outputs/figures/calibration_before_after.png`, `feature_importance_top15.png`, `sample_fire_risk_curves.png` | Planned calibration & SHAP explainability plots (embedded by `app.py` once created) |

---

## Project Structure

```text
PyroHorizon/
├── app.py                   # Dark-slate Streamlit dashboard (live + demo preview mode)
├── data/
│   ├── raw/                 # Drop WiDS Global Datathon 2026 CSV/Parquet files here
│   └── processed/           # Train / val / test splits (parquet or csv fallback)
├── models/                  # preprocessor.joblib, cox_ph/rsf/gbsa/xgb_aft, best_model.joblib
├── notebooks/               # Optional exploratory notebooks
├── outputs/
│   ├── figures/             # Generated dark-slate diagnostic & comparison plots
│   └── reports/             # EDA, Phase 2–4 reports, metrics_log.{json,csv}, portfolio_summary.txt
├── src/
│   ├── eda.py               # Phase 1: EDA & 5-hour leakage audit
│   ├── features.py          # Phase 2: 0–5h feature engineering & leak-free splitting
│   ├── evaluate.py          # Phase 3+: Reusable survival evaluation harness
│   ├── train_baselines.py   # Phase 3: Kaplan-Meier & Cox PH baselines
│   └── train_advanced.py    # Phase 4: RSF, GBSA & XGBoost AFT suite
├── requirements.txt
└── README.md
```

---

## Quickstart

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Drop the WiDS Global Datathon 2026 CSV/Parquet files into data/raw/, then run:
python src/eda.py
python src/features.py
python src/train_baselines.py
python src/train_advanced.py

# 4. Launch the interactive dashboard (works immediately in Demo Preview Mode before training)
streamlit run app.py
```

---

## Limitations & Scope Note

- Phase 5 (isotonic calibration & SHAP attribution script) has not yet been implemented in `src/`; `app.py` automatically detects and loads `models/calibrator.joblib` and the Phase 5 plots as soon as they are added.
- Dataset-dependent metrics will populate automatically in `outputs/reports/metrics_log.json` and `outputs/reports/metrics_log.csv` once the WiDS Global Datathon 2026 dataset is placed in `data/raw/`.
