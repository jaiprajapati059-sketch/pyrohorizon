# PyroHorizon — Multi-Horizon Wildfire Threat Survival Analysis

Survival analysis project trained on the **WiDS Global Datathon 2026** dataset (`train=154`, `val=33`, `test=34`, `36` engineered/preprocessed features) to forecast the probability that a wildfire threatens an evacuation zone within **12, 24, 48, and 72 hours**, using **only the first 5 hours** of observations after ignition.

---

## Problem Statement

Emergency managers rarely have complete information when deciding whether to issue evacuation warnings. Standard binary classification breaks down on wildfire data for three reasons:

1. **Right-Censoring:** ~68% of fires in this dataset (`val=69.7%`, `test=67.6%`) are censored without an observed evacuation-zone threat. Dropping censored fires discards critical signal; treating them as "safe negatives" biases risk estimates downward.
2. **Multi-Horizon Urgency:** Knowing *when* a fire threatens a zone matters as much as *whether* it does. Survival analysis produces a coherent, monotone cumulative threat curve $F(t) = 1 - S(t)$ across **12h, 24h, 48h, and 72h**.
3. **Strict Early-Signal Constraint (0–5h Cutoff):** Models are restricted strictly to features observed within the first 5 hours post-ignition. Post-hoc outcomes (final burned area, containment time, total duration, future weather) are audited and excluded before splitting or modeling.

---

## Architecture & Pipeline

| Phase | Module | Responsibility |
| :--- | :--- | :--- |
| **Phase 1 — EDA & Leakage Audit** | `src/eda.py` | Schema/missingness check, duplicate & fire-ID audit, censoring rate, horizon counts, strict 5-hour leakage audit, and dark-slate diagnostic plots. |
| **Phase 2 — Features & Splitting** | `src/features.py` | Survival target formatting (`duration`, `event`), leakage removal, domain features (e.g., `shape_compactness_index`, `inv_dist_to_zone_risk`), stratified 70/15/15 split, and train-only `ColumnTransformer` preprocessing (`models/preprocessor.joblib`). |
| **Phase 3 — Evaluation & Baseline** | `src/evaluate.py`, `src/train_baselines.py` | Shared evaluation harness and **Kaplan-Meier** population baseline (`lifelines`). |
| **Phase 4 — Multi-Model Survival Suite** | `src/train_advanced.py` | Validation-tuned **Cox PH** (`lifelines.CoxPHFitter`), **Weibull AFT** (`lifelines.WeibullAFTFitter`), and **XGBoost AFT** (`objective="survival:aft"`, `logistic`, `scale=1.5`, `best_iteration=269`) using zero `sksurv` DLL imports (Application Control safe on Windows). Winner selected strictly on validation IBS + IPCW C-index (`models/best_model.joblib`). |
| **Phase 5 — Calibration & SHAP** | `src/calibrate_and_explain.py` | Per-horizon IPCW-weighted `IsotonicRegression` calibration (`models/calibrator.joblib`), strict monotonicity enforcement, `SHAP TreeExplainer` global feature importance, and Low/Moderate/High-risk sample fire trajectories. |
| **Phase 6 — Interactive Dashboard** | `app.py` | Dark-slate Streamlit dashboard supporting live `xgb_aft`, `lifelines_cox_ph`, and `lifelines_weibull_aft` inference (plus Demo Preview fallback), top-SHAP sidebar sliders, preset scenarios, 4 horizon KPI cards, and technical tabs. |

---

## Results Table (Exact Values from `outputs/reports/metrics_log.json`)

> **Follow-up support note:** Maximum observed follow-up duration is `66.99h` (`train`), `66.73h` (`val`), and `66.79h` (`test`). Consequently, IPCW C-index is truncated to `tau = 66.99h` and **72h** IPCW Brier/AUC are honestly reported as `n/a` (beyond follow-up support).

### TEST Split (`n = 34`, `11` events, `67.6%` censored)

| Model | C-index | IPCW C-idx | IBS [12–67h] | Mean AUC | Brier@12h | Brier@24h | Brier@48h | Brier@72h | AUC@12h | AUC@24h | AUC@48h | Mono |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Kaplan-Meier | `0.5000` | `0.5000` | `0.2039` | `0.5000` | `0.1680` | `0.1805` | `0.2306` | `n/a` | `0.5000` | `0.5000` | `0.5000` | OK |
| Cox PH (`lifelines`) | `0.9018` | `0.9002` | `0.1313` | `0.9373` | `0.1139` | `0.1219` | `0.1421` | `n/a` | `0.9147` | `0.9281` | `0.9691` | OK |
| Weibull AFT (`lifelines`) | `0.9053` | `0.9033` | `0.1253` | `0.9331` | `0.1143` | `0.1197` | `0.1278` | `n/a` | `0.9200` | `0.9161` | `0.9631` | OK |
| **XGBoost AFT** *(Winner)* | **`0.9123`** | **`0.9206`** | **`0.0608`** | **`0.9401`** | **`0.0979`** | **`0.0866`** | **`0.0269`** | `n/a` | `0.9098` | `0.9104` | **`1.0000`** | OK |

### VALIDATION Split (`n = 33`, `10` events, `69.7%` censored)

| Model | C-index | IPCW C-idx | IBS [12–67h] | Mean AUC | Brier@12h | Brier@24h | Brier@48h | Brier@72h | Mono |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Kaplan-Meier | `0.5000` | `0.5000` | `0.2002` | `0.5000` | `0.1530` | `0.2071` | `0.2069` | `n/a` | OK |
| Cox PH (`lifelines`) | `0.9109` | `0.9127` | `0.1166` | `0.9646` | `0.0879` | `0.1213` | `0.1219` | `n/a` | OK |
| Weibull AFT (`lifelines`) | `0.9147` | `0.9161` | `0.1123` | `0.9643` | `0.0939` | `0.1366` | `0.1075` | `n/a` | OK |
| **XGBoost AFT** *(Winner)* | **`0.9438`** | **`0.9460`** | **`0.0223`** | **`0.9915`** | **`0.0764`** | **`0.0207`** | **`0.0123`** | `n/a` | OK |

### Post-Hoc Isotonic Calibration (XGBoost AFT, `models/calibrator.joblib`)

| Horizon | Val Pre | Val Post | Test Pre | Test Post | Mode |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `12h` | `0.0764` | `0.0244` | `0.0979` | `0.1382` | `isotonic` |
| `24h` | `0.0207` | `0.0000` | `0.0866` | `0.1039` | `isotonic` |
| `48h` | `0.0123` | `0.0000` | `0.0269` | **`0.0025`** | `isotonic` |
| `72h` | `n/a` | `n/a` | `n/a` | `n/a` | `identity` (beyond follow-up support) |

> **Honest calibration finding:** Because the validation split has `n = 33` fires (`10` events), unconstrained isotonic regression strongly improved `48h` (`0.0269 → 0.0025` test Brier) but slightly overfit `12h` and `24h` on test (`0.0979 → 0.1382`, `0.0866 → 0.1039`). Uncalibrated XGBoost AFT probabilities remain well-calibrated across `12h–24h`; cross-validated or parametric Platt scaling is a natural next step.

---

## Top Early-Window Drivers (`SHAP TreeExplainer`, Mean `|SHAP|`)

1. `dist_min_ci_0_5h` (`2.06315`) — Minimum observed distance to evacuation zone within 0–5h
2. `inv_dist_to_zone_risk` (`1.06055`) — Phase 2 engineered feature (`1 / (dist_min_ci_0_5h + 1)`)
3. `alignment_abs` (`0.07053`) — Absolute alignment between fire spread vector and zone bearing
4. `dt_first_last_0_5h` (`0.05857`) — Elapsed observation span within first 5 hours
5. `num_perimeters_0_5h` (`0.03937`) — Number of perimeter snapshots observed in 0–5h

---

## Visual Diagnostics & Key Figures

### Sample Individual Fire Threat Curves (Hero Visual)
![Sample Individual Fire Threat Curves](outputs/figures/sample_fire_risk_curves.png)

### Model Comparison — C-index & Integrated Brier Score
![Model Comparison: C-index and IBS](outputs/figures/model_comparison_cindex_ibs.png)

### Time-Dependent ROC-AUC Across Horizons
![Time-Dependent ROC-AUC Across Horizons](outputs/figures/model_comparison_horizon_auc.png)

### Calibration Before vs. After (XGBoost AFT)
![Calibration Before vs After](outputs/figures/calibration_before_after.png)

### Top 15 Early-Window Features (SHAP)
![Top 15 Feature Importances](outputs/figures/feature_importance_top15.png)

### Exploratory & Baseline Diagnostics
| Missingness Audit | Time-to-Event Distribution |
| :---: | :---: |
| ![Missingness](outputs/figures/missingness.png) | ![Time to Event Distribution](outputs/figures/time_to_event_distribution.png) |

| Cumulative Horizon Breakdown | Kaplan-Meier Baseline Survival Curve |
| :---: | :---: |
| ![Horizon Breakdown](outputs/figures/horizon_breakdown.png) | ![Kaplan-Meier Baseline](outputs/figures/kaplan_meier_baseline.png) |

![Kaplan-Meier Baseline Calibration](outputs/figures/baseline_calibration_kaplan_meier.png)

---

## Project Structure

```text
PyroHorizon/
├── app.py                   # Dark-slate Streamlit dashboard (live xgb_aft / lifelines + demo mode)
├── data/
│   ├── raw/                 # WiDS Global Datathon 2026 CSV files
│   └── processed/           # train.csv, val.csv, test.csv
├── models/                  # preprocessor, cox_ph_lifelines, weibull_aft, xgb_aft, best_model, calibrator
├── outputs/
│   ├── figures/             # 10 generated dark-slate diagnostic & comparison PNGs
│   └── reports/             # EDA, Phase 2/4/5 reports, metrics_log.{json,csv}, portfolio_summary.txt
├── src/
│   ├── eda.py               # Phase 1: EDA & 5-hour leakage audit
│   ├── features.py          # Phase 2: 0–5h feature engineering & leak-free splitting
│   ├── evaluate.py          # Shared evaluation harness
│   ├── train_baselines.py   # Phase 3: Kaplan-Meier baseline
│   ├── train_advanced.py    # Phase 4: lifelines Cox PH, Weibull AFT & XGBoost AFT (no sksurv DLL)
│   └── calibrate_and_explain.py  # Phase 5: Isotonic calibration, SHAP & sample fire curves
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

# 3. Reproduce the full pipeline (with WiDS 2026 files in data/raw/)
python src/eda.py
python src/features.py
python src/train_baselines.py
python src/train_advanced.py
python src/calibrate_and_explain.py

# 4. Launch the interactive dashboard
streamlit run app.py
```

---

## Platform Note

On Windows machines where Application Control blocks `sksurv.linear_model._coxnet`, `src/train_advanced.py` and `src/calibrate_and_explain.py` run with **zero `sksurv` imports** using `lifelines`, `xgboost`, `shap`, `scikit-learn`, `scipy`, and pure NumPy IPCW estimators (Graf Brier score, Uno IPCW C-index, and cumulative/dynamic ROC-AUC).
