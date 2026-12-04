# Startup Outcome Prediction

Predicting whether a startup will stay **Operating**, be **Acquired**, or **Closed** at the time of its first dated funding round ($T_0$), to help VC and angel investors score and prioritize deal-flow.

**Target variable:** `Operating_Status` (`Operating`, `Acquired`, `Closed`) — built from Crunchbase `objects.status` (`ipo` excluded, not merged).  
**Primary dataset:** [Crunchbase Startup Investments (Kaggle)](https://www.kaggle.com/datasets/justinas/startup-investments) — 10,029 companies in the 2005–2009 cohort (plus 19,197 in the 2005–2011 sensitivity cohort).

## Project Status

| Phase | Description | Status | Main Deliverable |
|---|---|---|---|
| 1 | Business Understanding | ✅ Done | `notebooks/Phase_1_Business_Understanding.ipynb`, `docs/business_angles.md` |
| 2 | Data Understanding | ✅ Done | `notebooks/Phase_2_Data_Understanding.ipynb`, `docs/dataset_overview.md` |
| 3 | Data Preparation | ✅ Done | `notebooks/Phase_3_Data_Preparation.ipynb`, `src/prepare_data.py` |
| 4 | Modeling | ✅ Done | `notebooks/Phase_4_Modeling_Operating_Status.ipynb`, `models/best_model_operating_status.joblib` |
| 5 | Evaluation | ✅ Done | `notebooks/Phase_5_Evaluation_Operating_Status.ipynb`, `reports/phase5_evaluation_results.json` |
| 6 | Deployment | ✅ Done | `app/streamlit_app.py`, `src/scoring.py`, `src/enrichment.py`, `docs/MODEL_CARD.md` |

## Key Results (Held-Out Test 2008–2009)

- **Selected Model (by Temporal CV 2005–2007):** `RandomForest_Balanced` (tuned via `RandomizedSearchCV`) + `isotonic` probability calibration.
- **OvR PR-AUC (Macro):** `0.4612` (vs. Dummy `0.3333`, Logistic Regression `0.4335`, and Temporal CV `0.4618`).
- **Macro-F1 (Balanced argmax):** `0.4592` (vs. Dummy `0.2879`, Logistic Regression `0.4116`).
- **Ranking Lift@20%:** `2.02x` on `Closed` | `2.24x` on `Acquired`.
- **Calibration:** Log Loss `0.6817` | Brier Score `0.3822`.
- **Decision Simulation:** Auto-deprioritizing the top `10%` highest `P(Closed)` deals (`P(Closed) >= 0.2510`) simulates a **`17.4%`** relative reduction in `Closed` deals (Phase 1 target: `-15%`) with `5.1%` `Acquired` loss.
- **Governance Decision:** **CONDITIONAL GO (Shadow / Pilot Deployment)**.

## Quickstart (Run the App from Scratch)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Prepare data (only if `data/processed/startup_features_t0.parquet` is not present):**
   Place the 11 Crunchbase CSV files in `data/raw/`, then run:
   ```bash
   python src/prepare_data.py
   ```
3. **Launch the Deal-Flow Screener UI (Streamlit):**
   ```bash
   streamlit run app/streamlit_app.py
   ```
4. **Score a startup programmatically in Python:**
   ```python
   from src.scoring import StartupScorer, get_feature_defaults

   scorer = StartupScorer()
   sample = get_feature_defaults()
   sample.update({"category_code_clean": "software", "country_code_clean": "USA", "first_round_raised_clean": 3_000_000})
   print(scorer.score_startup(sample))
   ```

## Project Structure

```text
├── app/
│   └── streamlit_app.py                         # Interactive VC deal-flow screener UI
├── data/
│   ├── raw/                                     # 11 raw Crunchbase CSVs (not tracked by git)
│   └── processed/                               # startup_features_t0.* & startup_features_2005_2011.*
├── docs/
│   ├── business_angles.md
│   ├── crisp_dm_traceability_matrix.md
│   ├── dataset_overview.md
│   ├── MODEL_CARD.md                            # Model card, metrics, fairness & limitations
│   └── FINAL_REPORT_AND_SLIDES.md               # Executive report & 10-slide deck outline
├── models/
│   ├── best_model_operating_status.joblib       # Frozen calibrated Phase 4 model
│   └── best_model_operating_status_uncalibrated.joblib
├── notebooks/
│   ├── Phase_1_Business_Understanding.ipynb
│   ├── Phase_2_Data_Understanding.ipynb
│   ├── Phase_3_Data_Preparation.ipynb
│   ├── Phase_4_Modeling_Operating_Status.ipynb
│   ├── Phase_5_Evaluation_Operating_Status.ipynb
│   └── Phase_6_Deployment_Operating_Status.ipynb
├── reports/
│   ├── data_quality_report.json
│   ├── phase4_results.json
│   ├── phase5_evaluation_results.json
│   └── figures/                                 # All Phase 2-6 plots
├── src/
│   ├── config.py
│   ├── prepare_data.py
│   ├── scoring.py                               # Production inference module
│   └── enrichment.py                            # Analyst-only external enrichment (decoupled from ML)
├── requirements.txt
└── README.md
```

## Notes on External Enrichment (Clearbit API)
Clearbit was acquired by HubSpot in 2023 and its standalone API was sunset for non-HubSpot users. Furthermore, live enrichment returns a company's *current* state and cannot be used to train historical $T_0$ models without look-ahead leakage. `src/enrichment.py` provides optional People Data Labs live lookup (via `PDL_API_KEY`) with curated offline sample profiles, strictly displayed as supplementary analyst context.
