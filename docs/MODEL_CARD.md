# Model Card — Startup Outcome Prediction (`Operating_Status`)

## 1. Model Details
- **Model Name:** `RandomForest_Balanced` (tuned via `RandomizedSearchCV` on expanding-window temporal CV) + `isotonic` probability calibration (`CalibratedClassifierCV`, 5-fold internal CV on Train).
- **Artifact:** `models/best_model_operating_status.joblib`
- **Target Variable:** `Operating_Status` (`Operating`, `Acquired`, `Closed`) derived from Crunchbase `objects.status` (excluding `ipo` rather than merging it).
- **Prediction Point:** Strictly at the startup's first dated funding round ($T_0$). All 64 features are point-in-time ($T \le T_0$) with zero post-funding leakage.
- **Training Cohort:** First funding rounds in **2005–2007** (5,330 startups).
- **Held-Out Evaluation Cohort:** First funding rounds in **2008–2009** (4,699 startups).
- **Best Hyperparameters:** `{"clf__n_estimators": 500, "clf__min_samples_leaf": 5, "clf__max_features": "log2", "clf__max_depth": null}`

## 2. Intended Use & Out-of-Scope Uses
- **Intended Use:** Decision-support triage for VC / angel investment analysts screening newly funded startups at $T_0$:
  - **Fast-Track:** `P(Acquired) >= 0.2591` (advance to deep due diligence)
  - **Reject / Deprioritize:** `P(Closed) >= 0.2510` (deprioritize before heavy DD hours)
  - **Standard Review:** All other deals
- **Out-of-Scope:**
  - Automated investment rejection without human oversight.
  - Pre-funding or bootstrapped startups (never raised a dated round).
  - Valuation / IPO multiple prediction.
  - Direct ingestion of live enrichment APIs (e.g., Clearbit / People Data Labs) as model features (causes look-ahead leakage; displayed only as analyst context in `src/enrichment.py`).

## 3. Quantitative Performance (Held-Out Test 2008–2009)
| Metric | Dummy (Majority) | Logistic Regression | Frozen Winner (Uncalibrated) | Frozen Winner (Isotonic Calibrated) |
|---|---:|---:|---:|---:|
| **OvR PR-AUC (Macro)** | 0.3333 | 0.4335 | 0.4535 | **0.4612** |
| **Macro-F1 (argmax)** | 0.2879 | 0.4116 | **0.4592** | 0.3714 |
| **PR-AUC (`Closed`)** | 0.1311 | 0.2591 | 0.2621 | **0.2666** |
| **PR-AUC (`Acquired`)** | 0.1090 | 0.1995 | 0.2474 | **0.2703** |
| **Lift@20% (`Closed`)** | 1.12x | 2.15x | 1.96x | **2.02x** |
| **Lift@20% (`Acquired`)** | 1.10x | 1.96x | 2.14x | **2.24x** |
| **Log Loss** | 3.8692 | 0.9968 | 0.8908 | **0.6817** |
| **Brier Score** | 0.4801 | 0.6016 | 0.5356 | **0.3822** |

- **Temporal Stability (CV vs Test):** Tuned CV OvR PR-AUC = `0.4618` vs Test 2008–2009 = `0.4612`.
- **Simulated Business Impact (Phase 5):** Auto-deprioritizing the top `10%` highest `P(Closed)` deals (`P(Closed) >= 0.2510`) yields a simulated **`17.4%`** relative reduction in portfolio `Closed` rate (target: `>= 15%`), while losing `5.1%` of `Acquired` deals.

## 4. Top Predictive Drivers (Permutation Importance on Test 2008–2009)
- `has_twitter` (mean `neg_log_loss` drop: `0.02925` ± `0.00160`)
- `category_code_clean` (mean `neg_log_loss` drop: `0.01121` ± `0.00313`)
- `unique_universities_t0` (mean `neg_log_loss` drop: `0.00320` ± `0.00038`)
- `early_team_size_t0` (mean `neg_log_loss` drop: `0.00318` ± `0.00089`)
- `has_disclosed_team_t0` (mean `neg_log_loss` drop: `0.00207` ± `0.00076`)
- `country_code_clean` (mean `neg_log_loss` drop: `0.00205` ± `0.00067`)
- `max_team_degree_level` (mean `neg_log_loss` drop: `0.00204` ± `0.00048`)
- `has_homepage` (mean `neg_log_loss` drop: `0.00146` ± `0.00032`)

## 5. Sensitivity & Fairness Summary
### Sensitivity Checks
| Evaluation Slice | N | OvR PR-AUC | Lift@20% Closed | Lift@20% Acquired | Brier Score |
|---|---:|---:|---:|---:|---:|
| Primary Test (2008–2009, Dec 2013 snapshot) | 4,699 | 0.4612 | 2.02x | 2.24x | 0.3822 |
| Fixed 4-Year Window Label (2008–2009) | 4,699 | 0.4478 | 2.03x | 2.29x | 0.3486 |
| Out-of-Cohort Temporal Drift (2010–2011) | 9,168 | 0.4012 | 1.88x | 2.46x | 0.2724 |

### Fairness Slices (at Recommended Reject Threshold)
| Group | N | Actual Closed Rate | Reject Flag Rate | TPR (Closed) | FPR (Non-Closed) |
|---|---:|---:|---:|---:|---:|
| Non-USA | 1,997 | 14.3% | 11.4% | 27.7% | 8.7% |
| USA | 2,702 | 12.3% | 9.0% | 23.9% | 6.9% |
| Non-Hub | 3,349 | 13.8% | 11.2% | 26.6% | 8.8% |
| Major Tech Hub | 1,350 | 11.3% | 7.0% | 22.9% | 4.9% |

## 6. Ethical Considerations, Limitations & Governance
- **No protected attributes:** Founder gender, race, age, and nationality are excluded from features.
- **Right-censoring:** Snapshot date is December 2013; newer companies had less time to close or exit.
- **Survivorship / coverage bias:** Only Crunchbase-funded startups from 2005–2009 are represented.
- **Governance Decision:** **CONDITIONAL GO (Shadow / Pilot Deployment)** — deploy in shadow mode first, monitor PSI drift and quarterly Brier score, and retrain on recent venture vintages before fully automated gating.
