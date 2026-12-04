# Final Report & Presentation Deck Outline — Startup Outcome Prediction

## Executive Summary
- **Problem:** Early-stage investors screen thousands of startups annually with limited information at first funding ($T_0$). Wrong picks waste capital (`Closed` startups) and analyst screening hours.
- **Solution:** End-to-end CRISP-DM ML system predicting `Operating_Status` (`Operating`, `Acquired`, `Closed`) using 64 leakage-free point-in-time ($T \le T_0$) features across 10,029 startups (2005–2009 cohort).
- **Winning Model:** `RandomForest_Balanced` (tuned on expanding-window temporal CV) + `isotonic` probability calibration.
- **Key Result (Test 2008–2009):**
  - OvR PR-AUC: **`0.4612`** (beats Dummy `0.3333` and Logistic Regression `0.4335`, matching CV `0.4618`).
  - Ranking Lift@20%: **`2.02x`** on `Closed` and **`2.24x`** on `Acquired`.
  - Calibration: Log Loss improved from `0.8908` → **`0.6817`**; Brier Score from `0.5356` → **`0.3822`**.
  - Simulated Business Impact: Deprioritizing top `10%` highest `P(Closed)` deals reduces remaining portfolio `Closed` rate by **`17.4%`** (meeting the `-15%` operational objective in simulation) with `5.1%` `Acquired` opportunity cost.
- **Governance Decision:** **CONDITIONAL GO (Shadow / Pilot Deployment)**.

---

## 3-Tier Triage Routing Summary (Test 2008–2009)
| Workflow Tier | Deals | Share | Actual Closed Rate | Actual Acquired Rate | Actual Operating Rate |
|---|---:|---:|---:|---:|---:|
| Fast-Track | 909 | 19.3% | 9.4% | 24.3% | 66.3% |
| Standard Review | 3,320 | 70.7% | 11.2% | 8.0% | 80.8% |
| Reject / Deprioritize | 470 | 10.0% | 33.6% | 5.5% | 60.9% |

---

## Presentation Slide-by-Slide Outline (10 Slides)
1. **Title & Business Context:** Deal-flow screening bottleneck, SMART objective (`-15% Closed`, `-30% screening time`), 3-class `Operating_Status` target.
2. **Data & Leakage Quarantine (Phases 2–3):** 11 Crunchbase tables → 10,029 companies (2005–2009), strict $T \le T_0$ cutoff, 64 relational features, Non-MCAR missingness flags.
3. **Temporal Validation Design (Phase 4):** Train 2005–2007 (expanding-window 2-fold CV) vs untouched Test 2008–2009; CV-inside `ColumnTransformer`; MLflow experiment tracking.
4. **Model Comparison & Calibration (Phase 4):** 7 candidate models → top-2 `RandomizedSearchCV` → `RandomForest_Balanced` + `isotonic` calibration (`reports/figures/phase4_model_comparison.png`, `phase4_confusion_matrix.png`).
5. **What Drives Predictions (Phases 4–5):** Permutation importance & SHAP drivers for `Closed` vs `Acquired` (`phase4_permutation_importance.png`, `phase5_shap_summary.png`).
6. **Calibration & Ranking Power (Phase 5):** Reliability curves + Decile Lift/Gain (`Lift@20% Closed = 2.02x`, `Acquired = 2.24x`) (`phase5_calibration_curves.png`, `phase5_lift_gain_curves.png`).
7. **Business Decision Simulation (Phase 5):** Trade-off curve translating ML probabilities into Fast-Track / Standard Review / Reject (`phase5_decision_simulation.png`).
8. **Sensitivity, Fairness & Honest Limitations (Phase 5):** Fixed 4-year window check, 2010–2011 temporal drift check, USA vs Non-USA & Hub vs Non-Hub slice audit (`phase5_sensitivity_fairness.png`).
9. **Deployment & Decoupled Enrichment (Phase 6):** `src/scoring.py` + `app/streamlit_app.py` live demo + `src/enrichment.py` (Clearbit sunset note + look-ahead leakage prevention).
10. **Monitoring & Go/No-Go Roadmap (Phase 6):** PSI drift monitoring (`phase6_psi_drift_monitoring.png`), 90-day shadow pilot plan, and **CONDITIONAL GO (Shadow / Pilot Deployment)**.
