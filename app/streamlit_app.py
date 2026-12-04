"""
Phase 6 Deployment — Streamlit Deal-Flow Screening App
Startup Outcome Prediction (`Operating_Status`: Operating / Acquired / Closed)

Structured into 3 role-tailored pages/tabs:
  Tab 1: Market & Deal-Flow Insights (Visualizations for Fund Partners & Analysts)
  Tab 2: Model Performance, Risk & Business Impact (Visualizations for IC & Data Team)
  Tab 3: Live Model Simulator & Triage Decision (Single Deal + Batch CSV + Enrichment)

Run from project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PROCESSED, FIGURES
from src.enrichment import enrich_company
from src.scoring import StartupScorer, get_feature_defaults

st.set_page_config(
    page_title="Startup Outcome Prediction | Deal-Flow Screener",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_scorer() -> StartupScorer:
    return StartupScorer()


@st.cache_data
def load_defaults() -> dict:
    return get_feature_defaults()


@st.cache_data
def load_processed_data() -> pd.DataFrame:
    p = DATA_PROCESSED / "startup_features_t0.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["first_round_at"] = pd.to_datetime(df["first_round_at"])
    df["first_round_year"] = df["first_round_at"].dt.year
    return df


@st.cache_data
def load_reports() -> tuple[dict, dict]:
    p4_path = ROOT / "reports" / "phase4_results.json"
    p5_path = ROOT / "reports" / "phase5_evaluation_results.json"
    p4 = json.loads(p4_path.read_text(encoding="utf-8")) if p4_path.exists() else {}
    p5 = json.loads(p5_path.read_text(encoding="utf-8")) if p5_path.exists() else {}
    return p4, p5


scorer = load_scorer()
defaults = load_defaults()
df_t0 = load_processed_data()
p4_rep, p5_rep = load_reports()

st.title("📊 Startup Outcome Prediction — Deal-Flow Intelligence")
st.caption(
    f"Target: `Operating_Status` (Operating / Acquired / Closed) at First Funding Round (T₀)  |  "
    f"Frozen Model: `{scorer.p4_meta.get('winner_base_model', 'N/A')}` "
    f"({scorer.p4_meta.get('calibration_method', 'calibrated')} calibrated)  |  "
    f"Reject if P(Closed) ≥ {scorer.reject_thresh:.2%} · Fast-Track if P(Acquired) ≥ {scorer.fast_track_thresh:.2%}"
)

tab_market, tab_model, tab_demo = st.tabs(
    [
        "📊 1. Market & Deal-Flow Visuals",
        "📈 2. Model Evaluation & Business Impact",
        "🤖 3. Live Model Simulator & Triage",
    ]
)

# ==============================================================================
# TAB 1: MARKET & DEAL-FLOW VISUALS (Partners & Analysts)
# ==============================================================================
with tab_market:
    st.subheader("Market & Deal-Flow Landscape (2005–2009 Funded Cohort)")
    st.caption("Designed for Fund Partners & Investment Analysts exploring historical startup survival, exits, and sector dynamics at T₀.")

    if not df_t0.empty:
        # Interactive filters
        f1, f2, f3 = st.columns(3)
        years = sorted(df_t0["first_round_year"].unique().tolist())
        sel_years = f1.multiselect("First-Round Year", years, default=years)
        geo_opt = f2.selectbox("Geography", ["All", "USA Only", "Non-USA Only"])
        top_cats = df_t0["category_code_clean"].value_counts().head(12).index.tolist()
        sel_cats = f3.multiselect("Sectors (leave empty for all)", top_cats, default=[])

        filt = df_t0[df_t0["first_round_year"].isin(sel_years)].copy()
        if geo_opt == "USA Only":
            filt = filt[filt["is_usa"] == 1]
        elif geo_opt == "Non-USA Only":
            filt = filt[filt["is_usa"] == 0]
        if sel_cats:
            filt = filt[filt["category_code_clean"].isin(sel_cats)]

        # KPI Strip
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Startups in Cohort", f"{len(filt):,}")
        k2.metric("Operating Share", f"{(filt['Operating_Status'] == 'Operating').mean():.1%}")
        k3.metric("Acquired Share", f"{(filt['Operating_Status'] == 'Acquired').mean():.1%}")
        k4.metric("Closed Share", f"{(filt['Operating_Status'] == 'Closed').mean():.1%}")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Outcome Distribution by First-Round Year**")
            yr_tbl = pd.crosstab(filt["first_round_year"], filt["Operating_Status"], normalize="index")
            for col in ["Operating", "Acquired", "Closed"]:
                if col not in yr_tbl.columns:
                    yr_tbl[col] = 0.0
            st.bar_chart(yr_tbl[["Operating", "Acquired", "Closed"]])

        with c_right:
            st.markdown("**Acquired vs Closed Rate Across Top Sectors**")
            sec_counts = filt["category_code_clean"].value_counts().head(10).index
            sec_tbl = pd.crosstab(
                filt[filt["category_code_clean"].isin(sec_counts)]["category_code_clean"],
                filt[filt["category_code_clean"].isin(sec_counts)]["Operating_Status"],
                normalize="index",
            )
            for col in ["Acquired", "Closed"]:
                if col not in sec_tbl.columns:
                    sec_tbl[col] = 0.0
            st.bar_chart(sec_tbl[["Acquired", "Closed"]].sort_values("Acquired", ascending=False))

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Outcome Rates by First-Round Type**")
            rt_tbl = pd.crosstab(filt["first_round_type"], filt["Operating_Status"], normalize="index")
            for col in ["Acquired", "Closed"]:
                if col not in rt_tbl.columns:
                    rt_tbl[col] = 0.0
            st.bar_chart(rt_tbl[["Acquired", "Closed"]])

        with c4:
            st.markdown("**Median First-Round Funding (USD) by Outcome**")
            med_fund = filt.groupby("Operating_Status")["first_round_raised_clean"].median().reindex(["Operating", "Acquired", "Closed"])
            st.bar_chart(med_fund)
    else:
        st.info("Processed dataset not found locally. Showing saved Phase 2 EDA figures.")

    st.divider()
    st.markdown("**Key EDA & Data Preparation Figures (Phases 2–3)**")
    p1, p2 = st.columns(2)
    if (FIGURES / "02_outcome_by_year.png").exists():
        p1.image(str(FIGURES / "02_outcome_by_year.png"), caption="Outcome Share by First-Round Year (Right-Censoring Audit)", use_container_width=True)
    if (FIGURES / "05b_category_vs_outcome.png").exists():
        p2.image(str(FIGURES / "05b_category_vs_outcome.png"), caption="Sector vs Operating_Status", use_container_width=True)

# ==============================================================================
# TAB 2: MODEL EVALUATION & BUSINESS IMPACT VISUALS (IC & Data Team)
# ==============================================================================
with tab_model:
    st.subheader("Model Validation, Calibration, Business Simulation & Drift Monitoring")
    st.caption("Designed for the Investment Committee & Data Team to audit model reliability before deploying into live deal-flow triage.")

    if p5_rep:
        cal_m = p5_rep.get("final_calibrated_test_metrics", {})
        thr = p5_rep.get("recommended_thresholds", {})
        st.success(f"**Phase 5 Governance Decision:** {p5_rep.get('decision', 'N/A')}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("OvR PR-AUC (Test 08–09)", f"{cal_m.get('ovr_pr_auc_macro', 0):.4f}")
        m2.metric("Lift@20% Closed / Acquired", f"{cal_m.get('lift20_Closed', 0):.2f}x / {cal_m.get('lift20_Acquired', 0):.2f}x")
        m3.metric("Simulated Closed Reduction", f"-{thr.get('simulated_relative_closed_reduction', 0):.1%}")
        m4.metric("Calibrated Log Loss / Brier", f"{cal_m.get('log_loss', 0):.3f} / {cal_m.get('brier_score', 0):.3f}")

        if "scorecard" in p5_rep:
            st.markdown("**Phase 1 Business & ML Scorecard**")
            st.dataframe(pd.DataFrame(p5_rep["scorecard"]), use_container_width=True, hide_index=True)

    st.divider()
    g1, g2 = st.columns(2)
    if (FIGURES / "phase4_model_comparison.png").exists():
        g1.image(str(FIGURES / "phase4_model_comparison.png"), caption="Phase 4: Model Comparison (Temporal CV vs Test 2008–2009)", use_container_width=True)
    if (FIGURES / "phase5_decision_simulation.png").exists():
        g2.image(str(FIGURES / "phase5_decision_simulation.png"), caption="Phase 5: Business Decision Simulation (-15% Closed Target)", use_container_width=True)

    g3, g4 = st.columns(2)
    if (FIGURES / "phase5_lift_gain_curves.png").exists():
        g3.image(str(FIGURES / "phase5_lift_gain_curves.png"), caption="Phase 5: Cumulative Gains & Lift Curves", use_container_width=True)
    if (FIGURES / "phase5_shap_summary.png").exists():
        g4.image(str(FIGURES / "phase5_shap_summary.png"), caption="Phase 5: SHAP Feature Attributions (Closed vs Acquired)", use_container_width=True)

    g5, g6 = st.columns(2)
    if (FIGURES / "phase5_calibration_curves.png").exists():
        g5.image(str(FIGURES / "phase5_calibration_curves.png"), caption="Phase 5: Probability Calibration Curves", use_container_width=True)
    if (FIGURES / "phase6_psi_drift_monitoring.png").exists():
        g6.image(str(FIGURES / "phase6_psi_drift_monitoring.png"), caption="Phase 6: Feature Drift Monitoring (PSI)", use_container_width=True)

# ==============================================================================
# TAB 3: LIVE MODEL SIMULATOR & TRIAGE DECISION
# ==============================================================================
with tab_demo:
    st.subheader("Live Deal-Flow Scoring & Triage Simulator")
    st.caption("Input a startup's T₀ attributes to compute calibrated outcome probabilities and the actionable VC triage decision (Fast-Track / Standard Review / Reject).")

    col_form, col_result = st.columns([1.25, 1.0], gap="large")

    with col_form:
        with st.form("deal_form"):
            st.markdown("**1. Company & Market**")
            c1, c2, c3 = st.columns(3)
            category = c1.selectbox(
                "Sector (`category_code_clean`)",
                [
                    "software", "web", "mobile", "enterprise", "biotech", "advertising",
                    "ecommerce", "games_video", "hardware", "cleantech", "network_hosting",
                    "semiconductor", "analytics", "security", "finance", "health", "other",
                ],
                index=0,
            )
            country = c2.selectbox(
                "Country (`country_code_clean`)",
                ["USA", "GBR", "CAN", "ISR", "DEU", "FRA", "IND", "CHN", "other"],
                index=0,
            )
            state = c3.selectbox(
                "US State (`state_code_clean`)",
                ["CA", "NY", "MA", "TX", "WA", "IL", "CO", "PA", "other"],
                index=0,
            )

            c4, c5, c6 = st.columns(3)
            days_to_r1 = c4.number_input("Days Founding → Round 1", min_value=0, max_value=10000, value=365, step=30)
            in_hub = c5.checkbox("In Major Tech Hub (SF/NYC/Boston)", value=True)
            has_homepage = c6.checkbox("Has Homepage & Logo", value=True)

            st.markdown("**2. First Funding Round (T₀)**")
            r1, r2, r3 = st.columns(3)
            round_type = r1.selectbox("First Round Type", ["venture", "series-a", "angel", "seed", "series-b", "other"], index=1)
            round_code = r2.selectbox("First Round Code", ["a", "seed", "angel", "unattributed", "b", "debt_round", "other"], index=0)
            raised_usd = r3.number_input("Amount Raised (USD)", min_value=0, max_value=500_000_000, value=3_000_000, step=250_000)

            r4, r5 = st.columns(2)
            r1_participants = r4.number_input("Round Participants", min_value=0, max_value=50, value=2)
            trailing_ratio = r5.number_input("Raised / Trailing Market Median Ratio", min_value=0.05, max_value=50.0, value=1.0, step=0.1)

            st.markdown("**3. Investors at T₀**")
            i1, i2, i3 = st.columns(3)
            vc_count = i1.number_input("VC Investors", min_value=0, max_value=20, value=1)
            angel_count = i2.number_input("Angel Investors", min_value=0, max_value=20, value=0)
            corp_count = i3.number_input("Corporate Investors", min_value=0, max_value=20, value=0)

            i4, i5 = st.columns(2)
            max_inv_deals = i4.number_input("Max Investor Prior Deals (< T₀)", min_value=0, max_value=500, value=12)
            max_inv_exits = i5.number_input("Max Investor Prior Exits (< T₀)", min_value=0, max_value=100, value=2)

            st.markdown("**4. Founding Team & Traction at T₀**")
            t1, t2, t3 = st.columns(3)
            team_size = t1.number_input("Early Team Size", min_value=0, max_value=100, value=3)
            founders_cnt = t2.number_input("Founders Count", min_value=0, max_value=20, value=2)
            prior_ventures = t3.number_input("Founder Prior Ventures (< T₀)", min_value=0, max_value=20, value=1)

            t4, t5, t6 = st.columns(3)
            prior_exits = t4.number_input("Founder Prior Exits (< T₀)", min_value=0, max_value=10, value=0)
            has_tech_exec = t5.checkbox("Has CTO / Tech Exec", value=True)
            has_mba_stem = t6.checkbox("STEM / MBA Background", value=True)

            m1, m2 = st.columns(2)
            pre_milestones = m1.number_input("Pre-Funding Milestones", min_value=0, max_value=50, value=1)
            office_count = m2.number_input("Offices at T₀", min_value=0, max_value=20, value=1)

            st.markdown("**5. Optional External Enrichment (Analyst Context Only — NOT Model Input)**")
            domain_input = st.text_input("Company Domain (try `acme-demo.io`, `notion.so`, or `stripe.com`)", value="acme-demo.io")

            st.form_submit_button("Score Startup", type="primary", use_container_width=True)

    row = dict(defaults)
    inv_total = vc_count + angel_count + corp_count
    row.update(
        {
            "category_code_clean": category,
            "country_code_clean": country,
            "state_code_clean": state if country == "USA" else "other",
            "is_usa": 1 if country == "USA" else 0,
            "in_major_tech_hub": 1 if in_hub else 0,
            "has_homepage": 1 if has_homepage else 0,
            "has_logo": 1 if has_homepage else 0,
            "days_to_first_round_clean": float(days_to_r1),
            "log_days_to_first_round": float(math.log1p(days_to_r1)),
            "founded_at_is_missing": 0,
            "funded_before_founding": 0,
            "first_round_type": round_type,
            "first_round_code": round_code,
            "first_round_raised_clean": float(raised_usd) if raised_usd > 0 else np.nan,
            "first_round_amount_is_zero": 1 if raised_usd == 0 else 0,
            "first_round_raised_is_missing": 1 if raised_usd == 0 else 0,
            "log_first_round_raised": float(math.log1p(raised_usd)) if raised_usd > 0 else np.nan,
            "r1_participants": float(r1_participants),
            "r1_raised_to_trailing_median_ratio": float(trailing_ratio),
            "log_r1_raised_to_trailing_median": float(math.log1p(trailing_ratio)),
            "r1_investor_count": float(inv_total),
            "r1_vc_investor_count": float(vc_count),
            "r1_angel_investor_count": float(angel_count),
            "r1_corp_investor_count": float(corp_count),
            "has_disclosed_r1_investor": 1 if inv_total > 0 else 0,
            "has_vc_investor_r1": 1 if vc_count > 0 else 0,
            "has_angel_investor_r1": 1 if angel_count > 0 else 0,
            "has_corp_investor_r1": 1 if corp_count > 0 else 0,
            "max_investor_prior_deals_lt_t0": float(max_inv_deals),
            "sum_investor_prior_deals_lt_t0": float(max_inv_deals * max(1, inv_total)),
            "max_investor_prior_exits_lt_t0": float(max_inv_exits),
            "has_proven_exit_investor_r1": 1 if max_inv_exits > 0 else 0,
            "early_team_size_t0": float(team_size),
            "founders_count_t0": float(founders_cnt),
            "has_disclosed_team_t0": 1 if team_size > 0 else 0,
            "has_tech_exec_t0": 1.0 if has_tech_exec else 0.0,
            "founder_prior_ventures_lt_t0": float(prior_ventures),
            "founder_prior_exits_lt_t0": float(prior_exits),
            "is_serial_founder_t0": 1 if prior_ventures > 0 else 0,
            "has_prior_exit_founder_t0": 1 if prior_exits > 0 else 0,
            "has_stem_member_t0": 1.0 if has_mba_stem else 0.0,
            "has_mba_member_t0": 1.0 if has_mba_stem else 0.0,
            "pre_funding_milestones_count": float(pre_milestones),
            "has_pre_funding_milestone": 1 if pre_milestones > 0 else 0,
            "office_count_t0": float(office_count),
            "is_multi_office_t0": 1 if office_count > 1 else 0,
        }
    )

    result = scorer.score_startup(row)
    probs = result["probabilities"]
    decision = result["decision"]

    with col_result:
        st.subheader("Actionable Triage Decision")
        if decision == "Fast-Track":
            st.success(f"### 🟢 {decision}\nHigh exit potential (`P(Acquired) = {probs['Acquired']:.1%}` ≥ `{scorer.fast_track_thresh:.1%}`). Advance immediately to deep due diligence.")
        elif decision == "Reject / Deprioritize":
            st.error(f"### 🔴 {decision}\nElevated closure risk (`P(Closed) = {probs['Closed']:.1%}` ≥ `{scorer.reject_thresh:.1%}`). Auto-deprioritize before heavy analyst DD hours.")
        else:
            st.warning(f"### 🟡 {decision}\nModerate risk/reward profile. Route to standard analyst screening queue.")

        p1, p2, p3 = st.columns(3)
        p1.metric("P(Operating)", f"{probs['Operating']:.1%}")
        p2.metric("P(Acquired)", f"{probs['Acquired']:.1%}")
        p3.metric("P(Closed)", f"{probs['Closed']:.1%}")

        prob_df = pd.DataFrame(
            {"Class": ["Operating", "Acquired", "Closed"], "Probability": [probs["Operating"], probs["Acquired"], probs["Closed"]]}
        ).set_index("Class")
        st.bar_chart(prob_df)

        st.divider()
        st.subheader("🌐 External Enrichment (Context Only)")
        st.caption("Strictly decoupled from ML inference to prevent look-ahead leakage.")
        enrich = enrich_company(domain_input, category=category)
        if enrich.get("status") == "no_domain":
            st.info(enrich["message"])
        else:
            st.markdown(f"**Company:** {enrich.get('company_name')} (`{enrich.get('domain')}`)")
            st.markdown(f"**Headcount:** {enrich.get('employee_count')}  |  **Stage:** {enrich.get('estimated_stage')}")
            st.markdown(f"**HQ:** {enrich.get('hq_location')}")
            st.markdown(f"**Tech Stack:** {', '.join(enrich.get('tech_stack', []))}")
            st.markdown(f"**Hiring Signal:** {enrich.get('hiring_signal')}")
            st.caption(f"Source: {enrich.get('source')} · Used in model: `{enrich.get('used_in_model')}`")

    st.divider()
    with st.expander("📂 Batch CSV Deal-Flow Scoring (Upload or Demo 25 Startups)"):
        uploaded = st.file_uploader("Upload CSV with Phase 3 T₀ columns", type=["csv"])
        run_demo = st.button("Score 25 Sample Startups from Held-Out Test (2008–2009)")
        batch_df = None
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif run_demo and not df_t0.empty:
            batch_df = df_t0[df_t0["first_round_year"].isin([2008, 2009])].head(25).copy()

        if batch_df is not None:
            scored = scorer.score_batch(batch_df)
            if "Operating_Status" in batch_df.columns:
                scored["Actual_Status"] = batch_df["Operating_Status"].values
            st.write("Triage Summary:", scored["Decision"].value_counts().to_dict())
            st.dataframe(scored.sort_values("P_Acquired", ascending=False), use_container_width=True)
            st.download_button(
                "Download Scored CSV",
                scored.to_csv(index=False).encode("utf-8"),
                file_name="scored_startups.csv",
                mime="text/csv",
            )
