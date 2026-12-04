"""
Phase 6 Deployment — Streamlit Deal-Flow Screening App
Startup Outcome Prediction (`Operating_Status`: Operating / Acquired / Closed)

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

from src.config import DATA_PROCESSED
from src.enrichment import enrich_company
from src.scoring import StartupScorer, get_feature_defaults

st.set_page_config(
    page_title="Startup Deal-Flow Screener | Operating_Status",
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
def load_reports() -> tuple[dict, dict]:
    p4_path = ROOT / "reports" / "phase4_results.json"
    p5_path = ROOT / "reports" / "phase5_evaluation_results.json"
    p4 = json.loads(p4_path.read_text(encoding="utf-8")) if p4_path.exists() else {}
    p5 = json.loads(p5_path.read_text(encoding="utf-8")) if p5_path.exists() else {}
    return p4, p5


scorer = load_scorer()
defaults = load_defaults()
p4_rep, p5_rep = load_reports()

st.title("📊 Startup Outcome Prediction — Deal-Flow Screener")
st.caption(
    f"Target: `Operating_Status` (Operating / Acquired / Closed) at First Funding Round (T₀)  |  "
    f"Frozen Model: `{scorer.p4_meta.get('winner_base_model', 'N/A')}` "
    f"({scorer.p4_meta.get('calibration_method', 'calibrated')} calibrated)  |  "
    f"Reject if P(Closed) ≥ {scorer.reject_thresh:.2%} · Fast-Track if P(Acquired) ≥ {scorer.fast_track_thresh:.2%}"
)

tab_single, tab_batch, tab_perf = st.tabs(
    ["🔍 Single Deal Screener", "📂 Batch CSV Scoring", "📈 Model & Governance"]
)

# ==============================================================================
# TAB 1: SINGLE DEAL SCREENER
# ==============================================================================
with tab_single:
    col_form, col_result = st.columns([1.25, 1.0], gap="large")

    with col_form:
        st.subheader("Startup Features at First Funding Round (T₀)")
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
            in_hub = c5.checkbox("In Major Tech Hub (SF/NYC/Boston/etc.)", value=True)
            has_homepage = c6.checkbox("Has Homepage & Logo", value=True)

            st.markdown("**2. First Funding Round (T₀)**")
            r1, r2, r3 = st.columns(3)
            round_type = r1.selectbox(
                "First Round Type",
                ["venture", "series-a", "angel", "seed", "series-b", "other"],
                index=1,
            )
            round_code = r2.selectbox(
                "First Round Code",
                ["a", "seed", "angel", "unattributed", "b", "debt_round", "other"],
                index=0,
            )
            raised_usd = r3.number_input(
                "Amount Raised (USD)", min_value=0, max_value=500_000_000, value=3_000_000, step=250_000
            )

            r4, r5 = st.columns(2)
            r1_participants = r4.number_input("Round Participants", min_value=0, max_value=50, value=2)
            trailing_ratio = r5.number_input(
                "Raised / Trailing Market Median Ratio", min_value=0.05, max_value=50.0, value=1.0, step=0.1
            )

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
            domain_input = st.text_input(
                "Company Domain (try `acme-demo.io`, `notion.so`, or `stripe.com`)",
                value="acme-demo.io",
            )

            submitted = st.form_submit_button("Score Startup", type="primary", use_container_width=True)

    # Build feature dictionary starting from Phase 3 medians/modes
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
        st.subheader("Model Recommendation")
        if decision == "Fast-Track":
            st.success(f"### 🟢 {decision}\nHigh predicted exit potential (`P(Acquired) = {probs['Acquired']:.1%}`). Advance to deep due diligence.")
        elif decision == "Reject / Deprioritize":
            st.error(f"### 🔴 {decision}\nElevated closure risk (`P(Closed) = {probs['Closed']:.1%}` ≥ `{scorer.reject_thresh:.1%}`). Auto-deprioritize before heavy DD.")
        else:
            st.warning(f"### 🟡 {decision}\nBalanced risk/reward profile. Route to standard analyst screening.")

        m1, m2, m3 = st.columns(3)
        m1.metric("P(Operating)", f"{probs['Operating']:.1%}")
        m2.metric("P(Acquired)", f"{probs['Acquired']:.1%}")
        m3.metric("P(Closed)", f"{probs['Closed']:.1%}")

        prob_df = pd.DataFrame(
            {"Class": ["Operating", "Acquired", "Closed"], "Probability": [probs["Operating"], probs["Acquired"], probs["Closed"]]}
        ).set_index("Class")
        st.bar_chart(prob_df)

        st.divider()
        st.subheader("🌐 External Enrichment (Context Only)")
        st.caption("Decoupled from ML inference to prevent look-ahead leakage.")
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

# ==============================================================================
# TAB 2: BATCH SCORING
# ==============================================================================
with tab_batch:
    st.subheader("Score a Batch of Startups (CSV)")
    st.write("Upload a CSV containing Phase 3 `T₀` feature columns, or run a live demo on 25 startups from the held-out 2008–2009 cohort.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    run_demo = st.button("Load 25 Sample Startups from Test (2008–2009)")

    batch_df = None
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
    elif run_demo:
        p_path = DATA_PROCESSED / "startup_features_t0.parquet"
        if p_path.exists():
            full_df = pd.read_parquet(p_path)
            full_df["first_round_at"] = pd.to_datetime(full_df["first_round_at"])
            batch_df = full_df[full_df["first_round_at"].dt.year.isin([2008, 2009])].head(25).copy()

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

# ==============================================================================
# TAB 3: MODEL & GOVERNANCE
# ==============================================================================
with tab_perf:
    st.subheader("Phase 4 & 5 Evaluation Summary (Held-Out Test 2008–2009)")
    if p5_rep:
        st.info(f"**Phase 5 Governance Decision:** {p5_rep.get('decision', 'N/A')}")
        if "scorecard" in p5_rep:
            st.dataframe(pd.DataFrame(p5_rep["scorecard"]), use_container_width=True)
    if p4_rep:
        st.markdown("**Top Predictive Drivers (Permutation Importance on Test 2008–2009):**")
        top_imp = pd.DataFrame(p4_rep.get("top20_permutation_importance", [])[:10])
        if not top_imp.empty:
            st.dataframe(top_imp, use_container_width=True)

    st.markdown(
        """
        ### Key Limitations & Monitoring Commitments
        - **Right-censoring:** Trained on the Dec 2013 Crunchbase snapshot; newer vintages have less time to close/exit.
        - **Funded companies only:** Applicable only at or after a startup's first dated funding round ($T_0$).
        - **Monitoring:** Track PSI drift on `first_round_raised_clean`, `category_code_clean`, and `r1_investor_count`, plus quarterly calibration checks before moving out of shadow mode.
        """
    )
