"""
Run the Phase 3 data-preparation pipeline.

Place this file in the project root beside the data/ folder, then run:
    python prepare_data.py

Input:  data/raw/*.csv
Output: data/processed/startup_features_t0.csv
        data/processed/startup_features_t0.parquet
        data/processed/cohort_audit.json
"""

import re
import json
from pathlib import Path
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 140)

# ==============================================================================
# Phase 3 - cell 1
# ==============================================================================

import re
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 140)

# Project layout expected:
# project/
#   prepare_data.py
#   data/raw/*.csv
#   data/processed/  (created automatically)
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

COHORT_START_YEAR = 2005
COHORT_END_YEAR = 2011
TARGET_COL = "Operating_Status"
CLASSES = ["Operating", "Acquired", "Closed"]
# Map ORIGINAL `status` values to the 3 proposal classes. `ipo` is NOT merged into Acquired.
STATUS_MAP = {"operating": "Operating", "acquired": "Acquired", "closed": "Closed"}


def clean_id_col(series: pd.Series) -> pd.Series:
    """Normalize ID keys using nullable string dtype without turning NaN into 'nan'."""
    s = series.astype("string").str.strip()
    return s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NaN": pd.NA, "<NA>": pd.NA})


# ==============================================================================
# Phase 3 - cell 2
# ==============================================================================

def load_csv_safe(filepath: Path) -> pd.DataFrame:
    return pd.read_csv(
        filepath,
        encoding="utf-8",
        encoding_errors="replace",
        low_memory=False,
    )

TABLE_NAMES = [
    "objects",
    "funding_rounds",
    "investments",
    "acquisitions",
    "ipos",
    "relationships",
    "people",
    "degrees",
    "milestones",
    "offices",
    "funds",
]

tables = {}
for name in TABLE_NAMES:
    path = RAW_DATA_DIR / f"{name}.csv"
    tables[name] = load_csv_safe(path)
    print(f"Loaded {name:<16} -> {tables[name].shape[0]:>9,} rows x {tables[name].shape[1]:>2} cols")


# ==============================================================================
# Phase 3 - cell 3
# ==============================================================================

objects = tables["objects"].copy()
funding_rounds = tables["funding_rounds"].copy()
acquisitions = tables["acquisitions"].copy()
ipos = tables["ipos"].copy()

# Normalize IDs safely using nullable string dtype (prevents NaN -> 'nan')
objects["id"] = clean_id_col(objects["id"])
funding_rounds["object_id"] = clean_id_col(funding_rounds["object_id"])
acquisitions["acquired_object_id"] = clean_id_col(acquisitions["acquired_object_id"])
ipos["object_id"] = clean_id_col(ipos["object_id"])

objects = objects.dropna(subset=["id"]).copy()

# 1. Filter to Companies
companies = objects[objects["entity_type"] == "Company"].copy()
n_raw_companies = len(companies)

# 2. Derive true T0 (first dated round) and the type of that first round
#    (same deterministic tie-break as Phase 2)
funding_rounds["funded_at_dt"] = pd.to_datetime(funding_rounds["funded_at"], errors="coerce")
valid_rounds = funding_rounds.dropna(subset=["object_id", "funded_at_dt"]).copy()
tie_col = next((c for c in ["funding_round_id", "id"] if c in valid_rounds.columns), None)
sort_cols = ["object_id", "funded_at_dt"] + ([tie_col] if tie_col else [])

t0_df = (
    valid_rounds.sort_values(sort_cols)
    .drop_duplicates("object_id")[["object_id", "funded_at_dt", "funding_round_type"]]
    .rename(columns={"object_id": "id", "funded_at_dt": "first_round_at", "funding_round_type": "_t0_round_type"})
)
companies = companies.merge(t0_df, on="id", how="inner")

# 3. Restrict to the first-funding cohort
cohort = companies[
    companies["first_round_at"].dt.year.between(COHORT_START_YEAR, COHORT_END_YEAR)
].copy()
cohort_pre_filter_count = len(cohort)
print(f"Companies in [{COHORT_START_YEAR}, {COHORT_END_YEAR}] cohort: {cohort_pre_filter_count:,}")

# 3b. Exclude companies whose first round is already post-ipo (consistent with Phase 2)
post_ipo_mask = (
    cohort["_t0_round_type"].astype("string").str.strip().str.lower().eq("post-ipo").fillna(False).astype(bool)
)
n_post_ipo = int(post_ipo_mask.sum())
cohort = cohort.loc[~post_ipo_mask].drop(columns=["_t0_round_type"]).copy()
print(f"Excluded post-ipo first rounds                : {n_post_ipo:,}")

# 4. Build Operating_Status from the ORIGINAL `status` column (no IPO merge)
status_norm = cohort["status"].astype("string").str.strip().str.lower()
cohort[TARGET_COL] = status_norm.map(STATUS_MAP).astype(object)
out_of_scope = cohort[TARGET_COL].isna()
n_excluded_status = int(out_of_scope.sum())
excluded_status_counts = {str(k): int(v) for k, v in status_norm[out_of_scope].value_counts(dropna=False).items()}
print(f"Excluded: status outside {CLASSES}              : {n_excluded_status:,}")
for k, v in excluded_status_counts.items():
    print(f"    status = {k!r:<12} -> {v:,}")
cohort = cohort.loc[~out_of_scope].copy()

# 5. Informational consistency check between `status` and the exit tables (labels are NOT changed)
acq_valid = acquisitions.dropna(subset=["acquired_object_id"]).copy()
acquisitions["acquired_at_dt"] = pd.to_datetime(acquisitions["acquired_at"], errors="coerce")
acq_valid["acquired_at_dt"] = pd.to_datetime(acq_valid["acquired_at"], errors="coerce")
acq_earliest = (
    acq_valid.groupby("acquired_object_id", as_index=False)["acquired_at_dt"]
    .min()
    .rename(columns={"acquired_object_id": "id", "acquired_at_dt": "acq_table_date"})
)
acq_ids = set(acq_valid["acquired_object_id"].unique())

# IPO dates are kept ONLY for causal prior-exit features (< T0) in sections 4.2/4.3, never for the target
ipos["public_at_dt"] = pd.to_datetime(ipos["public_at"], errors="coerce")

print("\nStatus vs exit-table consistency (info only):")
print(f"    Acquired without acquisitions record : {int((cohort[TARGET_COL].eq('Acquired') & ~cohort['id'].isin(acq_ids)).sum()):,}")
print(f"    Operating with an acquisitions record: {int((cohort[TARGET_COL].eq('Operating') & cohort['id'].isin(acq_ids)).sum()):,}")
print(f"    Closed without closed_at             : {int((cohort[TARGET_COL].eq('Closed') & cohort['closed_at'].isna()).sum()):,}")

# 6. Exclude records whose acquisition/closure date is BEFORE T0 (target-integrity anomaly)
cohort = cohort.merge(acq_earliest, on="id", how="left")
cohort["closed_at_dt"] = pd.to_datetime(cohort["closed_at"], errors="coerce")
days_to_acq = (cohort["acq_table_date"] - cohort["first_round_at"]).dt.days
days_to_close = (cohort["closed_at_dt"] - cohort["first_round_at"]).dt.days
pre_t0_anomaly = (
    (cohort[TARGET_COL].eq("Acquired") & (days_to_acq < 0))
    | (cohort[TARGET_COL].eq("Closed") & (days_to_close < 0))
)
n_pre_t0 = int(pre_t0_anomaly.sum())
print(f"\nRemoving pre-T0 acquisition/closure anomalies  : {n_pre_t0:,}")
cohort = cohort.loc[~pre_t0_anomaly].drop(columns=["acq_table_date", "closed_at_dt"]).copy()

class_counts = cohort[TARGET_COL].value_counts().reindex(CLASSES).fillna(0).astype(int)
print(f"\nFinal cohort: {len(cohort):,} companies")
print("Operating_Status distribution:")
print(pd.DataFrame({"count": class_counts, "share_%": (class_counts / class_counts.sum() * 100).round(2)}))

cohort_audit = {
    "raw_companies": int(n_raw_companies),
    "cohort_pre_filter": int(cohort_pre_filter_count),
    "excluded_post_ipo_first_round": n_post_ipo,
    "excluded_status_outside_3_classes": n_excluded_status,
    "excluded_status_breakdown": excluded_status_counts,
    "excluded_pre_t0_anomaly": n_pre_t0,
    "final_rows": int(len(cohort)),
    "class_counts": {k: int(v) for k, v in class_counts.items()},
}


# ==============================================================================
# Phase 3 - cell 4
# ==============================================================================

BASE_LEAKAGE_COLUMNS = [
    "status", "closed_at", "acquired_at", "funding_total_usd", "funding_rounds",
    "first_funding_at", "last_funding_at", "first_milestone_at", "last_milestone_at",
    "milestones", "relationships", "investment_rounds", "invested_companies",
    "first_investment_at", "last_investment_at",
]

POST_OUTCOME_AND_ID_TEXT_COLUMNS = [
    "name", "normalized_name", "permalink", "overview",
    "description", "short_description", "tag_list",
]

TEMPORAL_PROXY_COLUMNS = [
    "created_at", "updated_at", "created_by", "entity_type", "entity_id", "parent_id",
]

RAW_DIGITAL_PRESENCE_COLUMNS = [
    "homepage_url", "domain", "twitter_username", "logo_url", "logo_width", "logo_height",
]

base_df = cohort.copy()

# 1. Binary digital presence flags
base_df["has_homepage"] = (
    base_df["homepage_url"].notna() & (base_df["homepage_url"].astype(str).str.strip() != "")
).astype(int)
base_df["has_twitter"] = (
    base_df["twitter_username"].notna() & (base_df["twitter_username"].astype(str).str.strip() != "")
).astype(int)
base_df["has_logo"] = (
    base_df["logo_url"].notna() & (base_df["logo_url"].astype(str).str.strip() != "")
).astype(int)

# 2. Non-MCAR Missingness Indicators
for col in ["country_code", "state_code", "category_code", "founded_at", "city", "region"]:
    if col in base_df.columns:
        base_df[f"{col}_is_missing"] = base_df[col].isna().astype(int)

# 3. Company age at T0
founded_dt = pd.to_datetime(base_df["founded_at"], errors="coerce")
raw_days = (base_df["first_round_at"] - founded_dt).dt.days

base_df["funded_before_founding"] = (raw_days < 0).astype(int)
base_df["days_to_first_round_clean"] = np.where(raw_days >= 0, raw_days, np.nan)
base_df["log_days_to_first_round"] = np.log1p(base_df["days_to_first_round_clean"])
base_df["founded_month"] = founded_dt.dt.month

# 4. Geography & Sector normalization (top categories/countries + 'other', preserving NaN)
base_df["is_usa"] = (base_df["country_code"] == "USA").astype(int)

cat_clean = base_df["category_code"].astype("string").str.strip().str.lower()
top_cats = cat_clean.value_counts(dropna=True).head(15).index
base_df["category_code_clean"] = np.where(
    cat_clean.isna(), np.nan, np.where(cat_clean.isin(top_cats), cat_clean, "other")
)

cnt_clean = base_df["country_code"].astype("string").str.strip().str.upper()
top_cnts = cnt_clean.value_counts(dropna=True).head(10).index
base_df["country_code_clean"] = np.where(
    cnt_clean.isna(), np.nan, np.where(cnt_clean.isin(top_cnts), cnt_clean, "other")
)

st_clean = base_df["state_code"].astype("string").str.strip().str.upper()
major_states = {"CA", "NY", "MA", "TX", "WA", "CO", "IL", "PA", "VA", "NJ"}
base_df["state_code_clean"] = np.where(
    st_clean.isna(), np.nan, np.where(st_clean.isin(major_states), st_clean, "other")
)

# 5. Drop leakage, raw text, proxy, and superseded columns
cols_to_drop = (
    BASE_LEAKAGE_COLUMNS
    + POST_OUTCOME_AND_ID_TEXT_COLUMNS
    + TEMPORAL_PROXY_COLUMNS
    + RAW_DIGITAL_PRESENCE_COLUMNS
    + ["founded_at", "category_code", "country_code", "state_code", "city", "region"]
)
base_df = base_df.drop(columns=[c for c in cols_to_drop if c in base_df.columns])
print(f"Base cleaned shape: {base_df.shape}")


# ==============================================================================
# Phase 3 - cell 5
# ==============================================================================

# 4.1 First Funding Round Features (T == T0)
fr = tables["funding_rounds"].copy()
fr["object_id"] = clean_id_col(fr["object_id"])
fr = fr.dropna(subset=["object_id"]).copy()
fr["funded_at_dt"] = pd.to_datetime(fr["funded_at"], errors="coerce")

anchor = base_df[["id", "first_round_at"]].rename(columns={"id": "object_id"})
r1 = fr.merge(anchor, on="object_id", how="inner")
r1 = r1[r1["funded_at_dt"] == r1["first_round_at"]].copy()

r1["raised_usd_raw"] = pd.to_numeric(r1["raised_amount_usd"], errors="coerce")
r1["is_zero_sentinel"] = (r1["raised_usd_raw"] == 0).astype(int)
r1["raised_usd_clean"] = np.where(r1["raised_usd_raw"] > 0, r1["raised_usd_raw"], np.nan)
r1["participants_clean"] = pd.to_numeric(r1["participants"], errors="coerce")
r1["has_valuation"] = (
    pd.to_numeric(r1["pre_money_valuation_usd"], errors="coerce").notna()
    | pd.to_numeric(r1["post_money_valuation_usd"], errors="coerce").notna()
).astype(int)

sort_col = "funding_round_id" if "funding_round_id" in r1.columns else "id"
r1 = r1.sort_values(["object_id", sort_col])

agg_r1 = r1.groupby("object_id", as_index=False).agg(
    r1_same_day_rounds_count=(sort_col, "count"),
    first_round_type=("funding_round_type", "first"),
    first_round_code=("funding_round_code", "first"),
    first_round_raised_clean=("raised_usd_clean", "sum"),
    r1_valid_amount_entries=("raised_usd_clean", "count"),
    first_round_amount_is_zero=("is_zero_sentinel", "max"),
    r1_participants=("participants_clean", "max"),
    r1_has_valuation_disclosed=("has_valuation", "max"),
)

agg_r1["first_round_raised_clean"] = np.where(
    agg_r1["r1_valid_amount_entries"] > 0, agg_r1["first_round_raised_clean"], np.nan
)
agg_r1 = agg_r1.drop(columns=["r1_valid_amount_entries"])
agg_r1["first_round_raised_is_missing"] = agg_r1["first_round_raised_clean"].isna().astype(int)
agg_r1["log_first_round_raised"] = np.log1p(agg_r1["first_round_raised_clean"])

# Causal trailing-365D median normalization per round type
all_valid_fr = fr.dropna(subset=["funded_at_dt", "funding_round_type"]).copy()
all_valid_fr["funding_round_type"] = all_valid_fr["funding_round_type"].astype(str).str.strip().str.lower()
all_valid_fr["raised_pos"] = pd.to_numeric(all_valid_fr["raised_amount_usd"], errors="coerce")
all_valid_fr = all_valid_fr[all_valid_fr["raised_pos"] > 0].sort_values("funded_at_dt")

trailing_medians = []
for rtype, grp in all_valid_fr.groupby("funding_round_type"):
    g = grp.set_index("funded_at_dt").sort_index()
    med = g["raised_pos"].rolling("365D", min_periods=5).median()
    tmp = pd.DataFrame(
        {"funding_round_type": rtype, "funded_at_dt": med.index, "trailing_365d_median": med.values}
    ).drop_duplicates(subset=["funding_round_type", "funded_at_dt"], keep="last")
    trailing_medians.append(tmp)

tm_df = pd.concat(trailing_medians, ignore_index=True).sort_values("funded_at_dt")
agg_r1 = agg_r1.merge(anchor, on="object_id", how="left").sort_values("first_round_at")

# توحيد مفتاح الدمج بين الجدولين وتفادي القيم الفارغة أثناء merge_asof
agg_r1["_merge_rtype"] = agg_r1["first_round_type"].fillna("__missing__").astype(str).str.strip().str.lower()

agg_r1 = pd.merge_asof(
    agg_r1,
    tm_df,
    left_on="first_round_at",
    right_on="funded_at_dt",
    left_by="_merge_rtype",
    right_by="funding_round_type",
    direction="backward",
)

agg_r1["r1_raised_to_trailing_median_ratio"] = (
    agg_r1["first_round_raised_clean"] / agg_r1["trailing_365d_median"]
)
agg_r1["log_r1_raised_to_trailing_median"] = np.log1p(agg_r1["r1_raised_to_trailing_median_ratio"])
agg_r1 = agg_r1.drop(
    columns=["first_round_at", "funded_at_dt", "trailing_365d_median", "_merge_rtype", "funding_round_type"]
)

agg_r1["first_round_type"] = agg_r1["first_round_type"].astype("string").str.strip().str.lower()
agg_r1["first_round_code"] = agg_r1["first_round_code"].astype("string").str.strip().str.lower()
r1_feats = agg_r1.rename(columns={"object_id": "id"})
r1_lookup = r1[[sort_col, "object_id", "first_round_at"]].drop_duplicates()

print(f"Round 1 features shape: {r1_feats.shape}")


# ==============================================================================
# Phase 3 - cell 6
# ==============================================================================

# 4.2 Round 1 Investor Composition & Causal Prior Track Record (< T0)
inv = tables["investments"].copy()
inv["funded_object_id"] = clean_id_col(inv["funded_object_id"])
inv["investor_object_id"] = clean_id_col(inv["investor_object_id"])
inv = inv.dropna(subset=["funded_object_id", "investor_object_id"]).copy()

r1_inv = inv.merge(
    r1_lookup,
    left_on=["funding_round_id", "funded_object_id"],
    right_on=["funding_round_id", "object_id"],
    how="inner",
)

inv_types = objects[["id", "entity_type"]].copy()
inv_types["id"] = clean_id_col(inv_types["id"])
inv_types = inv_types.dropna(subset=["id"]).copy()
r1_inv = r1_inv.merge(inv_types, left_on="investor_object_id", right_on="id", how="left")

# Global deal log for causal prior deals/exits (< T0)
fr_dates = funding_rounds[["funding_round_id", "funded_at"]].copy()
fr_dates["funded_at_dt"] = pd.to_datetime(fr_dates["funded_at"], errors="coerce")

all_deals = (
    inv[["funding_round_id", "funded_object_id", "investor_object_id"]]
    .merge(fr_dates[["funding_round_id", "funded_at_dt"]], on="funding_round_id", how="inner")
    .dropna(subset=["funded_at_dt"])
)

exits_all = (
    pd.concat(
        [
            acquisitions[["acquired_object_id", "acquired_at_dt"]].rename(
                columns={"acquired_object_id": "portfolio_id", "acquired_at_dt": "exit_dt"}
            ),
            ipos[["object_id", "public_at_dt"]].rename(
                columns={"object_id": "portfolio_id", "public_at_dt": "exit_dt"}
            ),
        ],
        ignore_index=True,
    )
    .dropna(subset=["portfolio_id", "exit_dt"])
    .groupby("portfolio_id", as_index=False)["exit_dt"]
    .min()
)

all_deals = all_deals.merge(exits_all, left_on="funded_object_id", right_on="portfolio_id", how="left")
cohort_investors = set(r1_inv["investor_object_id"].unique())
rel_deals = all_deals[all_deals["investor_object_id"].isin(cohort_investors)].copy()

pair_history = (
    r1_inv[["funded_object_id", "investor_object_id", "first_round_at"]]
    .drop_duplicates()
    .merge(rel_deals, on="investor_object_id", how="left")
)

prior_deals = pair_history[
    (pair_history["funded_at_dt"] < pair_history["first_round_at"])
    & (pair_history["funded_object_id_x"] != pair_history["funded_object_id_y"])
].copy()

prior_deals["is_prior_exit"] = (
    prior_deals["exit_dt"].notna() & (prior_deals["exit_dt"] < prior_deals["first_round_at"])
).astype(int)

inv_track = (
    prior_deals.groupby(["funded_object_id_x", "investor_object_id"], as_index=False)
    .agg(
        inv_prior_deals=("funding_round_id", "nunique"),
        inv_prior_exits=("is_prior_exit", "sum"),
    )
    .rename(columns={"funded_object_id_x": "funded_object_id"})
)

r1_inv = r1_inv.merge(inv_track, on=["funded_object_id", "investor_object_id"], how="left")
r1_inv["inv_prior_deals"] = r1_inv["inv_prior_deals"].fillna(0)
r1_inv["inv_prior_exits"] = r1_inv["inv_prior_exits"].fillna(0)
r1_inv["is_vc"] = (r1_inv["entity_type"] == "FinancialOrg").astype(int)
r1_inv["is_corp"] = (r1_inv["entity_type"] == "Company").astype(int)
r1_inv["is_angel"] = (r1_inv["entity_type"] == "Person").astype(int)

inv_agg = r1_inv.groupby("funded_object_id", as_index=False).agg(
    r1_investor_count=("investor_object_id", "nunique"),
    r1_vc_investor_count=("is_vc", "sum"),
    r1_corp_investor_count=("is_corp", "sum"),
    r1_angel_investor_count=("is_angel", "sum"),
    max_investor_prior_deals_lt_t0=("inv_prior_deals", "max"),
    sum_investor_prior_deals_lt_t0=("inv_prior_deals", "sum"),
    max_investor_prior_exits_lt_t0=("inv_prior_exits", "max"),
)

inv_feats = (
    base_df[["id"]]
    .merge(inv_agg, left_on="id", right_on="funded_object_id", how="left")
    .drop(columns=["funded_object_id"])
)
for c in [
    "r1_investor_count", "r1_vc_investor_count", "r1_corp_investor_count",
    "r1_angel_investor_count", "max_investor_prior_deals_lt_t0",
    "sum_investor_prior_deals_lt_t0", "max_investor_prior_exits_lt_t0",
]:
    inv_feats[c] = inv_feats[c].fillna(0)

inv_feats["has_disclosed_r1_investor"] = (inv_feats["r1_investor_count"] > 0).astype(int)
inv_feats["has_vc_investor_r1"] = (inv_feats["r1_vc_investor_count"] > 0).astype(int)
inv_feats["has_corp_investor_r1"] = (inv_feats["r1_corp_investor_count"] > 0).astype(int)
inv_feats["has_angel_investor_r1"] = (inv_feats["r1_angel_investor_count"] > 0).astype(int)
inv_feats["has_proven_exit_investor_r1"] = (inv_feats["max_investor_prior_exits_lt_t0"] > 0).astype(int)

print(f"Investor features shape: {inv_feats.shape}")


# ==============================================================================
# Phase 3 - cell 7
# ==============================================================================

# 4.3 Founding Team, Serial Founder Experience (< T0) & Education (<= T0)
rel = tables["relationships"].copy()
rel["person_object_id"] = clean_id_col(rel["person_object_id"])
rel["relationship_object_id"] = clean_id_col(rel["relationship_object_id"])
rel = rel.dropna(subset=["person_object_id", "relationship_object_id"]).copy()
rel["start_at_dt"] = pd.to_datetime(rel["start_at"], errors="coerce")
rel["title_lower"] = rel["title"].fillna("").astype(str).str.lower()

founder_pattern = re.compile(r"\bfounder\b|\bco-?founder\b|\bowner\b")
rel["is_founder_title"] = rel["title_lower"].apply(lambda t: int(bool(founder_pattern.search(t))))

rel_anchor = base_df[["id", "first_round_at"]].rename(columns={"id": "relationship_object_id"})
cohort_rel = rel.merge(rel_anchor, on="relationship_object_id", how="inner")

# Keep only roles started <= T0 OR explicitly titled Founder when start_at is missing
valid_t0_team = cohort_rel[
    (cohort_rel["start_at_dt"] <= cohort_rel["first_round_at"])
    | (cohort_rel["start_at_dt"].isna() & (cohort_rel["is_founder_title"] == 1))
].copy()

valid_t0_team["is_tech_role"] = valid_t0_team["title_lower"].str.contains(
    r"\bcto\b|chief technology|vp engineering|head of engineering|architect|developer|engineer",
    regex=True,
).astype(int)
valid_t0_team["is_ceo_role"] = valid_t0_team["title_lower"].str.contains(
    r"\bceo\b|chief executive|president", regex=True
).astype(int)
valid_t0_team["is_ops_fin_role"] = valid_t0_team["title_lower"].str.contains(
    r"\bcoo\b|\bcfo\b|chief operating|chief financial", regex=True
).astype(int)
valid_t0_team["is_advisor_board"] = valid_t0_team["title_lower"].str.contains(
    r"\badvisor\b|\bboard\b|\bdirector\b", regex=True
).astype(int)

team_agg = valid_t0_team.groupby("relationship_object_id", as_index=False).agg(
    early_team_size_t0=("person_object_id", "nunique"),
    founders_count_t0=("is_founder_title", "sum"),
    has_tech_exec_t0=("is_tech_role", "max"),
    has_ceo_t0=("is_ceo_role", "max"),
    has_coo_cfo_t0=("is_ops_fin_role", "max"),
    has_advisor_or_board_t0=("is_advisor_board", "max"),
)

# Serial founder prior ventures & exits (< T0)
founders_df = valid_t0_team[valid_t0_team["is_founder_title"] == 1][
    ["relationship_object_id", "person_object_id", "first_round_at"]
].drop_duplicates()

comp_founded = objects[objects["entity_type"] == "Company"][["id", "founded_at"]].copy()
comp_founded["comp_founded_dt"] = pd.to_datetime(comp_founded["founded_at"], errors="coerce")

founder_ids = set(founders_df["person_object_id"].unique())
all_founder_rels = (
    rel[rel["person_object_id"].isin(founder_ids)]
    .merge(comp_founded[["id", "comp_founded_dt"]], left_on="relationship_object_id", right_on="id", how="left")
    .merge(exits_all, left_on="relationship_object_id", right_on="portfolio_id", how="left")
)
all_founder_rels["role_start_dt"] = all_founder_rels["start_at_dt"].fillna(all_founder_rels["comp_founded_dt"])

f_hist = founders_df.merge(all_founder_rels, on="person_object_id", how="inner")
prior_ventures = f_hist[
    (f_hist["relationship_object_id_x"] != f_hist["relationship_object_id_y"])
    & (f_hist["role_start_dt"] < f_hist["first_round_at"])
].copy()
prior_ventures["prior_exit_lt_t0"] = (
    prior_ventures["exit_dt"].notna() & (prior_ventures["exit_dt"] < prior_ventures["first_round_at"])
).astype(int)

serial_agg = (
    prior_ventures.groupby("relationship_object_id_x", as_index=False)
    .agg(
        founder_prior_ventures_lt_t0=("relationship_object_id_y", "nunique"),
        founder_prior_exits_lt_t0=("prior_exit_lt_t0", "sum"),
    )
    .rename(columns={"relationship_object_id_x": "relationship_object_id"})
)

# Founder / early team education (graduated_at <= T0 or NaN)
deg = tables["degrees"].copy()
deg["object_id"] = clean_id_col(deg["object_id"])
deg = deg.dropna(subset=["object_id"]).copy()
deg["grad_dt"] = pd.to_datetime(deg["graduated_at"], errors="coerce")

team_people = valid_t0_team[["relationship_object_id", "person_object_id", "first_round_at"]].drop_duplicates()
team_deg = team_people.merge(deg, left_on="person_object_id", right_on="object_id", how="inner")
team_deg = team_deg[team_deg["grad_dt"].isna() | (team_deg["grad_dt"] <= team_deg["first_round_at"])].copy()

def map_degree_level(val):
    if pd.isna(val):
        return 0
    s = str(val).lower().strip()
    if any(k in s for k in ["phd", "ph.d", "doctor", "md", "m.d", "jd", "j.d"]):
        return 5
    if "mba" in s or "m.b.a" in s:
        return 4
    if any(k in s for k in ["ms", "m.s", "ma", "m.a", "master", "meng", "msc"]):
        return 3
    if any(k in s for k in ["bs", "b.s", "ba", "b.a", "bachelor", "beng", "bsc"]):
        return 2
    if any(k in s for k in ["associate", "aa", "as"]):
        return 1
    return 0

team_deg["degree_level"] = team_deg["degree_type"].apply(map_degree_level)
team_deg["is_mba"] = (team_deg["degree_level"] == 4).astype(int)
team_deg["is_phd"] = (team_deg["degree_level"] == 5).astype(int)
team_deg["is_stem"] = (
    team_deg["subject"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.contains(r"computer|engineering|math|physics|statistics|data|electrical|mechanical", regex=True)
    .astype(int)
)

edu_agg = team_deg.groupby("relationship_object_id", as_index=False).agg(
    max_team_degree_level=("degree_level", "max"),
    has_mba_member_t0=("is_mba", "max"),
    has_phd_member_t0=("is_phd", "max"),
    has_stem_member_t0=("is_stem", "max"),
    unique_universities_t0=("institution", "nunique"),
)

team_feats = (
    base_df[["id"]]
    .merge(team_agg, left_on="id", right_on="relationship_object_id", how="left")
    .drop(columns=["relationship_object_id"])
    .merge(serial_agg, left_on="id", right_on="relationship_object_id", how="left")
    .drop(columns=["relationship_object_id"])
    .merge(edu_agg, left_on="id", right_on="relationship_object_id", how="left")
    .drop(columns=["relationship_object_id"])
)

team_feats["has_disclosed_team_t0"] = (team_feats["early_team_size_t0"].fillna(0) > 0).astype(int)
for col in [
    "early_team_size_t0", "founders_count_t0", "has_tech_exec_t0", "has_ceo_t0",
    "has_coo_cfo_t0", "has_advisor_or_board_t0", "founder_prior_ventures_lt_t0",
    "founder_prior_exits_lt_t0", "max_team_degree_level", "has_mba_member_t0",
    "has_phd_member_t0", "has_stem_member_t0", "unique_universities_t0",
]:
    team_feats[col] = team_feats[col].fillna(0)

team_feats["is_serial_founder_t0"] = (team_feats["founder_prior_ventures_lt_t0"] > 0).astype(int)
team_feats["has_prior_exit_founder_t0"] = (team_feats["founder_prior_exits_lt_t0"] > 0).astype(int)

print(f"Team & Education features shape: {team_feats.shape}")


# ==============================================================================
# Phase 3 - cell 8
# ==============================================================================

# 4.4 Pre-Funding Milestones (<= T0) & Office Footprint (<= T0)
anchor = base_df[["id", "first_round_at"]].rename(columns={"id": "object_id"})

ms = tables["milestones"].copy()
ms["object_id"] = clean_id_col(ms["object_id"])
ms = ms.dropna(subset=["object_id"]).copy()
ms["milestone_at_dt"] = pd.to_datetime(ms["milestone_at"], errors="coerce")

ms_t0 = ms.merge(anchor, on="object_id", how="inner")
ms_t0 = ms_t0[ms_t0["milestone_at_dt"].notna() & (ms_t0["milestone_at_dt"] <= ms_t0["first_round_at"])].copy()
ms_t0["days_before_r1"] = (ms_t0["first_round_at"] - ms_t0["milestone_at_dt"]).dt.days

ms_agg = (
    ms_t0.groupby("object_id", as_index=False)
    .agg(
        pre_funding_milestones_count=("milestone_at_dt", "count"),
        days_since_first_milestone_at_r1=("days_before_r1", "max"),
        days_since_last_milestone_at_r1=("days_before_r1", "min"),
    )
    .rename(columns={"object_id": "id"})
)

off = tables["offices"].copy()
off["object_id"] = clean_id_col(off["object_id"])
off = off.dropna(subset=["object_id"]).copy()
off["created_at_dt"] = pd.to_datetime(off["created_at"], errors="coerce")

off_t0 = off.merge(anchor, on="object_id", how="inner")
off_t0 = off_t0[off_t0["created_at_dt"].isna() | (off_t0["created_at_dt"] <= off_t0["first_round_at"])].copy()

MAJOR_HUBS = {
    "san francisco", "palo alto", "mountain view", "menlo park", "sunnyvale",
    "san jose", "redwood city", "berkeley", "oakland", "new york", "cambridge",
    "boston", "seattle", "los angeles", "santa monica", "austin", "london", "tel aviv",
}
off_t0["city_lower"] = off_t0["city"].fillna("").astype(str).str.strip().str.lower()
off_t0["is_hub"] = off_t0["city_lower"].isin(MAJOR_HUBS).astype(int)

off_agg = (
    off_t0.groupby("object_id", as_index=False)
    .agg(
        office_count_t0=("object_id", "count"),
        unique_office_countries_t0=("country_code", "nunique"),
        in_major_tech_hub=("is_hub", "max"),
    )
    .rename(columns={"object_id": "id"})
)

ms_off_feats = (
    base_df[["id"]]
    .merge(ms_agg, on="id", how="left")
    .merge(off_agg, on="id", how="left")
)
ms_off_feats["pre_funding_milestones_count"] = ms_off_feats["pre_funding_milestones_count"].fillna(0)
ms_off_feats["has_pre_funding_milestone"] = (ms_off_feats["pre_funding_milestones_count"] > 0).astype(int)
ms_off_feats["office_count_t0"] = ms_off_feats["office_count_t0"].fillna(0)
ms_off_feats["is_multi_office_t0"] = (ms_off_feats["office_count_t0"] > 1).astype(int)
ms_off_feats["unique_office_countries_t0"] = ms_off_feats["unique_office_countries_t0"].fillna(0)
ms_off_feats["in_major_tech_hub"] = ms_off_feats["in_major_tech_hub"].fillna(0)

# Master Join
prepared_df = (
    base_df.merge(r1_feats, on="id", how="left")
    .merge(inv_feats, on="id", how="left")
    .merge(team_feats, on="id", how="left")
    .merge(ms_off_feats, on="id", how="left")
).reset_index(drop=True)

print(f"Final merged dataset shape: {prepared_df.shape}")


# ==============================================================================
# Phase 3 - cell 9
# ==============================================================================

FORBIDDEN_COLUMNS = {
    "status", "closed_at", "acquired_at", "funding_total_usd", "funding_rounds",
    "first_funding_at", "last_funding_at", "first_milestone_at", "last_milestone_at",
    "milestones", "relationships", "investment_rounds", "invested_companies",
    "first_investment_at", "last_investment_at", "overview", "description",
    "short_description", "tag_list", "created_at", "updated_at",
    "first_round_year", "is_last_round",
}

# Assertions
assert prepared_df["id"].notna().all()
assert prepared_df["id"].nunique() == len(prepared_df), "Duplicate rows detected!"
assert prepared_df["first_round_at"].dt.year.between(COHORT_START_YEAR, COHORT_END_YEAR).all()

leaked = sorted(FORBIDDEN_COLUMNS.intersection(prepared_df.columns))
assert not leaked, f"Forbidden leakage columns found: {leaked}"

assert TARGET_COL in prepared_df.columns, "Target column missing!"
assert prepared_df[TARGET_COL].notna().all(), "Missing target values!"
assert set(prepared_df[TARGET_COL].unique()).issubset(set(CLASSES)), "Unexpected target classes!"
assert not {"outcome_4yr_label", "target_success_4yr"} & set(prepared_df.columns), "Old 4-year targets still present!"
num_cols = prepared_df.select_dtypes(include=[np.number]).columns
assert not any(np.isinf(prepared_df[c]).any() for c in num_cols), "Infinite values found!"
assert (prepared_df["days_to_first_round_clean"].dropna() >= 0).all()
assert (prepared_df["first_round_raised_clean"].dropna() > 0).all()

# Export clean dataset (retaining NaNs for CV-inside ColumnTransformer in Phase 4)
parquet_out = PROCESSED_DIR / "startup_features_2005_2011.parquet"
csv_out = PROCESSED_DIR / "startup_features_2005_2011.csv"

prepared_df.to_parquet(parquet_out, index=False)
prepared_df.to_csv(csv_out, index=False)

meta_cols = {"id", "first_round_at", TARGET_COL}
feature_cols = [c for c in prepared_df.columns if c not in meta_cols]

import json
cohort_audit["final_rows"] = int(len(prepared_df))
cohort_audit["class_counts"] = {k: int(v) for k, v in prepared_df[TARGET_COL].value_counts().reindex(CLASSES).fillna(0).items()}
with open(PROCESSED_DIR / "cohort_audit_2005_2011.json", "w") as f:
    json.dump(cohort_audit, f, indent=2)

print("ALL VALIDATION CHECKS PASSED!")
print(f"Target: {TARGET_COL} -> {cohort_audit['class_counts']}")
print(f"Saved Parquet -> {parquet_out}")
print(f"Saved CSV     -> {csv_out}")
print(f"Total Rows    : {len(prepared_df):,}")
print(f"Feature Count : {len(feature_cols)} ({prepared_df[feature_cols].select_dtypes(include=[np.number]).shape[1]} numeric, {prepared_df[feature_cols].select_dtypes(exclude=[np.number]).shape[1]} categorical)")
print("\\nPreview of processed data:")
print(prepared_df.head(5).to_string())
