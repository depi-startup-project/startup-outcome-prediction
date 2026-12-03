# Dataset Overview: Startup Success Prediction
 
**Source:** Kaggle `justinas/startup-investments` (Crunchbase relational export). The snapshot ends in December 2013.
**Target:** `Operating_Status` (`Operating`, `Acquired`, `Closed`), built directly from the original `objects.status` column.
 
## Tables
 
| Table | Rows | Columns |
|---|---:|---:|
| `objects` | 462,651 | 40 |
| `relationships` | 402,878 | 11 |
| `people` | 226,709 | 6 |
| `offices` | 112,718 | 15 |
| `degrees` | 109,610 | 8 |
| `investments` | 80,902 | 6 |
| `funding_rounds` | 52,928 | 23 |
| `milestones` | 39,456 | 9 |
| `acquisitions` | 9,562 | 12 |
| `funds` | 1,564 | 11 |
| `ipos` | 1,259 | 13 |
 
There are no duplicate rows in any table, `objects.id` is unique, and foreign-key orphan rates are at most 1.53% (`funds.object_id`).
 
## Target Definition
 
`Operating_Status` is the standardized original `status` value of each company:
 
| Original `status` | `Operating_Status` | Companies (all `Company` rows, N = 196,553) |
|---|---|---:|
| `operating` | `Operating` | 183,441 |
| `acquired` | `Acquired` | 9,394 |
| `closed` | `Closed` | 2,584 |
| `ipo` | **excluded, not merged** | 1,134 |
 
`status` agrees with the relational tables: 100% of `acquired` companies appear in `acquisitions`, 100% of `ipo` companies appear in `ipos`, and 100% of `closed` companies have a `closed_at` date. Companies with a status outside the three classes (here, `ipo`) are excluded and counted, never relabeled.
 
## Companies With Funding
 
31,707 companies (16.1%) have at least one funding round; 31,507 of them have a dated round. Funding dates range from 1960-01-01 to 2013-12-12, and 248 rounds have no date.
 
| Status | No funding round | At least one round |
|---|---:|---:|
| acquired | 6,801 | 2,593 |
| closed | 495 | 2,089 |
| ipo | 644 | 490 |
| operating | 156,906 | 26,535 |
 
## Observations
 
- **Class imbalance:** `Operating` dominates the modeling cohort (70.7%), so accuracy alone is misleading. Macro-F1, one-vs-rest PR-AUC, precision and recall on `Closed`, and top-decile lift are the primary metrics.
- **Right-censoring of `status`:** the share of closed and acquired companies falls sharply for recent first-round years (for example 0.3% closed for 2013, against 14.6% for 2008), because recent companies have had little time to close or be acquired. Modeling is restricted to first rounds in `[2005, 2009]`. Inside that cohort the effect is still visible: the `Acquired` share drops from 29.2% (2005) to 10.2% (2009) while `Operating` rises from 61.7% to 78.1%, and `first_round_year` differs strongly between `Acquired` and `Operating` (Mann-Whitney p ≈ 7e-63). For this reason `first_round_year` is excluded from the predictors, the evaluation uses a time-aware split, and a fixed 4-year-window label is used only as a sensitivity check in Phase 4.
- **Few early records:** first rounds before 2005 are rare (64 to 201 per year, against 1,428 in 2005), which suggests different data coverage in the early years.
- **Zeros that mean unknown:** `funding_total_usd` has 0% missing values but 85.8% zeros. In the modeling cohort, 12.9% of first rounds have `raised_amount_usd == 0`; they are converted to `NaN` with an explicit zero-sentinel flag (`first_round_amount_is_zero`).
- **Non-MCAR missing values:** across all companies, `founded_at` is 53.6% missing, `country_code` 55.2%, `city` 57.3%, `category_code` 37.3%, `description` 53.2%, and `tag_list` 58.6%. Inside the modeling cohort, missingness of `tag_list` (55.5%), `state_code` (39.8%), `description` (30.3%), `founded_at` (21.8%), `city` (9.9%), `country_code` (6.3%), `homepage_url` (5.8%), and `category_code` (4.8%) is significantly associated with `Operating_Status` (χ², p < 0.01). It is preserved through `_is_missing` flags.
- **Date anomalies:** 747 cohort companies (7.45%) have `first_round_at < founded_at` (median -184 days). They are flagged with `funded_before_founding` and the negative durations are set to `NaN`.
- **Garbled characters:** 16.8% of `overview` values contain Latin-1 mojibake artifacts (the column is excluded from modeling anyway); ingestion uses UTF-8 with replacement.
 
## Enforced Leakage Quarantine Contract (`FORBIDDEN_COLUMNS`)
 
These 23 post-outcome, cumulative snapshot, or proxy columns are purged from `objects` and verified absent by automated assertions before exporting `data/processed/startup_features_t0.parquet`:
 
`status`, `closed_at`, `acquired_at`, `funding_total_usd`, `funding_rounds`, `first_funding_at`, `last_funding_at`, `first_milestone_at`, `last_milestone_at`, `milestones`, `relationships`, `investment_rounds`, `invested_companies`, `first_investment_at`, `last_investment_at`, `overview`, `description`, `short_description`, `tag_list`, `created_at`, `updated_at`, `first_round_year`, `is_last_round`
 
`Operating_Status` is kept in the exported table as the target column only; it is excluded from the feature matrix in Phase 4.
 
## Modeling Cohort Summary (Post-Phase 3)
 
| Step | Companies |
|---|---:|
| Funded companies with a dated first round in `[2005, 2009]` | 10,238 |
| Excluded: first round is `post-ipo` | -8 |
| Excluded: `status` outside the three classes (all `ipo`) | -155 |
| Excluded: acquisition or closure date before $T_0$ | -46 |
| **Clean modeling cohort** | **10,029** |
 
The exported dataset (`startup_features_t0.parquet`) has **10,029 startups** and **64 point-in-time features** (59 numeric, 5 categorical):
 
| `Operating_Status` | Companies | Share |
|---|---:|---:|
| `Operating` | 7,093 | 70.72% |
| `Acquired` | 1,719 | 17.14% |
| `Closed` | 1,217 | 12.13% |
 