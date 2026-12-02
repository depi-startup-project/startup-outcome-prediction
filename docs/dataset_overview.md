# Dataset Overview: Crunchbase Startup Investments

**Source:** Kaggle, [justinas/startup-investments](https://www.kaggle.com/datasets/justinas/startup-investments)
**Latest funding date in the data:** 2013-12-12

## Tables

| Table | Rows | Columns | Size (MB) | Content |
|---|---|---|---|---|
| objects | 462,651 | 40 | 284.8 | Main entity table: companies, people, products, financial organizations |
| relationships | 402,878 | 11 | 41.3 | Links between people and companies |
| people | 226,709 | 6 | 10.2 | People records |
| offices | 112,718 | 15 | 11.2 | Office locations |
| degrees | 109,610 | 8 | 12.0 | Education records |
| investments | 80,902 | 6 | 5.4 | Investor and funded company per funding round |
| funding_rounds | 52,928 | 23 | 13.1 | Funding rounds with date, type, and amount |
| milestones | 39,456 | 9 | 9.8 | Company milestones |
| acquisitions | 9,562 | 12 | 2.1 | Acquisition deals |
| funds | 1,564 | 11 | 0.4 | Investment funds |
| ipos | 1,259 | 13 | 0.1 | IPO records |

## Keys and Joins

Every entity has a string id with a type prefix (for example `c:11` for a company). `objects.id` is the main key. Other tables point to it through `object_id` (degrees, funding_rounds, funds, ipos, milestones, offices, people) or through specific columns (`acquired_object_id` and `acquiring_object_id` in acquisitions). `funding_round_id` links investments to funding_rounds.

## Entity Types in `objects`

| Entity type | Rows |
|---|---|
| Person | 226,708 |
| Company | 196,553 |
| Product | 27,738 |
| FinancialOrg | 11,652 |

## Target: `status` (companies only)

| Status | Companies | Share |
|---|---|---|
| operating | 183,441 | 93.3% |
| acquired | 9,394 | 4.8% |
| closed | 2,584 | 1.3% |
| ipo | 1,134 | 0.6% |

Status agrees with the other tables: every `acquired` company appears in acquisitions, every `ipo` company in ipos, and every `closed` company has a `closed_at` date.

## Companies With Funding

31,707 companies (16.1%) have at least one funding round; 31,507 of them have a dated round. Funding dates range from 1960-01-01 to 2013-12-12, and 248 rounds have no date.

| Status | No funding round | At least one round |
|---|---|---|
| acquired | 6,801 | 2,593 |
| closed | 495 | 2,089 |
| ipo | 644 | 490 |
| operating | 156,906 | 26,535 |

## Observations

- **Class imbalance:** operating dominates, so accuracy alone is misleading.
- **Right-censoring:** the share of closed and acquired companies falls sharply for recent first-round years (for example 0.3% closed for 2013, against 14.6% for 2008), because recent companies have had little time to close or be acquired.
- **Few early records:** first rounds before 2005 are rare (95 to 201 per year, against 1,428 in 2005), which suggests different data coverage in the early years.
- **Zeros that mean unknown:** `funding_total_usd` has 0% missing values but 85.8% zeros.
- **Missing values (companies):** `founded_at` 53.6%, `country_code` 55.2%, `city` 57.3%, `category_code` 37.3%, `description` 53.2%, `tag_list` 58.6%.
- **Garbled characters:** some text columns contain broken characters, for example in `acquisitions.source_description`.

## Candidate Leakage Columns

These columns in `objects` are summaries up to the data snapshot or reveal the label. The final list belongs in the Phase 1 leakage contract.

`status`, `closed_at`, `funding_total_usd`, `funding_rounds`, `first_funding_at`, `last_funding_at`, `milestones`, `relationships`, `investment_rounds`, `invested_companies`, `first_investment_at`, `last_investment_at`