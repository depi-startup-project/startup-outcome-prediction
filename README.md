# Startup Outcome Prediction

Predicting whether a startup will stay operating, be acquired, or close, to help investors score and prioritize deal-flow.

**Target variable:** `Operating_Status` (`Operating`, `Acquired`, `Closed`)
**Primary dataset:** [Crunchbase Startup Investments (Kaggle)](https://www.kaggle.com/datasets/justinas/startup-investments)

## Project Status

| Phase | Description | Status |
|---|---|---|
| 1 | Business Understanding | ✅ Done (below) |
| 2 | Data Understanding | ⬜ |
| 3 | Data Cleaning and Enrichment (API + scraping) | ⬜ |
| 4 | Feature Engineering (incl. NLP) | ⬜ |
| 5 | Modeling | ⬜ |
| 6 | Evaluation and Delivery | ⬜ |

## Project Structure

```
├── data/
│   ├── raw/          # original data (not tracked by git)
│   └── processed/    # cleaned data (not tracked by git)
├── notebooks/        # one notebook per phase
├── src/              # reusable code
├── requirements.txt
└── README.md
```

---

# Phase 1: Business Understanding

## 1. Business Problem

Early-stage investors (VCs, angel groups) screen thousands of startups per year with limited information and time. Most startups fail, and a few exits drive the returns, so each wrong pick wastes capital and analyst hours. Current screening depends on manual review and personal judgment, which is slow and inconsistent.

## 2. SMART Business Objective

Build a classification model that, at the time of a startup's first funding round, predicts its eventual outcome (Operating, Acquired, or Closed). Use it to rank deal-flow so that, over the next fiscal year, the fund reduces the share of new investments that end up Closed by 15% and cuts initial screening time by 30%.

| Criteria | How it's met |
|---|---|
| Specific | Rank startups by predicted outcome at first-funding time |
| Measurable | 15% fewer closed investments, 30% less screening time |
| Achievable | Crunchbase has funding, category, and location data for hundreds of thousands of companies |
| Relevant | Directly targets capital loss and analyst cost |
| Time-bound | One fiscal year |

## 3. Target Variable

| Attribute | Value |
|---|---|
| Name | `Operating_Status` |
| Type | Multi-class classification |
| Values | `Operating`, `Acquired`, `Closed` |
| Source | `status` column in the Crunchbase `objects` table |
| Open decision | The raw data may also contain `ipo`: merge with `Acquired` as "exit", or drop it (to be decided in Phase 2) |

**Prediction point:** the model only uses information available at the time of the first funding round. Anything that happens later (e.g. final total funding) is excluded to avoid data leakage.

**Limitation (right-censoring):** `Operating` at the snapshot date does not mean success; some of these companies will close later.

## 4. Candidate Features

| # | Feature | Why it might matter |
|---|---|---|
| 1 | `funding_total_usd` (up to prediction point) | Capital raised signals investor confidence and runway |
| 2 | `funding_rounds_count`, time between rounds | Fast, steady rounds suggest momentum |
| 3 | `category_code` / market | Survival and exit rates differ by sector |
| 4 | `country` / `city` | Ecosystem strength |
| 5 | `description` text (NLP) | Business model clarity carries signal |

**Wishlist (external enrichment, Phase 3):** `employee_count` and `tech_stack` (Clearbit or an alternative), `Hiring_Growth_Rate` (scraping). These reflect today's state, so leakage must be handled before using them.

**Ethics:** founder gender, nationality, and other protected attributes are not used as features. Bias is audited after training.

## 5. Success Metrics

| Level | Metric | Target |
|---|---|---|
| Business | % of new investments ending Closed | 15% reduction vs. baseline |
| Business | Analyst screening time per startup | 30% reduction |
| ML | Macro-F1 | Beat the majority-class baseline |
| ML | Recall on `Closed` | High (missing a failure costs the most) |
| Adoption | % of deals where analysts check the model score | >= 80% |

## 6. ROI (illustrative assumptions)

| Assumption | Value |
|---|---|
| Investments per year | 30 |
| Average check | $2M |
| Share ending Closed | 40% |
| Failures avoided by model | 20% |
| Model cost (one-time) | $150K |

| Step | Calculation | Result |
|---|---|---|
| Failed investments per year | 30 x 0.40 | 12 |
| Capital lost to failures | 12 x $2M | $24M |
| Failures avoided | 12 x 0.20 | 2.4 startups |
| Capital protected | 2.4 x $2M | $4.8M |
| ROI (Year 1) | ($4.8M - $0.15M) / $0.15M | ~3,100% |

*Caveat: the figures are assumptions, and the estimate is optimistic because an avoided failure does not recover the full check.*
