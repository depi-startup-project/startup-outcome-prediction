# Business Angles: Startup Success Prediction
 
## Stakeholder Audit
 
| Stakeholder | Role | What they need | How they use the model |
|---|---|---|---|
| Fund partner | Makes the final investment decision | Fewer write-offs, a higher hit-rate on acquisitions, and defensible decisions | Reads the ranked list and the key drivers before the investment committee |
| Investment analyst | Screens deal flow every day | Less time per startup, and a clear reason behind each score | Uses the predicted `Operating_Status` probabilities to decide which startups to review first |
| Limited partners (indirect) | Provide the capital | Controlled risk and stronger portfolio returns | Benefit from capital moving toward stronger startups; do not use the model directly |
| Data team | Builds and maintains the model | A leakage-free point-in-time dataset ($T_0$), clean data, measurable success | Owns the pipeline, monitoring, and retraining |
 
## Decision the Model Supports
 
When a startup raises its first funding round ($T_0$), should the fund prioritize analyst time and capital for due diligence? The model predicts the startup's **`Operating_Status`** (`Operating`, `Acquired`, or `Closed`) and returns a probability for each class, using only information available at or before $T_0$.
 
| Predicted `Operating_Status` | Meaning | Workflow decision |
|---|---|---|
| `Acquired` | High exit potential | **Fast-Track:** advance to deep due diligence |
| `Operating` | Moderate risk, sustainable growth | **Standard Review:** normal analyst evaluation |
| `Closed` | High failure risk | **Auto-Deprioritize / Reject:** filter out before heavy due-diligence hours |
 
## Business Angles
 
1. **Deal-flow prioritization:** Rank newly funded startups by `P(Acquired)` so analysts review the top deciles first.
2. **Early risk filtering:** Deprioritize startups with a high `P(Closed)` before spending due-diligence hours. This supports the objective of reducing the share of investments ending `Closed` by 15%.
3. **Due-diligence focus:** Use the model's feature attributions (investor track record, serial founder history, round size vs. the trailing market median) to guide analyst investigation.
 
## Known Limitations
 
- **Snapshot-based target:** `status` reflects the Crunchbase snapshot of December 2013, so companies funded later had less time to be acquired or to close. The cohort is limited to first rounds in 2005–2009, `first_round_year` is not used as a predictor, performance is measured on a later time period, and a fixed 4-year label is used as a sensitivity check.
- **Funded companies only:** the model sees companies that raised a dated first round, so it says nothing about startups that never raised.
- **Source coverage:** Crunchbase coverage and disclosure were uneven in the 2005–2009 period.
 
## Out of Scope
 
- Predicting exact acquisition or IPO valuations or financial multiples.
- Treating IPOs as a class: companies with `status = ipo` are excluded from the dataset, not merged into `Acquired`.
- Replacing human judgment: the model supports deal screening, it does not make the final investment decision.
- Scoring startups that have not yet raised a dated first funding round.
- Live web scraping. Any API enrichment (for example, company metadata for new deals) is shown to analysts as extra context and is not an input to the model.
 