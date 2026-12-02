# Business Angles: Startup Outcome Prediction

## Stakeholder Audit

| Stakeholder | Role | What they need | How they use the model |
|---|---|---|---|
| Fund partner | Makes the final investment decision | Fewer failed investments and defensible decisions | Reads the ranked list and risk flag before the investment committee |
| Investment analyst | Screens deal flow every day | Less time per startup, and a reason behind each score | Uses the score to decide which startups to review first |
| Limited partners (indirect) | Provide the capital | Controlled risk and stable returns | Benefit from fewer capital losses; do not use the model directly |
| Data team | Builds and maintains the model | A clear target, clean data, measurable success | Owns the pipeline, monitoring, and retraining |

## Decision the Model Supports

When a startup raises its first funding round, should the fund spend analyst time and capital on it? The model estimates the startup's likely outcome (Operating, Acquired, or Closed) from information available at that moment.

## Business Angles

1. **Risk screening:** flag startups with a high chance of closing before analysts spend time on them.
2. **Deal-flow prioritization:** rank startups so analysts review the most promising ones first.
3. **Due-diligence focus:** use the model's main drivers to decide what to investigate for a flagged startup.

## Out of Scope

- Predicting valuation or returns.
- Replacing human judgment: the model supports the decision, it does not make it.
- Scoring startups that have not raised any funding round.