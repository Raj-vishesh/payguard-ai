# Fraud Risk Scoring and Decision Threshold Policy

## Policy ID: FR-201 — Risk Triage Bands
All incoming transactions receive a calibrated fraud probability score `p` between 0 and 1 from the production ML ensemble:
- **LOW RISK (`p < 0.25`)**: Eligible for `APPROVE` unless overridden by a hard compliance rule (e.g., confirmed fraud ring or sanctions match).
- **MEDIUM RISK (`0.25 <= p < 0.72`)**: Route to `MANUAL_REVIEW` for analyst investigation with supporting SQL history, graph links, and policy citations.
- **HIGH RISK (`p >= 0.72`)**: Default to `BLOCK` and trigger automated step-up verification or account protection hold.

## Policy ID: FR-202 — Velocity and Card-Testing Indicators
Card testing typically appears as multiple small transactions (under USD 25) followed by a larger purchase, or 5 or more attempts within 24 hours. High 1-hour velocity (`velocity_1h >= 4`) combined with a new device warrants immediate escalation even when the ticket amount is modest.

## Policy ID: FR-203 — Cost-Aware Threshold Optimization
Decision thresholds must account for asymmetric business costs: missing a true fraud costs substantially more (USD 120 average unrecovered loss) than a false decline (USD 18 margin and friction cost) or a manual review (USD 6 analyst cost). Review policies should be periodically evaluated using PR-AUC, Recall at target precision, and Brier calibration score rather than raw accuracy alone.

## Policy ID: FR-204 — New Account Risk
Accounts younger than 30 days carry elevated first-party and stolen-credential risk. When `account_age_days < 30` and `amount_vs_user_avg > 3.0`, escalate to `MANUAL_REVIEW` even if the raw probability falls slightly below the high-risk band.
