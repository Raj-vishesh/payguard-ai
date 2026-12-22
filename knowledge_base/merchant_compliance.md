# Merchant Compliance and Category Risk Policy

## Policy ID: MC-401 — Merchant Chargeback Monitoring
Merchants are tracked monthly using trailing chargeback ratios calculated from settled transactions and confirmed disputes:
- Standard monitoring: chargeback rate below 0.8% (`0.008`).
- Watchlist tier: chargeback rate between 0.8% and 1.5% (`0.008 - 0.015`). Require closer review on high-value disputes.
- Excessive risk tier: chargeback rate above 1.5% (`0.015`). Escalate linked transactions and flag merchant for underwriting review.

## Policy ID: MC-402 — High-Risk Categories
Digital goods, crypto vouchers, electronics, and gift cards attract disproportionate chargeback abuse compared to groceries or utilities. However, analysts must avoid blanket declines based solely on merchant category or region; combine category baseline risk with behavioral signals to prevent unfair false declines.

## Policy ID: MC-403 — Cross-Border Transactions
Cross-border (`is_international = 1`) payments are legitimately common for travel and e-commerce. Cross-border status alone is never sufficient grounds to block a transaction without corroborating anomalies such as new device, high velocity, unusual amount ratio, or graph collusion links.
