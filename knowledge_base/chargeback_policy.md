# Chargeback and Dispute Resolution Policy

## Policy ID: CB-101 — Unauthorized Transaction Disputes
When a buyer reports an unauthorized transaction, analysts must verify three core signals before issuing a final decision:
1. Device fingerprint match: Whether the transaction originated from a previously trusted device (`is_new_device = 0`).
2. IP and geolocation consistency: Whether the checkout distance exceeds 500 km from the account's usual location.
3. Velocity spike: Three or more transactions within 60 minutes strongly indicate potential card testing or account takeover.

Transactions exceeding USD 500 from a new device with distance above 500 km should be escalated to `MANUAL_REVIEW` or `BLOCK` depending on risk score.

## Policy ID: CB-102 — Chargeback Time Windows
Buyers may submit unauthorized-transaction disputes within 120 days of the settlement date. Friendly-fraud claims (where the buyer's known device, usual IP, and normal shopping category match historical behavior) must be routed to `MANUAL_REVIEW` with seller protection evidence collected rather than auto-refunding.

## Policy ID: CB-103 — Seller Protection Eligibility
Merchants are eligible for Seller Protection when:
- Shipping proof confirms delivery to the verified address on the transaction record.
- Merchant historical chargeback rate remains below 1.0% (0.01) over the trailing 90 days.
- The transaction was not flagged as part of a confirmed shared-device collusion ring.

## Policy ID: CB-104 — High-Value Instant Refunds
Never automatically approve refunds or high-risk authorizations above USD 1,000 when model fraud probability is at or above 0.45. Always require human-in-the-loop analyst approval to balance customer trust against financial loss.
