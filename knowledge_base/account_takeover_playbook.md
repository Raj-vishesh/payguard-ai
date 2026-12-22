# Account Takeover and Fraud Ring Playbook

## Policy ID: ATO-301 — Shared Device and Shared IP Rings
Coordinated fraud rings frequently reuse devices, emulators, or residential proxy IPs across multiple accounts. Graph analytics checks connected entities (`user -> device`, `user -> ip`, `user -> merchant`):
- If a device is linked to **3 or more distinct users**, treat it as a high-confidence fraud ring indicator (`shared_device_users >= 3`) and escalate or block.
- If an IP address is linked to **4 or more distinct users** with elevated dispute rates, flag the connected component for ring investigation.

## Policy ID: ATO-302 — Impossible Travel and Nighttime Anomalies
Transactions initiated between 01:00 and 05:00 local time from a new device at a location more than 1,000 km away from the account's home region indicate potential impossible travel / account takeover. Combine graph ring status, SQL velocity history, and ML score before placing a temporary hold.

## Policy ID: ATO-303 — Human-in-the-Loop Escalation
Account-level freezes or permanent blocks may only be executed after analyst verification. Automated agents must return a structured recommendation (`APPROVE`, `MANUAL_REVIEW`, or `BLOCK`), evidence from tool calls, confidence level, and exact policy IDs cited.
