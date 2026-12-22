"""Synthetic payment ecosystem generator for PayGuard AI.

Creates realistic users, merchants, transactions, disputes, and coordinated
shared-device / shared-IP fraud rings so every ML, SQL, Graph, RAG, and
Evaluation component runs end-to-end with zero external data dependencies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from payguard.config import RANDOM_SEED

REGIONS = ["NA", "EU", "APAC", "LATAM"]
MERCHANT_CATEGORIES = [
    ("groceries", 0.004),
    ("utilities", 0.003),
    ("travel", 0.008),
    ("apparel", 0.009),
    ("electronics", 0.015),
    ("digital_goods", 0.018),
    ("gift_cards", 0.021),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def generate_dataset(
    n_users: int = 800,
    n_merchants: int = 80,
    n_transactions: int = 6000,
    seed: int = RANDOM_SEED,
) -> dict[str, pd.DataFrame]:
    """Generate synthetic users, merchants, transactions, and disputes tables."""
    rng = np.random.default_rng(seed)

    # 1. Users
    user_ids = [f"U{idx:04d}" for idx in range(1, n_users + 1)]
    home_devices = [f"DEV-{idx:04d}" for idx in range(1, n_users + 1)]
    home_ips = [f"10.{(idx // 250) + 1}.{(idx % 250)}.{rng.integers(2, 250)}" for idx in range(n_users)]
    users = pd.DataFrame(
        {
            "user_id": user_ids,
            "region": rng.choice(REGIONS, size=n_users, p=[0.38, 0.27, 0.22, 0.13]),
            "account_age_days": rng.integers(5, 1800, size=n_users),
            "avg_spend": np.round(rng.lognormal(mean=4.2, sigma=0.55, size=n_users), 2),
            "home_device": home_devices,
            "home_ip": home_ips,
        }
    )

    # 2. Merchants
    cat_indices = rng.integers(0, len(MERCHANT_CATEGORIES), size=n_merchants)
    merchant_ids = [f"M{idx:03d}" for idx in range(1, n_merchants + 1)]
    merchants = pd.DataFrame(
        {
            "merchant_id": merchant_ids,
            "merchant_name": [f"Merchant_{idx:03d}" for idx in range(1, n_merchants + 1)],
            "category": [MERCHANT_CATEGORIES[i][0] for i in cat_indices],
            "base_cb_rate": [MERCHANT_CATEGORIES[i][1] for i in cat_indices],
            "region": rng.choice(REGIONS, size=n_merchants, p=[0.40, 0.25, 0.22, 0.13]),
        }
    )
    merchants["merchant_chargeback_rate"] = np.round(
        np.clip(
            merchants["base_cb_rate"] * rng.uniform(0.55, 1.85, size=n_merchants),
            0.001,
            0.045,
        ),
        4,
    )

    # Plant 4 coordinated fraud rings (shared device + shared IP across multiple users)
    ring_devices = [f"DEV-RING-{i}" for i in range(1, 5)]
    ring_ips = [f"198.51.100.{10 + i}" for i in range(1, 5)]
    ring_user_to_ring: dict[str, int] = {}
    for ring_idx in range(4):
        start = ring_idx * 8
        for uid in user_ids[start : start + 7]:
            ring_user_to_ring[uid] = ring_idx

    # 3. Transactions
    sampled_user_idx = rng.integers(0, n_users, size=n_transactions)
    sampled_merchant_idx = rng.integers(0, n_merchants, size=n_transactions)

    tx_user_ids = [user_ids[i] for i in sampled_user_idx]
    tx_merchant_ids = [merchant_ids[i] for i in sampled_merchant_idx]

    user_lookup = users.set_index("user_id")
    merch_lookup = merchants.set_index("merchant_id")

    hours = rng.integers(0, 24, size=n_transactions)
    is_night = ((hours >= 1) & (hours <= 5)).astype(int)

    # Create timestamps spanning 90 days
    base_ts = pd.Timestamp("2026-09-01 00:00:00")
    day_offsets = rng.integers(0, 90, size=n_transactions)
    minutes = rng.integers(0, 60, size=n_transactions)
    timestamps = [
        (base_ts + pd.Timedelta(days=int(d), hours=int(h), minutes=int(m))).isoformat()
        for d, h, m in zip(day_offsets, hours, minutes)
    ]

    # Assign devices & IPs (normal vs new vs fraud ring)
    devices: list[str] = []
    ips: list[str] = []
    is_new_device = np.zeros(n_transactions, dtype=int)
    in_ring_tx = np.zeros(n_transactions, dtype=int)

    for i, uid in enumerate(tx_user_ids):
        if uid in ring_user_to_ring and rng.random() < 0.62:
            r_idx = ring_user_to_ring[uid]
            devices.append(ring_devices[r_idx])
            ips.append(ring_ips[r_idx])
            is_new_device[i] = 1
            in_ring_tx[i] = 1
        elif rng.random() < 0.14:
            devices.append(f"DEV-TMP-{rng.integers(1000, 9999)}")
            ips.append(f"203.0.113.{rng.integers(2, 250)}")
            is_new_device[i] = 1
        else:
            devices.append(user_lookup.loc[uid, "home_device"])
            ips.append(user_lookup.loc[uid, "home_ip"])

    user_regions = np.array([user_lookup.loc[uid, "region"] for uid in tx_user_ids])
    merch_regions = np.array([merch_lookup.loc[mid, "region"] for mid in tx_merchant_ids])
    merch_categories = np.array([merch_lookup.loc[mid, "category"] for mid in tx_merchant_ids])
    merch_cb = np.array([merch_lookup.loc[mid, "merchant_chargeback_rate"] for mid in tx_merchant_ids])
    account_age = np.array([user_lookup.loc[uid, "account_age_days"] for uid in tx_user_ids])
    user_avg_spend = np.array([user_lookup.loc[uid, "avg_spend"] for uid in tx_user_ids])

    is_international = (user_regions != merch_regions).astype(int)
    distance_km = np.where(
        is_new_device == 1,
        rng.gamma(shape=2.6, scale=350.0, size=n_transactions),
        rng.gamma(shape=1.4, scale=45.0, size=n_transactions),
    )
    distance_km = np.round(np.clip(distance_km, 0.5, 9500.0), 1)

    velocity_1h = np.where(
        (in_ring_tx == 1) | (is_new_device == 1),
        rng.poisson(lam=2.4, size=n_transactions) + 1,
        rng.poisson(lam=0.6, size=n_transactions) + 1,
    )
    velocity_24h = velocity_1h + rng.poisson(lam=1.8, size=n_transactions)

    amount_multiplier = np.where(
        in_ring_tx == 1,
        rng.uniform(2.2, 6.5, size=n_transactions),
        np.where(
            is_new_device == 1,
            rng.uniform(1.0, 4.0, size=n_transactions),
            rng.lognormal(mean=0.0, sigma=0.45, size=n_transactions),
        ),
    )
    amount = np.round(np.clip(user_avg_spend * amount_multiplier, 3.0, 4800.0), 2)
    amount_vs_user_avg = np.round(amount / np.maximum(user_avg_spend, 1.0), 3)

    # Pre-compute shared entity counts (mirrors what graph.py computes from links)
    tx_df_tmp = pd.DataFrame({"user_id": tx_user_ids, "device_id": devices, "ip_address": ips})
    dev_counts = tx_df_tmp.groupby("device_id")["user_id"].nunique()
    ip_counts = tx_df_tmp.groupby("ip_address")["user_id"].nunique()
    shared_device_users = tx_df_tmp["device_id"].map(dev_counts).to_numpy()
    shared_ip_users = tx_df_tmp["ip_address"].map(ip_counts).to_numpy()

    high_risk_cat = np.isin(merch_categories, ["digital_goods", "gift_cards", "electronics"]).astype(float)

    # Realistic latent fraud log-odds (~7-9% positive class -> imbalanced!)
    logit = (
        -4.55
        + 1.35 * is_new_device
        + 0.72 * is_night
        + 0.45 * is_international
        + 0.0014 * np.minimum(distance_km, 2500.0)
        + 0.52 * np.maximum(velocity_1h - 2, 0)
        + 0.24 * np.maximum(amount_vs_user_avg - 2.0, 0)
        + 0.90 * (account_age < 30).astype(float)
        + 38.0 * merch_cb
        + 0.45 * high_risk_cat
        + 0.95 * (shared_device_users >= 3).astype(float)
        + 0.55 * (shared_ip_users >= 4).astype(float)
        + rng.normal(0, 0.55, size=n_transactions)
    )
    fraud_prob = _sigmoid(logit)
    is_fraud = (rng.random(n_transactions) < fraud_prob).astype(int)

    transactions = pd.DataFrame(
        {
            "tx_id": [f"TX{idx:05d}" for idx in range(1, n_transactions + 1)],
            "user_id": tx_user_ids,
            "merchant_id": tx_merchant_ids,
            "timestamp": timestamps,
            "amount": amount,
            "log_amount": np.round(np.log1p(amount), 4),
            "hour_of_day": hours,
            "is_night": is_night,
            "is_new_device": is_new_device,
            "is_international": is_international,
            "distance_km": distance_km,
            "velocity_1h": velocity_1h,
            "velocity_24h": velocity_24h,
            "device_id": devices,
            "ip_address": ips,
            "user_region": user_regions,
            "merchant_category": merch_categories,
            "account_age_days": account_age,
            "merchant_chargeback_rate": merch_cb,
            "amount_vs_user_avg": amount_vs_user_avg,
            "shared_device_users": shared_device_users,
            "shared_ip_users": shared_ip_users,
            "is_fraud": is_fraud,
        }
    )

    # 4. Disputes (most frauds + small fraction of legitimate friendly-fraud disputes)
    dispute_mask = (transactions["is_fraud"] == 1) & (rng.random(n_transactions) < 0.72)
    friendly_mask = (transactions["is_fraud"] == 0) & (rng.random(n_transactions) < 0.015)
    disputed_tx = transactions[dispute_mask | friendly_mask].copy()

    reasons = np.where(
        disputed_tx["is_fraud"] == 1,
        rng.choice(
            ["unauthorized_transaction", "account_takeover", "card_not_present_fraud"],
            size=len(disputed_tx),
        ),
        rng.choice(["item_not_received", "friendly_fraud_claim", "duplicate_charge"], size=len(disputed_tx)),
    )
    disputes = pd.DataFrame(
        {
            "dispute_id": [f"DSP{idx:04d}" for idx in range(1, len(disputed_tx) + 1)],
            "tx_id": disputed_tx["tx_id"].to_numpy(),
            "user_id": disputed_tx["user_id"].to_numpy(),
            "merchant_id": disputed_tx["merchant_id"].to_numpy(),
            "reason": reasons,
            "status": np.where(disputed_tx["is_fraud"] == 1, "confirmed_fraud", "resolved_legit"),
            "notes": [
                f"Buyer {uid} reports {rsn} on {tid} for USD {amt:.2f}."
                for uid, rsn, tid, amt in zip(
                    disputed_tx["user_id"], reasons, disputed_tx["tx_id"], disputed_tx["amount"]
                )
            ],
        }
    )

    return {
        "users": users,
        "merchants": merchants,
        "transactions": transactions,
        "disputes": disputes,
    }
