"""SQLite persistence and parameterized SQL analytics layer.

Demonstrates clean relational schema design and safe parameterized queries
(zero string-interpolated user input to prevent SQL injection).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from payguard.config import DB_PATH


def save_to_sqlite(tables: dict[str, pd.DataFrame], db_path: Path = DB_PATH) -> Path:
    """Persist generated tables into SQLite with useful indexes."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tx_user ON transactions(user_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tx_merchant ON transactions(merchant_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tx_device ON transactions(device_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_disp_user ON disputes(user_id)")
        conn.commit()
    return db_path


def load_transactions(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load the full transactions table from SQLite."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM transactions", conn)


def get_transaction_by_id(tx_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    """Fetch a single transaction with joined user and merchant context."""
    query = """
        SELECT
            t.*,
            u.region AS home_region,
            u.avg_spend AS user_avg_spend,
            m.merchant_name,
            m.category AS merchant_category_name,
            m.base_cb_rate
        FROM transactions t
        JOIN users u ON t.user_id = u.user_id
        JOIN merchants m ON t.merchant_id = m.merchant_id
        WHERE t.tx_id = ?
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(query, (tx_id,)).fetchone()
    return dict(row) if row else None


def get_user_risk_summary(user_id: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Compute SQL history stats for a user (parameterized query)."""
    summary_sql = """
        SELECT
            t.user_id,
            COUNT(*) AS total_tx,
            ROUND(COALESCE(AVG(t.amount), 0), 2) AS avg_amount,
            ROUND(COALESCE(MAX(t.amount), 0), 2) AS max_amount,
            SUM(t.is_new_device) AS new_device_tx_count,
            SUM(t.is_international) AS international_tx_count,
            ROUND(AVG(t.velocity_1h), 2) AS avg_velocity_1h,
            COALESCE(d.dispute_count, 0) AS prior_disputes,
            COALESCE(d.confirmed_fraud_count, 0) AS prior_confirmed_fraud
        FROM transactions t
        LEFT JOIN (
            SELECT
                user_id,
                COUNT(*) AS dispute_count,
                SUM(CASE WHEN status = 'confirmed_fraud' THEN 1 ELSE 0 END) AS confirmed_fraud_count
            FROM disputes
            WHERE user_id = ?
            GROUP BY user_id
        ) d ON t.user_id = d.user_id
        WHERE t.user_id = ?
        GROUP BY t.user_id
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(summary_sql, (user_id, user_id)).fetchone()
    if not row:
        return {"user_id": user_id, "total_tx": 0, "prior_disputes": 0, "prior_confirmed_fraud": 0}
    return dict(row)


def get_top_risky_merchants(limit: int = 8, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Aggregate merchant volume, fraud count, and dispute ratio via SQL."""
    query = """
        SELECT
            m.merchant_id,
            m.category,
            m.region,
            COUNT(t.tx_id) AS tx_count,
            SUM(t.is_fraud) AS fraud_count,
            ROUND(100.0 * SUM(t.is_fraud) / COUNT(t.tx_id), 2) AS observed_fraud_pct,
            ROUND(100.0 * m.merchant_chargeback_rate, 2) AS cb_rate_pct
        FROM merchants m
        JOIN transactions t ON m.merchant_id = t.merchant_id
        GROUP BY m.merchant_id, m.category, m.region, m.merchant_chargeback_rate
        HAVING COUNT(t.tx_id) >= 20
        ORDER BY observed_fraud_pct DESC, cb_rate_pct DESC
        LIMIT ?
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, (limit,)).fetchall()
    return [dict(r) for r in rows]


def get_region_summary(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return transaction volume and fraud rates grouped by region."""
    query = """
        SELECT
            user_region AS region,
            COUNT(*) AS tx_count,
            ROUND(AVG(amount), 2) AS avg_amount,
            SUM(is_fraud) AS fraud_count,
            ROUND(100.0 * SUM(is_fraud) / COUNT(*), 2) AS fraud_rate_pct
        FROM transactions
        GROUP BY user_region
        ORDER BY fraud_rate_pct DESC
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query).fetchall()
    return [dict(r) for r in rows]
