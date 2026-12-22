"""Tests for SQLite persistence and parameterized SQL queries."""

from pathlib import Path

from payguard.data_gen import generate_dataset
from payguard.database import (
    get_region_summary,
    get_top_risky_merchants,
    get_transaction_by_id,
    get_user_risk_summary,
    save_to_sqlite,
)


def test_sqlite_roundtrip_and_sql_injection_safety(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    tables = generate_dataset(n_users=60, n_merchants=15, n_transactions=300, seed=7)
    save_to_sqlite(tables, db_path=db_path)

    sample_tx = tables["transactions"].iloc[0]
    fetched = get_transaction_by_id(str(sample_tx["tx_id"]), db_path=db_path)
    assert fetched is not None
    assert fetched["tx_id"] == sample_tx["tx_id"]

    summary = get_user_risk_summary(str(sample_tx["user_id"]), db_path=db_path)
    assert summary["total_tx"] >= 1

    # Parameterized query must treat SQL injection payload as harmless literal string
    evil = get_user_risk_summary("' OR '1'='1", db_path=db_path)
    assert evil["total_tx"] == 0

    merchants = get_top_risky_merchants(limit=5, db_path=db_path)
    assert isinstance(merchants, list)
    regions = get_region_summary(db_path=db_path)
    assert len(regions) >= 1
