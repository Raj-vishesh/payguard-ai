"""Tests for NetworkX transaction entity graph fraud-ring detection."""

from payguard.data_gen import generate_dataset
from payguard.graph import FraudGraphAnalyzer


def test_graph_detects_planted_fraud_rings() -> None:
    tables = generate_dataset(n_users=100, n_merchants=20, n_transactions=800, seed=42)
    analyzer = FraudGraphAnalyzer(tables["transactions"])
    stats = analyzer.graph_stats()
    assert stats["total_nodes"] > 100
    assert stats["total_edges"] > 200

    rings = analyzer.summarize_rings(min_device_users=3)
    assert len(rings) >= 1

    ring_row = tables["transactions"][tables["transactions"]["shared_device_users"] >= 3].iloc[0]
    risk = analyzer.inspect_entity_risk(
        user_id=str(ring_row["user_id"]),
        device_id=str(ring_row["device_id"]),
        ip_address=str(ring_row["ip_address"]),
    )
    assert risk["ring_detected"] is True
    assert risk["shared_device_users"] >= 3
