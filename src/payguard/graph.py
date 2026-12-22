"""Transaction entity graph for shared-device and shared-IP fraud ring detection.

Builds a bipartite/heterogeneous graph using NetworkX:
    user  <-->  device
    user  <-->  ip_address
    user  <-->  merchant

If multiple distinct accounts share the same device or proxy IP, they form a
suspicious connected entity that single-row ML features often miss.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd


class FraudGraphAnalyzer:
    """Lightweight NetworkX graph analyzer for payment collusion rings."""

    def __init__(self, transactions: pd.DataFrame) -> None:
        self.graph = nx.Graph()
        self._build_graph(transactions)

    def _build_graph(self, transactions: pd.DataFrame) -> None:
        for row in transactions[["user_id", "device_id", "ip_address", "merchant_id"]].itertuples(
            index=False
        ):
            user_node = f"user:{row.user_id}"
            device_node = f"device:{row.device_id}"
            ip_node = f"ip:{row.ip_address}"
            merch_node = f"merchant:{row.merchant_id}"

            self.graph.add_node(user_node, node_type="user")
            self.graph.add_node(device_node, node_type="device")
            self.graph.add_node(ip_node, node_type="ip")
            self.graph.add_node(merch_node, node_type="merchant")

            self.graph.add_edge(user_node, device_node, rel="used_device")
            self.graph.add_edge(user_node, ip_node, rel="used_ip")
            self.graph.add_edge(user_node, merch_node, rel="paid_merchant")

    def inspect_entity_risk(
        self,
        user_id: str,
        device_id: str,
        ip_address: str,
    ) -> dict[str, Any]:
        """Return shared-device, shared-IP, and fraud-ring assessment."""
        device_node = f"device:{device_id}"
        ip_node = f"ip:{ip_address}"
        user_node = f"user:{user_id}"

        device_users = (
            sorted(
                n.split(":", 1)[1]
                for n in self.graph.neighbors(device_node)
                if n.startswith("user:")
            )
            if device_node in self.graph
            else [user_id]
        )
        ip_users = (
            sorted(
                n.split(":", 1)[1]
                for n in self.graph.neighbors(ip_node)
                if n.startswith("user:")
            )
            if ip_node in self.graph
            else [user_id]
        )

        # Two-hop neighbor count strictly over device/ip links
        linked_users = set(device_users) | set(ip_users)
        user_degree = self.graph.degree(user_node) if user_node in self.graph else 0

        shared_device_count = len(device_users)
        shared_ip_count = len(ip_users)
        ring_detected = shared_device_count >= 3 or shared_ip_count >= 4

        risk_level = "HIGH" if shared_device_count >= 3 else ("MEDIUM" if shared_ip_count >= 4 else "LOW")

        return {
            "user_id": user_id,
            "device_id": device_id,
            "ip_address": ip_address,
            "shared_device_users": shared_device_count,
            "shared_ip_users": shared_ip_count,
            "linked_accounts_sample": sorted(linked_users)[:6],
            "user_graph_degree": int(user_degree),
            "ring_detected": ring_detected,
            "graph_risk_level": risk_level,
        }

    def summarize_rings(self, min_device_users: int = 3) -> list[dict[str, Any]]:
        """List detected shared-device collusion rings across the network."""
        rings: list[dict[str, Any]] = []
        for node, data in self.graph.nodes(data=True):
            if data.get("node_type") != "device":
                continue
            users = sorted(
                n.split(":", 1)[1]
                for n in self.graph.neighbors(node)
                if n.startswith("user:")
            )
            if len(users) >= min_device_users:
                rings.append(
                    {
                        "device_id": node.split(":", 1)[1],
                        "linked_user_count": len(users),
                        "sample_users": users[:6],
                    }
                )
        rings.sort(key=lambda r: r["linked_user_count"], reverse=True)
        return rings

    def graph_stats(self) -> dict[str, int]:
        """Return compact graph topology metrics."""
        counts: dict[str, int] = {"user": 0, "device": 0, "ip": 0, "merchant": 0}
        for _, data in self.graph.nodes(data=True):
            ntype = data.get("node_type", "")
            if ntype in counts:
                counts[ntype] += 1
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            **{f"{k}_nodes": v for k, v in counts.items()},
        }
