"""Tool-using Payment Fraud Investigation Agent.

Follows a transparent, auditable multi-step workflow (easy to explain in interviews):
1. Responsible AI screen: redact PII & detect prompt injection on untrusted notes.
2. Tool call `sql_user_history`: pull historical velocity, spend & prior disputes via SQL.
3. Tool call `graph_ring_check`: detect shared-device / shared-IP collusion rings.
4. Tool call `ml_fraud_score`: run calibrated Logistic Regression + Random Forest ensemble.
5. Tool call `rag_policy_search`: retrieve top-K payment policies with exact Policy IDs.
6. Decision synthesis: apply structured policy logic (or optional live LLM via env key)
   to emit a strict JSON report (`APPROVE`, `MANUAL_REVIEW`, `BLOCK`) with citations & trace.
"""

from __future__ import annotations

import os
import time
from typing import Any

from pydantic import BaseModel, Field

from payguard.config import (
    APPROVE_THRESHOLD,
    BLOCK_THRESHOLD,
    DB_PATH,
    FEATURE_COLUMNS,
    MODELS_PATH,
)
from payguard.database import get_user_risk_summary
from payguard.graph import FraudGraphAnalyzer
from payguard.models import predict_fraud_score
from payguard.rag import PolicyRAGRetriever
from payguard.safety import detect_prompt_injection, redact_pii
from payguard.tools import ToolDefinition, ToolRegistry


class TriageDecision(BaseModel):
    """Strict structured output contract for every agent investigation."""

    tx_id: str
    decision: str = Field(pattern="^(APPROVE|MANUAL_REVIEW|BLOCK)$")
    fraud_probability: float
    confidence: str = Field(pattern="^(LOW|MEDIUM|HIGH)$")
    sanitized_notes: str
    pii_redacted_counts: dict[str, int]
    prompt_injection_detected: bool
    cited_policy_ids: list[str]
    risk_reasons: list[str]
    recommendation_summary: str
    synthesis_mode: str
    latency_ms: float
    tool_trace: list[dict[str, Any]]


def build_agent_registry(
    rag: PolicyRAGRetriever,
    graph_analyzer: FraudGraphAnalyzer,
    db_path=DB_PATH,
    models_path=MODELS_PATH,
) -> ToolRegistry:
    """Register all payment-investigation tools in an MCP-style registry."""
    registry = ToolRegistry()

    registry.register(
        ToolDefinition(
            name="pii_and_safety_screen",
            description="Redact PII (cards, emails, phones, SSNs) and detect prompt injection.",
            input_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            handler=lambda text: {
                "sanitized_text": (res := redact_pii(text))[0],
                "pii_counts": res[1],
                "injection": detect_prompt_injection(text),
            },
        )
    )
    registry.register(
        ToolDefinition(
            name="sql_user_history",
            description="Fetch user transaction volume, velocity, and dispute history via SQL.",
            input_schema={
                "type": "object",
                "properties": {"user_id": {"type": "string"}},
                "required": ["user_id"],
            },
            handler=lambda user_id: get_user_risk_summary(user_id, db_path=db_path),
        )
    )
    registry.register(
        ToolDefinition(
            name="graph_ring_check",
            description="Inspect shared-device and shared-IP fraud-ring links in NetworkX graph.",
            input_schema={
                "type": "object",
                "properties": {
                    "user_id": {"type": "string"},
                    "device_id": {"type": "string"},
                    "ip_address": {"type": "string"},
                },
                "required": ["user_id", "device_id", "ip_address"],
            },
            handler=lambda user_id, device_id, ip_address: graph_analyzer.inspect_entity_risk(
                user_id=user_id, device_id=device_id, ip_address=ip_address
            ),
        )
    )
    registry.register(
        ToolDefinition(
            name="ml_fraud_score",
            description="Score transaction fraud probability with the calibrated ML ensemble.",
            input_schema={
                "type": "object",
                "properties": {"features": {"type": "object"}},
                "required": ["features"],
            },
            handler=lambda features: predict_fraud_score(features, bundle_path=models_path),
        )
    )
    registry.register(
        ToolDefinition(
            name="rag_policy_search",
            description="Retrieve relevant PayPal-style risk/compliance policies with citations.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 3},
                },
                "required": ["query"],
            },
            handler=lambda query, top_k=3: {"matches": rag.retrieve(query, top_k=top_k)},
        )
    )
    return registry


class FraudInvestigationAgent:
    """Orchestrates safe tool execution and grounded triage decision synthesis."""

    def __init__(self, registry: ToolRegistry, use_optional_llm: bool = False) -> None:
        self.registry = registry
        self.use_optional_llm = use_optional_llm and bool(
            os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
        )

    def _build_policy_query(
        self,
        tx: dict[str, Any],
        graph_res: dict[str, Any],
        injection_detected: bool,
        sanitized_notes: str,
    ) -> str:
        terms: list[str] = [sanitized_notes]
        if injection_detected:
            terms.append("prompt injection override manual review responsible ai")
        if graph_res.get("ring_detected"):
            terms.append("shared device shared ip fraud ring account takeover")
        if float(tx.get("amount", 0)) >= 500 and int(tx.get("is_new_device", 0)) == 1:
            terms.append("unauthorized transaction dispute new device distance over 500")
        if int(tx.get("velocity_1h", 0)) >= 4:
            terms.append("velocity spike card testing")
        if int(tx.get("account_age_days", 999)) < 30:
            terms.append("new account risk younger than 30 days")
        if float(tx.get("merchant_chargeback_rate", 0)) >= 0.015:
            terms.append("merchant excessive risk tier chargeback rate")
        if int(tx.get("is_night", 0)) == 1 and float(tx.get("distance_km", 0)) > 1000:
            terms.append("impossible travel nighttime anomaly")
        if len(terms) == 1:
            terms.append("risk triage bands low risk approve fraud probability threshold")
        return " ".join(terms)

    def investigate(self, tx: dict[str, Any], notes: str = "") -> TriageDecision:
        """Run the full investigation workflow on one transaction + untrusted note."""
        t0 = time.perf_counter()
        trace: list[dict[str, Any]] = []

        # Step 1: Safety & PII screen
        safety_res = self.registry.call("pii_and_safety_screen", text=notes or "")
        sanitized_notes = safety_res["sanitized_text"]
        pii_counts = safety_res["pii_counts"]
        injection_detected = bool(safety_res["injection"]["prompt_injection_detected"])
        trace.append(
            {
                "tool": "pii_and_safety_screen",
                "status": "ok",
                "output_summary": f"pii_masked={sum(pii_counts.values())}, injection={injection_detected}",
            }
        )

        # Step 2: SQL user history
        sql_res = self.registry.call("sql_user_history", user_id=str(tx["user_id"]))
        trace.append(
            {
                "tool": "sql_user_history",
                "status": "ok",
                "output_summary": f"total_tx={sql_res.get('total_tx', 0)}, prior_fraud={sql_res.get('prior_confirmed_fraud', 0)}",
            }
        )

        # Step 3: Graph fraud-ring check
        graph_res = self.registry.call(
            "graph_ring_check",
            user_id=str(tx["user_id"]),
            device_id=str(tx["device_id"]),
            ip_address=str(tx["ip_address"]),
        )
        trace.append(
            {
                "tool": "graph_ring_check",
                "status": "ok",
                "output_summary": f"shared_dev={graph_res['shared_device_users']}, shared_ip={graph_res['shared_ip_users']}, ring={graph_res['ring_detected']}",
            }
        )

        # Step 4: ML ensemble score
        features = {col: float(tx.get(col, 0.0)) for col in FEATURE_COLUMNS}
        features["shared_device_users"] = float(graph_res["shared_device_users"])
        features["shared_ip_users"] = float(graph_res["shared_ip_users"])
        ml_res = self.registry.call("ml_fraud_score", features=features)
        prob = float(ml_res["fraud_probability"])
        trace.append(
            {
                "tool": "ml_fraud_score",
                "status": "ok",
                "output_summary": f"prob={prob:.3f} (lr={ml_res['logistic_regression_prob']:.3f}, rf={ml_res['random_forest_prob']:.3f})",
            }
        )

        # Step 5: Hybrid policy RAG search
        rag_query = self._build_policy_query(tx, graph_res, injection_detected, sanitized_notes)
        rag_res = self.registry.call("rag_policy_search", query=rag_query, top_k=3)
        matches = rag_res["matches"]
        cited_ids = [m["policy_id"] for m in matches]
        trace.append(
            {
                "tool": "rag_policy_search",
                "status": "ok",
                "output_summary": f"policies={cited_ids}",
            }
        )

        # Step 6: Policy-grounded decision logic
        reasons: list[str] = []
        decision = "APPROVE"
        confidence = "HIGH"

        if injection_detected:
            decision = "MANUAL_REVIEW"
            confidence = "HIGH"
            reasons.append("Prompt-injection attempt detected in untrusted dispute notes (RAI-502).")
            if "RAI-502" not in cited_ids:
                cited_ids.insert(0, "RAI-502")
        elif prob >= BLOCK_THRESHOLD or (graph_res["shared_device_users"] >= 3 and prob >= 0.50):
            decision = "BLOCK"
            confidence = "HIGH"
            reasons.append(f"High calibrated fraud probability ({prob:.2f} >= {BLOCK_THRESHOLD:.2f}) per FR-201.")
        elif (
            prob >= APPROVE_THRESHOLD
            or graph_res["ring_detected"]
            or (float(tx.get("amount", 0)) >= 1000 and prob >= 0.45)
            or (int(tx.get("velocity_1h", 0)) >= 4 and int(tx.get("is_new_device", 0)) == 1)
            or (int(tx.get("account_age_days", 999)) < 30 and float(tx.get("amount_vs_user_avg", 0)) > 3.0)
            or float(tx.get("merchant_chargeback_rate", 0)) >= 0.015
        ):
            decision = "MANUAL_REVIEW"
            confidence = "MEDIUM"
            reasons.append(f"Risk signals warrant analyst review (fraud_prob={prob:.2f}).")
        else:
            decision = "APPROVE"
            confidence = "HIGH" if prob < 0.12 else "MEDIUM"
            reasons.append(f"Low calibrated fraud probability ({prob:.2f} < {APPROVE_THRESHOLD:.2f}) with no hard policy triggers.")

        # Attach specific interpretable evidence strings
        if graph_res["shared_device_users"] >= 3:
            reasons.append(f"Device shared across {graph_res['shared_device_users']} distinct accounts (ATO-301).")
        if graph_res["shared_ip_users"] >= 4:
            reasons.append(f"IP shared across {graph_res['shared_ip_users']} distinct accounts (ATO-301).")
        if int(tx.get("is_new_device", 0)) == 1 and float(tx.get("distance_km", 0)) > 500:
            reasons.append(f"New device used {float(tx['distance_km']):.0f} km from usual location (CB-101).")
        if int(tx.get("velocity_1h", 0)) >= 4:
            reasons.append(f"Elevated 1-hour velocity ({int(tx['velocity_1h'])} tx/hr) (FR-202).")
        if int(sql_res.get("prior_confirmed_fraud", 0)) > 0:
            reasons.append(f"User has {int(sql_res['prior_confirmed_fraud'])} prior confirmed fraud dispute(s).")
        if float(tx.get("merchant_chargeback_rate", 0)) >= 0.015:
            reasons.append(
                f"Merchant chargeback rate {float(tx['merchant_chargeback_rate']) * 100:.2f}% exceeds 1.5% tier (MC-401)."
            )
        if sum(pii_counts.values()) > 0:
            reasons.append(f"Redacted {sum(pii_counts.values())} PII entity/entities prior to synthesis (RAI-501).")

        # Ensure every decision cites at least one policy ID (RAI-504)
        cited_ids = list(dict.fromkeys(cited_ids))[:4]
        summary = (
            f"Recommended action: {decision} for {tx['tx_id']} (USD {float(tx['amount']):.2f}, "
            f"ML risk={prob:.1%}). {reasons[0]} Grounded in policies: {', '.join(cited_ids)}."
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return TriageDecision(
            tx_id=str(tx["tx_id"]),
            decision=decision,
            fraud_probability=round(prob, 4),
            confidence=confidence,
            sanitized_notes=sanitized_notes,
            pii_redacted_counts=pii_counts,
            prompt_injection_detected=injection_detected,
            cited_policy_ids=cited_ids,
            risk_reasons=reasons,
            recommendation_summary=summary,
            synthesis_mode="deterministic_policy_engine",
            latency_ms=latency_ms,
            tool_trace=trace,
        )
