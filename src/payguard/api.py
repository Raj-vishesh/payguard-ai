"""FastAPI backend serving the PayGuard AI live dashboard and REST endpoints.

Run locally:
    uvicorn payguard.api:app --reload --port 8000
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from payguard.agent import FraudInvestigationAgent, build_agent_registry
from payguard.config import DB_PATH, EVAL_REPORT_PATH, METRICS_PATH, MODELS_PATH, WEB_DIR
from payguard.database import get_transaction_by_id, load_transactions
from payguard.graph import FraudGraphAnalyzer
from payguard.pipeline import run_pipeline
from payguard.rag import PolicyRAGRetriever

app = FastAPI(title="PayGuard AI", version="0.1.0")

# Lazy-initialized runtime state
_STATE: dict[str, Any] = {}


def _ensure_ready() -> dict[str, Any]:
    if _STATE.get("ready"):
        return _STATE
    if not (DB_PATH.exists() and MODELS_PATH.exists() and METRICS_PATH.exists() and EVAL_REPORT_PATH.exists()):
        run_pipeline(enable_hf_embeddings=False)
    tx_df = load_transactions(DB_PATH)
    graph_analyzer = FraudGraphAnalyzer(tx_df)
    rag = PolicyRAGRetriever(enable_hf_embeddings=False)
    registry = build_agent_registry(rag=rag, graph_analyzer=graph_analyzer, db_path=DB_PATH, models_path=MODELS_PATH)
    agent = FraudInvestigationAgent(registry=registry)
    _STATE.update(
        {
            "ready": True,
            "tx_df": tx_df,
            "graph": graph_analyzer,
            "rag": rag,
            "registry": registry,
            "agent": agent,
        }
    )
    return _STATE


class InvestigateRequest(BaseModel):
    tx_id: str
    notes: str = ""


class RagSearchRequest(BaseModel):
    query: str
    top_k: int = 3


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def serve_dashboard() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found")
    return FileResponse(index_path)


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    _ensure_ready()
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    eval_report = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    return {"metrics": metrics, "eval": eval_report}


@app.get("/api/transactions")
def list_sample_transactions() -> dict[str, Any]:
    state = _ensure_ready()
    df = state["tx_df"]
    ring_sample = df[df["shared_device_users"] >= 3].head(5)
    fraud_sample = df[(df["is_fraud"] == 1) & (df["shared_device_users"] < 3)].head(5)
    legit_sample = df[df["is_fraud"] == 0].head(6)
    import pandas as pd

    combined = pd.concat([ring_sample, fraud_sample, legit_sample], ignore_index=True).drop_duplicates("tx_id")
    cols = [
        "tx_id",
        "user_id",
        "merchant_id",
        "amount",
        "user_region",
        "merchant_category",
        "is_new_device",
        "velocity_1h",
        "shared_device_users",
        "is_fraud",
    ]
    return {"transactions": combined[cols].to_dict(orient="records")}


@app.post("/api/investigate")
def investigate_transaction(req: InvestigateRequest) -> dict[str, Any]:
    state = _ensure_ready()
    tx = get_transaction_by_id(req.tx_id, db_path=DB_PATH)
    if not tx:
        raise HTTPException(status_code=404, detail=f"Transaction {req.tx_id} not found")
    result = state["agent"].investigate(tx, notes=req.notes)
    return result.model_dump()


@app.post("/api/rag")
def rag_search(req: RagSearchRequest) -> dict[str, Any]:
    state = _ensure_ready()
    matches = state["rag"].retrieve(req.query, top_k=max(1, min(req.top_k, 5)))
    return {"mode": state["rag"].retrieval_mode, "matches": matches}


@app.get("/api/tools")
def list_tools() -> dict[str, Any]:
    state = _ensure_ready()
    return {"tools": state["registry"].list_manifests()}
