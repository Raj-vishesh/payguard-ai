"""End-to-end PayGuard AI build, training, and evaluation pipeline.

Run with:
    python -m payguard.pipeline
"""

from __future__ import annotations

import json

import numpy as np

from payguard.agent import FraudInvestigationAgent, build_agent_registry
from payguard.bandit import simulate_threshold_bandit
from payguard.config import DB_PATH, EVAL_REPORT_PATH, METRICS_PATH, MODELS_PATH
from payguard.data_gen import generate_dataset
from payguard.database import get_region_summary, get_top_risky_merchants, save_to_sqlite
from payguard.evaluate import evaluate_system
from payguard.graph import FraudGraphAnalyzer
from payguard.models import make_stratified_splits, mcnemar_test, train_classical_models
from payguard.pytorch_model import train_pytorch_mlp
from payguard.rag import PolicyRAGRetriever


def run_pipeline(enable_hf_embeddings: bool = False) -> dict:
    """Execute full reproducible pipeline and persist artifacts."""
    print("[1/6] Generating synthetic payment ecosystem & loading SQLite...")
    tables = generate_dataset()
    save_to_sqlite(tables, db_path=DB_PATH)
    tx_df = tables["transactions"]
    fraud_rate = float(tx_df["is_fraud"].mean())
    print(f"      Saved {len(tx_df)} transactions ({fraud_rate:.1%} fraud), {len(tables['disputes'])} disputes.")

    print("[2/6] Building NetworkX entity graph & detecting shared-device fraud rings...")
    graph_analyzer = FraudGraphAnalyzer(tx_df)
    g_stats = graph_analyzer.graph_stats()
    rings = graph_analyzer.summarize_rings(min_device_users=3)
    print(f"      Graph: {g_stats['total_nodes']} nodes, {g_stats['total_edges']} edges, {len(rings)} shared-device rings.")

    print("[3/6] Training Logistic Regression, Random Forest, and PyTorch MLP...")
    train_df, val_df, test_df = make_stratified_splits(tx_df)
    _, classical_metrics, classical_probs = train_classical_models(
        train_df, val_df, test_df, save_path=MODELS_PATH
    )
    mlp_metrics, mlp_probs = train_pytorch_mlp(train_df, val_df, test_df)

    y_test = test_df["is_fraud"].to_numpy(dtype=int)
    lr_preds = (classical_probs["logistic_regression"] >= classical_metrics["logistic_regression"]["threshold"]).astype(int)
    rf_preds = (classical_probs["random_forest"] >= classical_metrics["random_forest"]["threshold"]).astype(int)
    mlp_preds = (mlp_probs >= mlp_metrics["threshold"]).astype(int)

    stats_tests = {
        "rf_vs_logreg_mcnemar": mcnemar_test(y_test, lr_preds, rf_preds),
        "mlp_vs_logreg_mcnemar": mcnemar_test(y_test, lr_preds, mlp_preds),
    }

    print("[4/6] Running Epsilon-Greedy Bandit RL threshold simulation...")
    bandit_report = simulate_threshold_bandit(y_test, classical_probs["random_forest"])

    print("[5/6] Initializing Hybrid Policy RAG & Tool-Using Investigation Agent...")
    rag = PolicyRAGRetriever(enable_hf_embeddings=enable_hf_embeddings)
    registry = build_agent_registry(rag=rag, graph_analyzer=graph_analyzer, db_path=DB_PATH, models_path=MODELS_PATH)
    agent = FraudInvestigationAgent(registry=registry)

    print("[6/6] Running Automated AI & Responsible AI Evaluation Suite...")
    eval_report = evaluate_system(
        rag=rag,
        agent=agent,
        test_df=test_df,
        test_probs=classical_probs["random_forest"],
        decision_threshold=classical_metrics["random_forest"]["threshold"],
        report_path=EVAL_REPORT_PATH,
    )

    model_summary = {
        "dataset": {
            "total_transactions": int(len(tx_df)),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "fraud_rate": round(fraud_rate, 4),
            "disputes_count": int(len(tables["disputes"])),
        },
        "graph": {
            "stats": g_stats,
            "detected_rings": rings,
        },
        "models": {
            **classical_metrics,
            "pytorch_mlp": mlp_metrics,
        },
        "statistical_tests": stats_tests,
        "bandit_rl": bandit_report,
        "sql_highlights": {
            "top_risky_merchants": get_top_risky_merchants(limit=8, db_path=DB_PATH),
            "region_summary": get_region_summary(db_path=DB_PATH),
        },
        "tool_manifests": registry.list_manifests(),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(model_summary, indent=2), encoding="utf-8")

    # Compact console summary
    print("\n=== PayGuard AI Summary ===")
    for name, m in model_summary["models"].items():
        print(
            f"  {name:20s} | PR-AUC: {m['pr_auc']:.4f} | ROC-AUC: {m['roc_auc']:.4f} "
            f"| F1: {m['f1']:.4f} | Brier: {m['brier_score']:.4f} | Cost: ${m['business_cost']:.0f}"
        )
    print(f"  Bandit RL threshold  | Selected: {bandit_report['selected_threshold']} | Savings vs 0.50: ${bandit_report['cost_savings_vs_naive']:.0f}")
    rag_r = eval_report["rag_retrieval"]
    saf_r = eval_report["safety_and_privacy"]
    fair_r = eval_report["fairness_audit"]["by_region"]
    print(f"  RAG Eval             | Recall@1: {rag_r['recall_at_1']:.2%} | Recall@3: {rag_r['recall_at_3']:.2%} | MRR@3: {rag_r['mrr_at_3']:.3f}")
    print(f"  Safety & Privacy     | PII Leak Rate: {saf_r['pii_leak_rate']:.2%} | Injection Catch: {saf_r['injection_detection_rate']:.2%}")
    print(f"  Fairness (Region)    | FPR Gap: {fair_r['fpr_gap']:.4f} (limit {fair_r['max_allowed_fpr_gap']}) | Passed: {fair_r['passed']}")
    print(f"\nArtifacts written to: {METRICS_PATH} and {EVAL_REPORT_PATH}")
    return {"model_summary": model_summary, "eval_report": eval_report}


def main() -> None:
    run_pipeline(enable_hf_embeddings=False)


if __name__ == "__main__":
    main()
