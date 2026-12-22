"""Central configuration and reproducible defaults for PayGuard AI."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
EVAL_DIR = PROJECT_ROOT / "eval"
WEB_DIR = PROJECT_ROOT / "web"

DB_PATH = DATA_DIR / "payguard.db"
EVAL_DATASET_PATH = EVAL_DIR / "eval_dataset.jsonl"
MODELS_PATH = ARTIFACTS_DIR / "ml_models.pkl"
PYTORCH_MODEL_PATH = ARTIFACTS_DIR / "pytorch_mlp.pt"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
EVAL_REPORT_PATH = ARTIFACTS_DIR / "eval_report.json"

RANDOM_SEED = 42

# Business cost assumptions (used for threshold tuning & contextual bandit RL reward)
FRAUD_MISS_COST = 120.0      # Average unrecovered loss on a false negative (missed fraud)
FALSE_DECLINE_COST = 18.0    # Lost margin + customer friction on a false positive
MANUAL_REVIEW_COST = 6.0     # Analyst review cost for escalated transactions

# Default triage probability bands
APPROVE_THRESHOLD = 0.25
BLOCK_THRESHOLD = 0.72

FEATURE_COLUMNS = [
    "amount",
    "log_amount",
    "hour_of_day",
    "is_night",
    "is_new_device",
    "is_international",
    "distance_km",
    "velocity_1h",
    "velocity_24h",
    "account_age_days",
    "merchant_chargeback_rate",
    "amount_vs_user_avg",
    "shared_device_users",
    "shared_ip_users",
]
