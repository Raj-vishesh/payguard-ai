"""Tests for ML models, statistical comparison tests, and Bandit RL simulation."""

import numpy as np

from payguard.bandit import simulate_threshold_bandit
from payguard.data_gen import generate_dataset
from payguard.models import make_stratified_splits, mcnemar_test, train_classical_models


def test_classical_models_and_bandit(tmp_path) -> None:
    tables = generate_dataset(n_users=120, n_merchants=20, n_transactions=900, seed=42)
    train_df, val_df, test_df = make_stratified_splits(tables["transactions"])

    _, metrics, probs = train_classical_models(
        train_df, val_df, test_df, save_path=tmp_path / "models.pkl"
    )
    assert metrics["random_forest"]["roc_auc"] > 0.70
    assert metrics["logistic_regression"]["pr_auc"] > 0.25

    y_test = test_df["is_fraud"].to_numpy(dtype=int)
    p1 = (probs["logistic_regression"] >= metrics["logistic_regression"]["threshold"]).astype(int)
    p2 = (probs["random_forest"] >= metrics["random_forest"]["threshold"]).astype(int)
    mc = mcnemar_test(y_test, p1, p2)
    assert 0.0 <= mc["p_value"] <= 1.0

    bandit = simulate_threshold_bandit(y_test, probs["random_forest"])
    assert bandit["selected_threshold"] in [0.25, 0.35, 0.45, 0.55, 0.65]
    assert bandit["bandit_total_cost"] >= 0.0
