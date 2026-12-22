"""Smoke test for the PyTorch MLP fraud classifier."""

import torch

from payguard.data_gen import generate_dataset
from payguard.models import make_stratified_splits
from payguard.pytorch_model import FraudMLP, train_pytorch_mlp


def test_fraud_mlp_forward_shape() -> None:
    model = FraudMLP(in_features=14)
    x = torch.randn(16, 14)
    out = model(x)
    assert out.shape == (16,)


def test_train_pytorch_mlp_smoke(tmp_path) -> None:
    tables = generate_dataset(n_users=100, n_merchants=20, n_transactions=600, seed=42)
    train_df, val_df, test_df = make_stratified_splits(tables["transactions"])
    metrics, probs = train_pytorch_mlp(
        train_df,
        val_df,
        test_df,
        epochs=6,
        save_path=tmp_path / "pytorch_mlp.pt",
    )
    assert len(probs) == len(test_df)
    assert 0.50 < metrics["roc_auc"] <= 1.0
    assert (tmp_path / "pytorch_mlp.pt").exists()
