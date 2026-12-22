"""Compact PyTorch MLP fraud classifier (clean, readable deep learning baseline).

Uses:
- Standardization fit strictly on train split (no data leakage)
- Class-weighted BCEWithLogitsLoss for imbalanced fraud detection
- Adam optimizer + Dropout + Early Stopping on validation PR-AUC
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from payguard.config import FEATURE_COLUMNS, PYTORCH_MODEL_PATH, RANDOM_SEED
from payguard.models import (
    bootstrap_pr_auc_ci,
    compute_classification_metrics,
    tune_cost_threshold,
)


class FraudMLP(nn.Module):
    """Simple 2-hidden-layer feed-forward network for tabular fraud scoring."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_pytorch_mlp(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    save_path: Path = PYTORCH_MODEL_PATH,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, Any], np.ndarray]:
    """Train the PyTorch MLP and evaluate on the held-out test set."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    y_train = train_df["is_fraud"].to_numpy(dtype=np.float32)
    X_val = scaler.transform(val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    y_val = val_df["is_fraud"].to_numpy(dtype=np.float32)
    X_test = scaler.transform(test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    y_test = test_df["is_fraud"].to_numpy(dtype=int)

    # Weight positive class inversely to prevalence so model doesn't ignore rare fraud
    pos_count = max(float(y_train.sum()), 1.0)
    neg_count = max(float(len(y_train) - pos_count), 1.0)
    pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = FraudMLP(in_features=len(FEATURE_COLUMNS))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_ap = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    val_tensor = torch.tensor(X_val)

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(val_tensor)).numpy()
        val_ap = float(average_precision_score(y_val, val_probs))
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(val_tensor)).numpy()
        test_probs = torch.sigmoid(model(torch.tensor(X_test))).numpy()

    best_thresh = tune_cost_threshold(y_val.astype(int), val_probs)
    metrics = compute_classification_metrics(y_test, test_probs, best_thresh)
    metrics["pr_auc_ci_95"] = bootstrap_pr_auc_ci(y_test, test_probs)
    metrics["epochs_trained"] = epochs
    metrics["pos_weight"] = round(float(pos_weight.item()), 2)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "feature_columns": FEATURE_COLUMNS,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "threshold": best_thresh,
        },
        save_path,
    )
    return metrics, test_probs
