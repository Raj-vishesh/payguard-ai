"""Classical ML baselines, calibration metrics, cost-based threshold tuning,
and statistical model comparison (bootstrap CI + McNemar's test).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from payguard.config import (
    FALSE_DECLINE_COST,
    FEATURE_COLUMNS,
    FRAUD_MISS_COST,
    MODELS_PATH,
    RANDOM_SEED,
)


def make_stratified_splits(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into 70% train / 15% validation / 15% test with class stratification."""
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=seed, stratify=df["is_fraud"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=seed, stratify=temp_df["is_fraud"]
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def expected_business_cost(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Total expected cost combining missed fraud (FN) and false declines (FP)."""
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return float(fn * FRAUD_MISS_COST + fp * FALSE_DECLINE_COST)


def tune_cost_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pick the probability threshold on the validation set minimizing business cost."""
    best_thresh = 0.50
    best_cost = float("inf")
    for thresh in np.linspace(0.08, 0.85, 78):
        preds = (y_prob >= thresh).astype(int)
        cost = expected_business_cost(y_true, preds)
        if cost < best_cost:
            best_cost = cost
            best_thresh = float(thresh)
    return round(best_thresh, 3)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute imbalanced-friendly ranking, calibration, and threshold metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "business_cost": round(expected_business_cost(y_true, y_pred), 2),
    }


def bootstrap_pr_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 300,
    alpha: float = 0.05,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    """Compute a non-parametric bootstrap confidence interval for PR-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if y_true[idx].sum() == 0 or y_true[idx].sum() == n:
            continue
        scores.append(float(average_precision_score(y_true[idx], y_prob[idx])))
    low = float(np.percentile(scores, 100 * alpha / 2))
    high = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return {"low": round(low, 4), "high": round(high, 4), "confidence": round(1 - alpha, 2)}


def mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, Any]:
    """Paired McNemar's test checking if two classifiers differ significantly."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int((correct_a & ~correct_b).sum())  # A right, B wrong
    c = int((~correct_a & correct_b).sum())  # A wrong, B right
    denom = b + c
    if denom == 0:
        return {"chi2": 0.0, "p_value": 1.0, "a_only_correct": b, "b_only_correct": c, "significant_0_05": False}
    stat = ((abs(b - c) - 1) ** 2) / denom  # continuity-corrected
    p_val = float(1.0 - chi2.cdf(stat, df=1))
    return {
        "chi2": round(float(stat), 4),
        "p_value": round(p_val, 5),
        "a_only_correct": b,
        "b_only_correct": c,
        "significant_0_05": p_val < 0.05,
    }


def train_classical_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    save_path: Path = MODELS_PATH,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Train Logistic Regression baseline and Random Forest challenger."""
    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df["is_fraud"].to_numpy(dtype=int)
    X_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_val = val_df["is_fraud"].to_numpy(dtype=int)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df["is_fraud"].to_numpy(dtype=int)

    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    rf = RandomForestClassifier(
        n_estimators=220,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    models = {"logistic_regression": logreg, "random_forest": rf}
    results: dict[str, Any] = {}
    test_probs: dict[str, np.ndarray] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]
        best_thresh = tune_cost_threshold(y_val, val_prob)
        metrics = compute_classification_metrics(y_test, test_prob, best_thresh)
        metrics["pr_auc_ci_95"] = bootstrap_pr_auc_ci(y_test, test_prob)
        results[name] = metrics
        test_probs[name] = test_prob

    # Save trained bundle for agent tool inference
    save_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "models": models,
        "feature_columns": FEATURE_COLUMNS,
        "thresholds": {name: res["threshold"] for name, res in results.items()},
    }
    with save_path.open("wb") as f:
        pickle.dump(bundle, f)

    return bundle, results, test_probs


_MODEL_CACHE: dict[tuple[str, float], dict[str, Any]] = {}


def predict_fraud_score(features: dict[str, float], bundle_path: Path = MODELS_PATH) -> dict[str, Any]:
    """Score a single transaction feature dict using the cached ensemble bundle."""
    resolved = str(bundle_path.resolve())
    mtime = bundle_path.stat().st_mtime
    cache_key = (resolved, mtime)
    bundle = _MODEL_CACHE.get(cache_key)
    if bundle is None:
        with bundle_path.open("rb") as f:
            bundle = pickle.load(f)
        _MODEL_CACHE.clear()
        _MODEL_CACHE[cache_key] = bundle
    cols = bundle["feature_columns"]
    x_row = np.array([[float(features.get(c, 0.0)) for c in cols]], dtype=float)
    lr_prob = float(bundle["models"]["logistic_regression"].predict_proba(x_row)[0, 1])
    rf_prob = float(bundle["models"]["random_forest"].predict_proba(x_row)[0, 1])
    # Simple weighted blend favoring the calibrated Random Forest challenger
    ensemble_prob = 0.35 * lr_prob + 0.65 * rf_prob
    return {
        "fraud_probability": round(ensemble_prob, 4),
        "logistic_regression_prob": round(lr_prob, 4),
        "random_forest_prob": round(rf_prob, 4),
    }
