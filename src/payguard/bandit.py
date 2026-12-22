"""Basic Reinforcement Learning demo: Epsilon-Greedy Bandit for Review Thresholds.

Shows how RL frames fraud triage as a sequential reward-optimization problem:
- Arms (actions): candidate fraud-blocking thresholds (e.g., 0.25, 0.35, 0.45, 0.55, 0.65)
- Reward: negative business cost (missed fraud loss vs. false decline friction)
- Policy: epsilon-greedy balances exploration vs. exploitation over streaming decisions
"""

from __future__ import annotations

from typing import Any

import numpy as np

from payguard.config import FALSE_DECLINE_COST, FRAUD_MISS_COST, RANDOM_SEED


def simulate_threshold_bandit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    arms: list[float] | None = None,
    epsilon: float = 0.12,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run an epsilon-greedy multi-armed bandit over fraud decision thresholds."""
    candidate_arms = arms or [0.25, 0.35, 0.45, 0.55, 0.65]
    rng = np.random.default_rng(seed)

    # Ensure every arm gets balanced warm-up pulls before greedy exploitation
    # (prevents early variance on rare fraud from prematurely locking a suboptimal arm)
    n_arms = len(candidate_arms)
    counts = np.zeros(n_arms, dtype=int)
    avg_rewards = np.zeros(n_arms, dtype=float)
    total_reward = 0.0

    # Run across 3 shuffled epochs of the evaluation stream so rewards stabilize
    warmup_pulls_per_arm = 40
    steps = 0
    for _ in range(3):
        order = rng.permutation(len(y_true))
        for idx in order:
            if steps < warmup_pulls_per_arm * n_arms:
                arm_idx = steps % n_arms
            elif rng.random() < epsilon:
                arm_idx = int(rng.integers(0, n_arms))
            else:
                arm_idx = int(np.argmax(avg_rewards))

            threshold = candidate_arms[arm_idx]
            pred = 1 if y_prob[idx] >= threshold else 0
            actual = int(y_true[idx])

            # Negative cost as reward
            if actual == 1 and pred == 0:
                reward = -FRAUD_MISS_COST
            elif actual == 0 and pred == 1:
                reward = -FALSE_DECLINE_COST
            else:
                reward = 0.0

            counts[arm_idx] += 1
            avg_rewards[arm_idx] += (reward - avg_rewards[arm_idx]) / counts[arm_idx]
            total_reward += reward
            steps += 1

    best_arm_idx = int(np.argmax(avg_rewards))
    best_thresh = candidate_arms[best_arm_idx]

    # Compare the learned policy cost on the stream against naive fixed threshold 0.50
    learned_preds = (y_prob >= best_thresh).astype(int)
    learned_cost = float(
        ((y_true == 1) & (learned_preds == 0)).sum() * FRAUD_MISS_COST
        + ((y_true == 0) & (learned_preds == 1)).sum() * FALSE_DECLINE_COST
    )
    naive_preds = (y_prob >= 0.50).astype(int)
    naive_cost = float(
        ((y_true == 1) & (naive_preds == 0)).sum() * FRAUD_MISS_COST
        + ((y_true == 0) & (naive_preds == 1)).sum() * FALSE_DECLINE_COST
    )

    return {
        "epsilon": epsilon,
        "arms": [
            {
                "threshold": thresh,
                "pulls": int(counts[i]),
                "avg_reward": round(float(avg_rewards[i]), 3),
            }
            for i, thresh in enumerate(candidate_arms)
        ],
        "selected_threshold": best_thresh,
        "bandit_total_cost": round(learned_cost, 2),
        "naive_0_50_total_cost": round(naive_cost, 2),
        "cost_savings_vs_naive": round(float(naive_cost - learned_cost), 2),
    }
