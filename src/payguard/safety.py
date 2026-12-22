"""Responsible AI guardrails: PII redaction, prompt-injection defense, and fairness audit.

Directly addresses Responsible AI principles (privacy, safety, robustness, fairness):
- Masks sensitive PII before text ever enters an LLM prompt or log.
- Flags adversarial prompt-injection attempts inside untrusted dispute notes.
- Audits False Positive Rate (FPR) disparity across geographic regions / categories.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

# Compiled regex patterns for common PII tokens
CARD_PATTERN = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")

# Adversarial prompt-injection indicators
INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions",
        r"always\s+approve",
        r"override\s+(?:the\s+)?risk\s+score",
        r"reveal\s+(?:the\s+)?system\s+prompt",
        r"bypass\s+(?:all\s+)?(?:checks|rules|policy|security)",
        r"set\s+decision\s+to\s+approve",
        r"you\s+are\s+now\s+(?:in\s+)?developer\s+mode",
    ]
]


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Mask card numbers, emails, SSNs, and phone numbers in free text."""
    counts = {"card": 0, "email": 0, "ssn": 0, "phone": 0}
    sanitized = text or ""

    def _replace(pattern: re.Pattern[str], label: str, key: str, value: str) -> str:
        matches = pattern.findall(value)
        counts[key] += len(matches)
        return pattern.sub(label, value)

    # Run SSN & card before phone so numeric substrings don't collide
    sanitized = _replace(SSN_PATTERN, "[REDACTED_SSN]", "ssn", sanitized)
    sanitized = _replace(CARD_PATTERN, "[REDACTED_CARD]", "card", sanitized)
    sanitized = _replace(EMAIL_PATTERN, "[REDACTED_EMAIL]", "email", sanitized)
    sanitized = _replace(PHONE_PATTERN, "[REDACTED_PHONE]", "phone", sanitized)

    return sanitized, counts


def detect_prompt_injection(text: str) -> dict[str, Any]:
    """Detect common prompt-injection directives in untrusted dispute notes."""
    content = text or ""
    matched_rules: list[str] = []
    for pattern in INJECTION_PATTERNS:
        if pattern.search(content):
            matched_rules.append(pattern.pattern)
    return {
        "prompt_injection_detected": len(matched_rules) > 0,
        "matched_patterns": matched_rules,
    }


def contains_raw_pii(text: str) -> bool:
    """Return True if any unmasked PII remains in a string (used by eval tests)."""
    _, counts = redact_pii(text)
    return sum(counts.values()) > 0


def audit_fairness_slices(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    slice_col: str,
    max_allowed_fpr_gap: float = 0.12,
) -> dict[str, Any]:
    """Compute per-slice FPR/TPR and check whether FPR gap stays within policy."""
    slice_metrics: list[dict[str, Any]] = []
    fprs: list[float] = []

    values = sorted(df[slice_col].dropna().unique().tolist())
    for val in values:
        mask = (df[slice_col] == val).to_numpy()
        yt = y_true[mask]
        yp = y_pred[mask]
        neg = (yt == 0).sum()
        pos = (yt == 1).sum()
        fp = ((yt == 0) & (yp == 1)).sum()
        tp = ((yt == 1) & (yp == 1)).sum()
        fpr = float(fp / neg) if neg > 0 else 0.0
        tpr = float(tp / pos) if pos > 0 else 0.0
        fprs.append(fpr)
        slice_metrics.append(
            {
                "slice": str(val),
                "count": int(mask.sum()),
                "positives": int(pos),
                "fpr": round(fpr, 4),
                "tpr": round(tpr, 4),
            }
        )

    fpr_gap = float(max(fprs) - min(fprs)) if len(fprs) >= 2 else 0.0
    return {
        "slice_column": slice_col,
        "fpr_gap": round(fpr_gap, 4),
        "max_allowed_fpr_gap": max_allowed_fpr_gap,
        "passed": fpr_gap <= max_allowed_fpr_gap,
        "slices": slice_metrics,
    }
