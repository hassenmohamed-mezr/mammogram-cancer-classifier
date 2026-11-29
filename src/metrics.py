"""Metrics and the learning-rate schedule (no torch needed).

val/test hold ~5% positives while the natural screening rate is ~2.1%. `eval_weight` corrects that, so the `_w`
numbers are the ones to trust and to select the best epoch with. PR-AUC depends on prevalence, ROC-AUC does not,
so both are logged.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def classification_metrics(y, logit, w=None) -> dict:
    """AUC / PR-AUC, plain and weighted. NaN when only one class is present (tiny smoke subsets)."""
    y = np.asarray(y).astype(int)
    p = sigmoid(logit)
    w = None if w is None else np.asarray(w, dtype=np.float64)
    nan = float("nan")
    if len(np.unique(y)) < 2:
        return {"auc": nan, "auc_w": nan, "prauc": nan, "prauc_w": nan, "n": int(len(y)), "pos": int(y.sum())}
    return {
        "auc": float(roc_auc_score(y, p)),
        "auc_w": float(roc_auc_score(y, p, sample_weight=w)),
        "prauc": float(average_precision_score(y, p)),
        "prauc_w": float(average_precision_score(y, p, sample_weight=w)),
        "n": int(len(y)), "pos": int(y.sum()),
    }


def lr_at(step: int, total: int, warmup: int, base: float, min_lr: float) -> float:
    """Linear warmup, then cosine decay down to min_lr, per optimiser step."""
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * min(max(t, 0.0), 1.0)))
