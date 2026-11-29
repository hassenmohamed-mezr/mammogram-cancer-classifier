import math

import numpy as np

from src import metrics as M


def test_perfect_and_random_scores():
    y = np.array([0] * 50 + [1] * 50)
    assert M.classification_metrics(y, np.where(y == 1, 5.0, -5.0))["auc"] == 1.0
    rng = np.random.default_rng(0)
    assert abs(M.classification_metrics(y, rng.normal(size=100))["auc"] - 0.5) < 0.15


def test_weights_equal_replication():
    """Weighting negatives by 3 must equal repeating each negative 3 times."""
    rng = np.random.default_rng(1)
    y = np.array([0] * 40 + [1] * 10)
    logit = rng.normal(size=50) + 1.2 * y
    w = np.where(y == 0, 3.0, 1.0)
    weighted = M.classification_metrics(y, logit, w)
    idx = np.concatenate([np.repeat(np.where(y == 0)[0], 3), np.where(y == 1)[0]])
    rep = M.classification_metrics(y[idx], logit[idx])
    assert abs(weighted["auc_w"] - rep["auc"]) < 1e-9
    assert abs(weighted["prauc_w"] - rep["prauc"]) < 1e-9


def test_weighting_lowers_prauc_when_positives_are_rarer():
    rng = np.random.default_rng(2)
    y = np.array([0] * 200 + [1] * 50)
    logit = rng.normal(size=250) + 1.5 * y
    plain = M.classification_metrics(y, logit)
    w = M.classification_metrics(y, logit, np.where(y == 0, 4.0, 1.0))
    assert w["prauc_w"] < plain["prauc"]           # PR-AUC depends on prevalence
    assert abs(w["auc_w"] - plain["auc"]) < 0.02   # ROC-AUC does not


def test_single_class_gives_nan():
    m = M.classification_metrics(np.zeros(10), np.zeros(10))
    assert math.isnan(m["auc"]) and m["pos"] == 0


def test_lr_schedule():
    base, lo, total, warm = 1e-4, 1e-6, 100, 10
    lrs = [M.lr_at(s, total, warm, base, lo) for s in range(total)]
    assert lrs[0] < lrs[warm - 1] <= base + 1e-12
    assert abs(lrs[warm] - base) < 1e-9
    assert all(a >= b - 1e-12 for a, b in zip(lrs[warm:], lrs[warm + 1:]))
    assert lrs[-1] < base * 0.02 and lrs[-1] >= lo
