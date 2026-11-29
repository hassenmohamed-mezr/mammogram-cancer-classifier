"""Stage 4 - evaluation helpers (numpy / sklearn / scipy only; no torch).

val/test keep ~5% positives but screening prevalence is ~2%: `eval_weight` fixes that, so every number below has
a weighted version. The model was trained on class-balanced batches, so its raw probabilities are far too high;
calibration (Platt: p = sigmoid(a * logit + b)) is fitted on VAL and judged on TEST.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .metrics import sigmoid


# ------------------------------------------------------------------------------------- calibration
def fit_platt(logit, y, w=None) -> dict:
    """Weighted logistic regression on one feature: p = sigmoid(a * logit + b). Returns {'a', 'b'}."""
    z, y = np.asarray(logit, np.float64), np.asarray(y, np.float64)
    w = np.ones_like(z) if w is None else np.asarray(w, np.float64)
    w = w / w.mean()

    def f(params):
        a, b = params
        s = a * z + b
        nll = np.sum(w * (np.logaddexp(0.0, s) - y * s))
        p = sigmoid(s)
        g = w * (p - y)
        return nll, np.array([np.sum(g * z), np.sum(g)])

    r = minimize(f, x0=np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
    return {"a": float(r.x[0]), "b": float(r.x[1])}


def apply_platt(logit, cal: dict):
    return sigmoid(cal["a"] * np.asarray(logit, np.float64) + cal["b"])


def brier(y, p, w=None) -> float:
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    w = np.ones_like(p) if w is None else np.asarray(w, np.float64)
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def calibration_table(y, p, w=None, bins: int = 10) -> pd.DataFrame:
    """Equal-count bins of the predicted probability (probabilities pile up at low values, so equal-width bins
    would be nearly empty). Columns: mean predicted, observed rate, weight share (all weighted)."""
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    w = np.ones_like(p) if w is None else np.asarray(w, np.float64)
    order = np.argsort(p, kind="stable")
    rows = []
    for idx in np.array_split(order, bins):
        ww = w[idx]
        rows.append({"pred": np.sum(ww * p[idx]) / ww.sum(), "obs": np.sum(ww * y[idx]) / ww.sum(),
                     "share": ww.sum() / w.sum(), "n": len(idx)})
    return pd.DataFrame(rows)


def ece(y, p, w=None, bins: int = 10) -> float:
    t = calibration_table(y, p, w, bins)
    return float(np.sum(t["share"] * (t["pred"] - t["obs"]).abs()))


# ------------------------------------------------------------------------------------ thresholds
def operating_points(y, score, w=None, sens_target: float = 0.90, spec_target: float = 0.90) -> dict:
    """Three thresholds chosen on `score` (use VAL): high sensitivity, balanced (Youden), high specificity.
    Returns {name: threshold}; flag an image when score >= threshold."""
    fpr, tpr, thr = roc_curve(y, score, sample_weight=w)
    i_sens = int(np.argmax(tpr >= sens_target))                 # first (= highest) threshold reaching the target
    ok = np.where(fpr <= 1 - spec_target)[0]
    i_spec = int(ok[-1])                                        # most sensitive point that still meets the specificity
    i_bal = int(np.argmax(tpr - fpr))
    out = {}
    for name, i in (("high_sensitivity", i_sens), ("balanced", i_bal), ("high_specificity", i_spec)):
        out[name] = float(thr[i]) if np.isfinite(thr[i]) else float(np.max(score) + 1e-9)
    return out


def metrics_at(y, score, w, thr: float) -> dict:
    """Sensitivity / specificity / PPV / flagged share at one threshold. `_w` = at screening prevalence."""
    y = np.asarray(y).astype(bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, np.float64)
    pred = np.asarray(score) >= thr
    def r(num, den):
        return float(num / den) if den > 0 else float("nan")
    return {"threshold": float(thr),
            "sens": r((pred & y).sum(), y.sum()), "spec": r((~pred & ~y).sum(), (~y).sum()),
            "sens_w": r(w[pred & y].sum(), w[y].sum()), "spec_w": r(w[~pred & ~y].sum(), w[~y].sum()),
            "ppv_w": r(w[pred & y].sum(), w[pred].sum()), "flagged_w": r(w[pred].sum(), w.sum())}


# ------------------------------------------------------------------------------------ uncertainty
def _auc_set(y, score, w) -> dict:
    if len(np.unique(y)) < 2:
        return {"auc": np.nan, "auc_w": np.nan, "prauc_w": np.nan}
    return {"auc": roc_auc_score(y, score), "auc_w": roc_auc_score(y, score, sample_weight=w),
            "prauc_w": average_precision_score(y, score, sample_weight=w)}


def cluster_bootstrap(y, score, w, groups, n: int = 300, seed: int = 0) -> pd.DataFrame:
    """95% intervals that resample PATIENTS (images of one patient are correlated, so resampling images
    would give intervals that are too narrow). Returns one row per metric: point, lo, hi."""
    y, score, w = np.asarray(y), np.asarray(score), np.asarray(w)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    point = _auc_set(y, score, w)
    draws = {k: [] for k in point}
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        for k, v in _auc_set(y[idx], score[idx], w[idx]).items():
            draws[k].append(v)
    rows = []
    for k, v in point.items():
        d = np.array(draws[k], dtype=float)
        rows.append({"metric": k, "point": v, "lo": np.nanpercentile(d, 2.5), "hi": np.nanpercentile(d, 97.5)})
    return pd.DataFrame(rows).set_index("metric")


# --------------------------------------------------------------------------------------- subgroups
def subgroup_table(df: pd.DataFrame, col: str, min_pos: int = 10, min_neg: int = 10) -> pd.DataFrame:
    """AUC per category of `col`. df needs: cancer, logit, eval_weight. Groups with too few positives or
    negatives are listed with NaN (an AUC from 3 positives means nothing)."""
    rows = []
    for key, g in df.groupby(col, dropna=False):
        pos, neg = int((g["cancer"] == 1).sum()), int((g["cancer"] == 0).sum())
        ok = pos >= min_pos and neg >= min_neg
        m = _auc_set(g["cancer"].values, g["logit"].values, g["eval_weight"].values) if ok else {"auc": np.nan, "auc_w": np.nan, "prauc_w": np.nan}
        rows.append({col: key, "n": len(g), "pos": pos, "auc": m["auc"], "auc_w": m["auc_w"], "prauc_w": m["prauc_w"],
                     "note": "" if ok else f"<{min_pos} pos or <{min_neg} neg"})
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
