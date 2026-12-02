"""Business-cost helpers for the cancellation-risk model (reused by Stage 3 and Part E).

A cancellation that is not flagged (false negative) costs INR 120 (wasted rider dispatch).
A flag on an order that would have completed (false positive) costs INR 15 (confirmation call).
An order is flagged when predicted probability >= threshold.
"""
import numpy as np
import pandas as pd

FN_COST = 120.0
FP_COST = 15.0
THRESHOLDS = np.round(np.arange(5, 96) / 100, 2)      # 0.05 .. 0.95 step 0.01 (91 values, no float drift)


def confusion_counts(y, pred):
    """Return tn, fp, fn, tp as ints for binary arrays y (truth) and pred (0/1)."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    return (int(((y == 0) & (pred == 0)).sum()), int(((y == 0) & (pred == 1)).sum()),
            int(((y == 1) & (pred == 0)).sum()), int(((y == 1) & (pred == 1)).sum()))


def prf_by_hand(tp, fp, fn):
    """Precision, recall, F1 straight from confusion-matrix cells (0 when a denominator is 0)."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def cost_per_1000(y, pred, fn_cost=FN_COST, fp_cost=FP_COST):
    """Expected cost in INR per 1,000 orders = (fn_cost*FN + fp_cost*FP) / n * 1000."""
    tn, fp, fn, tp = confusion_counts(y, pred)
    return (fn_cost * fn + fp_cost * fp) / len(y) * 1000.0


def sweep(y, proba, thresholds=THRESHOLDS):
    """One row per threshold: counts, flagged volume, recall, precision and cost per 1,000 orders."""
    y, proba = np.asarray(y).astype(int), np.asarray(proba, dtype=float)
    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_counts(y, pred)
        p, r, _ = prf_by_hand(tp, fp, fn)
        rows.append(dict(threshold=float(t), tp=tp, fp=fp, fn=fn, tn=tn,
                         flagged_per_1000=(tp + fp) / len(y) * 1000, recall=r, precision=p,
                         cost_per_1000=cost_per_1000(y, pred)))
    return pd.DataFrame(rows)


def pick_threshold(sweep_df):
    """Lowest-cost threshold; on exact ties the lowest threshold (first row) wins."""
    i = int(sweep_df["cost_per_1000"].to_numpy().argmin())
    return float(sweep_df["threshold"].iloc[i])