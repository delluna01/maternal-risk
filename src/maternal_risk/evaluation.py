"""Metrics, threshold selection and subgroup (fairness) evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def metrics_at(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": (tp + tn) / len(y_true),
        "recall_TPR": recall_score(y_true, pred, zero_division=0),
        "specificity_TNR": tn / (tn + fp) if (tn + fp) else np.nan,
        "precision": precision_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, pred),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "Brier": brier_score_loss(y_true, y_prob),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }


def threshold_for_recall(y_true, y_prob, target_recall: float = 0.95) -> float:
    """Highest threshold that still reaches ``target_recall`` for the high-risk class.

    Must be computed on out-of-fold TRAINING predictions, never on the test set.
    """
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    for t in np.unique(np.round(y_prob, 4))[::-1]:
        if recall_score(y_true, (y_prob >= t).astype(int)) >= target_recall:
            return float(t)
    return 0.0


def subgroup_table(y_true, y_prob, groups: pd.Series, threshold: float, min_n: int = 30) -> pd.DataFrame:
    """Recall, false-positive rate and AUC per subgroup - a basic bias audit."""
    rows = []
    y_true = pd.Series(np.asarray(y_true), index=groups.index)
    y_prob = pd.Series(np.asarray(y_prob), index=groups.index)
    for g, idx in groups.groupby(groups).groups.items():
        yt, yp = y_true.loc[idx], y_prob.loc[idx]
        if len(yt) < min_n:
            continue
        pred = (yp >= threshold).astype(int)
        pos, neg = (yt == 1).sum(), (yt == 0).sum()
        rows.append({
            "group": g, "n": len(yt), "share_high_risk": yt.mean(),
            "recall_TPR": ((pred == 1) & (yt == 1)).sum() / pos if pos else np.nan,
            "false_positive_rate": ((pred == 1) & (yt == 0)).sum() / neg if neg else np.nan,
            "ROC_AUC": roc_auc_score(yt, yp) if yt.nunique() == 2 else np.nan,
        })
    return pd.DataFrame(rows)
