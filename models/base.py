"""
models/base.py
--------------
Shared evaluation helpers imported by every model module.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, auc,
    precision_recall_curve
)
from sklearn.model_selection import StratifiedKFold, cross_val_score


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """Return standard binary classification metrics."""
    return {
        'Accuracy':  accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall':    recall_score(y_true, y_pred, zero_division=0),
        'F1':        f1_score(y_true, y_pred, zero_division=0),
        'AUC-ROC':   roc_auc_score(y_true, y_proba),
    }


def roc_data(y_true: np.ndarray, y_proba: np.ndarray) -> tuple:
    """Return (fpr, tpr, auc_val)."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return fpr, tpr, auc(fpr, tpr)


def pr_data(y_true: np.ndarray, y_proba: np.ndarray) -> tuple:
    """Return (precision_arr, recall_arr)."""
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    return prec, rec


def cross_val_auc(model, X: np.ndarray, y: np.ndarray, cv: int = 5) -> tuple:
    """Return (mean_auc, std_auc) over stratified k-fold."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring='roc_auc')
    return float(scores.mean()), float(scores.std())
