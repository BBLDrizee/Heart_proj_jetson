"""
models/svm.py
-------------
Support Vector Machine with RBF kernel on scaled OHE features.

Why use this on the UCI Heart dataset:
  - Maximises geometric margin → excellent on small, well-separated data
  - RBF kernel captures non-linear boundaries without requiring many parameters
  - Class weighting handles the mild imbalance cleanly
  - Slow to scale (O(n²–n³)) but irrelevant at n=303

Standalone usage:
    python models/svm.py processed_data.csv
"""

import time
import sys
import os
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sklearn.svm import SVC
from models.base import evaluate, roc_data, pr_data, cross_val_auc

MODEL_NAME = 'SVM (RBF)'


def build_model() -> SVC:
    """Return a configured (unfitted) SVC with probability calibration."""
    return SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        probability=True,       # Platt scaling for predict_proba
        class_weight='balanced',
        random_state=42,
    )


def train(splits: dict) -> dict:
    """
    Fit on scaled OHE training features.

    Args:
        splits: output dict from data_loader.split_and_scale()

    Returns:
        result dict with keys: model, metrics, roc, pr, cv_score, train_time
    """
    X_train = splits['X_tr_scaled']
    y_train = splits['y_train']
    X_test  = splits['X_te_scaled']
    y_test  = splits['y_test']

    model = build_model()

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred  = model.predict(X_test)

    cv_mean, cv_std = cross_val_auc(model, X_train, y_train)

    return {
        'name':       MODEL_NAME,
        'model':      model,
        'metrics':    evaluate(y_test, y_pred, y_proba),
        'roc':        roc_data(y_test, y_proba),
        'pr':         pr_data(y_test, y_proba),
        'cv_score':   (cv_mean, cv_std),
        'train_time': elapsed,
        'y_proba':    y_proba,
    }


def predict(model: SVC, X) -> tuple:
    """Return (y_pred, y_proba) for scaled OHE input X."""
    y_proba = model.predict_proba(X)[:, 1]
    return (y_proba > 0.5).astype(int), y_proba


def save(model: SVC, path: str = 'svm.pkl') -> None:
    joblib.dump(model, path)
    print(f"[{MODEL_NAME}]  Saved → {path}")


def load(path: str = 'svm.pkl') -> SVC:
    return joblib.load(path)


# ── Standalone entry point ────────────────────────────────────────────────────

if __name__ == '__main__':
    from data_loader import load_dataset

    csv = sys.argv[1] if len(sys.argv) > 1 else 'processed_data.csv'
    splits, _ = load_dataset(csv)
    result = train(splits)
    m = result['metrics']
    cv_mean, cv_std = result['cv_score']

    print(f"\n{'='*55}")
    print(f"  {MODEL_NAME}")
    print(f"{'='*55}")
    print(f"  Accuracy  : {m['Accuracy']:.4f}")
    print(f"  Precision : {m['Precision']:.4f}")
    print(f"  Recall    : {m['Recall']:.4f}")
    print(f"  F1        : {m['F1']:.4f}")
    print(f"  AUC-ROC   : {m['AUC-ROC']:.4f}")
    print(f"  CV AUC    : {cv_mean:.4f} ± {cv_std:.4f}")
    print(f"  Train time: {result['train_time']:.3f}s")
    print(f"{'='*55}")
