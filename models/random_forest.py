"""
models/random_forest.py
-----------------------
Random Forest classifier on raw (un-encoded) features.

Why use this on the UCI Heart dataset:
  - Tree ensembles naturally handle ordinal/categorical features without OHE
  - Bootstrap aggregation reduces variance without explicit dropout
  - Feature importance rankings are clinically interpretable
  - max_depth=6 prevents individual trees from memorising 303 rows

Standalone usage:
    python models/random_forest.py processed_data.csv
"""

import time
import sys
import os
import joblib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sklearn.ensemble import RandomForestClassifier
from models.base import evaluate, roc_data, pr_data, cross_val_auc

MODEL_NAME = 'Random Forest'


def build_model() -> RandomForestClassifier:
    """Return a configured (unfitted) RandomForestClassifier."""
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=2,     # Prevents single-sample leaves
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )


def train(splits: dict) -> dict:
    """
    Fit on raw (un-scaled, un-encoded) training features.

    Args:
        splits: output dict from data_loader.split_and_scale()

    Returns:
        result dict with keys: model, metrics, roc, pr, cv_score, train_time,
                               feature_importances
    """
    X_train = splits['X_tr_raw']
    y_train = splits['y_train']
    X_test  = splits['X_te_raw']
    y_test  = splits['y_test']

    model = build_model()

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred  = model.predict(X_test)

    cv_mean, cv_std = cross_val_auc(model, X_train, y_train)

    importances = dict(zip(
        splits['X_tr_raw'].columns,
        model.feature_importances_
    ))

    return {
        'name':               MODEL_NAME,
        'model':              model,
        'metrics':            evaluate(y_test, y_pred, y_proba),
        'roc':                roc_data(y_test, y_proba),
        'pr':                 pr_data(y_test, y_proba),
        'cv_score':           (cv_mean, cv_std),
        'train_time':         elapsed,
        'feature_importances': importances,
        'y_proba':            y_proba,
    }


def print_importances(result: dict, top_n: int = 10) -> None:
    """Print top-N feature importances."""
    imp = result.get('feature_importances', {})
    ranked = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:top_n]
    print(f"\n  Top-{top_n} Feature Importances:")
    for feat, score in ranked:
        bar = '█' * int(score * 40)
        print(f"    {feat:<12} {score:.4f}  {bar}")


def predict(model: RandomForestClassifier, X) -> tuple:
    """Return (y_pred, y_proba) for raw feature input X."""
    y_proba = model.predict_proba(X)[:, 1]
    return (y_proba > 0.5).astype(int), y_proba


def save(model: RandomForestClassifier, path: str = 'random_forest.pkl') -> None:
    joblib.dump(model, path)
    print(f"[{MODEL_NAME}]  Saved → {path}")


def load(path: str = 'random_forest.pkl') -> RandomForestClassifier:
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
    print_importances(result)
    print(f"{'='*55}")
