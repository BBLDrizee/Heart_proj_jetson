"""
models/lightgbm_model.py
------------------------
Gradient-boosted trees via LightGBM on raw features.

Why use this on the UCI Heart dataset:
  - Leaf-wise tree growth finds better splits than XGBoost's level-wise strategy
  - Histogram-based binning is 5-10x faster (less relevant at n=303, but clean)
  - num_leaves=15 (kept low) prevents leaf-wise strategy from overfitting small data
  - class_weight='balanced' handles imbalance without manual scale_pos_weight

Standalone usage:
    python models/lightgbm_model.py processed_data.csv
"""

import time
import sys
import os
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import lightgbm as lgb
from models.base import evaluate, roc_data, pr_data, cross_val_auc

MODEL_NAME = 'LightGBM'


def build_model() -> lgb.LGBMClassifier:
    """Return a configured (unfitted) LGBMClassifier."""
    return lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=4,
        num_leaves=15,          # Critical: keep low on small datasets
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        class_weight='balanced',
        random_state=42,
        verbose=-1,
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
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
    )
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
    imp = result.get('feature_importances', {})
    ranked = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:top_n]
    print(f"\n  Top-{top_n} Feature Importances:")
    for feat, score in ranked:
        bar = '█' * int(score / max(imp.values()) * 30)
        print(f"    {feat:<12} {score:>5}  {bar}")


def predict(model: lgb.LGBMClassifier, X) -> tuple:
    """Return (y_pred, y_proba) for raw feature input X."""
    y_proba = model.predict_proba(X)[:, 1]
    return (y_proba > 0.5).astype(int), y_proba


def save(model: lgb.LGBMClassifier, path: str = 'lightgbm.pkl') -> None:
    joblib.dump(model, path)
    print(f"[{MODEL_NAME}]  Saved → {path}")


def load(path: str = 'lightgbm.pkl') -> lgb.LGBMClassifier:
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
