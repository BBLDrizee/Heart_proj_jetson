"""
models/dnn_model.py
-------------------
Deep Neural Network (original architecture) on scaled OHE features.

Architecture: Input → [256 → BN → Drop(0.4)] → [128 → BN → Drop(0.4)]
                     → [64 → BN → Drop(0.3)] → [32 → BN → Drop(0.2)]
                     → sigmoid

Known limitation:
  Deep networks require large datasets (typically 10k+ samples) to outperform
  well-regularised tree ensembles on tabular data. At n=303 this model is the
  most computationally expensive and typically the least accurate of the six.
  It is included for direct comparison and as the original system baseline.

Standalone usage:
    python models/dnn_model.py processed_data.csv
"""

import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from models.base import evaluate, roc_data, pr_data

MODEL_NAME = 'DNN'

# Architecture: (neurons, dropout_rate) per hidden block
ARCHITECTURE = [(256, 0.4), (128, 0.4), (64, 0.3), (32, 0.2)]
EPOCHS       = 200
BATCH_SIZE   = 16
LEARNING_RATE = 1e-4


def build_model(input_dim: int) -> keras.Model:
    """Return a compiled Keras model."""
    m = models.Sequential()
    m.add(layers.Input(shape=(input_dim,)))

    for neurons, drop in ARCHITECTURE:
        m.add(layers.Dense(neurons, activation='relu',
                           kernel_initializer='he_normal'))
        m.add(layers.BatchNormalization())
        m.add(layers.Dropout(drop))

    m.add(layers.Dense(1, activation='sigmoid'))

    m.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy'],
    )
    return m


def train(splits: dict) -> dict:
    """
    Fit on scaled OHE training features.

    Args:
        splits: output dict from data_loader.split_and_scale()

    Returns:
        result dict with keys: model, metrics, roc, pr, cv_score, train_time,
                               history (Keras History object)
    Note:
        CV AUC is approximated as the single-split test AUC (DNN CV is expensive).
    """
    X_train = splits['X_tr_scaled']
    y_train = splits['y_train']
    X_test  = splits['X_te_scaled']
    y_test  = splits['y_test']
    cw      = splits['class_weights']

    model = build_model(X_train.shape[1])

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=30,
                      restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=10, min_lr=1e-7, verbose=0),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=cw,
        verbose=0,
    )
    elapsed = time.perf_counter() - t0

    y_proba = model.predict(X_test, verbose=0).flatten()
    y_pred  = (y_proba > 0.5).astype(int)

    auc_val = evaluate(y_test, y_pred, y_proba)['AUC-ROC']

    return {
        'name':       MODEL_NAME,
        'model':      model,
        'metrics':    evaluate(y_test, y_pred, y_proba),
        'roc':        roc_data(y_test, y_proba),
        'pr':         pr_data(y_test, y_proba),
        'cv_score':   (auc_val, 0.0),   # single-split proxy
        'train_time': elapsed,
        'history':    history,
        'y_proba':    y_proba,
    }


def predict(model: keras.Model, X) -> tuple:
    """Return (y_pred, y_proba) for scaled OHE input X."""
    y_proba = model.predict(X, verbose=0).flatten()
    return (y_proba > 0.5).astype(int), y_proba


def save(model: keras.Model, path: str = 'dnn.keras') -> None:
    model.save(path)
    print(f"[{MODEL_NAME}]  Saved → {path}")


def load(path: str = 'dnn.keras') -> keras.Model:
    return keras.models.load_model(path, compile=False)


# ── Standalone entry point ────────────────────────────────────────────────────

if __name__ == '__main__':
    from data_loader import load_dataset

    csv = sys.argv[1] if len(sys.argv) > 1 else 'processed_data.csv'
    splits, _ = load_dataset(csv)
    result = train(splits)
    m = result['metrics']
    auc_val = result['cv_score'][0]
    hist    = result['history']

    print(f"\n{'='*55}")
    print(f"  {MODEL_NAME}")
    print(f"{'='*55}")
    print(f"  Accuracy  : {m['Accuracy']:.4f}")
    print(f"  Precision : {m['Precision']:.4f}")
    print(f"  Recall    : {m['Recall']:.4f}")
    print(f"  F1        : {m['F1']:.4f}")
    print(f"  AUC-ROC   : {m['AUC-ROC']:.4f}")
    print(f"  Test AUC  : {auc_val:.4f}  (single-split, not CV)")
    print(f"  Epochs run: {len(hist.history['loss'])}")
    print(f"  Train time: {result['train_time']:.1f}s")
    print(f"{'='*55}")
