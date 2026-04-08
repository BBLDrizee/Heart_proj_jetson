"""
data_loader.py
--------------
Shared preprocessing for the UCI Cleveland Heart Disease dataset.
All model files import from here to guarantee identical splits/scaling.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from typing import Tuple

COLUMN_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope',
    'ca', 'thal', 'target'
]
CATEGORICAL_COLS = ['cp', 'restecg', 'slope', 'thal']
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_csv(csv_path: str) -> pd.DataFrame:
    """Load raw CSV, drop missing values, binarise target."""
    df = pd.read_csv(
        csv_path, na_values='?', sep=None, engine='python'
    )
    df.dropna(inplace=True)
    df['target'] = (df['target'] > 0).astype(int)
    return df


def make_features(df: pd.DataFrame):
    """
    Returns:
        X_raw : DataFrame — no OHE (for tree models)
        X_ohe : DataFrame — one-hot encoded (for linear / DNN models)
        y      : ndarray
    """
    y = df['target'].values
    X_raw = df.drop('target', axis=1)
    X_ohe = pd.get_dummies(X_raw, columns=CATEGORICAL_COLS, prefix=CATEGORICAL_COLS)
    return X_raw, X_ohe, y


def split_and_scale(X_raw, X_ohe, y) -> dict:
    """
    Stratified 80/20 split + StandardScaler on OHE features.

    Returns a dict with keys:
        X_tr_raw, X_te_raw   — unscaled raw features
        X_tr_scaled, X_te_scaled — scaled OHE features
        y_train, y_test
        scaler               — fitted StandardScaler
        class_weights        — dict {0: w0, 1: w1}
        ohe_feature_names    — list of column names after OHE
    """
    X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y
    )
    X_tr_ohe, X_te_ohe, _, _ = train_test_split(
        X_ohe, y, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_ohe)
    X_te_scaled = scaler.transform(X_te_ohe)

    cw = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights = {0: float(cw[0]), 1: float(cw[1])}

    return {
        'X_tr_raw':         X_tr_raw,
        'X_te_raw':         X_te_raw,
        'X_tr_scaled':      X_tr_scaled,
        'X_te_scaled':      X_te_scaled,
        'y_train':          y_train,
        'y_test':           y_test,
        'scaler':           scaler,
        'class_weights':    class_weights,
        'ohe_feature_names': X_ohe.columns.tolist(),
    }


def load_dataset(csv_path: str) -> Tuple[dict, pd.DataFrame]:
    """One-call convenience: load → features → split → scale."""
    df = load_csv(csv_path)
    X_raw, X_ohe, y = make_features(df)
    splits = split_and_scale(X_raw, X_ohe, y)
    print(
        f"[data_loader]  {len(df)} samples | "
        f"{X_raw.shape[1]} raw features | "
        f"{X_ohe.shape[1]} OHE features | "
        f"class balance 0:{(y==0).sum()} 1:{(y==1).sum()}"
    )
    return splits, df

def load_dataset(csv_path: str):
    """A shortcut function to load, process, and split the data in one go."""
    df = load_csv(csv_path)
    X_raw, X_ohe, y = make_features(df)
    splits = split_and_scale(X_raw, X_ohe, y)
    return splits, df