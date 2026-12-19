import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parent / "data"
LABEL_COLUMNS = {"bank": "y", "credit": "default payment next month", "bank_marketing": "y"}
EXPECTED_ROWS = {"bank": 41188, "credit": 30000, "bank_marketing": 4521}


def split_rows(size, seed):
    order = np.random.default_rng(seed).permutation(size)
    boundary = size * 4 // 5
    return order[:boundary], order[boundary:]


def preprocess(train, test):
    categorical = list(train.select_dtypes(exclude="number").columns)
    categorical += [name for name in ("SEX", "EDUCATION", "MARRIAGE") if name in train]
    numerical = [name for name in train if name not in categorical]
    encoder = ColumnTransformer([
        ("numeric", StandardScaler(), numerical),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    train_features = encoder.fit_transform(train).astype(np.float32)
    test_features = encoder.transform(test).astype(np.float32)
    if not all(np.isfinite(part).all() for part in (train_features, test_features)):
        raise ValueError("Missing or nonfinite features after preprocessing")
    return train_features, test_features, train_features.shape[1]


def load_dataset(name, split_seed, data_dir=DATA_DIR):
    path = data_dir / f"{name}.csv.gz"
    frame = pd.read_csv(path, keep_default_na=False)
    labels = frame.pop(LABEL_COLUMNS[name]).replace({"no": 0, "yes": 1}).to_numpy(dtype=np.float32)
    if len(frame) != EXPECTED_ROWS[name] or set(labels) != {0, 1}:
        raise ValueError(f"{name}: unexpected row count or labels")
    excluded = "ID" if name == "credit" else "duration"
    features = frame.drop(columns=excluded)
    train, test = split_rows(len(frame), split_seed)
    train_labels, test_labels = labels[train, None], labels[test, None]
    if any(np.unique(part).size != 2 for part in (train_labels, test_labels)):
        raise ValueError(f"{name}: a split contains only one class")
    info = {
        "rows": len(frame), "train_rows": len(train), "test_rows": len(test),
        "train_positives": int(train_labels.sum()), "test_positives": int(test_labels.sum()),
        "excluded_column": excluded,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return features.iloc[train], features.iloc[test], train_labels, test_labels, info
