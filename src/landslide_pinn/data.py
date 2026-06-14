"""Data loading and splitting utilities."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

NUMERIC_FEATURES = [
    "Est_m",
    "Nrt_m",
    "HC_m",
    "VC_m",
    "Slp_m",
    "Prc_m",
    "NDVI_m",
    "PGA_Usgs",
    "Sand_m",
    "Silt_m",
    "Clay_m",
    "Bdod_m",
]
CATEGORICAL_FEATURES = ["GLG"]
TARGET_COLUMN = "Landslide"
ID_COLUMNS = ["fid", "cat", "id"]
DEFAULT_TABLE = "NepalEqUSGSGallen"


def load_landslide_data(
    path: str | Path,
    min_slope: float = 10.0,
    table: str = DEFAULT_TABLE,
) -> pd.DataFrame:
    """Load model columns from the GeoPackage attribute table."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file does not exist: {path}")
    if not table.replace("_", "").isalnum():
        raise ValueError(f"Unsafe table name: {table}")

    columns = ID_COLUMNS + NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
    query = (
        f'SELECT {", ".join(columns)} FROM "{table}" '
        "WHERE Slp_m > ? ORDER BY fid"
    )
    with sqlite3.connect(path) as connection:
        frame = pd.read_sql_query(query, connection, params=(float(min_slope),))

    validate_frame(frame)
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(np.int8)
    frame["GLG"] = frame["GLG"].astype(str)
    return frame


def validate_frame(frame: pd.DataFrame) -> None:
    required = set(ID_COLUMNS + NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN])
    missing_columns = sorted(required.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    model_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
    null_counts = frame[model_columns].isna().sum()
    if int(null_counts.sum()) > 0:
        bad = null_counts[null_counts > 0].to_dict()
        raise ValueError(f"Missing model values: {bad}")

    labels = set(frame[TARGET_COLUMN].astype(int).unique())
    if not labels.issubset({0, 1}) or len(labels) != 2:
        raise ValueError(f"Expected binary labels 0 and 1, got {sorted(labels)}")


def model_inputs(frame: pd.DataFrame) -> dict[str, object]:
    """Convert a frame to Keras-compatible named arrays."""
    # Keras 3 rejects NumPy fixed-width Unicode and object arrays. Returning
    # tensors also keeps mixed numeric/string inputs on one data-adapter path.
    import tensorflow as tf

    inputs: dict[str, tf.Tensor] = {}
    for name in NUMERIC_FEATURES:
        inputs[name] = tf.convert_to_tensor(
            frame[name].to_numpy(dtype=np.float32).reshape(-1, 1),
            dtype=tf.float32,
        )
    for name in CATEGORICAL_FEATURES:
        inputs[name] = tf.reshape(
            tf.constant(frame[name].astype(str).tolist(), dtype=tf.string),
            (-1, 1),
        )
    return inputs


def targets(frame: pd.DataFrame) -> np.ndarray:
    return frame[TARGET_COLUMN].to_numpy(dtype=np.float32)


def split_train_validation_test(
    frame: pd.DataFrame,
    test_fraction: float = 0.15,
    validation_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified train, validation and test partitions."""
    holdout_fraction = test_fraction + validation_fraction
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError("Validation and test fractions must sum to a value in (0, 1).")

    train, holdout = train_test_split(
        frame,
        test_size=holdout_fraction,
        random_state=seed,
        stratify=frame[TARGET_COLUMN],
    )
    relative_test_fraction = test_fraction / holdout_fraction
    validation, test = train_test_split(
        holdout,
        test_size=relative_test_fraction,
        random_state=seed,
        stratify=holdout[TARGET_COLUMN],
    )
    return _reset(train), _reset(validation), _reset(test)


def split_outer_train_validation(
    outer_train: pd.DataFrame,
    validation_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, validation = train_test_split(
        outer_train,
        test_size=validation_fraction,
        random_state=seed,
        stratify=outer_train[TARGET_COLUMN],
    )
    return _reset(train), _reset(validation)


def subset_columns(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    return frame.loc[:, list(columns)].copy()


def _reset(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values("fid").reset_index(drop=True)
