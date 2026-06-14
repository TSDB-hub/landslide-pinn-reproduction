"""Shared training and evaluation helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .data import ID_COLUMNS, TARGET_COLUMN, model_inputs, targets


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def fit_model(
    model: tf.keras.Model,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    output_dir: str | Path,
    epochs: int,
    batch_size: int,
    positive_class_weight: float,
    patience: int = 0,
    verbose: int = 1,
) -> tf.keras.callbacks.History:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "best.weights.h5"

    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
        ),
        tf.keras.callbacks.CSVLogger(output_dir / "history.csv"),
    ]
    if patience > 0:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_auc",
                mode="max",
                patience=patience,
                restore_best_weights=False,
            )
        )

    history = model.fit(
        model_inputs(train_frame),
        targets(train_frame),
        validation_data=(
            model_inputs(validation_frame),
            targets(validation_frame),
        ),
        epochs=epochs,
        batch_size=batch_size,
        class_weight={0: 1.0, 1: positive_class_weight},
        callbacks=callbacks,
        verbose=verbose,
    )
    model.load_weights(checkpoint)
    return history


def predict_probabilities(
    model: tf.keras.Model,
    frame: pd.DataFrame,
    batch_size: int,
) -> np.ndarray:
    prediction = model.predict(
        model_inputs(frame), batch_size=batch_size, verbose=0
    )
    return np.asarray(prediction).reshape(-1)


def binary_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    probability = np.asarray(probability, dtype=float).reshape(-1)
    prediction = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()

    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "average_precision": float(average_precision_score(y_true, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, probability)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "n": int(y_true.size),
        "positive_rate": float(y_true.mean()),
    }


def prediction_frame(
    source: pd.DataFrame,
    probability: np.ndarray,
) -> pd.DataFrame:
    result = source[ID_COLUMNS + [TARGET_COLUMN]].copy()
    result["probability"] = np.asarray(probability).reshape(-1)
    result["prediction"] = (result["probability"] >= 0.5).astype(np.int8)
    return result


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_model_summary(model: tf.keras.Model, path: str | Path) -> None:
    lines: list[str] = []

    def collect(line: str, line_break: bool = True) -> None:
        if line_break or not lines:
            lines.append(str(line))
        else:
            lines[-1] += str(line)

    model.summary(print_fn=collect)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
