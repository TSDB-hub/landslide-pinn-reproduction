#!/usr/bin/env python3
"""Run random and/or spatial cross-validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import KFold, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from landslide_pinn.data import (  # noqa: E402
    TARGET_COLUMN,
    load_landslide_data,
    split_outer_train_validation,
    targets,
)
from landslide_pinn.model import ModelConfig, build_model, compile_model  # noqa: E402
from landslide_pinn.training import (  # noqa: E402
    binary_metrics,
    fit_model,
    prediction_frame,
    predict_probabilities,
    set_global_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data/raw/NepalEqUSGSGallen.gpkg",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs/cross_validation",
    )
    parser.add_argument("--mode", choices=["random", "spatial", "both"], default="both")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--positive-class-weight", type=float, default=5.0)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--non-stratified-random", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip folds that already contain metrics.json and predictions.csv.",
    )
    parser.add_argument("--verbose", type=int, default=1, choices=[0, 1, 2])
    return parser.parse_args()


def random_splits(frame: pd.DataFrame, args: argparse.Namespace):
    if args.non_stratified_random:
        splitter = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        iterator = splitter.split(frame)
    else:
        splitter = StratifiedKFold(
            n_splits=args.folds, shuffle=True, random_state=args.seed
        )
        iterator = splitter.split(frame, frame[TARGET_COLUMN])
    for fold, (train_index, test_index) in enumerate(iterator, start=1):
        yield fold, frame.iloc[train_index].copy(), frame.iloc[test_index].copy()


def spatial_splits(frame: pd.DataFrame, args: argparse.Namespace):
    groups = sorted(frame["id"].dropna().unique().tolist())
    if args.folds != len(groups):
        raise ValueError(
            f"Spatial data contains {len(groups)} groups; use --folds {len(groups)}."
        )
    for group in groups:
        outer_train = frame[frame["id"] != group].copy()
        outer_test = frame[frame["id"] == group].copy()
        yield int(group), outer_train, outer_test


def run_mode(
    mode: str,
    frame: pd.DataFrame,
    args: argparse.Namespace,
    config: ModelConfig,
) -> tuple[list[dict], list[pd.DataFrame]]:
    split_iterator = (
        random_splits(frame, args) if mode == "random" else spatial_splits(frame, args)
    )
    metrics_rows: list[dict] = []
    prediction_rows: list[pd.DataFrame] = []

    for fold, outer_train, outer_test in split_iterator:
        fold_dir = args.output / mode / f"fold_{int(fold):02d}"
        metrics_path = fold_dir / "metrics.json"
        predictions_path = fold_dir / "predictions.csv"
        if args.resume and metrics_path.exists() and predictions_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            predictions = pd.read_csv(predictions_path)
            metrics_rows.append(metrics)
            prediction_rows.append(predictions)
            print(f"{mode} fold {fold}: loaded completed fold")
            continue

        fold_seed = args.seed + int(fold)
        set_global_seed(fold_seed)
        train, validation = split_outer_train_validation(
            outer_train, args.validation_fraction, fold_seed
        )
        model = build_model(train, config)
        compile_model(model, config)
        fit_model(
            model,
            train,
            validation,
            fold_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            positive_class_weight=args.positive_class_weight,
            patience=args.patience,
            verbose=args.verbose,
        )

        probability = predict_probabilities(model, outer_test, args.batch_size)
        metrics = binary_metrics(targets(outer_test), probability)
        metrics.update(
            {
                "mode": mode,
                "fold": int(fold),
                "train_rows": len(train),
                "validation_rows": len(validation),
                "test_rows": len(outer_test),
                "seed": fold_seed,
            }
        )
        metrics_rows.append(metrics)

        predictions = prediction_frame(outer_test, probability)
        predictions.insert(0, "fold", int(fold))
        predictions.insert(0, "mode", mode)
        prediction_rows.append(predictions)
        write_json(metrics_path, metrics)
        predictions.to_csv(predictions_path, index=False)
        _write_partial_results(args.output, mode, metrics_rows, prediction_rows)

        tf.keras.backend.clear_session()
        print(
            f"{mode} fold {fold}: AUC={metrics['roc_auc']:.4f}, "
            f"balanced_accuracy={metrics['balanced_accuracy']:.4f}"
        )

    return metrics_rows, prediction_rows


def _write_partial_results(
    output_dir: Path,
    mode: str,
    metrics_rows: list[dict],
    prediction_rows: list[pd.DataFrame],
) -> None:
    """Persist completed folds so an interrupted run can resume safely."""
    mode_dir = output_dir / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics_rows).sort_values("fold").to_csv(
        mode_dir / "completed_fold_metrics.csv", index=False
    )
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        mode_dir / "completed_predictions.csv", index=False
    )


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "run_config.json",
        {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    )
    frame = load_landslide_data(args.data)
    config = ModelConfig(
        depth=args.depth,
        width=args.width,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
    )
    modes = ["random", "spatial"] if args.mode == "both" else [args.mode]

    all_metrics: list[dict] = []
    all_predictions: list[pd.DataFrame] = []
    for mode in modes:
        metrics, predictions = run_mode(mode, frame, args, config)
        all_metrics.extend(metrics)
        all_predictions.extend(predictions)

    metrics_frame = pd.DataFrame(all_metrics)
    metrics_frame.to_csv(args.output / "fold_metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(
        args.output / "predictions.csv", index=False
    )
    summary = (
        metrics_frame.groupby("mode")[
            ["roc_auc", "balanced_accuracy", "f1", "brier_score"]
        ]
        .agg(["mean", "std", "min", "max"])
        .round(6)
    )
    summary.to_csv(args.output / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
