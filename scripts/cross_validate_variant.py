#!/usr/bin/env python3
"""Cross-validate the pure MLP baseline or improved PINN."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
from landslide_pinn.model import (  # noqa: E402
    ModelConfig,
    build_improved_model,
    build_mlp_model,
    compile_model,
)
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
        "--model-type",
        choices=["mlp", "improved_pinn"],
        required=True,
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data/raw/NepalEqUSGSGallen.gpkg",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["random", "spatial", "both"], default="both")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--positive-class-weight", type=float, default=5.0)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Defaults to 0 for MLP and 0.3 for improved_pinn.",
    )
    parser.add_argument("--cohesion-max", type=float, default=20.0)
    parser.add_argument("--friction-min-degrees", type=float, default=20.0)
    parser.add_argument("--friction-max-degrees", type=float, default=50.0)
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
        yield (
            int(group),
            frame[frame["id"] != group].copy(),
            frame[frame["id"] == group].copy(),
        )


def write_partial_results(
    output_dir: Path,
    mode: str,
    metrics_rows: list[dict],
    prediction_rows: list[pd.DataFrame],
) -> None:
    mode_dir = output_dir / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics_rows).sort_values("fold").to_csv(
        mode_dir / "completed_fold_metrics.csv", index=False
    )
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        mode_dir / "completed_predictions.csv", index=False
    )


def run_mode(
    mode: str,
    frame: pd.DataFrame,
    args: argparse.Namespace,
    config: ModelConfig,
) -> tuple[list[dict], list[pd.DataFrame]]:
    split_iterator = (
        random_splits(frame, args) if mode == "random" else spatial_splits(frame, args)
    )
    builder = {
        "mlp": build_mlp_model,
        "improved_pinn": build_improved_model,
    }[args.model_type]
    metrics_rows: list[dict] = []
    prediction_rows: list[pd.DataFrame] = []

    for fold, outer_train, outer_test in split_iterator:
        fold_dir = args.output / mode / f"fold_{int(fold):02d}"
        metrics_path = fold_dir / "metrics.json"
        predictions_path = fold_dir / "predictions.csv"
        if args.resume and metrics_path.exists() and predictions_path.exists():
            metrics_rows.append(json.loads(metrics_path.read_text(encoding="utf-8")))
            prediction_rows.append(pd.read_csv(predictions_path))
            print(f"{mode} fold {fold}: loaded completed fold")
            continue

        fold_seed = args.seed + int(fold)
        set_global_seed(fold_seed)
        train, validation = split_outer_train_validation(
            outer_train, args.validation_fraction, fold_seed
        )
        model = builder(train, config)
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
                "model_type": args.model_type,
                "mode": mode,
                "fold": int(fold),
                "train_rows": len(train),
                "validation_rows": len(validation),
                "test_rows": len(outer_test),
                "seed": fold_seed,
            }
        )
        predictions = prediction_frame(outer_test, probability)
        predictions.insert(0, "fold", int(fold))
        predictions.insert(0, "mode", mode)
        predictions.insert(0, "model_type", args.model_type)

        metrics_rows.append(metrics)
        prediction_rows.append(predictions)
        write_json(metrics_path, metrics)
        predictions.to_csv(predictions_path, index=False)
        write_partial_results(args.output, mode, metrics_rows, prediction_rows)
        tf.keras.backend.clear_session()
        print(
            f"{args.model_type} {mode} fold {fold}: "
            f"AUC={metrics['roc_auc']:.4f}, "
            f"balanced_accuracy={metrics['balanced_accuracy']:.4f}"
        )

    return metrics_rows, prediction_rows


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dropout = args.dropout
    if dropout is None:
        dropout = 0.3 if args.model_type == "improved_pinn" else 0.0
    if not 0.0 <= dropout < 1.0:
        raise ValueError("--dropout must be in [0, 1).")
    if not args.friction_min_degrees < args.friction_max_degrees:
        raise ValueError("Friction angle minimum must be below the maximum.")

    run_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    run_config["effective_dropout"] = dropout
    write_json(args.output / "run_config.json", run_config)

    frame = load_landslide_data(args.data)
    config = ModelConfig(
        depth=args.depth,
        width=args.width,
        dropout=dropout,
        learning_rate=args.learning_rate,
        cohesion_max_kpa_per_m=args.cohesion_max,
        friction_min_degrees=args.friction_min_degrees,
        friction_max_degrees=args.friction_max_degrees,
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
    metric_columns = [
        "roc_auc",
        "average_precision",
        "balanced_accuracy",
        "accuracy",
        "f1",
        "precision",
        "recall",
        "brier_score",
    ]
    summary = (
        metrics_frame.groupby(["model_type", "mode"])[metric_columns]
        .agg(["mean", "std", "min", "max"])
        .round(6)
    )
    summary.to_csv(args.output / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
