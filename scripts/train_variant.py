#!/usr/bin/env python3
"""Train the pure MLP baseline or the improved physics-embedded model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from landslide_pinn.data import (  # noqa: E402
    load_landslide_data,
    model_inputs,
    split_train_validation_test,
    targets,
)
from landslide_pinn.model import (  # noqa: E402
    ModelConfig,
    build_improved_model,
    build_mlp_model,
    compile_model,
    intermediate_model,
)
from landslide_pinn.training import (  # noqa: E402
    binary_metrics,
    fit_model,
    prediction_frame,
    predict_probabilities,
    set_global_seed,
    write_json,
    write_model_summary,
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
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--positive-class-weight", type=float, default=5.0)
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
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="0 matches the repository protocol; use a positive value for early stopping.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", type=int, default=1, choices=[0, 1, 2])
    return parser.parse_args()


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
    set_global_seed(args.seed)

    frame = load_landslide_data(args.data)
    train, validation, test = split_train_validation_test(
        frame,
        test_fraction=args.test_fraction,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    config = ModelConfig(
        depth=args.depth,
        width=args.width,
        dropout=dropout,
        learning_rate=args.learning_rate,
        cohesion_max_kpa_per_m=args.cohesion_max,
        friction_min_degrees=args.friction_min_degrees,
        friction_max_degrees=args.friction_max_degrees,
    )
    builders = {
        "mlp": build_mlp_model,
        "improved_pinn": build_improved_model,
    }
    model = builders[args.model_type](train, config)
    compile_model(model, config)
    write_model_summary(model, args.output / "model_summary.txt")

    fit_model(
        model,
        train,
        validation,
        output_dir=args.output / "checkpoint",
        epochs=args.epochs,
        batch_size=args.batch_size,
        positive_class_weight=args.positive_class_weight,
        patience=args.patience,
        verbose=args.verbose,
    )

    probability = predict_probabilities(model, test, args.batch_size)
    metrics = binary_metrics(targets(test), probability)
    metrics.update(
        {
            "model_type": args.model_type,
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "seed": args.seed,
        }
    )
    write_json(args.output / "test_metrics.json", metrics)
    prediction_frame(test, probability).to_csv(
        args.output / "test_predictions.csv", index=False
    )

    if args.model_type == "improved_pinn":
        all_outputs = intermediate_model(model).predict(
            model_inputs(frame), batch_size=args.batch_size, verbose=0
        )
        names = [
            "cohesion_kpa_per_m",
            "internal_friction_rad",
            "displacement_cm",
            "safety_factor",
            "critical_acceleration_ms2",
            "probability",
        ]
        products = frame[["fid", "cat", "id", "Landslide"]].copy()
        for name, values in zip(names, all_outputs):
            products[name] = np.asarray(values).reshape(-1)
        products["internal_friction_deg"] = np.rad2deg(
            products["internal_friction_rad"]
        )
        products.to_csv(args.output / "all_products.csv", index=False)

    print(pd.Series(metrics).to_string())


if __name__ == "__main__":
    main()
