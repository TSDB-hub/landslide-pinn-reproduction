#!/usr/bin/env python3
"""Validation-selected late fusion of the repository PINN and MLP baseline."""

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
    split_train_validation_test,
    targets,
)
from landslide_pinn.model import (  # noqa: E402
    ModelConfig,
    build_mlp_model,
    build_model,
)
from landslide_pinn.training import (  # noqa: E402
    binary_metrics,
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
        "--pinn-weights",
        type=Path,
        default=PROJECT_ROOT
        / "outputs/main_seed42_bs32/checkpoint/best.weights.h5",
    )
    parser.add_argument(
        "--mlp-weights",
        type=Path,
        default=PROJECT_ROOT
        / "outputs/mlp_seed42_bs32/checkpoint/best.weights.h5",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs/ensemble_pinn_mlp_seed42",
    )
    parser.add_argument(
        "--objective",
        choices=["roc_auc", "average_precision"],
        default="average_precision",
        help="Metric used only on validation data to choose the MLP weight.",
    )
    parser.add_argument("--weight-step", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def component_probabilities(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    config: ModelConfig,
    builder,
    weights: Path,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not weights.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {weights}")
    model = builder(train, config)
    model.load_weights(weights)
    validation_probability = predict_probabilities(
        model, validation, batch_size
    )
    test_probability = predict_probabilities(model, test, batch_size)
    return validation_probability, test_probability


def main() -> None:
    args = parse_args()
    if not 0.0 < args.weight_step <= 1.0:
        raise ValueError("--weight-step must be in (0, 1].")
    args.output.mkdir(parents=True, exist_ok=True)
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
        dropout=0.0,
        learning_rate=args.learning_rate,
    )
    pinn_validation, pinn_test = component_probabilities(
        train,
        validation,
        test,
        config,
        build_model,
        args.pinn_weights,
        args.batch_size,
    )
    mlp_validation, mlp_test = component_probabilities(
        train,
        validation,
        test,
        config,
        build_mlp_model,
        args.mlp_weights,
        args.batch_size,
    )

    validation_target = targets(validation)
    weights = np.arange(0.0, 1.0 + args.weight_step / 2.0, args.weight_step)
    weights = np.clip(weights, 0.0, 1.0)
    rows: list[dict] = []
    for mlp_weight in weights:
        probability = (
            (1.0 - mlp_weight) * pinn_validation
            + mlp_weight * mlp_validation
        )
        rows.append(
            {
                "mlp_weight": float(mlp_weight),
                "pinn_weight": float(1.0 - mlp_weight),
                **binary_metrics(validation_target, probability),
            }
        )
    search = pd.DataFrame(rows)
    search.to_csv(args.output / "validation_weight_search.csv", index=False)

    best_value = search[args.objective].max()
    candidates = search[np.isclose(search[args.objective], best_value)].copy()
    candidates["distance_from_equal_weight"] = (
        candidates["mlp_weight"] - 0.5
    ).abs()
    best = candidates.sort_values(
        ["distance_from_equal_weight", "mlp_weight"]
    ).iloc[0]
    mlp_weight = float(best["mlp_weight"])
    pinn_weight = 1.0 - mlp_weight

    validation_metrics = {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in best.drop("distance_from_equal_weight").items()
    }
    validation_metrics["selection_objective"] = args.objective
    write_json(args.output / "validation_metrics.json", validation_metrics)

    test_probability = pinn_weight * pinn_test + mlp_weight * mlp_test
    test_metrics = binary_metrics(targets(test), test_probability)
    test_metrics.update(
        {
            "model_type": "pinn_mlp_late_fusion",
            "selection_objective": args.objective,
            "pinn_weight": pinn_weight,
            "mlp_weight": mlp_weight,
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "seed": args.seed,
        }
    )
    write_json(args.output / "test_metrics.json", test_metrics)

    predictions = prediction_frame(test, test_probability)
    predictions["pinn_probability"] = pinn_test
    predictions["mlp_probability"] = mlp_test
    predictions.to_csv(args.output / "test_predictions.csv", index=False)
    write_json(
        args.output / "run_config.json",
        {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )

    print(
        f"Selected weights on validation {args.objective}: "
        f"PINN={pinn_weight:.2f}, MLP={mlp_weight:.2f}"
    )
    print(pd.Series(test_metrics).to_string())


if __name__ == "__main__":
    main()
