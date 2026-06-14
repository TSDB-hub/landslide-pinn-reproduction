#!/usr/bin/env python3
"""Estimate latent geotechnical parameter uncertainty by repeated subsampling."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from landslide_pinn.data import (  # noqa: E402
    load_landslide_data,
    model_inputs,
    split_outer_train_validation,
)
from landslide_pinn.model import (  # noqa: E402
    ModelConfig,
    build_model,
    compile_model,
    intermediate_model,
)
from landslide_pinn.training import (  # noqa: E402
    fit_model,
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
        "--output", type=Path, default=PROJECT_ROOT / "outputs/bootstrap"
    )
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--sample-fraction", type=float, default=0.5)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--positive-class-weight", type=float, default=5.0)
    parser.add_argument("--cohesion-scale", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse per-run geotechnical NPZ files that are already complete.",
    )
    parser.add_argument("--verbose", type=int, default=1, choices=[0, 1, 2])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "run_config.json",
        {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    )
    frame = load_landslide_data(args.data)
    sample_size = args.sample_size or round(len(frame) * args.sample_fraction)
    if not 2 <= sample_size < len(frame):
        raise ValueError("Sample size must be at least 2 and smaller than the dataset.")

    config = ModelConfig(
        depth=args.depth,
        width=args.width,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
    )
    cohesion = np.full((args.runs, len(frame)), np.nan, dtype=np.float32)
    friction = np.full((args.runs, len(frame)), np.nan, dtype=np.float32)
    runs_dir = args.output / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    for run in range(args.runs):
        run_path = runs_dir / f"run_{run:03d}.npz"
        if args.resume and run_path.exists():
            saved = np.load(run_path)
            cohesion[run] = saved["cohesion_kpa_per_m"]
            friction[run] = saved["internal_friction_rad"]
            print(f"bootstrap run {run + 1}/{args.runs} loaded")
            continue

        run_seed = args.seed + run
        set_global_seed(run_seed)
        sampled = frame.sample(
            n=sample_size, replace=False, random_state=run_seed
        ).copy()
        train, validation = split_outer_train_validation(
            sampled, args.validation_fraction, run_seed
        )

        model = build_model(train, config)
        compile_model(model, config)
        fit_model(
            model,
            train,
            validation,
            args.output / "checkpoints" / f"run_{run:03d}",
            epochs=args.epochs,
            batch_size=args.batch_size,
            positive_class_weight=args.positive_class_weight,
            patience=args.patience,
            verbose=args.verbose,
        )
        geo_model = intermediate_model(model)
        outputs = geo_model.predict(
            model_inputs(frame), batch_size=args.batch_size, verbose=0
        )
        cohesion[run] = (
            np.asarray(outputs[0]).reshape(-1) * args.cohesion_scale
        )
        friction[run] = np.asarray(outputs[1]).reshape(-1)
        np.savez_compressed(
            run_path,
            cohesion_kpa_per_m=cohesion[run],
            internal_friction_rad=friction[run],
            seed=np.asarray(run_seed),
        )
        _write_partial_bootstrap(args.output, frame, cohesion, friction)
        tf.keras.backend.clear_session()
        print(f"bootstrap run {run + 1}/{args.runs} complete")

    np.savez_compressed(
        args.output / "geotechnical_samples.npz",
        cohesion_kpa_per_m=cohesion,
        internal_friction_rad=friction,
    )

    summary = frame[["fid", "cat", "id", "Landslide"]].copy()
    for prefix, values in [
        ("cohesion_kpa_per_m", cohesion),
        ("internal_friction_rad", friction),
    ]:
        summary[f"{prefix}_q05"] = np.quantile(values, 0.05, axis=0)
        summary[f"{prefix}_median"] = np.median(values, axis=0)
        summary[f"{prefix}_q95"] = np.quantile(values, 0.95, axis=0)

    for suffix in ["q05", "median", "q95"]:
        summary[f"internal_friction_deg_{suffix}"] = np.rad2deg(
            summary[f"internal_friction_rad_{suffix}"]
        )
    summary.to_csv(args.output / "geotechnical_summary.csv", index=False)


def _write_partial_bootstrap(
    output_dir: Path,
    frame: pd.DataFrame,
    cohesion: np.ndarray,
    friction: np.ndarray,
) -> None:
    """Write summaries from all completed runs after every iteration."""
    completed = np.isfinite(cohesion).all(axis=1) & np.isfinite(friction).all(axis=1)
    if not completed.any():
        return

    partial = frame[["fid", "cat", "id", "Landslide"]].copy()
    for prefix, values in [
        ("cohesion_kpa_per_m", cohesion[completed]),
        ("internal_friction_rad", friction[completed]),
    ]:
        partial[f"{prefix}_q05"] = np.quantile(values, 0.05, axis=0)
        partial[f"{prefix}_median"] = np.median(values, axis=0)
        partial[f"{prefix}_q95"] = np.quantile(values, 0.95, axis=0)
    partial["completed_runs"] = int(completed.sum())
    partial.to_csv(output_dir / "geotechnical_summary_partial.csv", index=False)


if __name__ == "__main__":
    main()
