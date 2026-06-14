#!/usr/bin/env python3
"""Run a short end-to-end check before launching workstation experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from landslide_pinn.data import (  # noqa: E402
    load_landslide_data,
    model_inputs,
    split_train_validation_test,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data/raw/NepalEqUSGSGallen.gpkg",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "outputs/preflight"
    )
    parser.add_argument("--sample-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-gpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import tensorflow as tf
    except Exception as exc:
        raise SystemExit(f"TensorFlow import failed: {exc}") from exc

    from landslide_pinn.model import (
        ModelConfig,
        build_model,
        compile_model,
        intermediate_model,
    )
    from landslide_pinn.training import fit_model, set_global_seed

    devices = {
        "cpu": [device.name for device in tf.config.list_physical_devices("CPU")],
        "gpu": [device.name for device in tf.config.list_physical_devices("GPU")],
    }
    if args.require_gpu and not devices["gpu"]:
        raise SystemExit("No TensorFlow GPU device detected.")

    frame = load_landslide_data(args.data)
    if not 100 <= args.sample_size <= len(frame):
        raise SystemExit("--sample-size must be between 100 and the dataset size.")
    sample = frame.sample(
        n=args.sample_size, random_state=args.seed
    ).reset_index(drop=True)
    train, validation, test = split_train_validation_test(
        sample,
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=args.seed,
    )

    set_global_seed(args.seed)
    config = ModelConfig()
    model = build_model(train, config)
    compile_model(model, config)
    fit_model(
        model,
        train,
        validation,
        output_dir=args.output / "checkpoint",
        epochs=1,
        batch_size=args.batch_size,
        positive_class_weight=5.0,
        verbose=0,
    )

    probability = model.predict(
        model_inputs(test), batch_size=args.batch_size, verbose=0
    ).reshape(-1)
    physical_outputs = intermediate_model(model).predict(
        model_inputs(test.head(min(32, len(test)))),
        batch_size=args.batch_size,
        verbose=0,
    )
    arrays = [probability] + [np.asarray(value) for value in physical_outputs]
    if not all(np.isfinite(value).all() for value in arrays):
        raise SystemExit("Preflight produced NaN or infinite values.")

    result = {
        "status": "ok",
        "python": sys.version.split()[0],
        "tensorflow": tf.__version__,
        "keras": getattr(tf.keras, "__version__", "unknown"),
        "devices": devices,
        "sample_rows": len(sample),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "probability_min": float(probability.min()),
        "probability_max": float(probability.max()),
        "checkpoint": str(args.output / "checkpoint/best.weights.h5"),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "preflight.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
