#!/usr/bin/env python3
"""Inspect the downloaded GeoPackage without importing TensorFlow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from landslide_pinn.data import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    load_landslide_data,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data/raw/NepalEqUSGSGallen.gpkg",
    )
    parser.add_argument("--min-slope", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_landslide_data(args.data, min_slope=args.min_slope)
    summary = {
        "path": str(args.data),
        "rows": len(frame),
        "positive_count": int(frame[TARGET_COLUMN].sum()),
        "positive_rate": float(frame[TARGET_COLUMN].mean()),
        "spatial_groups": {
            str(int(group)): int(count)
            for group, count in frame.groupby("id").size().items()
        },
        "geology_categories": sorted(
            frame[CATEGORICAL_FEATURES[0]].unique().tolist()
        ),
        "numeric_features": NUMERIC_FEATURES,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

