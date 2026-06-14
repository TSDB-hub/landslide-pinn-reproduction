#!/usr/bin/env python3
"""Create GIF or MP4 output from numbered PNG frames."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--hold-first", type=int, default=5)
    return parser.parse_args()


def natural_key(path: Path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def read_frame(path: Path, scale: float) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if scale != 1.0:
        size = (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        )
        image = image.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(image)


def main() -> None:
    args = parse_args()
    files = sorted(args.frames.glob("*.png"), key=natural_key)
    if not files:
        raise FileNotFoundError(f"No PNG frames found in {args.frames}")
    if args.scale <= 0:
        raise ValueError("--scale must be greater than zero.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames = [read_frame(path, args.scale) for path in files]
    frames = [frames[0]] * max(args.hold_first, 0) + frames
    imageio.mimsave(args.output, frames, fps=args.fps)
    print(f"Wrote {len(frames)} frames to {args.output}")


if __name__ == "__main__":
    main()

