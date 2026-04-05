#!/usr/bin/env python3
"""Visualize a color space as an interactive 3D point cloud.

Each point is positioned at its color space coordinates and colored with
its sRGB equivalent. Only representable colors are shown.

Examples:
    scripts/show_color_space.py
    scripts/show_color_space.py --space oklab --mode random --count 5000
    scripts/show_color_space.py --space hsv --mode random --seed 42
    scripts/show_color_space.py --space srgb --resolution 25
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from color_utilities.visualization import (
    build_color_space_points,
    run_point_cloud_viewer,
    sample_color_space_points,
)

SPACES = ["srgb", "linear-srgb", "hsv", "oklab", "oklch"]

# Axis labels per color space.
# HSV uses cylindrical layout: x = S·cos(H), y = S·sin(H), z = V.
# Oklch projects to (a, b, L) identically to Oklab.
AXIS_LABELS = {
    "srgb":        ("R", "G", "B"),
    "linear-srgb": ("R", "G", "B"),
    "hsv":         ("S cos H", "S sin H", "V"),
    "oklab":       ("a", "b", "L"),
    "oklch":       ("a", "b", "L"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--space",
        choices=SPACES,
        default="srgb",
        help="Color space to visualize (default: srgb)",
    )
    p.add_argument(
        "--mode",
        choices=["grid", "random"],
        default="grid",
        help="Sampling mode: regular grid or uniform random (default: grid)",
    )
    p.add_argument(
        "--resolution",
        type=int,
        default=20,
        help="[grid] Steps per axis; total candidates = resolution³ (default: 20)",
    )
    p.add_argument(
        "--count",
        type=int,
        default=20000,
        help="[random] Number of points to sample (default: 20000)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="[random] Random seed",
    )
    p.add_argument(
        "--point-size",
        type=int,
        default=3,
        dest="point_size",
        help="Point radius in pixels (default: 3)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "grid":
        print(f"Building {args.space} grid (resolution={args.resolution})…", flush=True)
        positions, colors = build_color_space_points(args.space, args.resolution)
    else:
        print(f"Sampling {args.count} random points from {args.space}…", flush=True)
        rng = np.random.default_rng(args.seed)
        positions, colors = sample_color_space_points(args.space, args.count, rng=rng)

    print(f"{len(positions)} points. Opening viewer…")
    run_point_cloud_viewer(
        positions,
        colors,
        title=f"Color space: {args.space}  [{args.mode}]",
        point_size=args.point_size,
        axis_labels=AXIS_LABELS[args.space],
    )


if __name__ == "__main__":
    main()
