#!/usr/bin/env python3
"""Visualize a color space as an interactive 3D point cloud.

Each point is positioned at its color space coordinates and colored with
its sRGB equivalent. Only representable colors are shown.

Examples:
    scripts/show_color_space.py
    scripts/show_color_space.py --space oklab
    scripts/show_color_space.py --space hsv --resolution 25
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from color_utilities.visualization import build_color_space_points, run_point_cloud_viewer

SPACES = ["srgb", "linear-srgb", "hsv", "oklab", "oklch"]

# Axis labels for each color space.
# HSV is displayed in cylindrical layout: x = S·cos(H), y = S·sin(H), z = V.
# Oklch projects to (a, b, L) just like Oklab, so they share labels.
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
        "--resolution",
        type=int,
        default=20,
        help="Grid steps per axis; total candidates = resolution³ (default: 20)",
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
    print(f"Building {args.space} grid (resolution={args.resolution})…", flush=True)
    positions, colors = build_color_space_points(args.space, args.resolution)
    print(f"{len(positions)} representable points. Opening viewer…")
    run_point_cloud_viewer(
        positions,
        colors,
        title=f"Color space: {args.space}",
        point_size=args.point_size,
        axis_labels=AXIS_LABELS[args.space],
    )


if __name__ == "__main__":
    main()
