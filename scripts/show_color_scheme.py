#!/usr/bin/env python3
"""Visualize a color scheme's colors within a color space.

Each scheme color is plotted at its position in the chosen color space.
Optionally, the full color space is shown as a dimmed background cloud
for spatial context — rotate to see how deeply embedded each color is.

Examples:
    scripts/show_color_scheme.py --scheme dracula
    scripts/show_color_scheme.py --scheme nord --space oklab
    scripts/show_color_scheme.py --scheme solarized-dark --space srgb --no-background
    scripts/show_color_scheme.py --list
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from color_utilities.schemes import get_color_scheme, list_schemes
from color_utilities.visualization import (
    hex_colors_to_space_points,
    run_point_cloud_viewer,
    sample_color_space_points,
)

SPACES = ["srgb", "linear-srgb", "hsv", "oklab", "oklch"]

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
        "--scheme",
        default="dracula",
        metavar="NAME",
        help="Color scheme to visualize (default: dracula)",
    )
    p.add_argument(
        "--space",
        choices=SPACES,
        default="oklab",
        help="Color space to use as the coordinate frame (default: oklab)",
    )
    p.add_argument(
        "--background",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show the full color space as a background cloud (default: on)",
    )
    p.add_argument(
        "--count",
        type=int,
        default=20000,
        help="Number of background cloud points (default: 20000)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for background cloud",
    )
    p.add_argument(
        "--point-size",
        type=int,
        default=2,
        dest="point_size",
        help="Background point radius in pixels (default: 2)",
    )
    p.add_argument(
        "--scheme-point-size",
        type=int,
        default=7,
        dest="scheme_point_size",
        help="Scheme point radius in pixels (default: 7)",
    )
    p.add_argument(
        "--list",
        action="store_true",
        dest="list_schemes",
        help="List available color schemes and exit",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_schemes:
        print("Available color schemes:")
        for name in list_schemes():
            scheme = get_color_scheme(name)
            print(f"  {name:<20} {scheme['name']}  ({len(scheme['colors'])} colors)")
        return

    scheme = get_color_scheme(args.scheme)
    print(f"Scheme: {scheme['name']}  ({len(scheme['colors'])} colors)")

    scheme_positions, scheme_colors = hex_colors_to_space_points(scheme["colors"], args.space)

    if args.background:
        print(f"Sampling {args.count} background points from {args.space}…", flush=True)
        rng = np.random.default_rng(args.seed)
        bg_positions, bg_colors = sample_color_space_points(args.space, args.count, rng=rng)
        print("Opening viewer…")
        run_point_cloud_viewer(
            bg_positions,
            bg_colors,
            title=f"{scheme['name']}  [{args.space}]",
            point_size=args.point_size,
            axis_labels=AXIS_LABELS[args.space],
            overlay_positions=scheme_positions,
            overlay_colors=scheme_colors,
            overlay_point_size=args.scheme_point_size,
        )
    else:
        print("Opening viewer…")
        run_point_cloud_viewer(
            scheme_positions,
            scheme_colors,
            title=f"{scheme['name']}  [{args.space}]",
            point_size=args.scheme_point_size,
            axis_labels=AXIS_LABELS[args.space],
        )


if __name__ == "__main__":
    main()
