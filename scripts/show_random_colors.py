#!/usr/bin/env python3
"""Display a grid of randomly sampled colors from a color space.

Examples:
    scripts/show_random_colors.py
    scripts/show_random_colors.py --space oklch --rows 8 --cols 16
    scripts/show_random_colors.py --space hsv --seed 42
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from color_utilities import render_color_grid, sample_colors

SPACES = ["srgb", "linear-srgb", "hsv", "oklab", "oklch"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--space",
        choices=SPACES,
        default="srgb",
        help="Color space to sample from (default: srgb)",
    )
    p.add_argument("--rows", type=int, default=8, help="Grid rows (default: 8)")
    p.add_argument("--cols", type=int, default=8, help="Grid columns (default: 8)")
    p.add_argument("--cell-width", type=int, default=8, dest="cell_width",
                   help="Cell width in characters (default: 8)")
    p.add_argument("--cell-height", type=int, default=4, dest="cell_height",
                   help="Cell height in lines (default: 4)")
    p.add_argument("--seed", type=int, default=None, help="Random seed")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    colors = sample_colors(args.space, args.rows * args.cols, rng=rng).reshape(args.rows, args.cols, 3)
    print(f"Space: {args.space}  |  {args.rows} rows  |  {args.cols} columns")
    print(render_color_grid(colors, cell_width=args.cell_width, cell_height=args.cell_height))


if __name__ == "__main__":
    main()
