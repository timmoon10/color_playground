"""Terminal rendering utilities."""

import numpy as np


def render_color_grid(
    colors: np.ndarray,
    *,
    cell_width: int = 8,
    cell_height: int = 4,
) -> str:
    """Render sRGB colors as a grid using ANSI 24-bit truecolor escape codes.

    Args:
        colors: Array of shape (rows, cols, 3) with sRGB uint8 values.
        cell_width: Width of each cell in characters.
        cell_height: Height of each cell in terminal lines.

    Returns:
        A string ready to print to a truecolor-capable terminal.
    """
    lines: list[str] = []
    for row in colors:
        cell_line = "".join(
            f"\033[48;2;{r};{g};{b}m{' ' * cell_width}\033[0m"
            for r, g, b in row
        )
        lines.extend([cell_line] * cell_height)
    return "\n".join(lines)
