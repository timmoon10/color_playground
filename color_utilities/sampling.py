"""Uniform color sampling for various color spaces."""

import numpy as np

from .spaces import hsv_to_srgb, linear_srgb_to_srgb, oklab_to_linear_srgb

# Conservative bounding boxes / radii for rejection sampling.
# These contain the full sRGB gamut with some margin.
_OKLAB_A_MAX = 0.5
_OKLAB_B_MAX = 0.5
_OKLCH_C_MAX = 0.5


def sample_colors(
    space: str,
    n: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample n colors uniformly from the given color space.

    For spaces with non-representable sRGB colors (Oklab, Oklch), rejection
    sampling is used. For cylindrical spaces (HSV, Oklch), the radial
    dimension is sampled via inverse CDF — S = sqrt(u) or C = C_max*sqrt(u)
    for u ~ Uniform[0,1] — so that samples are uniform over the disc rather
    than over-dense near the axis.

    Args:
        space: One of "srgb", "linear-srgb", "hsv", "oklab", "oklch".
        n: Number of colors to sample.
        rng: NumPy random generator; created fresh if not provided.

    Returns:
        Array of shape (n, 3) with sRGB uint8 values.
    """
    if rng is None:
        rng = np.random.default_rng()

    match space:
        case "srgb":
            return _to_uint8(rng.uniform(0.0, 1.0, (n, 3)))

        case "linear-srgb":
            return _to_uint8(linear_srgb_to_srgb(rng.uniform(0.0, 1.0, (n, 3))))

        case "hsv":
            h = rng.uniform(0.0, 360.0, n)
            # Uniform over the cylindrical disc requires S = sqrt(u) because
            # the area element in polar coords is S dS dH, giving P(S<=s) = s^2.
            s = np.sqrt(rng.uniform(0.0, 1.0, n))
            v = rng.uniform(0.0, 1.0, n)
            return _to_uint8(hsv_to_srgb(h, s, v))

        case "oklab":
            return _rejection_sample_oklab(n, rng)

        case "oklch":
            return _rejection_sample_oklch(n, rng)

        case _:
            raise ValueError(
                f"Unknown color space: {space!r}. "
                "Choose from: srgb, linear-srgb, hsv, oklab, oklch"
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_uint8(rgb_01: np.ndarray) -> np.ndarray:
    return np.clip(np.round(rgb_01 * 255), 0, 255).astype(np.uint8)


def _in_srgb_gamut(rgb_lin: np.ndarray) -> np.ndarray:
    """Boolean mask: True where all three linear sRGB channels are in [0, 1]."""
    return np.all((rgb_lin >= 0.0) & (rgb_lin <= 1.0), axis=-1)


def _rejection_sample_oklab(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform sampling in the Oklab bounding box, rejecting out-of-gamut colors."""
    collected: list[np.ndarray] = []
    remaining = n
    while remaining > 0:
        batch = max(remaining * 8, 512)
        L = rng.uniform(0.0, 1.0, batch)
        a = rng.uniform(-_OKLAB_A_MAX, _OKLAB_A_MAX, batch)
        b = rng.uniform(-_OKLAB_B_MAX, _OKLAB_B_MAX, batch)
        rgb_lin = oklab_to_linear_srgb(L, a, b)
        valid = rgb_lin[_in_srgb_gamut(rgb_lin)][:remaining]
        if len(valid):
            collected.append(_to_uint8(linear_srgb_to_srgb(valid)))
            remaining -= len(valid)
    return np.concatenate(collected)[:n]


def _rejection_sample_oklch(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform sampling over the Oklch cylinder, rejecting out-of-gamut colors.

    Hue is sampled uniformly over [0, 2π). Chroma uses C = C_max*sqrt(u) so
    that the joint (C, h) distribution is uniform over the disc.
    """
    collected: list[np.ndarray] = []
    remaining = n
    while remaining > 0:
        batch = max(remaining * 8, 512)
        L = rng.uniform(0.0, 1.0, batch)
        C = _OKLCH_C_MAX * np.sqrt(rng.uniform(0.0, 1.0, batch))
        h_rad = rng.uniform(0.0, 2.0 * np.pi, batch)
        a = C * np.cos(h_rad)
        b = C * np.sin(h_rad)
        rgb_lin = oklab_to_linear_srgb(L, a, b)
        valid = rgb_lin[_in_srgb_gamut(rgb_lin)][:remaining]
        if len(valid):
            collected.append(_to_uint8(linear_srgb_to_srgb(valid)))
            remaining -= len(valid)
    return np.concatenate(collected)[:n]
