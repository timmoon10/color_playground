"""Color space conversion functions and shared color utilities."""

import numpy as np

# Conservative bounding boxes / radii that fully contain the sRGB gamut.
OKLAB_A_MAX = 0.5
OKLAB_B_MAX = 0.5
OKLCH_C_MAX = 0.5


def to_srgb_uint8(rgb_01: np.ndarray) -> np.ndarray:
    """Clip, round, and cast [0, 1] float sRGB values to uint8."""
    return np.clip(np.round(rgb_01 * 255), 0, 255).astype(np.uint8)


def in_srgb_gamut(rgb_lin: np.ndarray) -> np.ndarray:
    """Boolean mask: True where all three linear sRGB channels are in [0, 1]."""
    return np.all((rgb_lin >= 0.0) & (rgb_lin <= 1.0), axis=-1)


def linear_srgb_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Apply sRGB gamma correction to linear RGB values.

    Args:
        rgb: Linear RGB values, shape (..., 3). May contain out-of-gamut values.

    Returns:
        sRGB values in the same shape. In-gamut inputs map to [0, 1].
    """
    rgb = np.asarray(rgb, dtype=float)
    return np.where(
        rgb <= 0.0031308,
        12.92 * rgb,
        1.055 * np.power(np.maximum(rgb, 0.0), 1.0 / 2.4) - 0.055,
    )


def hsv_to_srgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Convert HSV to sRGB.

    Args:
        h: Hue in [0, 360).
        s: Saturation in [0, 1].
        v: Value in [0, 1].

    Returns:
        Array of shape (..., 3) with sRGB values in [0, 1].
    """
    h = np.asarray(h, dtype=float) % 360.0
    s = np.asarray(s, dtype=float)
    v = np.asarray(v, dtype=float)

    i = (h / 60.0).astype(int) % 6
    f = h / 60.0 - np.floor(h / 60.0)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    r = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [v, q, p, p, t, v])
    g = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [t, v, v, q, p, p])
    b = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [p, p, t, v, v, q])

    return np.stack([r, g, b], axis=-1)


def srgb_to_linear_srgb(rgb: np.ndarray) -> np.ndarray:
    """Apply inverse sRGB gamma correction to get linear RGB values.

    Args:
        rgb: sRGB values, shape (..., 3), in [0, 1].

    Returns:
        Linear RGB values in the same shape.
    """
    rgb = np.asarray(rgb, dtype=float)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def srgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert sRGB to HSV.

    Args:
        rgb: sRGB values, shape (..., 3), in [0, 1].

    Returns:
        h: Hue in [0, 360).
        s: Saturation in [0, 1].
        v: Value in [0, 1].
    """
    rgb = np.asarray(rgb, dtype=float)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc

    v = maxc
    s = np.where(maxc > 0, delta / maxc, 0.0)

    h = np.zeros_like(r)
    nz = delta > 0
    h = np.where(nz & (maxc == r), (g - b) / delta % 6, h)
    h = np.where(nz & (maxc == g), (b - r) / delta + 2.0, h)
    h = np.where(nz & (maxc == b), (r - g) / delta + 4.0, h)
    h = h * 60.0

    return h, s, v


def linear_srgb_to_oklab(
    rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert linear sRGB to Oklab.

    Reference: https://bottosson.github.io/posts/oklab/

    Args:
        rgb: Linear sRGB values, shape (..., 3).

    Returns:
        L: Lightness in [0, 1].
        a: Green–red axis.
        b: Blue–yellow axis.
    """
    rgb = np.asarray(rgb, dtype=float)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = np.cbrt(l)
    m_ = np.cbrt(m)
    s_ = np.cbrt(s)

    L     = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a_out = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_out = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_

    return L, a_out, b_out


def oklab_to_linear_srgb(L: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Convert Oklab to linear sRGB.

    Reference: https://bottosson.github.io/posts/oklab/

    Args:
        L: Lightness in [0, 1].
        a: Green–red axis, roughly in [-0.5, 0.5] for sRGB colors.
        b: Blue–yellow axis, roughly in [-0.5, 0.5] for sRGB colors.

    Returns:
        Array of shape (..., 3) with linear sRGB values. Out-of-gamut colors
        will have channels outside [0, 1].
    """
    L = np.asarray(L, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ ** 3
    m = m_ ** 3
    s = s_ ** 3

    r     =  4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g     = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_out = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    return np.stack([r, g, b_out], axis=-1)
