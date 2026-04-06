"""3D point cloud viewer and color space grid/sample builders."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .spaces import (
    OKLAB_A_MAX,
    OKLAB_B_MAX,
    OKLCH_C_MAX,
    hsv_to_srgb,
    in_srgb_gamut,
    linear_srgb_to_oklab,
    linear_srgb_to_srgb,
    oklab_to_linear_srgb,
    srgb_to_hsv,
    srgb_to_linear_srgb,
    to_srgb_uint8,
)

# Supported color spaces, in canonical order.
SPACES: list[str] = ["srgb", "linear-srgb", "hsv", "oklab", "oklch"]

# Axis labels for the 3D viewer per color space.
# HSV uses cylindrical layout: x = S·cos(H), y = S·sin(H), z = V.
# Oklch projects to (a, b, L) identically to Oklab.
AXIS_LABELS: dict[str, tuple[str, str, str]] = {
    "srgb":        ("R", "G", "B"),
    "linear-srgb": ("R", "G", "B"),
    "hsv":         ("S cos H", "S sin H", "V"),
    "oklab":       ("a", "b", "L"),
    "oklch":       ("a", "b", "L"),
}

_AXIS_LENGTH = 0.65
_CAM_DISTANCE = 3.0
_BG_COLOR = (15, 15, 15)
_AXIS_COLORS = [(220, 80, 80), (80, 220, 80), (80, 120, 220)]  # X, Y, Z


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------

def _Ry(angle: float) -> np.ndarray:
    """Rotation matrix around the world Y axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_around(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix for `angle` radians around `axis` (Rodrigues' formula)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    t = 1.0 - c
    x, y, z = axis
    return np.array([
        [t*x*x + c,   t*x*y - s*z, t*x*z + s*y],
        [t*x*y + s*z, t*y*y + c,   t*y*z - s*x],
        [t*x*z - s*y, t*y*z + s*x, t*z*z + c  ],
    ])


# ---------------------------------------------------------------------------
# Point generators
# ---------------------------------------------------------------------------

def build_color_space_points(
    space: str,
    resolution: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a regular 3D grid of points in a color space.

    Positions are centered near the origin at scale ~[-0.5, 0.5] per axis.
    Out-of-gamut points (Oklab, Oklch) are excluded.

    For HSV and Oklch, positions are expressed in Cartesian coordinates
    derived from the cylindrical parameterization:
      HSV:   x = S·cos(H),  y = S·sin(H),  z = V − 0.5
      Oklch: x = C·cos(h),  y = C·sin(h),  z = L − 0.5   (same layout as Oklab)

    Args:
        space: One of "srgb", "linear-srgb", "hsv", "oklab", "oklch".
        resolution: Steps per axis; total candidate points = resolution³.

    Returns:
        positions: (N, 3) float array of 3D display coordinates.
        colors: (N, 3) uint8 sRGB display colors.
    """
    match space:
        case "srgb":
            v = np.linspace(0.0, 1.0, resolution)
            R, G, B = np.meshgrid(v, v, v, indexing="ij")
            rgb = np.stack([R.ravel(), G.ravel(), B.ravel()], axis=-1)
            return rgb - 0.5, to_srgb_uint8(rgb)

        case "linear-srgb":
            v = np.linspace(0.0, 1.0, resolution)
            R, G, B = np.meshgrid(v, v, v, indexing="ij")
            rgb_lin = np.stack([R.ravel(), G.ravel(), B.ravel()], axis=-1)
            return rgb_lin - 0.5, to_srgb_uint8(linear_srgb_to_srgb(rgb_lin))

        case "hsv":
            h = np.linspace(0.0, 2.0 * np.pi, resolution, endpoint=False)
            s = np.linspace(0.0, 1.0, resolution)
            v = np.linspace(0.0, 1.0, resolution)
            H, S, V = np.meshgrid(h, s, v, indexing="ij")
            H, S, V = H.ravel(), S.ravel(), V.ravel()
            positions = np.stack([S * np.cos(H), S * np.sin(H), V - 0.5], axis=-1)
            return positions, to_srgb_uint8(hsv_to_srgb(np.degrees(H), S, V))

        case "oklab":
            l = np.linspace(0.0, 1.0, resolution)
            a = np.linspace(-OKLAB_A_MAX, OKLAB_A_MAX, resolution)
            b = np.linspace(-OKLAB_B_MAX, OKLAB_B_MAX, resolution)
            L, A, B = np.meshgrid(l, a, b, indexing="ij")
            L, A, B = L.ravel(), A.ravel(), B.ravel()
            rgb_lin = oklab_to_linear_srgb(L, A, B)
            mask = in_srgb_gamut(rgb_lin)
            return (
                np.stack([A[mask], B[mask], L[mask] - 0.5], axis=-1),
                to_srgb_uint8(linear_srgb_to_srgb(rgb_lin[mask])),
            )

        case "oklch":
            l = np.linspace(0.0, 1.0, resolution)
            c = np.linspace(0.0, OKLCH_C_MAX, resolution)
            h = np.linspace(0.0, 2.0 * np.pi, resolution, endpoint=False)
            L, C, H = np.meshgrid(l, c, h, indexing="ij")
            L, C, H = L.ravel(), C.ravel(), H.ravel()
            A, B = C * np.cos(H), C * np.sin(H)
            rgb_lin = oklab_to_linear_srgb(L, A, B)
            mask = in_srgb_gamut(rgb_lin)
            return (
                np.stack([A[mask], B[mask], L[mask] - 0.5], axis=-1),
                to_srgb_uint8(linear_srgb_to_srgb(rgb_lin[mask])),
            )

        case _:
            raise ValueError(
                f"Unknown color space: {space!r}. "
                "Choose from: srgb, linear-srgb, hsv, oklab, oklch"
            )


def sample_color_space_points(
    space: str,
    n: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample n uniform-random points from a color space for visualization.

    Uses the same cylindrical corrections as sample_colors: S = sqrt(u) for
    HSV, C = C_max·sqrt(u) for Oklch. Out-of-gamut points are rejected.

    Args:
        space: One of "srgb", "linear-srgb", "hsv", "oklab", "oklch".
        n: Number of points to return.
        rng: NumPy random generator; created fresh if not provided.

    Returns:
        positions: (N, 3) float array of 3D display coordinates.
        colors: (N, 3) uint8 sRGB display colors.
    """
    if rng is None:
        rng = np.random.default_rng()

    match space:
        case "srgb":
            rgb = rng.uniform(0.0, 1.0, (n, 3))
            return rgb - 0.5, to_srgb_uint8(rgb)

        case "linear-srgb":
            rgb_lin = rng.uniform(0.0, 1.0, (n, 3))
            return rgb_lin - 0.5, to_srgb_uint8(linear_srgb_to_srgb(rgb_lin))

        case "hsv":
            h = rng.uniform(0.0, 2.0 * np.pi, n)
            s = np.sqrt(rng.uniform(0.0, 1.0, n))
            v = rng.uniform(0.0, 1.0, n)
            return (
                np.stack([s * np.cos(h), s * np.sin(h), v - 0.5], axis=-1),
                to_srgb_uint8(hsv_to_srgb(np.degrees(h), s, v)),
            )

        case "oklab":
            return _rejection_sample_lab_points(n, rng, _sample_lab_oklab)

        case "oklch":
            return _rejection_sample_lab_points(n, rng, _sample_lab_oklch)

        case _:
            raise ValueError(
                f"Unknown color space: {space!r}. "
                "Choose from: srgb, linear-srgb, hsv, oklab, oklch"
            )


# ---------------------------------------------------------------------------
# Shared Oklab rejection-sampling helpers
# ---------------------------------------------------------------------------

def _sample_lab_oklab(rng: np.random.Generator, batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        rng.uniform(0.0, 1.0, batch),
        rng.uniform(-OKLAB_A_MAX, OKLAB_A_MAX, batch),
        rng.uniform(-OKLAB_B_MAX, OKLAB_B_MAX, batch),
    )


def _sample_lab_oklch(rng: np.random.Generator, batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    L = rng.uniform(0.0, 1.0, batch)
    C = OKLCH_C_MAX * np.sqrt(rng.uniform(0.0, 1.0, batch))
    h = rng.uniform(0.0, 2.0 * np.pi, batch)
    return L, C * np.cos(h), C * np.sin(h)


def _rejection_sample_lab_points(
    n: int,
    rng: np.random.Generator,
    sample_lab: Callable[[np.random.Generator, int], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Rejection-sample n in-gamut Oklab-family points, returning positions and colors."""
    pos_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []
    remaining = n
    while remaining > 0:
        batch = max(remaining * 8, 512)
        L, a, b = sample_lab(rng, batch)
        rgb_lin = oklab_to_linear_srgb(L, a, b)
        idx = np.where(in_srgb_gamut(rgb_lin))[0][:remaining]
        pos_chunks.append(np.stack([a[idx], b[idx], L[idx] - 0.5], axis=-1))
        col_chunks.append(to_srgb_uint8(linear_srgb_to_srgb(rgb_lin[idx])))
        remaining -= len(idx)
    return np.concatenate(pos_chunks)[:n], np.concatenate(col_chunks)[:n]


# ---------------------------------------------------------------------------
# Scheme point projector
# ---------------------------------------------------------------------------

def hex_colors_to_space_points(
    hexes: list[str],
    space: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert hex color strings to 3D positions in a color space.

    Positions use the same coordinate convention as build_color_space_points
    so that scheme points can be overlaid directly on the color space cloud.

    Args:
        hexes: List of hex color strings, e.g. ['#ff0000', '#00ff00'].
        space: One of "srgb", "linear-srgb", "hsv", "oklab", "oklch".

    Returns:
        positions: (N, 3) float array of 3D display coordinates.
        colors: (N, 3) uint8 sRGB display colors (the original hex values).
    """
    rgb_uint8 = np.array(
        [np.frombuffer(bytes.fromhex(h.lstrip("#")), dtype=np.uint8) for h in hexes]
    )
    rgb_01 = rgb_uint8.astype(float) / 255.0
    colors = rgb_uint8

    match space:
        case "srgb":
            return rgb_01 - 0.5, colors

        case "linear-srgb":
            return srgb_to_linear_srgb(rgb_01) - 0.5, colors

        case "hsv":
            h_deg, s, v = srgb_to_hsv(rgb_01)
            h_rad = np.radians(h_deg)
            return np.stack([s * np.cos(h_rad), s * np.sin(h_rad), v - 0.5], axis=-1), colors

        case "oklab" | "oklch":
            L, a, b = linear_srgb_to_oklab(srgb_to_linear_srgb(rgb_01))
            return np.stack([a, b, L - 0.5], axis=-1), colors

        case _:
            raise ValueError(
                f"Unknown color space: {space!r}. "
                "Choose from: srgb, linear-srgb, hsv, oklab, oklch"
            )


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------

def run_point_cloud_viewer(
    positions: np.ndarray,
    colors: np.ndarray,
    *,
    title: str = "Color Space Viewer",
    point_size: int = 3,
    axis_labels: tuple[str, str, str] = ("x", "y", "z"),
    window_size: tuple[int, int] = (900, 700),
    overlay_positions: np.ndarray | None = None,
    overlay_colors: np.ndarray | None = None,
    overlay_point_size: int = 8,
) -> None:
    """Run an interactive 3D point cloud viewer.

    Camera orientation is tracked as a 3×3 rotation matrix. Yaw (A/D and
    horizontal drag) rotates around world Y, keeping the horizon stable.
    Pitch (W/S and vertical drag) and roll (Q/E) rotate around the camera's
    current local X and Z axes, so they are always relative to the current
    view and free of gimbal lock.

    When overlay_positions is provided, overlay points are drawn on top of the
    main cloud at overlay_point_size with a black-then-white outline ring.

    Controls:
        Left-drag      Yaw + pitch
        Scroll wheel   Zoom
        A / D          Yaw left / right
        W / S          Pitch up / down
        Q / E          Roll left / right
        Escape         Quit

    Args:
        positions: (N, 3) float array of 3D point positions.
        colors: (N, 3) uint8 sRGB display colors.
        title: Window title and HUD label.
        point_size: Radius of each rendered point in pixels.
        axis_labels: (x, y, z) labels shown at each axis tip.
        window_size: (width, height) in pixels.
        overlay_positions: (M, 3) float array of overlay point positions.
        overlay_colors: (M, 3) uint8 sRGB colors for overlay points.
        overlay_point_size: Radius of each overlay point in pixels.
    """
    import pygame  # imported here to keep pygame an optional dependency

    pygame.init()
    screen = pygame.display.set_mode(window_size)
    pygame.display.set_caption(title)
    font = pygame.font.SysFont("monospace", 14)
    clock = pygame.time.Clock()

    W, H = window_size
    cx, cy = W // 2, H // 2

    has_overlay = overlay_positions is not None and overlay_colors is not None

    # Rotation matrix: rows are camera right, up, forward in world space.
    # Initialised to match the old azimuth=π/6, elevation=π/8 starting view.
    R: np.ndarray = _rot_around([1.0, 0.0, 0.0], np.pi / 8) @ _Ry(np.pi / 6)
    zoom = min(W, H) * 1.5

    mouse_down = False
    last_mouse = (0, 0)

    # Axis geometry: row 0 = origin, rows 1–3 = axis tips
    axis_pts = np.array([
        [0.0, 0.0, 0.0],
        [_AXIS_LENGTH, 0.0, 0.0],
        [0.0, _AXIS_LENGTH, 0.0],
        [0.0, 0.0, _AXIS_LENGTH],
    ])

    def project(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rot = pts @ R.T
        z_depth = rot[:, 2] + _CAM_DISTANCE
        x_screen = rot[:, 0] / z_depth * zoom + cx
        y_screen = -rot[:, 1] / z_depth * zoom + cy
        return x_screen, y_screen, z_depth

    running = True
    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    mouse_down, last_mouse = True, event.pos
                elif event.button == 4:
                    zoom *= 1.1
                elif event.button == 5:
                    zoom /= 1.1
            elif event.type == pygame.MOUSEWHEEL:
                zoom *= 1.1 ** event.y
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                mouse_down = False
            elif event.type == pygame.MOUSEMOTION and mouse_down:
                dx = event.pos[0] - last_mouse[0]
                dy = event.pos[1] - last_mouse[1]
                R = _Ry(-dx * 0.005) @ R                            # yaw around world Y
                R = _rot_around([1.0, 0.0, 0.0], dy * 0.005) @ R   # pitch around camera X
                last_mouse = event.pos

        speed = 1.2 * dt
        keys = pygame.key.get_pressed()
        if keys[pygame.K_a]: R = _Ry(speed) @ R
        if keys[pygame.K_d]: R = _Ry(-speed) @ R
        if keys[pygame.K_w]: R = _rot_around([1.0, 0.0, 0.0], -speed) @ R
        if keys[pygame.K_s]: R = _rot_around([1.0, 0.0, 0.0],  speed) @ R
        if keys[pygame.K_q]: R = _rot_around([0.0, 0.0, 1.0], -speed) @ R
        if keys[pygame.K_e]: R = _rot_around([0.0, 0.0, 1.0],  speed) @ R

        screen.fill(_BG_COLOR)

        # Axes
        ax, ay, _ = project(axis_pts)
        ox, oy = int(ax[0]), int(ay[0])
        for i, (label, color) in enumerate(zip(axis_labels, _AXIS_COLORS)):
            ex, ey = int(ax[i + 1]), int(ay[i + 1])
            pygame.draw.line(screen, color, (ox, oy), (ex, ey), 2)
            screen.blit(font.render(label, True, color), (ex + 4, ey - 7))

        # Background points (back to front — painter's algorithm)
        px, py, pz = project(positions)
        order = np.argsort(-pz)
        xs = np.round(px[order]).astype(np.int32).tolist()
        ys = np.round(py[order]).astype(np.int32).tolist()
        cs = colors[order].tolist()
        for i in range(len(order)):
            if 0 <= xs[i] < W and 0 <= ys[i] < H:
                pygame.draw.circle(screen, cs[i], (xs[i], ys[i]), point_size)

        # Overlay points — always drawn on top, with a black+white outline ring.
        if has_overlay:
            opx, opy, opz = project(overlay_positions)
            oorder = np.argsort(-opz)
            oxs = np.round(opx[oorder]).astype(np.int32).tolist()
            oys = np.round(opy[oorder]).astype(np.int32).tolist()
            ocs = overlay_colors[oorder].tolist()
            for i in range(len(oorder)):
                if 0 <= oxs[i] < W and 0 <= oys[i] < H:
                    pygame.draw.circle(screen, (0, 0, 0),       (oxs[i], oys[i]), overlay_point_size + 3)
                    pygame.draw.circle(screen, (255, 255, 255), (oxs[i], oys[i]), overlay_point_size + 1)
                    pygame.draw.circle(screen, ocs[i],          (oxs[i], oys[i]), overlay_point_size)

        # HUD
        screen.blit(
            font.render(
                f"{title}  |  {len(positions)} pts  "
                f"|  drag/WASD: orbit  |  Q/E: roll  |  scroll: zoom  |  Esc: quit",
                True, (140, 140, 140),
            ),
            (10, 10),
        )

        pygame.display.flip()

    pygame.quit()
