"""3D point cloud viewer and color space grid builders."""

from __future__ import annotations

import numpy as np

from .spaces import (
    OKLAB_A_MAX,
    OKLAB_B_MAX,
    OKLCH_C_MAX,
    hsv_to_srgb,
    in_srgb_gamut,
    linear_srgb_to_srgb,
    oklab_to_linear_srgb,
    to_srgb_uint8,
)

_AXIS_LENGTH = 0.65
_CAM_DISTANCE = 3.0
_BG_COLOR = (15, 15, 15)
_AXIS_COLORS = [(220, 80, 80), (80, 220, 80), (80, 120, 220)]  # X, Y, Z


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
      Oklch: x = C·cos(h),  y = C·sin(h),  z = L − 0.5   (same as Oklab)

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


def run_point_cloud_viewer(
    positions: np.ndarray,
    colors: np.ndarray,
    *,
    title: str = "Color Space Viewer",
    point_size: int = 3,
    axis_labels: tuple[str, str, str] = ("x", "y", "z"),
    window_size: tuple[int, int] = (900, 700),
) -> None:
    """Run an interactive 3D point cloud viewer.

    Controls:
        Left-drag      Orbit
        Scroll wheel   Zoom
        W / S          Orbit up / down
        A / D          Orbit left / right
        Q / Escape     Quit

    Args:
        positions: (N, 3) float array of 3D point positions.
        colors: (N, 3) uint8 sRGB display colors.
        title: Window title and HUD label.
        point_size: Radius of each rendered point in pixels.
        axis_labels: (x, y, z) labels shown at each axis tip.
        window_size: (width, height) in pixels.
    """
    import pygame  # imported here to keep pygame an optional dependency

    pygame.init()
    screen = pygame.display.set_mode(window_size)
    pygame.display.set_caption(title)
    font = pygame.font.SysFont("monospace", 14)
    clock = pygame.time.Clock()

    W, H = window_size
    cx, cy = W // 2, H // 2

    azimuth = np.pi / 6      # initial horizontal angle
    elevation = np.pi / 8    # initial vertical angle
    zoom = min(W, H) * 1.5

    mouse_down = False
    last_mouse = (0, 0)

    # Axis geometry: row 0 = origin, rows 1-3 = axis tips
    axis_pts = np.array([
        [0.0, 0.0, 0.0],
        [_AXIS_LENGTH, 0.0, 0.0],
        [0.0, _AXIS_LENGTH, 0.0],
        [0.0, 0.0, _AXIS_LENGTH],
    ])

    def project(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rotate pts and project to screen space. Returns (x, y, z_depth)."""
        ca, sa = np.cos(azimuth), np.sin(azimuth)
        ce, se = np.cos(elevation), np.sin(elevation)
        Ry = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]])
        rot = pts @ (Rx @ Ry).T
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
            elif event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE):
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
                azimuth -= dx * 0.005
                elevation = float(np.clip(
                    elevation + dy * 0.005, -np.pi / 2 + 0.01, np.pi / 2 - 0.01
                ))
                last_mouse = event.pos

        speed = 1.2 * dt
        keys = pygame.key.get_pressed()
        if keys[pygame.K_a]: azimuth += speed
        if keys[pygame.K_d]: azimuth -= speed
        if keys[pygame.K_w]:
            elevation = float(np.clip(elevation + speed, -np.pi / 2 + 0.01, np.pi / 2 - 0.01))
        if keys[pygame.K_s]:
            elevation = float(np.clip(elevation - speed, -np.pi / 2 + 0.01, np.pi / 2 - 0.01))

        screen.fill(_BG_COLOR)

        # Draw axes
        ax, ay, _ = project(axis_pts)
        ox, oy = int(ax[0]), int(ay[0])
        for i, (label, color) in enumerate(zip(axis_labels, _AXIS_COLORS)):
            ex, ey = int(ax[i + 1]), int(ay[i + 1])
            pygame.draw.line(screen, color, (ox, oy), (ex, ey), 2)
            screen.blit(font.render(label, True, color), (ex + 4, ey - 7))

        # Draw points (back to front — painter's algorithm)
        px, py, pz = project(positions)
        order = np.argsort(-pz)
        xs = np.round(px[order]).astype(np.int32).tolist()
        ys = np.round(py[order]).astype(np.int32).tolist()
        cs = colors[order].tolist()
        for i in range(len(order)):
            if 0 <= xs[i] < W and 0 <= ys[i] < H:
                pygame.draw.circle(screen, cs[i], (xs[i], ys[i]), point_size)

        # HUD
        screen.blit(
            font.render(
                f"{title}  |  {len(positions)} pts  "
                f"|  drag/WASD: orbit  |  scroll: zoom  |  Q: quit",
                True, (140, 140, 140),
            ),
            (10, 10),
        )

        pygame.display.flip()

    pygame.quit()
