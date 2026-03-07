"""
RGB array renderer for waterway environments.

This module provides a lightweight, dependency-minimal renderer intended for:
- Gymnasium `render_mode="rgb_array"`
- Generating GIFs for documentation (README)
- Offline visualization/debugging

The style is intentionally simple (top-down 2D) and works with `waterway-v0`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Camera:
    """Camera parameters for world→screen transform."""

    center_x: float
    center_y: float
    pixels_per_meter: float


def render_rgb_array(
    env: Any,
    width: int,
    height: int,
    *,
    view_radius_m: float = 1500.0,
    show_trajectory: bool = True,
    max_targets: int = 20,
) -> np.ndarray:
    """
    Render the environment state as an RGB numpy array.

    Notes:
    - World coordinates are expected to be local meters (X=North, Y=East).
    - Camera follows ego ship.
    """
    unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env

    ego_x, ego_y, ego_heading_rad = _get_ego_pose(unwrapped)
    camera = Camera(
        center_x=ego_x,
        center_y=ego_y,
        pixels_per_meter=min(width, height) / (2.0 * max(view_radius_m, 1.0)),
    )

    img = Image.new("RGB", (width, height), (10, 14, 20))  # deep water background
    draw = ImageDraw.Draw(img, "RGBA")

    _draw_boundary(draw, unwrapped, camera, width, height)
    _draw_route(draw, unwrapped, camera, width, height)

    if show_trajectory:
        _draw_trajectory(draw, unwrapped, camera, width, height)

    _draw_targets(draw, unwrapped, camera, width, height, max_targets=max_targets)
    _draw_ego(draw, ego_x, ego_y, ego_heading_rad, camera, width, height)
    _draw_hud(draw, unwrapped, width, height)

    return np.asarray(img, dtype=np.uint8)


def _world_to_screen(
    x: float, y: float, camera: Camera, width: int, height: int
) -> tuple[float, float]:
    # Screen convention: +x right, +y down.
    # World convention: X=North, Y=East. Map world Y→screen X, world X→screen -Y.
    dx = x - camera.center_x
    dy = y - camera.center_y
    px = width / 2.0 + dy * camera.pixels_per_meter
    py = height / 2.0 - dx * camera.pixels_per_meter
    return px, py


def _poly_world_to_screen(
    points: np.ndarray, camera: Camera, width: int, height: int
) -> list[tuple[float, float]]:
    return [
        _world_to_screen(float(p[0]), float(p[1]), camera, width, height)
        for p in points
    ]


def _get_ego_pose(unwrapped: Any) -> tuple[float, float, float]:
    if getattr(unwrapped, "_ego_state", None) is None:
        return 0.0, 0.0, 0.0
    ego_state = unwrapped._ego_state
    x = float(ego_state.position.x)
    y = float(ego_state.position.y)
    heading_deg = float(ego_state.heading)
    heading_rad = float(np.radians(heading_deg))
    return x, y, heading_rad


def _draw_boundary(draw: ImageDraw.ImageDraw, unwrapped: Any, camera: Camera, width: int, height: int) -> None:
    waterway_map = getattr(unwrapped, "_waterway_map", None)
    if waterway_map is None:
        return
    boundary = waterway_map.get_boundary_points()
    if boundary is None or len(boundary) < 3:
        return
    pts = _poly_world_to_screen(boundary, camera, width, height)
    # Fill + outline
    draw.polygon(pts, fill=(20, 35, 55, 220), outline=(120, 170, 220, 255))


def _draw_route(draw: ImageDraw.ImageDraw, unwrapped: Any, camera: Camera, width: int, height: int) -> None:
    route = getattr(unwrapped, "_route", None)
    if route is None or not getattr(route, "waypoints", None):
        return
    pts_world = np.array([[wp.position.x, wp.position.y] for wp in route.waypoints], dtype=float)
    pts = _poly_world_to_screen(pts_world, camera, width, height)
    if len(pts) >= 2:
        draw.line(pts, fill=(255, 230, 140, 220), width=2)
        # Draw goal marker
        gx, gy = pts[-1]
        r = 6
        draw.ellipse((gx - r, gy - r, gx + r, gy + r), outline=(255, 230, 140, 255), width=2)


def _draw_trajectory(draw: ImageDraw.ImageDraw, unwrapped: Any, camera: Camera, width: int, height: int) -> None:
    traj = getattr(unwrapped, "_trajectory", None)
    if not traj:
        return
    pts_world = np.array(traj[-200:], dtype=float)
    if pts_world.ndim != 2 or pts_world.shape[0] < 2:
        return
    pts = _poly_world_to_screen(pts_world, camera, width, height)
    draw.line(pts, fill=(0, 255, 180, 110), width=2)


def _draw_ego(draw: ImageDraw.ImageDraw, x: float, y: float, heading_rad: float, camera: Camera, width: int, height: int) -> None:
    cx, cy = _world_to_screen(x, y, camera, width, height)
    # Ship triangle in screen coords (pointing along heading).
    # Heading is in world frame; convert to screen angle.
    # World heading: 0 rad points East? In codebase, heading convention is 0=North for env state,
    # but we converted from degrees assuming 0=North, clockwise. Convert to math rad with 0=East CCW:
    # We want a forward vector in world (North/East):
    forward_world = np.array([np.cos(np.pi / 2 - heading_rad), np.sin(np.pi / 2 - heading_rad)])
    # Convert forward vector to screen
    fx = forward_world[1]
    fy = -forward_world[0]
    f = np.array([fx, fy], dtype=float)
    f_norm = np.linalg.norm(f)
    if f_norm < 1e-6:
        f = np.array([1.0, 0.0])
    else:
        f /= f_norm
    r = np.array([-f[1], f[0]])

    size = 18.0
    p1 = (cx + f[0] * size, cy + f[1] * size)
    p2 = (cx - f[0] * size * 0.6 + r[0] * size * 0.6, cy - f[1] * size * 0.6 + r[1] * size * 0.6)
    p3 = (cx - f[0] * size * 0.6 - r[0] * size * 0.6, cy - f[1] * size * 0.6 - r[1] * size * 0.6)
    draw.polygon([p1, p2, p3], fill=(0, 255, 140, 255), outline=(0, 0, 0, 220))
    draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=(0, 0, 0, 255))


def _draw_targets(
    draw: ImageDraw.ImageDraw,
    unwrapped: Any,
    camera: Camera,
    width: int,
    height: int,
    *,
    max_targets: int,
) -> None:
    targets = getattr(unwrapped, "_targets", None)
    if not targets:
        return
    for target in targets[:max_targets]:
        tx = float(target.position.x)
        ty = float(target.position.y)
        vx = float(target.velocity.vx)
        vy = float(target.velocity.vy)
        cx, cy = _world_to_screen(tx, ty, camera, width, height)
        speed = float(np.hypot(vx, vy))

        # Body
        r = 10
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 95, 95, 235), outline=(20, 20, 20, 220))
        # Velocity vector
        if speed > 0.2:
            scale = min(40.0, speed * 6.0)
            # Convert world vel to screen
            svx = vy
            svy = -vx
            vnorm = np.hypot(svx, svy)
            if vnorm > 1e-6:
                svx /= vnorm
                svy /= vnorm
                draw.line(
                    (cx, cy, cx + svx * scale, cy + svy * scale),
                    fill=(255, 190, 190, 200),
                    width=2,
                )


def _draw_hud(draw: ImageDraw.ImageDraw, unwrapped: Any, width: int, height: int) -> None:
    step = int(getattr(unwrapped, "_current_step", 0))
    time_s = float(getattr(unwrapped, "_current_time", 0.0))
    n_targets = len(getattr(unwrapped, "_targets", []) or [])
    speed = 0.0
    if getattr(unwrapped, "_ego_state", None) is not None:
        speed = float(unwrapped._ego_state.speed)

    lines = [
        f"waterway-v0  step={step}  t={time_s:.1f}s",
        f"ego speed={speed:.1f} m/s   targets={n_targets}",
    ]
    font = _get_font()
    pad = 8
    y = pad
    for line in lines:
        draw.text((pad, y), line, fill=(240, 245, 255, 255), font=font)
        y += 16


_FONT_CACHE: ImageFont.ImageFont | None = None


def _get_font() -> ImageFont.ImageFont:
    global _FONT_CACHE
    if _FONT_CACHE is not None:
        return _FONT_CACHE
    try:
        _FONT_CACHE = ImageFont.truetype("DejaVuSans.ttf", 13)
    except Exception:
        _FONT_CACHE = ImageFont.load_default()
    return _FONT_CACHE
