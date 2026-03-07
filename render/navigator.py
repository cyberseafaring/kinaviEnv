"""Enhanced bird's-eye navigation HUD renderer.

Produces a dark-themed, HUD-style visualization inspired by autonomous
driving displays. Camera follows the ego ship.

Usage:
    from waterway_env.render.navigator import render_navigation_view
    frame = render_navigation_view(env, width=960, height=720)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .rgb_array import Camera, _world_to_screen, _poly_world_to_screen

# ──────────────────────────────────────────────────────────────────
# Colour palette (RGBA)
# ──────────────────────────────────────────────────────────────────
_BG = (8, 12, 21)
_WATER = (15, 25, 45, 200)
_BOUNDARY_FILL = (18, 30, 52, 210)
_BOUNDARY_EDGE = (60, 140, 210, 255)
_ROUTE_LINE = (255, 210, 80, 200)
_ROUTE_WP = (255, 230, 120, 255)
_TRAIL = (0, 255, 160, 100)
_EGO_FILL = (0, 230, 120, 255)
_EGO_OUTLINE = (0, 0, 0, 200)
_SAFETY_CIRCLE = (0, 200, 100, 50)
_TARGET_SAFE = (160, 175, 190, 220)
_TARGET_WARN = (255, 180, 50, 235)
_TARGET_DANGER = (255, 60, 60, 245)
_CPA_LINE = (255, 80, 80, 140)
_HUD_BG = (0, 0, 0, 150)
_HUD_TEXT = (230, 240, 255, 255)
_HUD_ACCENT = (0, 220, 130, 255)
_HUD_WARN = (255, 180, 50, 255)
_HUD_DANGER = (255, 70, 70, 255)
_COMPASS_RING = (80, 100, 130, 180)
_COMPASS_N = (255, 80, 80, 255)
_COMPASS_TEXT = (200, 210, 225, 230)
_SCALE_BAR = (150, 165, 180, 200)


def render_navigation_view(
    env: Any,
    width: int = 960,
    height: int = 720,
    *,
    view_radius_m: float = 2000.0,
    show_trajectory: bool = True,
    show_cpa_lines: bool = True,
    show_hud: bool = True,
    show_compass: bool = True,
    show_scale_bar: bool = True,
    danger_cpa_m: float = 200.0,
    warning_cpa_m: float = 500.0,
) -> np.ndarray:
    """Render the environment as an enhanced navigation HUD.

    Args:
        env: Gymnasium environment (or its unwrapped core).
        width, height: Image dimensions in pixels.
        view_radius_m: Camera radius in metres.
        show_trajectory: Draw ego trail.
        show_cpa_lines: Draw CPA intercept indicators.
        show_hud: Draw info panel.
        show_compass: Draw compass rose.
        show_scale_bar: Draw distance scale bar.
        danger_cpa_m: CPA threshold for red colouring.
        warning_cpa_m: CPA threshold for orange colouring.

    Returns:
        RGB numpy array of shape (height, width, 3).
    """
    unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env

    ego_x, ego_y, heading_deg = _get_ego(unwrapped)
    ppm = min(width, height) / (2.0 * max(view_radius_m, 1.0))
    camera = Camera(center_x=ego_x, center_y=ego_y, pixels_per_meter=ppm)

    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img, "RGBA")

    _draw_boundary(draw, unwrapped, camera, width, height)
    _draw_route(draw, unwrapped, camera, width, height)

    if show_trajectory:
        _draw_trail(draw, unwrapped, camera, width, height)

    # Targets (collect CPA info for HUD)
    cpa_list = _draw_targets(
        draw, unwrapped, camera, width, height,
        danger_cpa_m=danger_cpa_m,
        warning_cpa_m=warning_cpa_m,
        show_cpa_lines=show_cpa_lines,
    )

    _draw_ego(draw, ego_x, ego_y, heading_deg, camera, width, height)

    if show_compass:
        _draw_compass(draw, heading_deg, width, height)

    if show_scale_bar:
        _draw_scale_bar(draw, camera, width, height)

    if show_hud:
        _draw_hud(draw, unwrapped, cpa_list, width, height)

    return np.asarray(img, dtype=np.uint8)


# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────

def _get_ego(uw: Any) -> tuple[float, float, float]:
    ego = getattr(uw, "_ego_state", None)
    if ego is None:
        return 0.0, 0.0, 0.0
    return float(ego.position.x), float(ego.position.y), float(ego.heading)


def _font(size: int = 13) -> ImageFont.ImageFont:
    """Get a cached font at the given size."""
    key = f"_nav_font_{size}"
    cache = _font.__dict__
    if key in cache:
        return cache[key]
    try:
        f = ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        try:
            f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
        except Exception:
            f = ImageFont.load_default()
    cache[key] = f
    return f


# ──────────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────────

def _draw_boundary(draw: ImageDraw.ImageDraw, uw: Any, cam: Camera, w: int, h: int) -> None:
    wm = getattr(uw, "_waterway_map", None)
    if wm is None:
        return
    boundary = wm.get_boundary_points()
    if boundary is None or len(boundary) < 3:
        return
    pts = _poly_world_to_screen(boundary, cam, w, h)

    # Filled area
    draw.polygon(pts, fill=_BOUNDARY_FILL)
    # Glow outline (draw twice for thickness)
    draw.line(pts + [pts[0]], fill=(40, 110, 180, 100), width=5)
    draw.line(pts + [pts[0]], fill=_BOUNDARY_EDGE, width=2)


def _draw_route(draw: ImageDraw.ImageDraw, uw: Any, cam: Camera, w: int, h: int) -> None:
    route = getattr(uw, "_route", None)
    if route is None or not getattr(route, "waypoints", None):
        return
    pts_world = np.array(
        [[wp.position.x, wp.position.y] for wp in route.waypoints], dtype=float
    )
    pts = _poly_world_to_screen(pts_world, cam, w, h)

    if len(pts) >= 2:
        # Dashed look via multiple short segments
        draw.line(pts, fill=_ROUTE_LINE, width=2)

    # Waypoint markers
    for i, (px, py) in enumerate(pts):
        r = 4 if i < len(pts) - 1 else 7
        color = _ROUTE_WP if i < len(pts) - 1 else (100, 255, 100, 255)
        draw.ellipse((px - r, py - r, px + r, py + r), outline=color, width=2)
        if i == len(pts) - 1:
            # Goal star
            _draw_star(draw, px, py, r + 2, color)


def _draw_star(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, color: tuple) -> None:
    """Draw a small 4-point star."""
    pts = []
    for i in range(8):
        a = math.pi / 4 * i - math.pi / 2
        d = r if i % 2 == 0 else r * 0.4
        pts.append((cx + d * math.cos(a), cy + d * math.sin(a)))
    draw.polygon(pts, fill=color)


def _draw_trail(draw: ImageDraw.ImageDraw, uw: Any, cam: Camera, w: int, h: int) -> None:
    traj = getattr(uw, "_trajectory", None)
    if not traj:
        return
    pts_world = np.array(traj[-300:], dtype=float)
    if pts_world.ndim != 2 or pts_world.shape[0] < 2:
        return
    pts = _poly_world_to_screen(pts_world, cam, w, h)

    # Fade effect: draw segments with decreasing alpha
    n = len(pts)
    for i in range(n - 1):
        alpha = int(40 + 120 * (i / n))
        draw.line([pts[i], pts[i + 1]], fill=(0, 255, 160, alpha), width=2)


def _draw_ego(
    draw: ImageDraw.ImageDraw,
    x: float, y: float, heading_deg: float,
    cam: Camera, w: int, h: int,
) -> None:
    cx, cy = _world_to_screen(x, y, cam, w, h)

    # Safety circle
    sr = 50 * cam.pixels_per_meter  # 50m safety radius in pixels
    if sr > 3:
        draw.ellipse(
            (cx - sr, cy - sr, cx + sr, cy + sr),
            outline=_SAFETY_CIRCLE,
            width=1,
        )

    # Ship body - triangle pointing in heading direction
    heading_rad = math.radians(heading_deg)
    # Convert nautical heading (0=North CW) to screen
    # World: x=East, y=North. Screen: +px=right, +py=down.
    # Forward in world = (sin(heading), cos(heading))
    # Screen: forward_x = cos(heading) * ppm maps world_y,
    #         forward_y = -sin(heading) * ppm maps world_x (inverted)
    fx = math.sin(heading_rad)
    fy = math.cos(heading_rad)
    # Convert world forward to screen forward
    sfx = fy * cam.pixels_per_meter  # world_y maps to... actually use the _world_to_screen diff
    # Simpler: compute offset in world, then project
    size_m = 25.0  # Ship display size in meters
    # Bow (front)
    bx, by = _world_to_screen(
        x + fx * size_m, y + fy * size_m, cam, w, h
    )
    # Port stern
    rx, ry = -fy, fx  # right perpendicular in world
    px1, py1 = _world_to_screen(
        x - fx * size_m * 0.5 + rx * size_m * 0.4,
        y - fy * size_m * 0.5 + ry * size_m * 0.4,
        cam, w, h,
    )
    # Starboard stern
    px2, py2 = _world_to_screen(
        x - fx * size_m * 0.5 - rx * size_m * 0.4,
        y - fy * size_m * 0.5 - ry * size_m * 0.4,
        cam, w, h,
    )

    draw.polygon([(bx, by), (px1, py1), (px2, py2)], fill=_EGO_FILL, outline=_EGO_OUTLINE)

    # Centre dot
    draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=(0, 0, 0, 255))

    # Heading line extending forward
    hx, hy = _world_to_screen(
        x + fx * size_m * 2.0, y + fy * size_m * 2.0, cam, w, h
    )
    draw.line([(cx, cy), (hx, hy)], fill=(0, 255, 160, 140), width=1)


def _draw_targets(
    draw: ImageDraw.ImageDraw,
    uw: Any,
    cam: Camera,
    w: int,
    h: int,
    *,
    danger_cpa_m: float,
    warning_cpa_m: float,
    show_cpa_lines: bool,
) -> list[dict]:
    """Draw target ships and return CPA info list for HUD."""
    targets = getattr(uw, "_targets", None) or []
    snapshot = getattr(uw, "_state_snapshot", None)
    ego = getattr(uw, "_ego_state", None)

    cpa_infos = snapshot.cpa_infos if snapshot else []
    cpa_map = {}
    for info in cpa_infos:
        cpa_map[info.target_mmsi] = info

    results = []

    for target in targets[:20]:
        tx = float(target.position.x)
        ty = float(target.position.y)
        tcx, tcy = _world_to_screen(tx, ty, cam, w, h)

        # Get CPA info
        cpa_info = cpa_map.get(target.mmsi)
        cpa_val = cpa_info.cpa if cpa_info else 9999.0
        tcpa_val = cpa_info.tcpa if cpa_info else 9999.0

        # Choose colour based on CPA
        if cpa_val < danger_cpa_m and tcpa_val > 0:
            color = _TARGET_DANGER
            ring_color = (255, 60, 60, 120)
        elif cpa_val < warning_cpa_m and tcpa_val > 0:
            color = _TARGET_WARN
            ring_color = (255, 180, 50, 80)
        else:
            color = _TARGET_SAFE
            ring_color = None

        # Body circle
        r = 8
        draw.ellipse(
            (tcx - r, tcy - r, tcx + r, tcy + r),
            fill=color,
            outline=(20, 20, 20, 200),
        )

        # Danger ring
        if ring_color:
            rr = 14
            draw.ellipse(
                (tcx - rr, tcy - rr, tcx + rr, tcy + rr),
                outline=ring_color,
                width=2,
            )

        # Velocity vector
        vx = float(target.velocity.vx)
        vy = float(target.velocity.vy)
        speed = math.hypot(vx, vy)
        if speed > 0.2:
            scale = min(60.0, speed * 8.0)
            vx_n, vy_n = vx / speed, vy / speed
            # World to screen direction
            end_x, end_y = _world_to_screen(
                tx + vx_n * scale / cam.pixels_per_meter * 3,
                ty + vy_n * scale / cam.pixels_per_meter * 3,
                cam, w, h,
            )
            draw.line(
                [(tcx, tcy), (end_x, end_y)],
                fill=color[:3] + (160,),
                width=2,
            )

        # CPA intercept line
        if show_cpa_lines and ego and cpa_info and cpa_val < warning_cpa_m and tcpa_val > 0:
            ego_cx, ego_cy = _world_to_screen(
                ego.position.x, ego.position.y, cam, w, h
            )
            draw.line(
                [(ego_cx, ego_cy), (tcx, tcy)],
                fill=_CPA_LINE,
                width=1,
            )

        # Distance label
        if ego:
            dist = math.hypot(tx - ego.position.x, ty - ego.position.y)
            label = f"{dist:.0f}m"
            draw.text((tcx + r + 3, tcy - 6), label, fill=color, font=_font(10))

        results.append({
            "mmsi": target.mmsi,
            "cpa": cpa_val,
            "tcpa": tcpa_val,
            "distance": math.hypot(tx - ego.position.x, ty - ego.position.y) if ego else 0,
        })

    return results


def _draw_compass(draw: ImageDraw.ImageDraw, heading_deg: float, w: int, h: int) -> None:
    """Draw compass rose in top-right corner."""
    cx = w - 55
    cy = 55
    r_outer = 35
    r_inner = 25

    # Outer ring
    draw.ellipse(
        (cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer),
        outline=_COMPASS_RING,
        width=2,
    )

    # Cardinal direction ticks
    h_rad = math.radians(heading_deg)
    directions = [("N", 0), ("E", 90), ("S", 180), ("W", 270)]
    for label, angle in directions:
        # Angle relative to heading (screen-up = current heading)
        rel = math.radians(angle - heading_deg)
        tx = cx + r_inner * math.sin(rel)
        ty = cy - r_inner * math.cos(rel)

        color = _COMPASS_N if label == "N" else _COMPASS_TEXT
        f = _font(11)
        bbox = draw.textbbox((0, 0), label, font=f)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((tx - tw / 2, ty - th / 2), label, fill=color, font=f)

    # Heading readout
    heading_str = f"{heading_deg:.0f}\u00b0"
    f = _font(12)
    bbox = draw.textbbox((0, 0), heading_str, font=f)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw / 2, cy + r_outer + 4), heading_str, fill=_HUD_TEXT, font=f)


def _draw_scale_bar(draw: ImageDraw.ImageDraw, cam: Camera, w: int, h: int) -> None:
    """Draw a distance scale bar at bottom-right."""
    # Choose a round distance that fits ~100-200 px
    target_px = 120
    metres = target_px / cam.pixels_per_meter

    # Round to nice number
    nice = [50, 100, 200, 500, 1000, 2000, 5000]
    dist_m = min(nice, key=lambda n: abs(n - metres))
    bar_px = dist_m * cam.pixels_per_meter

    x0 = w - 30 - bar_px
    y0 = h - 25
    x1 = w - 30
    y1 = y0

    draw.line([(x0, y0), (x1, y1)], fill=_SCALE_BAR, width=2)
    draw.line([(x0, y0 - 4), (x0, y0 + 4)], fill=_SCALE_BAR, width=1)
    draw.line([(x1, y1 - 4), (x1, y1 + 4)], fill=_SCALE_BAR, width=1)

    label = f"{dist_m}m" if dist_m < 1000 else f"{dist_m / 1000:.0f}km"
    f = _font(10)
    bbox = draw.textbbox((0, 0), label, font=f)
    tw = bbox[2] - bbox[0]
    draw.text(((x0 + x1) / 2 - tw / 2, y1 + 4), label, fill=_SCALE_BAR, font=f)


def _draw_hud(
    draw: ImageDraw.ImageDraw,
    uw: Any,
    cpa_list: list[dict],
    w: int,
    h: int,
) -> None:
    """Draw heads-up display info panel."""
    ego = getattr(uw, "_ego_state", None)
    step = int(getattr(uw, "_current_step", 0))
    time_s = float(getattr(uw, "_current_time", 0.0))
    n_targets = len(getattr(uw, "_targets", []) or [])
    last_reward = float(getattr(uw, "_last_reward", 0.0))
    total_reward = float(getattr(uw, "_total_reward", 0.0))

    speed = 0.0
    heading = 0.0
    speed_knots = 0.0
    if ego:
        speed = float(ego.speed)
        heading = float(ego.heading)
        speed_knots = speed * 1.94384  # m/s to knots

    # Min CPA
    min_cpa = 9999.0
    min_tcpa = 9999.0
    n_danger = 0
    for c in cpa_list:
        if c["cpa"] < min_cpa:
            min_cpa = c["cpa"]
            min_tcpa = c["tcpa"]
        if c["cpa"] < 200 and c["tcpa"] > 0:
            n_danger += 1

    # Panel background
    panel_w = 220
    panel_h = 200
    px, py = 12, 12
    draw.rounded_rectangle(
        (px, py, px + panel_w, py + panel_h),
        radius=8,
        fill=_HUD_BG,
    )

    # Title
    f_title = _font(14)
    f_body = _font(12)
    f_small = _font(10)

    y = py + 8
    draw.text((px + 10, y), "WATERWAY NAV", fill=_HUD_ACCENT, font=f_title)
    y += 22

    # Divider
    draw.line([(px + 8, y), (px + panel_w - 8, y)], fill=(60, 80, 100, 120), width=1)
    y += 6

    # Speed
    speed_color = _HUD_TEXT
    draw.text((px + 10, y), f"SPD  {speed:.1f} m/s ({speed_knots:.1f} kn)", fill=speed_color, font=f_body)
    y += 18

    # Heading
    draw.text((px + 10, y), f"HDG  {heading:.1f}\u00b0", fill=_HUD_TEXT, font=f_body)
    y += 18

    # Step / Time
    draw.text((px + 10, y), f"STEP {step}  T={time_s:.0f}s", fill=_HUD_TEXT, font=f_body)
    y += 18

    # Targets
    tgt_color = _HUD_DANGER if n_danger > 0 else _HUD_TEXT
    draw.text(
        (px + 10, y),
        f"TGT  {n_targets} total, {n_danger} danger",
        fill=tgt_color, font=f_body,
    )
    y += 18

    # CPA
    if min_cpa < 9999:
        cpa_color = _HUD_DANGER if min_cpa < 200 else (_HUD_WARN if min_cpa < 500 else _HUD_TEXT)
        draw.text(
            (px + 10, y),
            f"CPA  {min_cpa:.0f}m  TCPA={min_tcpa:.0f}s",
            fill=cpa_color, font=f_body,
        )
    else:
        draw.text((px + 10, y), "CPA  --", fill=_HUD_TEXT, font=f_body)
    y += 18

    # Reward
    r_color = _HUD_ACCENT if last_reward >= 0 else _HUD_WARN
    draw.text(
        (px + 10, y),
        f"RWD  {last_reward:+.3f}  \u03a3={total_reward:+.1f}",
        fill=r_color, font=f_body,
    )

    # Status indicator (bottom-right of panel)
    status = "TRAINING"
    draw.text(
        (px + panel_w - 70, py + panel_h - 18),
        status,
        fill=_HUD_ACCENT,
        font=f_small,
    )
