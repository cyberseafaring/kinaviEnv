"""Training-focused 2D HUD renderer for README GIF generation.

This renderer is intentionally opinionated for showcasing DRL interaction:
- Fixed 16:9 layout
- Top control/parameter strips
- Left nav-state panel
- Right nearest-target panel
- Ego ship near lower center
- Minimal map clutter (boundary + targets + ego + LimCPA circle)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class HudMeta:
    """Static metadata for the HUD."""

    area_ids: list[str]
    algorithm: str
    mode: str
    model_tag: str
    seed: int | None = None
    heading_up: bool = True
    lim_cpa_m: float = 200.0
    lim_tcpa_s: float = 300.0


@dataclass(frozen=True)
class _Camera:
    """World-to-screen transform for EN (east,north) coordinates."""

    ego_x: float
    ego_y: float
    ppm: float
    anchor_x: float
    anchor_y: float
    heading_deg: float
    heading_up: bool


@dataclass(frozen=True)
class _DepthPolygon:
    points: tuple[tuple[float, float], ...]  # local EN coords
    depth_m: float | None


@dataclass(frozen=True)
class _DepthContour:
    points: tuple[tuple[float, float], ...]  # local EN coords
    depth_m: float | None


@dataclass(frozen=True)
class _EncOverlay:
    fairway_polygons: tuple[tuple[tuple[float, float], ...], ...]
    depth_polygons: tuple[_DepthPolygon, ...]
    depth_contours: tuple[_DepthContour, ...]
    depth_levels: tuple[float, ...]


_BG = (8, 14, 24)
_SEA = (12, 24, 42, 255)
_BOUNDARY_FILL = (20, 38, 62, 145)
_BOUNDARY_EDGE = (88, 162, 235, 245)
_HUD_BG = (5, 10, 18, 215)
_PANEL_BG = (7, 14, 24, 220)
_PANEL_EDGE = (50, 78, 110, 235)
_TEXT = (230, 240, 255, 255)
_SUBTEXT = (165, 185, 210, 255)
_ACCENT = (0, 215, 130, 255)
_WARN = (255, 190, 80, 255)
_DANGER = (255, 88, 88, 255)
_TARGET_SAFE = (158, 176, 198, 240)
_TARGET_WARN = (255, 190, 80, 245)
_TARGET_DANGER = (255, 88, 88, 245)
_EGO_FILL = (0, 230, 130, 255)
_EGO_EDGE = (8, 15, 20, 240)
_LIM_CPA = (0, 220, 125, 110)
_FAIRWAY_EDGE = (120, 205, 255, 210)
_DEP_CNT = (130, 205, 255, 165)
_DEP_LABEL = (155, 220, 255, 220)

_ENC_OVERLAY_CACHE: dict[tuple[str, float, float, int], _EncOverlay | None] = {}


def render_training_hud(
    env: Any,
    meta: HudMeta,
    *,
    width: int = 1280,
    height: int = 720,
    view_radius_m: float = 1800.0,
    max_targets_draw: int = 32,
    nearest_targets: int = 7,
) -> np.ndarray:
    """Render one RGB frame of training-focused HUD view."""
    uw = env.unwrapped if hasattr(env, "unwrapped") else env
    ego = getattr(uw, "_ego_state", None)
    if ego is None:
        img = Image.new("RGB", (width, height), _BG)
        return np.asarray(img, dtype=np.uint8)

    ego_x = float(ego.position.x)
    ego_y = float(ego.position.y)
    heading_deg = float(ego.heading)
    ppm = min(width, height) / (2.0 * max(view_radius_m, 1.0))
    cam = _Camera(
        ego_x=ego_x,
        ego_y=ego_y,
        ppm=ppm,
        anchor_x=0.50,
        anchor_y=0.73,
        heading_deg=heading_deg,
        heading_up=bool(meta.heading_up),
    )

    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img, "RGBA")

    draw.rectangle((0, 0, width, height), fill=_SEA)
    overlay = _get_enc_overlay(uw)
    _draw_enc_depth(draw, overlay, cam, width, height)
    _draw_boundary(draw, uw, cam, width, height)
    _draw_fairway_overlay(draw, overlay, cam, width, height)

    nearest = _draw_targets(
        draw,
        uw,
        cam,
        width,
        height,
        lim_cpa_m=float(meta.lim_cpa_m),
        lim_tcpa_s=float(meta.lim_tcpa_s),
        max_targets_draw=max_targets_draw,
        nearest_targets=nearest_targets,
    )

    _draw_ego(
        draw,
        uw,
        cam,
        width,
        height,
        lim_cpa_m=float(meta.lim_cpa_m),
    )

    _draw_top_bar(draw, uw, meta, width, height)
    _draw_nav_state_panel(draw, uw, meta, width, height)
    _draw_nearest_target_panel(draw, nearest, width, height)

    return np.asarray(img, dtype=np.uint8)


def _font(size: int) -> ImageFont.ImageFont:
    key = f"_training_hud_font_{size}"
    cache = _font.__dict__
    if key in cache:
        return cache[key]
    try:
        value = ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        value = ImageFont.load_default()
    cache[key] = value
    return value


def _heading_basis(heading_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return forward/right unit vectors in EN frame."""
    hdg = math.radians(heading_deg)
    forward = np.array([math.sin(hdg), math.cos(hdg)], dtype=float)  # east,north
    right = np.array([math.cos(hdg), -math.sin(hdg)], dtype=float)
    return forward, right


def _to_screen(x_east: float, y_north: float, cam: _Camera, w: int, h: int) -> tuple[float, float]:
    dx = float(x_east - cam.ego_x)
    dy = float(y_north - cam.ego_y)

    if cam.heading_up:
        forward, right = _heading_basis(cam.heading_deg)
        d = np.array([dx, dy], dtype=float)
        longitudinal = float(np.dot(d, forward))
        lateral = float(np.dot(d, right))
    else:
        # North-up: x axis -> east, y axis -> north
        longitudinal = dy
        lateral = dx

    px = cam.anchor_x * w + lateral * cam.ppm
    py = cam.anchor_y * h - longitudinal * cam.ppm
    return px, py


def _draw_boundary(draw: ImageDraw.ImageDraw, uw: Any, cam: _Camera, w: int, h: int) -> None:
    wm = getattr(uw, "_waterway_map", None)
    if wm is None:
        return
    boundary = wm.get_boundary_points()
    if boundary is None or len(boundary) < 3:
        return
    points = [_to_screen(float(p[0]), float(p[1]), cam, w, h) for p in boundary]
    draw.polygon(points, fill=_BOUNDARY_FILL)
    draw.line(points + [points[0]], fill=(70, 130, 195, 125), width=6)
    draw.line(points + [points[0]], fill=_BOUNDARY_EDGE, width=3)


def _depth_color(depth_m: float | None) -> tuple[int, int, int, int]:
    if depth_m is None:
        return (22, 46, 76, 70)
    if depth_m <= 0:
        return (28, 52, 84, 95)
    if depth_m <= 2:
        return (24, 60, 98, 95)
    if depth_m <= 5:
        return (20, 69, 112, 95)
    if depth_m <= 10:
        return (16, 78, 128, 90)
    return (14, 84, 138, 85)


def _draw_enc_depth(
    draw: ImageDraw.ImageDraw,
    overlay: _EncOverlay | None,
    cam: _Camera,
    w: int,
    h: int,
) -> None:
    if overlay is None:
        return

    # Draw depth areas first.
    for poly in overlay.depth_polygons:
        if len(poly.points) < 3:
            continue
        pts = [_to_screen(p[0], p[1], cam, w, h) for p in poly.points]
        draw.polygon(pts, fill=_depth_color(poly.depth_m))

    # Draw depth contours and sparse labels near viewport center.
    labels_drawn = 0
    for contour in overlay.depth_contours:
        if len(contour.points) < 2:
            continue
        pts = [_to_screen(p[0], p[1], cam, w, h) for p in contour.points]
        draw.line(pts, fill=_DEP_CNT, width=1)
        if labels_drawn >= 8 or contour.depth_m is None:
            continue
        mx, my = pts[len(pts) // 2]
        if 330 <= mx <= w - 370 and 85 <= my <= h - 60:
            draw.text((mx + 3, my - 9), f"D{contour.depth_m:.0f}m", fill=_DEP_LABEL, font=_font(10))
            labels_drawn += 1


def _draw_fairway_overlay(
    draw: ImageDraw.ImageDraw,
    overlay: _EncOverlay | None,
    cam: _Camera,
    w: int,
    h: int,
) -> None:
    if overlay is None:
        return
    for poly in overlay.fairway_polygons:
        if len(poly) < 3:
            continue
        pts = [_to_screen(p[0], p[1], cam, w, h) for p in poly]
        draw.line(pts + [pts[0]], fill=(90, 170, 245, 110), width=4)
        draw.line(pts + [pts[0]], fill=_FAIRWAY_EDGE, width=2)


def _risk_color(cpa: float, tcpa: float, lim_cpa_m: float, lim_tcpa_s: float) -> tuple[int, int, int, int]:
    if tcpa > 0 and tcpa <= lim_tcpa_s and cpa <= lim_cpa_m:
        return _TARGET_DANGER
    if tcpa > 0 and tcpa <= lim_tcpa_s * 1.8 and cpa <= lim_cpa_m * 1.8:
        return _TARGET_WARN
    return _TARGET_SAFE


def _draw_targets(
    draw: ImageDraw.ImageDraw,
    uw: Any,
    cam: _Camera,
    w: int,
    h: int,
    *,
    lim_cpa_m: float,
    lim_tcpa_s: float,
    max_targets_draw: int,
    nearest_targets: int,
) -> list[dict[str, Any]]:
    targets = list(getattr(uw, "_targets", None) or [])
    ego = getattr(uw, "_ego_state", None)
    if ego is None:
        return []

    cpa_map: dict[int, Any] = {}
    snapshot = getattr(uw, "_state_snapshot", None)
    if snapshot is not None:
        for cpa_info in getattr(snapshot, "cpa_infos", []):
            cpa_map[int(cpa_info.target_mmsi)] = cpa_info

    scored = []
    for t in targets:
        dist = float(math.hypot(t.position.x - ego.position.x, t.position.y - ego.position.y))
        scored.append((dist, t))
    scored.sort(key=lambda x: x[0])

    nearest_rows: list[dict[str, Any]] = []
    f_label = _font(12)
    f_small = _font(10)
    ego_heading = float(ego.heading)

    for idx, (dist, target) in enumerate(scored[: max_targets_draw]):
        tx = float(target.position.x)
        ty = float(target.position.y)
        sx, sy = _to_screen(tx, ty, cam, w, h)
        if sx < -30 or sx > w + 30 or sy < 45 or sy > h + 20:
            continue

        mmsi = int(target.mmsi)
        tag = f"T{idx + 1:02d}"
        cpa_info = cpa_map.get(mmsi)
        cpa = float(cpa_info.cpa) if cpa_info is not None else 9999.0
        tcpa = float(cpa_info.tcpa) if cpa_info is not None else 9999.0
        color = _risk_color(cpa, tcpa, lim_cpa_m, lim_tcpa_s)

        # Target ship symbol as oriented triangle.
        t_heading = float(getattr(target.state, "heading", 0.0))
        fwd = _screen_forward_for_heading(t_heading, ego_heading, cam.heading_up)
        right = np.array([fwd[1], -fwd[0]], dtype=float)
        size = 10.0
        p1 = (sx + fwd[0] * size, sy + fwd[1] * size)
        p2 = (sx - fwd[0] * size * 0.62 + right[0] * size * 0.50, sy - fwd[1] * size * 0.62 + right[1] * size * 0.50)
        p3 = (sx - fwd[0] * size * 0.62 - right[0] * size * 0.50, sy - fwd[1] * size * 0.62 - right[1] * size * 0.50)
        draw.polygon([p1, p2, p3], fill=color, outline=(8, 16, 22, 235))
        draw.text((sx + 9, sy - 9), tag, fill=color, font=f_label)
        draw.text((sx + 9, sy + 4), str(mmsi)[-6:], fill=_SUBTEXT, font=f_small)

        if len(nearest_rows) < nearest_targets:
            nearest_rows.append(
                {
                    "tag": tag,
                    "mmsi": mmsi,
                    "distance_m": dist,
                    "cpa_m": cpa,
                    "tcpa_s": tcpa,
                    "color": color,
                }
            )

    return nearest_rows


def _screen_forward_for_heading(target_heading_deg: float, ego_heading_deg: float, heading_up: bool) -> np.ndarray:
    """Convert target nautical heading to screen forward unit vector."""
    t = math.radians(target_heading_deg)
    v_world = np.array([math.sin(t), math.cos(t)], dtype=float)  # east,north

    if heading_up:
        forward, right = _heading_basis(ego_heading_deg)
        longitudinal = float(np.dot(v_world, forward))
        lateral = float(np.dot(v_world, right))
        v_screen = np.array([lateral, -longitudinal], dtype=float)
    else:
        v_screen = np.array([v_world[0], -v_world[1]], dtype=float)

    norm = float(np.linalg.norm(v_screen))
    if norm < 1e-6:
        return np.array([0.0, -1.0], dtype=float)
    return v_screen / norm


def _draw_ego(
    draw: ImageDraw.ImageDraw,
    uw: Any,
    cam: _Camera,
    w: int,
    h: int,
    *,
    lim_cpa_m: float,
) -> None:
    ego = getattr(uw, "_ego_state", None)
    if ego is None:
        return

    cx, cy = _to_screen(float(ego.position.x), float(ego.position.y), cam, w, h)

    # Lim CPA circle
    lim_r = max(4.0, lim_cpa_m * cam.ppm)
    draw.ellipse((cx - lim_r, cy - lim_r, cx + lim_r, cy + lim_r), outline=_LIM_CPA, width=2)

    # Ship symbol
    if cam.heading_up:
        f = np.array([0.0, -1.0], dtype=float)
    else:
        # North-up: project world heading to screen direction.
        hdg = math.radians(float(ego.heading))
        fw = np.array([math.sin(hdg), math.cos(hdg)], dtype=float)  # east,north
        f = np.array([fw[0], -fw[1]], dtype=float)
        norm = float(np.linalg.norm(f))
        if norm > 1e-6:
            f /= norm
        else:
            f = np.array([0.0, -1.0], dtype=float)
    r = np.array([f[1], -f[0]], dtype=float)

    size = 24.0
    p1 = (cx + f[0] * size, cy + f[1] * size)
    p2 = (cx - f[0] * size * 0.60 + r[0] * size * 0.55, cy - f[1] * size * 0.60 + r[1] * size * 0.55)
    p3 = (cx - f[0] * size * 0.60 - r[0] * size * 0.55, cy - f[1] * size * 0.60 - r[1] * size * 0.55)
    draw.polygon([p1, p2, p3], fill=_EGO_FILL, outline=_EGO_EDGE)

    # Heading line
    hlen = 76.0
    hx, hy = cx + f[0] * hlen, cy + f[1] * hlen
    draw.line([(cx, cy), (hx, hy)], fill=(0, 240, 155, 210), width=3)

    # Big speed/heading below ego
    speed_mps = float(ego.speed)
    speed_kn = speed_mps * 1.94384
    heading = float(ego.heading)
    f_big = _font(22)
    f_mid = _font(16)
    main = f"HDG {heading:05.1f} deg   SOG {speed_kn:04.1f} kn"
    sub = f"{speed_mps:04.1f} m/s"
    tw = draw.textlength(main, font=f_big)
    tx = cx - tw / 2
    ty = cy + 36
    draw.rounded_rectangle((tx - 10, ty - 6, tx + tw + 10, ty + 42), radius=8, fill=(0, 0, 0, 145))
    draw.text((tx, ty), main, fill=_ACCENT, font=f_big)
    draw.text((cx - draw.textlength(sub, font=f_mid) / 2, ty + 24), sub, fill=_SUBTEXT, font=f_mid)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    *,
    active: bool = False,
    font_size: int = 12,
) -> float:
    f = _font(font_size)
    tw = draw.textlength(text, font=f)
    pad_x = 10
    w = tw + pad_x * 2
    h = 24
    fill = (0, 76, 48, 215) if active else (20, 34, 52, 210)
    edge = _ACCENT if active else (78, 110, 150, 200)
    draw.rounded_rectangle((x, y, x + w, y + h), radius=7, fill=fill, outline=edge, width=1)
    draw.text((x + pad_x, y + 5), text, fill=_TEXT, font=f)
    return x + w + 8


def _draw_top_bar(draw: ImageDraw.ImageDraw, uw: Any, meta: HudMeta, w: int, h: int) -> None:
    draw.rounded_rectangle((12, 10, w - 12, 58), radius=10, fill=_HUD_BG, outline=_PANEL_EDGE, width=1)

    x = 22.0
    y = 22.0
    x = _draw_pill(draw, x, y, "HEADING-UP", active=bool(meta.heading_up))
    x = _draw_pill(draw, x, y, "NORTH-UP", active=not bool(meta.heading_up))
    x = _draw_pill(draw, x, y, f"AREAS({len(meta.area_ids)})")
    x = _draw_pill(draw, x, y, f"LimCPA {meta.lim_cpa_m:.0f}m")
    _draw_pill(draw, x, y, f"LimTCPA {meta.lim_tcpa_s:.0f}s")

    dt = getattr(getattr(uw, "config", None), "simulation", None)
    dt_s = float(getattr(dt, "dt", 0.2))
    top_k = int(getattr(getattr(getattr(uw, "config", None), "observation", None), "top_k_targets", 10))

    right_labels = [
        f"ALG {meta.algorithm.upper()}",
        f"MODE {meta.mode.upper()}",
        f"DT {dt_s:.1f}s",
        f"TOPK {top_k}",
    ]
    if meta.seed is not None:
        right_labels.append(f"SEED {meta.seed}")
    if meta.model_tag:
        right_labels.append(f"MODEL {meta.model_tag}")

    f = _font(12)
    total_w = 0.0
    widths = []
    for label in right_labels:
        tw = draw.textlength(label, font=f) + 20
        widths.append(tw)
        total_w += tw + 8
    x0 = w - 20 - total_w
    for idx, label in enumerate(right_labels):
        box_w = widths[idx]
        draw.rounded_rectangle(
            (x0, y, x0 + box_w, y + 24),
            radius=7,
            fill=(24, 36, 56, 210),
            outline=(88, 120, 160, 205),
            width=1,
        )
        draw.text((x0 + 10, y + 5), label, fill=_TEXT, font=f)
        x0 += box_w + 8


def _draw_nav_state_panel(draw: ImageDraw.ImageDraw, uw: Any, meta: HudMeta, w: int, h: int) -> None:
    ego = getattr(uw, "_ego_state", None)
    if ego is None:
        return

    px, py = 14, 72
    pw, ph = 302, 298
    draw.rounded_rectangle((px, py, px + pw, py + ph), radius=10, fill=_PANEL_BG, outline=_PANEL_EDGE, width=1)
    draw.text((px + 12, py + 10), "Nav State", fill=_ACCENT, font=_font(17))
    draw.text((px + 160, py + 12), f"Area {getattr(uw, 'area_id', 'NA')}", fill=_SUBTEXT, font=_font(12))

    speed_mps = float(ego.speed)
    speed_kn = speed_mps * 1.94384
    heading = float(ego.heading)
    rot = float(ego.rot)
    accel = float(getattr(uw, "_prev_ego_accel", 0.0))

    # Draft is not explicitly modeled in current dynamics.
    draught_est = max(2.0, min(12.5, float(getattr(ego.dimensions, "length", 100.0)) * 0.08))

    step = int(getattr(uw, "_current_step", 0))
    t_s = float(getattr(uw, "_current_time", 0.0))
    dist_goal = None
    try:
        info = uw._build_info()  # noqa: SLF001 - reuse existing info collector
        dist_goal = info.get("distance_to_goal")
        min_boundary = info.get("min_boundary_distance")
    except Exception:
        min_boundary = None
    else:
        min_boundary = info.get("min_boundary_distance")

    overlay = _get_enc_overlay(uw)
    depth_levels = "-".join(str(int(v)) for v in overlay.depth_levels[:6]) if overlay and overlay.depth_levels else "NA"

    lines = [
        ("Step / Time", f"{step} / {t_s:6.1f}s"),
        ("Heading", f"{heading:6.1f} deg"),
        ("Speed", f"{speed_mps:5.2f} m/s  ({speed_kn:4.1f} kn)"),
        ("ROT", f"{rot:+5.2f} deg/s"),
        ("Acceleration", f"{accel:+5.2f} m/s^2"),
        ("Draught", f"{draught_est:4.1f} m (est)"),
        ("ENC Depth", f"ON  ({depth_levels} m)"),
        ("LimCPA / LimTCPA", f"{meta.lim_cpa_m:.0f}m / {meta.lim_tcpa_s:.0f}s"),
    ]
    if dist_goal is not None:
        lines.append(("Distance to Goal", f"{float(dist_goal):7.1f} m"))
    if min_boundary is not None:
        lines.append(("Boundary Margin", f"{float(min_boundary):7.1f} m"))

    y = py + 44
    for k, v in lines:
        draw.text((px + 12, y), k, fill=_SUBTEXT, font=_font(12))
        draw.text((px + 168, y), v, fill=_TEXT, font=_font(13))
        y += 27


def _draw_nearest_target_panel(
    draw: ImageDraw.ImageDraw,
    nearest: list[dict[str, Any]],
    w: int,
    h: int,
) -> None:
    px, py = w - 356, 72
    pw, ph = 342, 362
    draw.rounded_rectangle((px, py, px + pw, py + ph), radius=10, fill=_PANEL_BG, outline=_PANEL_EDGE, width=1)
    draw.text((px + 12, py + 10), "Nearest Targets", fill=_ACCENT, font=_font(17))
    draw.text((px + 216, py + 12), "AIS", fill=_SUBTEXT, font=_font(12))

    if not nearest:
        draw.text((px + 12, py + 48), "No nearby AIS targets", fill=_SUBTEXT, font=_font(13))
        return

    y = py + 44
    for row in nearest:
        color = row["color"]
        tag = row["tag"]
        mmsi = row["mmsi"]
        dist = float(row["distance_m"])
        cpa = float(row["cpa_m"])
        tcpa = float(row["tcpa_s"])

        draw.rounded_rectangle((px + 10, y, px + pw - 10, y + 42), radius=7, fill=(16, 28, 44, 220))
        draw.text((px + 18, y + 7), f"{tag}  MMSI {mmsi}", fill=color, font=_font(13))

        cpa_txt = "--" if cpa >= 9000 else f"{cpa:.0f}m"
        tcpa_txt = "--" if tcpa >= 9000 else f"{tcpa:.0f}s"
        detail = f"D {dist:6.1f}m   CPA {cpa_txt:>6}   TCPA {tcpa_txt:>6}"
        draw.text((px + 18, y + 24), detail, fill=_SUBTEXT, font=_font(11))
        y += 47
        if y > py + ph - 44:
            break


def _get_enc_overlay(uw: Any) -> _EncOverlay | None:
    area_id = str(getattr(uw, "area_id", "") or "")
    projector = getattr(uw, "_projector", None)
    if not area_id or projector is None:
        return None

    epsg = int(getattr(projector, "epsg_code", 0))
    key = (
        area_id,
        round(float(getattr(projector, "origin_lon", 0.0)), 6),
        round(float(getattr(projector, "origin_lat", 0.0)), 6),
        epsg,
    )
    if key in _ENC_OVERLAY_CACHE:
        return _ENC_OVERLAY_CACHE[key]

    path = _resolve_enc_cache_path(uw, area_id)
    if path is None or not path.exists():
        _ENC_OVERLAY_CACHE[key] = None
        return None

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        _ENC_OVERLAY_CACHE[key] = None
        return None

    fairway_polygons: list[tuple[tuple[float, float], ...]] = []
    depth_polygons: list[_DepthPolygon] = []
    depth_contours: list[_DepthContour] = []
    depth_levels: set[float] = set()

    for feat in data.get("features", []):
        props = feat.get("properties", {}) or {}
        layer = str(props.get("layer", ""))
        geom = feat.get("geometry", {}) or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if not gtype or coords is None:
            continue

        if layer == "depare":
            d = _to_float(props.get("drval1"))
            if d is not None:
                depth_levels.add(d)
            for ring in _iter_polygon_rings(gtype, coords):
                points = _project_ring(ring, projector)
                if len(points) >= 3:
                    depth_polygons.append(_DepthPolygon(points=tuple(points), depth_m=d))

        elif layer == "depcnt":
            d = _to_float(props.get("valdco"))
            if d is not None:
                depth_levels.add(d)
            for line in _iter_lines(gtype, coords):
                points = _project_ring(line, projector)
                if len(points) >= 2:
                    depth_contours.append(_DepthContour(points=tuple(points), depth_m=d))

        elif layer == "fairwy":
            for ring in _iter_polygon_rings(gtype, coords):
                points = _project_ring(ring, projector)
                if len(points) >= 3:
                    fairway_polygons.append(tuple(points))

    overlay = _EncOverlay(
        fairway_polygons=tuple(fairway_polygons),
        depth_polygons=tuple(depth_polygons),
        depth_contours=tuple(depth_contours),
        depth_levels=tuple(sorted(depth_levels)),
    )
    _ENC_OVERLAY_CACHE[key] = overlay
    return overlay


def _resolve_enc_cache_path(uw: Any, area_id: str) -> Path | None:
    backend = getattr(uw, "_backend", None)
    data_dir = getattr(backend, "_data_dir", None)
    candidates: list[Path] = []
    if data_dir is not None:
        p = Path(data_dir) / "areas" / area_id / "enc_cache.geojson"
        candidates.append(p)

    module_root = Path(__file__).resolve().parents[1]
    candidates.append(module_root / "data" / "sample_pack" / "areas" / area_id / "enc_cache.geojson")
    candidates.append(module_root / "data" / "training_pack" / "areas" / area_id / "enc_cache.geojson")

    for p in candidates:
        if p.exists():
            return p
    return candidates[0] if candidates else None


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None


def _iter_polygon_rings(gtype: str, coords: Any):
    if gtype == "Polygon":
        if coords and isinstance(coords, list):
            yield coords[0]
        return
    if gtype == "MultiPolygon":
        for poly in coords or []:
            if poly and isinstance(poly, list):
                yield poly[0]


def _iter_lines(gtype: str, coords: Any):
    if gtype == "LineString":
        yield coords
        return
    if gtype == "MultiLineString":
        yield from coords or []


def _project_ring(ring: Any, projector: Any) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for pt in ring or []:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        lon = float(pt[0])
        lat = float(pt[1])
        x, y = projector.to_local(lon, lat)
        points.append((float(x), float(y)))
    return points
