"""Kinematics utilities for vessel motion.

Provides relative motion calculations and velocity decomposition.
"""

import numpy as np


def relative_velocity(
    own_vx: float,
    own_vy: float,
    target_vx: float,
    target_vy: float,
) -> tuple[float, float]:
    """Compute relative velocity of target with respect to own vessel.

    Args:
        own_vx, own_vy: Own vessel velocity (m/s).
        target_vx, target_vy: Target vessel velocity (m/s).

    Returns:
        Tuple of (relative_vx, relative_vy).
    """
    return (target_vx - own_vx, target_vy - own_vy)


def relative_speed(
    own_vx: float,
    own_vy: float,
    target_vx: float,
    target_vy: float,
) -> float:
    """Compute magnitude of relative velocity.

    Args:
        own_vx, own_vy: Own vessel velocity (m/s).
        target_vx, target_vy: Target vessel velocity (m/s).

    Returns:
        Relative speed (m/s).
    """
    rel_vx, rel_vy = relative_velocity(own_vx, own_vy, target_vx, target_vy)
    return float(np.sqrt(rel_vx * rel_vx + rel_vy * rel_vy))


def relative_course(
    own_vx: float,
    own_vy: float,
    target_vx: float,
    target_vy: float,
) -> float:
    """Compute course of relative velocity vector.

    Args:
        own_vx, own_vy: Own vessel velocity (m/s).
        target_vx, target_vy: Target vessel velocity (m/s).

    Returns:
        Relative course in degrees (0 = North, clockwise).
    """
    rel_vx, rel_vy = relative_velocity(own_vx, own_vy, target_vx, target_vy)
    rel_speed = np.sqrt(rel_vx * rel_vx + rel_vy * rel_vy)

    if rel_speed < 1e-6:
        return 0.0

    # atan2(vx, vy) gives angle from North
    angle = np.degrees(np.arctan2(rel_vx, rel_vy))
    return float(angle % 360.0)


def range_and_bearing(
    own_x: float,
    own_y: float,
    target_x: float,
    target_y: float,
) -> tuple[float, float]:
    """Compute range and bearing from own vessel to target.

    Args:
        own_x, own_y: Own vessel position.
        target_x, target_y: Target position.

    Returns:
        Tuple of (range_m, bearing_deg) where bearing is 0=North, clockwise.
    """
    dx = target_x - own_x
    dy = target_y - own_y

    range_m = np.sqrt(dx * dx + dy * dy)
    bearing = np.degrees(np.arctan2(dx, dy))

    return float(range_m), float(bearing % 360.0)


def range_rate(
    own_x: float,
    own_y: float,
    own_vx: float,
    own_vy: float,
    target_x: float,
    target_y: float,
    target_vx: float,
    target_vy: float,
) -> float:
    """Compute rate of change of range (closing speed).

    Positive means range is increasing (opening), negative means decreasing (closing).

    Args:
        own_*: Own vessel position and velocity.
        target_*: Target position and velocity.

    Returns:
        Range rate in m/s.
    """
    dx = target_x - own_x
    dy = target_y - own_y
    range_m = np.sqrt(dx * dx + dy * dy)

    if range_m < 1e-6:
        return 0.0

    # Relative velocity
    rel_vx = target_vx - own_vx
    rel_vy = target_vy - own_vy

    # Range rate is projection of relative velocity onto range vector
    # (positive = opening, negative = closing)
    range_rate = (dx * rel_vx + dy * rel_vy) / range_m

    return float(range_rate)


def velocity_from_speed_heading(
    speed: float,
    heading: float,
) -> tuple[float, float]:
    """Convert speed and heading to velocity components.

    Args:
        speed: Speed in m/s.
        heading: Heading in degrees (0 = North, clockwise).

    Returns:
        Tuple of (vx, vy) in m/s.
    """
    heading_rad = np.radians(heading)
    vx = speed * np.sin(heading_rad)
    vy = speed * np.cos(heading_rad)
    return float(vx), float(vy)


def speed_heading_from_velocity(
    vx: float,
    vy: float,
) -> tuple[float, float]:
    """Convert velocity components to speed and heading.

    Args:
        vx, vy: Velocity components in m/s.

    Returns:
        Tuple of (speed, heading) where heading is in degrees (0=North, clockwise).
    """
    speed = np.sqrt(vx * vx + vy * vy)

    if speed < 1e-6:
        return 0.0, 0.0

    heading = np.degrees(np.arctan2(vx, vy))
    return float(speed), float(heading % 360.0)


def apply_acceleration(
    vx: float,
    vy: float,
    ax: float,
    ay: float,
    dt: float,
    max_speed: float = float("inf"),
) -> tuple[float, float]:
    """Apply acceleration to velocity with speed limit.

    Args:
        vx, vy: Current velocity (m/s).
        ax, ay: Acceleration (m/s^2).
        dt: Time step (s).
        max_speed: Maximum speed limit (m/s).

    Returns:
        New velocity (vx, vy).
    """
    new_vx = vx + ax * dt
    new_vy = vy + ay * dt

    # Apply speed limit
    new_speed = np.sqrt(new_vx * new_vx + new_vy * new_vy)
    if new_speed > max_speed:
        scale = max_speed / new_speed
        new_vx *= scale
        new_vy *= scale

    return float(new_vx), float(new_vy)


def decompose_velocity_to_route(
    vx: float,
    vy: float,
    route_heading: float,
) -> tuple[float, float]:
    """Decompose velocity into along-route and cross-route components.

    Args:
        vx, vy: Velocity components (m/s).
        route_heading: Heading of route segment (degrees, 0=North).

    Returns:
        Tuple of (along_route, cross_route) velocities in m/s.
        Positive along_route is forward on route.
        Positive cross_route is to starboard of route.
    """
    route_rad = np.radians(route_heading)

    # Route direction unit vector
    route_ux = np.sin(route_rad)
    route_uy = np.cos(route_rad)

    # Perpendicular (starboard) direction
    perp_ux = np.cos(route_rad)
    perp_uy = -np.sin(route_rad)

    # Project velocity
    along_route = vx * route_ux + vy * route_uy
    cross_route = vx * perp_ux + vy * perp_uy

    return float(along_route), float(cross_route)


def predict_position(
    x: float,
    y: float,
    vx: float,
    vy: float,
    dt: float,
) -> tuple[float, float]:
    """Predict future position assuming constant velocity.

    Args:
        x, y: Current position (m).
        vx, vy: Velocity (m/s).
        dt: Prediction time (s).

    Returns:
        Predicted (x, y) position.
    """
    return (x + vx * dt, y + vy * dt)


def predict_position_with_turn(
    x: float,
    y: float,
    speed: float,
    heading: float,
    rot: float,
    dt: float,
) -> tuple[float, float, float]:
    """Predict future position and heading with constant turn rate.

    Args:
        x, y: Current position (m).
        speed: Speed (m/s).
        heading: Current heading (degrees).
        rot: Rate of turn (degrees/s).
        dt: Prediction time (s).

    Returns:
        Predicted (x, y, heading).
    """
    if abs(rot) < 1e-6:
        # Straight line motion
        vx, vy = velocity_from_speed_heading(speed, heading)
        return (x + vx * dt, y + vy * dt, heading)

    # Circular motion
    rot_rad = np.radians(rot)
    heading_rad = np.radians(heading)
    new_heading_rad = heading_rad + rot_rad * dt

    # Radius of turn
    radius = speed / rot_rad

    # Center of turn circle (perpendicular to heading)
    center_x = x - radius * np.cos(heading_rad)
    center_y = y + radius * np.sin(heading_rad)

    # New position on circle
    new_x = center_x + radius * np.cos(new_heading_rad)
    new_y = center_y - radius * np.sin(new_heading_rad)
    new_heading = np.degrees(new_heading_rad) % 360.0

    return (float(new_x), float(new_y), float(new_heading))
