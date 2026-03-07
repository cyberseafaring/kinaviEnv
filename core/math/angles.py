"""Angle utilities for maritime navigation.

Handles conversion between nautical (heading) and mathematical angle conventions,
as well as angle interpolation and wrapping.
"""

from typing import Union

import numpy as np

# Type alias for angle values
AngleType = Union[float, np.ndarray]


def wrap_angle_deg(angle: AngleType) -> AngleType:
    """Wrap angle to [0, 360) degrees.

    Args:
        angle: Angle in degrees (scalar or array).

    Returns:
        Wrapped angle in [0, 360).
    """
    return angle % 360.0


def wrap_angle_pm180(angle: AngleType) -> AngleType:
    """Wrap angle to [-180, 180) degrees.

    Args:
        angle: Angle in degrees (scalar or array).

    Returns:
        Wrapped angle in [-180, 180).
    """
    wrapped = wrap_angle_deg(angle)
    if isinstance(wrapped, np.ndarray):
        wrapped[wrapped >= 180.0] -= 360.0
    elif wrapped >= 180.0:
        wrapped -= 360.0
    return wrapped


def wrap_angle_rad(angle: AngleType) -> AngleType:
    """Wrap angle to [0, 2*pi) radians.

    Args:
        angle: Angle in radians (scalar or array).

    Returns:
        Wrapped angle in [0, 2*pi).
    """
    return angle % (2.0 * np.pi)


def wrap_angle_pm_pi(angle: AngleType) -> AngleType:
    """Wrap angle to [-pi, pi) radians.

    Args:
        angle: Angle in radians (scalar or array).

    Returns:
        Wrapped angle in [-pi, pi).
    """
    wrapped = wrap_angle_rad(angle)
    if isinstance(wrapped, np.ndarray):
        wrapped[wrapped >= np.pi] -= 2.0 * np.pi
    elif wrapped >= np.pi:
        wrapped -= 2.0 * np.pi
    return wrapped


def heading_to_math_angle(heading: AngleType) -> AngleType:
    """Convert nautical heading to mathematical angle.

    Nautical: 0° = North, clockwise positive
    Mathematical: 0° = East, counter-clockwise positive

    Args:
        heading: Heading in degrees (0 = North, clockwise).

    Returns:
        Mathematical angle in degrees (0 = East, CCW).
    """
    return wrap_angle_deg(90.0 - heading)


def math_angle_to_heading(math_angle: AngleType) -> AngleType:
    """Convert mathematical angle to nautical heading.

    Args:
        math_angle: Mathematical angle in degrees (0 = East, CCW).

    Returns:
        Heading in degrees (0 = North, clockwise).
    """
    return wrap_angle_deg(90.0 - math_angle)


def heading_to_unit_vector(heading: AngleType) -> tuple:
    """Convert heading to unit vector (vx, vy).

    Args:
        heading: Heading in degrees (0 = North, clockwise).

    Returns:
        Tuple (vx, vy) where vx is East and vy is North.
    """
    heading_rad = np.radians(heading)
    vx = np.sin(heading_rad)
    vy = np.cos(heading_rad)
    return (vx, vy)


def unit_vector_to_heading(vx: float, vy: float) -> float:
    """Convert unit vector to heading.

    Args:
        vx: East component.
        vy: North component.

    Returns:
        Heading in degrees (0 = North, clockwise).
    """
    heading = np.degrees(np.arctan2(vx, vy))
    return float(wrap_angle_deg(heading))


def angle_difference(from_angle: AngleType, to_angle: AngleType) -> AngleType:
    """Compute the shortest angular difference from one angle to another.

    Args:
        from_angle: Starting angle in degrees.
        to_angle: Target angle in degrees.

    Returns:
        Angular difference in degrees, in range [-180, 180).
        Positive means turn right (clockwise), negative means turn left.
    """
    diff = to_angle - from_angle
    return wrap_angle_pm180(diff)


def interpolate_angle(angle1: float, angle2: float, t: float, wrap: bool = True) -> float:
    """Interpolate between two angles along the shortest arc.

    Args:
        angle1: First angle in degrees.
        angle2: Second angle in degrees.
        t: Interpolation parameter in [0, 1].
        wrap: If True, wrap result to [0, 360).

    Returns:
        Interpolated angle in degrees.
    """
    # Compute shortest difference
    diff = angle_difference(angle1, angle2)

    # Linear interpolation along the shorter arc
    result = angle1 + t * diff

    if wrap:
        return float(wrap_angle_deg(result))
    return float(result)


def interpolate_angles_array(angles1: np.ndarray, angles2: np.ndarray, t: float) -> np.ndarray:
    """Interpolate between arrays of angles.

    Args:
        angles1: First angles in degrees.
        angles2: Second angles in degrees.
        t: Interpolation parameter in [0, 1].

    Returns:
        Interpolated angles in degrees (wrapped to [0, 360)).
    """
    diff = wrap_angle_pm180(angles2 - angles1)
    result = angles1 + t * diff
    return wrap_angle_deg(result)


def relative_bearing(
    own_heading: float,
    target_position_x: float,
    target_position_y: float,
    own_position_x: float = 0.0,
    own_position_y: float = 0.0,
) -> float:
    """Compute relative bearing to target.

    Args:
        own_heading: Own ship heading in degrees (0 = North, clockwise).
        target_position_x: Target x coordinate.
        target_position_y: Target y coordinate.
        own_position_x: Own x coordinate (default 0).
        own_position_y: Own y coordinate (default 0).

    Returns:
        Relative bearing in degrees, in range [-180, 180).
        Positive = starboard (right), negative = port (left).
    """
    # Compute absolute bearing to target
    dx = target_position_x - own_position_x
    dy = target_position_y - own_position_y
    absolute_bearing = np.degrees(np.arctan2(dx, dy))
    absolute_bearing = wrap_angle_deg(absolute_bearing)

    # Relative bearing is difference from own heading
    return float(angle_difference(own_heading, absolute_bearing))


def is_ahead(relative_bearing: float, tolerance: float = 22.5) -> bool:
    """Check if target is ahead (within tolerance of bow).

    Args:
        relative_bearing: Relative bearing in degrees.
        tolerance: Angular tolerance in degrees.

    Returns:
        True if target is ahead.
    """
    return abs(wrap_angle_pm180(relative_bearing)) <= tolerance


def is_astern(relative_bearing: float, tolerance: float = 22.5) -> bool:
    """Check if target is astern (within tolerance of stern).

    Args:
        relative_bearing: Relative bearing in degrees.
        tolerance: Angular tolerance in degrees.

    Returns:
        True if target is astern.
    """
    angle = wrap_angle_pm180(relative_bearing)
    return abs(angle) >= (180.0 - tolerance)


def is_starboard(relative_bearing: float) -> bool:
    """Check if target is on starboard side.

    Args:
        relative_bearing: Relative bearing in degrees.

    Returns:
        True if target is on starboard (right) side.
    """
    angle = wrap_angle_pm180(relative_bearing)
    return 0.0 < angle < 180.0


def is_port(relative_bearing: float) -> bool:
    """Check if target is on port side.

    Args:
        relative_bearing: Relative bearing in degrees.

    Returns:
        True if target is on port (left) side.
    """
    angle = wrap_angle_pm180(relative_bearing)
    return -180.0 < angle < 0.0
