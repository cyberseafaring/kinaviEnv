"""Collision detection module for waterway environment.

Provides geometric collision detection between vessels, boundaries, and obstacles.
Includes ship domain models for safety zone calculations.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass
class ShipDomain:
    """Ship domain (safety zone) dimensions.

    Based on Fujii and other domain models. Defines the elliptical
    safety zone around a vessel.
    """

    fore: float  # Distance ahead (meters)
    aft: float  # Distance astern (meters)
    port: float  # Distance to port (meters)
    starboard: float  # Distance to starboard (meters)


@dataclass
class DomainIntrusionResult:
    """Result of domain intrusion check."""

    intrusion: bool  # Whether intrusion occurred
    intrusion_level: float  # 0.0 (none) to 1.0 (critical)
    direction: str | None = None  # "fore", "aft", "port", "starboard"


def get_ship_corners(
    x: float,
    y: float,
    length: float,
    width: float,
    heading: float,
) -> np.ndarray:
    """Get the four corners of a ship's bounding rectangle.

    Args:
        x: Ship center x position
        y: Ship center y position
        length: Ship length (meters)
        width: Ship width (meters)
        heading: Ship heading in degrees (0=North, clockwise)

    Returns:
        Array of shape (4, 2) with corner coordinates
    """
    # Half dimensions
    half_l = length / 2
    half_w = width / 2

    # Convert heading to radians (nautical: 0=North, clockwise)
    theta = np.radians(90 - heading)  # Convert to math angle

    # Corners in local frame (fore-aft is x-axis)
    local_corners = np.array(
        [
            [half_l, half_w],  # Front-port
            [half_l, -half_w],  # Front-starboard
            [-half_l, -half_w],  # Aft-starboard
            [-half_l, half_w],  # Aft-port
        ]
    )

    # Rotation matrix
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])

    # Rotate and translate
    world_corners = (rot @ local_corners.T).T + np.array([x, y])
    return world_corners


def check_vessel_collision(
    own_x: float,
    own_y: float,
    own_length: float,
    own_width: float,
    own_heading: float,
    target_x: float,
    target_y: float,
    target_length: float,
    target_width: float,
    target_heading: float,
    safety_margin: float = 0.0,
) -> bool:
    """Check for collision between two vessels.

    Uses oriented bounding box (OBB) collision detection.

    Args:
        own_*: Own ship parameters
        target_*: Target ship parameters
        safety_margin: Additional margin around ships (meters)

    Returns:
        True if vessels are colliding
    """
    # Get corner points for both ships
    own_corners = get_ship_corners(
        own_x, own_y, own_length + safety_margin * 2, own_width + safety_margin * 2, own_heading
    )
    target_corners = get_ship_corners(
        target_x,
        target_y,
        target_length + safety_margin * 2,
        target_width + safety_margin * 2,
        target_heading,
    )

    # Use Separating Axis Theorem (SAT)
    return _sat_collision(own_corners, target_corners)


def _sat_collision(poly1: np.ndarray, poly2: np.ndarray) -> bool:
    """Check collision using Separating Axis Theorem.

    Args:
        poly1: First polygon vertices (N, 2)
        poly2: Second polygon vertices (M, 2)

    Returns:
        True if polygons overlap
    """

    def get_axes(polygon: np.ndarray) -> list[np.ndarray]:
        """Get perpendicular axes from polygon edges."""
        axes = []
        n = len(polygon)
        for i in range(n):
            edge = polygon[(i + 1) % n] - polygon[i]
            normal = np.array([-edge[1], edge[0]])
            norm = np.linalg.norm(normal)
            if norm > 1e-10:
                axes.append(normal / norm)
        return axes

    def project(polygon: np.ndarray, axis: np.ndarray) -> tuple[float, float]:
        """Project polygon onto axis."""
        dots = polygon @ axis
        return float(dots.min()), float(dots.max())

    # Get all axes to test
    axes = get_axes(poly1) + get_axes(poly2)

    # Check for separating axis
    for axis in axes:
        min1, max1 = project(poly1, axis)
        min2, max2 = project(poly2, axis)

        # Check for gap
        if max1 < min2 or max2 < min1:
            return False  # Separating axis found

    return True  # No separating axis = collision


def check_boundary_collision(
    x: float,
    y: float,
    length: float,
    width: float,
    heading: float,
    boundary_polygon: np.ndarray,
    check_inside: bool = True,
) -> bool:
    """Check for collision with waterway boundary.

    Args:
        x, y: Ship center position
        length, width: Ship dimensions
        heading: Ship heading (degrees)
        boundary_polygon: Boundary vertices (N, 2)
        check_inside: If True, checks if ship is outside boundary

    Returns:
        True if ship collides with boundary (i.e., outside navigable area)
    """
    # Get ship corners
    ship_corners = get_ship_corners(x, y, length, width, heading)

    # Check if any corner is outside the boundary
    for corner in ship_corners:
        if not _point_in_polygon(corner[0], corner[1], boundary_polygon):
            return True

    # Also check ship center
    if check_inside and not _point_in_polygon(x, y, boundary_polygon):
        return True

    return False


def _point_in_polygon(x: float, y: float, polygon: np.ndarray) -> bool:
    """Check if point is inside polygon using ray casting.

    Args:
        x, y: Point coordinates
        polygon: Polygon vertices (N, 2), should be closed

    Returns:
        True if point is inside polygon
    """
    n = len(polygon)
    inside = False

    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-10) + xi):
            inside = not inside
        j = i

    return inside


def check_obstacle_collision(
    ship_x: float,
    ship_y: float,
    ship_length: float,
    ship_width: float,
    ship_heading: float,
    obstacle_x: float,
    obstacle_y: float,
    obstacle_radius: float,
    safety_margin: float = 0.0,
) -> bool:
    """Check for collision between ship and circular obstacle.

    Args:
        ship_*: Ship parameters
        obstacle_*: Obstacle parameters (circular)
        safety_margin: Additional margin

    Returns:
        True if ship collides with obstacle
    """
    # Get ship corners
    ship_corners = get_ship_corners(ship_x, ship_y, ship_length, ship_width, ship_heading)

    effective_radius = obstacle_radius + safety_margin

    # Check distance from obstacle to each ship edge and corner
    # First, check corners
    for corner in ship_corners:
        dist = np.sqrt((corner[0] - obstacle_x) ** 2 + (corner[1] - obstacle_y) ** 2)
        if dist < effective_radius:
            return True

    # Check if obstacle center is inside ship polygon
    if _point_in_polygon(obstacle_x, obstacle_y, ship_corners):
        return True

    # Check distance from obstacle center to each edge
    n = len(ship_corners)
    for i in range(n):
        p1 = ship_corners[i]
        p2 = ship_corners[(i + 1) % n]

        dist = _point_to_segment_distance(obstacle_x, obstacle_y, p1[0], p1[1], p2[0], p2[1])
        if dist < effective_radius:
            return True

    return False


def _point_to_segment_distance(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    """Compute distance from point to line segment.

    Args:
        px, py: Point coordinates
        x1, y1: Segment start
        x2, y2: Segment end

    Returns:
        Distance from point to segment
    """
    dx = x2 - x1
    dy = y2 - y1

    if dx == 0 and dy == 0:
        return np.sqrt((px - x1) ** 2 + (py - y1) ** 2)

    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))

    proj_x = x1 + t * dx
    proj_y = y1 + t * dy

    return np.sqrt((px - proj_x) ** 2 + (py - proj_y) ** 2)


def compute_min_distance(
    own_x: float,
    own_y: float,
    own_length: float,
    own_width: float,
    own_heading: float,
    target_x: float,
    target_y: float,
    target_length: float,
    target_width: float,
    target_heading: float,
) -> float:
    """Compute minimum distance between two ships.

    Uses the distance between closest points on ship hulls.

    Args:
        own_*: Own ship parameters
        target_*: Target ship parameters

    Returns:
        Minimum distance between ship hulls (meters)
    """
    own_corners = get_ship_corners(own_x, own_y, own_length, own_width, own_heading)
    target_corners = get_ship_corners(target_x, target_y, target_length, target_width, target_heading)

    min_dist = float("inf")

    # Check distance between each pair of edges
    for i in range(4):
        p1 = own_corners[i]
        p2 = own_corners[(i + 1) % 4]

        for j in range(4):
            q1 = target_corners[j]
            q2 = target_corners[(j + 1) % 4]

            # Distance from each point to the opposite edge
            d1 = _point_to_segment_distance(p1[0], p1[1], q1[0], q1[1], q2[0], q2[1])
            d2 = _point_to_segment_distance(p2[0], p2[1], q1[0], q1[1], q2[0], q2[1])
            d3 = _point_to_segment_distance(q1[0], q1[1], p1[0], p1[1], p2[0], p2[1])
            d4 = _point_to_segment_distance(q2[0], q2[1], p1[0], p1[1], p2[0], p2[1])

            min_dist = min(min_dist, d1, d2, d3, d4)

    # Also check corner-to-corner distances
    for own_corner in own_corners:
        for target_corner in target_corners:
            dist = np.sqrt(
                (own_corner[0] - target_corner[0]) ** 2 + (own_corner[1] - target_corner[1]) ** 2
            )
            min_dist = min(min_dist, dist)

    return min_dist


def get_ship_domain(
    length: float,
    width: float,
    speed: float,
    domain_type: Literal["fujii", "goodwin", "simple"] = "fujii",
) -> dict[str, float]:
    """Compute ship domain (safety zone) dimensions.

    Args:
        length: Ship length (meters)
        width: Ship width (meters)
        speed: Ship speed (m/s)
        domain_type: Domain model to use

    Returns:
        Dictionary with fore, aft, port, starboard dimensions
    """
    if domain_type == "fujii":
        # Fujii domain model (speed-dependent elliptical domain)
        # Based on Fujii & Tanaka (1971)
        L = length

        # Speed factor (domain grows with speed)
        speed_knots = speed * 1.944  # Convert m/s to knots
        speed_factor = max(1.0, speed_knots / 10.0)

        fore = 3.0 * L * speed_factor  # Ahead
        aft = 1.0 * L  # Astern
        port = 1.5 * L  # Port
        starboard = 1.5 * L  # Starboard

    elif domain_type == "goodwin":
        # Goodwin domain model (sector-based)
        # Based on Goodwin (1975)
        L = length

        # Speed-dependent radius
        speed_knots = speed * 1.944
        r = max(0.5, speed_knots / 12.0)  # nm

        # Convert to meters (1 nm ≈ 1852 m)
        r_m = r * 1852

        fore = r_m * 1.0  # Sector 1 (fore)
        aft = r_m * 0.5  # Sector 2 (aft)
        port = r_m * 0.7  # Port
        starboard = r_m * 0.85  # Starboard (give-way sector)

    else:  # simple
        # Simple fixed domain (multiples of ship length)
        fore = 4.0 * length
        aft = 2.0 * length
        port = 2.0 * width
        starboard = 2.0 * width

    return {
        "fore": fore,
        "aft": aft,
        "port": port,
        "starboard": starboard,
    }


def check_domain_intrusion(
    own_x: float,
    own_y: float,
    own_speed: float,
    own_heading: float,
    target_x: float,
    target_y: float,
    domain_type: Literal["fujii", "goodwin", "simple"] = "fujii",
    ship_length: float = 100.0,
    ship_width: float = 20.0,
) -> dict:
    """Check if target intrudes on own ship's domain.

    Args:
        own_*: Own ship parameters
        target_x, target_y: Target position
        domain_type: Domain model to use
        ship_length, ship_width: Ship dimensions for domain calculation

    Returns:
        Dictionary with intrusion status and level
    """
    # Get domain dimensions
    domain = get_ship_domain(ship_length, ship_width, own_speed, domain_type)

    # Compute relative position of target in ship-fixed frame
    dx = target_x - own_x
    dy = target_y - own_y

    # Rotate to ship frame (heading = 0 points to positive y in nautical convention)
    theta = np.radians(90 - own_heading)  # Convert to math angle
    cos_t = np.cos(-theta)  # Inverse rotation
    sin_t = np.sin(-theta)

    # In ship frame: x_ship = ahead, y_ship = port
    x_ship = dx * cos_t - dy * sin_t
    y_ship = dx * sin_t + dy * cos_t

    # Determine which sector target is in
    if x_ship >= 0:
        if y_ship >= 0:
            # Fore-port quadrant
            r_domain = np.sqrt(
                (domain["fore"] ** 2 * domain["port"] ** 2)
                / (domain["fore"] ** 2 * (y_ship / (x_ship + 1e-10)) ** 2 + domain["port"] ** 2)
            )
            direction = "fore-port"
        else:
            # Fore-starboard quadrant
            r_domain = np.sqrt(
                (domain["fore"] ** 2 * domain["starboard"] ** 2)
                / (
                    domain["fore"] ** 2 * (abs(y_ship) / (x_ship + 1e-10)) ** 2
                    + domain["starboard"] ** 2
                )
            )
            direction = "fore-starboard"
    else:
        if y_ship >= 0:
            # Aft-port quadrant
            r_domain = np.sqrt(
                (domain["aft"] ** 2 * domain["port"] ** 2)
                / (domain["aft"] ** 2 * (y_ship / (abs(x_ship) + 1e-10)) ** 2 + domain["port"] ** 2)
            )
            direction = "aft-port"
        else:
            # Aft-starboard quadrant
            r_domain = np.sqrt(
                (domain["aft"] ** 2 * domain["starboard"] ** 2)
                / (
                    domain["aft"] ** 2 * (abs(y_ship) / (abs(x_ship) + 1e-10)) ** 2
                    + domain["starboard"] ** 2
                )
            )
            direction = "aft-starboard"

    # Distance to target
    r_target = np.sqrt(x_ship**2 + y_ship**2)

    # Check intrusion
    intrusion = r_target < r_domain
    intrusion_level = max(0.0, min(1.0, 1.0 - r_target / (r_domain + 1e-10))) if intrusion else 0.0

    return {
        "intrusion": intrusion,
        "intrusion_level": intrusion_level,
        "direction": direction if intrusion else None,
        "distance": r_target,
        "domain_radius": r_domain,
    }
