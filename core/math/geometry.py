"""Basic geometry utilities.

Provides functions for point-in-polygon tests, distance calculations,
and bounding box operations.
"""

import numpy as np


def point_in_polygon(
    px: float,
    py: float,
    polygon: np.ndarray,
) -> bool:
    """Test if a point is inside a polygon.

    Uses ray casting algorithm.

    Args:
        px, py: Point coordinates.
        polygon: Nx2 array of polygon vertices.

    Returns:
        True if point is inside polygon.
    """
    n = len(polygon)
    inside = False

    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside

        j = i

    return inside


def point_in_polygon_batch(
    points: np.ndarray,
    polygon: np.ndarray,
) -> np.ndarray:
    """Test if multiple points are inside a polygon.

    Args:
        points: Mx2 array of point coordinates.
        polygon: Nx2 array of polygon vertices.

    Returns:
        Boolean array of length M.
    """
    return np.array([point_in_polygon(p[0], p[1], polygon) for p in points])


def distance_point_to_segment(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[float, float, float]:
    """Compute shortest distance from point to line segment.

    Args:
        px, py: Point coordinates.
        x1, y1: Segment start.
        x2, y2: Segment end.

    Returns:
        Tuple of (distance, closest_x, closest_y).
    """
    # Vector from segment start to end
    dx = x2 - x1
    dy = y2 - y1

    # Length squared
    seg_len_sq = dx * dx + dy * dy

    if seg_len_sq < 1e-10:
        # Degenerate segment (point)
        dist = np.sqrt((px - x1) ** 2 + (py - y1) ** 2)
        return float(dist), x1, y1

    # Parameter t for projection onto line
    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / seg_len_sq))

    # Closest point on segment
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy

    dist = np.sqrt((px - closest_x) ** 2 + (py - closest_y) ** 2)
    return float(dist), float(closest_x), float(closest_y)


def distance_point_to_polyline(
    px: float,
    py: float,
    polyline: np.ndarray,
) -> tuple[float, int, float, float]:
    """Compute shortest distance from point to polyline.

    Args:
        px, py: Point coordinates.
        polyline: Nx2 array of polyline vertices.

    Returns:
        Tuple of (distance, segment_index, closest_x, closest_y).
    """
    min_dist = float("inf")
    min_segment = 0
    closest_x, closest_y = polyline[0]

    for i in range(len(polyline) - 1):
        dist, cx, cy = distance_point_to_segment(
            px,
            py,
            polyline[i, 0],
            polyline[i, 1],
            polyline[i + 1, 0],
            polyline[i + 1, 1],
        )
        if dist < min_dist:
            min_dist = dist
            min_segment = i
            closest_x = cx
            closest_y = cy

    return float(min_dist), min_segment, float(closest_x), float(closest_y)


def distance_point_to_polygon_boundary(
    px: float,
    py: float,
    polygon: np.ndarray,
) -> float:
    """Compute shortest distance from point to polygon boundary.

    Args:
        px, py: Point coordinates.
        polygon: Nx2 array of polygon vertices.

    Returns:
        Distance to nearest boundary edge (negative if inside, positive if outside).
    """
    n = len(polygon)
    min_dist = float("inf")

    for i in range(n):
        j = (i + 1) % n
        dist, _, _ = distance_point_to_segment(
            px,
            py,
            polygon[i, 0],
            polygon[i, 1],
            polygon[j, 0],
            polygon[j, 1],
        )
        min_dist = min(min_dist, dist)

    # Make distance negative if point is inside
    if point_in_polygon(px, py, polygon):
        return -min_dist

    return min_dist


def bounding_box(points: np.ndarray) -> tuple[float, float, float, float]:
    """Compute axis-aligned bounding box.

    Args:
        points: Nx2 array of points.

    Returns:
        Tuple of (min_x, min_y, max_x, max_y).
    """
    return (
        float(np.min(points[:, 0])),
        float(np.min(points[:, 1])),
        float(np.max(points[:, 0])),
        float(np.max(points[:, 1])),
    )


def bounding_box_contains(
    bbox: tuple[float, float, float, float],
    x: float,
    y: float,
) -> bool:
    """Test if point is inside bounding box.

    Args:
        bbox: (min_x, min_y, max_x, max_y).
        x, y: Point coordinates.

    Returns:
        True if point is inside box.
    """
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


def bounding_box_intersects(
    bbox1: tuple[float, float, float, float],
    bbox2: tuple[float, float, float, float],
) -> bool:
    """Test if two bounding boxes intersect.

    Args:
        bbox1, bbox2: (min_x, min_y, max_x, max_y).

    Returns:
        True if boxes intersect.
    """
    return not (
        bbox1[2] < bbox2[0]  # bbox1 is left of bbox2
        or bbox1[0] > bbox2[2]  # bbox1 is right of bbox2
        or bbox1[3] < bbox2[1]  # bbox1 is below bbox2
        or bbox1[1] > bbox2[3]  # bbox1 is above bbox2
    )


def oriented_bounding_box(
    center_x: float,
    center_y: float,
    length: float,
    width: float,
    heading: float,
) -> np.ndarray:
    """Compute oriented bounding box corners.

    Args:
        center_x, center_y: Box center.
        length: Box length (along heading).
        width: Box width (perpendicular to heading).
        heading: Heading in degrees (0 = North, clockwise).

    Returns:
        4x2 array of corner coordinates.
    """
    # Half dimensions
    half_length = length / 2.0
    half_width = width / 2.0

    # Heading in radians (nautical: 0 = North, clockwise)
    heading_rad = np.radians(heading)
    cos_h = np.cos(heading_rad)
    sin_h = np.sin(heading_rad)

    # Local corners (length along y-axis in local coords, width along x-axis)
    local_corners = np.array(
        [
            [-half_width, half_length],  # Front-left
            [half_width, half_length],  # Front-right
            [half_width, -half_length],  # Rear-right
            [-half_width, -half_length],  # Rear-left
        ]
    )

    # Rotation matrix for nautical heading
    # (x' = x*cos + y*sin, y' = -x*sin + y*cos for CCW rotation)
    # For nautical heading (CW from North), we use:
    rot_matrix = np.array(
        [
            [cos_h, sin_h],
            [-sin_h, cos_h],
        ]
    )

    # Actually for nautical: x = east, y = north, heading 0 = north
    # Forward direction is (sin(h), cos(h))
    # Starboard direction is (cos(h), -sin(h))

    # Local corners in ship frame: x_local = starboard, y_local = forward
    # Transform to world: x_world = x_local*cos(h) + y_local*sin(h)
    #                     y_world = -x_local*sin(h) + y_local*cos(h)

    corners = np.zeros((4, 2))
    for i, (lx, ly) in enumerate(local_corners):
        corners[i, 0] = center_x + lx * cos_h + ly * sin_h
        corners[i, 1] = center_y - lx * sin_h + ly * cos_h

    return corners


def obb_collision(
    center1: tuple[float, float],
    length1: float,
    width1: float,
    heading1: float,
    center2: tuple[float, float],
    length2: float,
    width2: float,
    heading2: float,
) -> bool:
    """Test if two oriented bounding boxes collide.

    Uses Separating Axis Theorem (SAT).

    Args:
        center1, length1, width1, heading1: First OBB parameters.
        center2, length2, width2, heading2: Second OBB parameters.

    Returns:
        True if OBBs overlap.
    """
    # Get corners
    corners1 = oriented_bounding_box(center1[0], center1[1], length1, width1, heading1)
    corners2 = oriented_bounding_box(center2[0], center2[1], length2, width2, heading2)

    # Get edge normals (perpendicular to each edge)
    def get_axes(corners: np.ndarray) -> list[np.ndarray]:
        axes = []
        for i in range(4):
            edge = corners[(i + 1) % 4] - corners[i]
            # Normal (perpendicular)
            normal = np.array([-edge[1], edge[0]])
            norm = np.linalg.norm(normal)
            if norm > 1e-10:
                axes.append(normal / norm)
        return axes

    axes = get_axes(corners1) + get_axes(corners2)

    # Project all corners onto each axis
    def project(corners: np.ndarray, axis: np.ndarray) -> tuple[float, float]:
        projections = np.dot(corners, axis)
        return float(np.min(projections)), float(np.max(projections))

    # Check for separation on each axis
    for axis in axes:
        min1, max1 = project(corners1, axis)
        min2, max2 = project(corners2, axis)

        # Check for separation
        if max1 < min2 or max2 < min1:
            return False  # Separating axis found, no collision

    return True  # No separating axis, collision detected


def circle_collision(
    x1: float,
    y1: float,
    r1: float,
    x2: float,
    y2: float,
    r2: float,
) -> bool:
    """Test if two circles collide.

    Args:
        x1, y1, r1: First circle center and radius.
        x2, y2, r2: Second circle center and radius.

    Returns:
        True if circles overlap.
    """
    dist_sq = (x2 - x1) ** 2 + (y2 - y1) ** 2
    radius_sum = r1 + r2
    return dist_sq <= radius_sum * radius_sum


def ellipse_contains_point(
    px: float,
    py: float,
    center_x: float,
    center_y: float,
    semi_major: float,
    semi_minor: float,
    rotation: float,
) -> bool:
    """Test if point is inside rotated ellipse.

    Args:
        px, py: Point coordinates.
        center_x, center_y: Ellipse center.
        semi_major, semi_minor: Semi-axis lengths.
        rotation: Rotation angle in degrees (nautical convention).

    Returns:
        True if point is inside ellipse.
    """
    # Translate to ellipse center
    dx = px - center_x
    dy = py - center_y

    # Rotate to ellipse frame
    rot_rad = np.radians(rotation)
    cos_r = np.cos(rot_rad)
    sin_r = np.sin(rot_rad)

    # For nautical heading rotation
    local_x = dx * cos_r - dy * sin_r
    local_y = dx * sin_r + dy * cos_r

    # Check if inside ellipse
    return (local_x / semi_major) ** 2 + (local_y / semi_minor) ** 2 <= 1.0
