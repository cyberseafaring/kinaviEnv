"""Waterway map utilities.

Provides functions for:
- Checking if position is in navigable area
- Computing distance to boundary
- Route projection and progress calculation
"""

from dataclasses import dataclass

import numpy as np

from ..core import EgoProgress, Position, Route, RouteWaypoint
from ..core.math import (
    Projector,
    distance_point_to_polygon_boundary,
    distance_point_to_polyline,
    point_in_polygon,
)


@dataclass
class WaterwayMap:
    """Represents a navigable waterway area.

    Contains the boundary polygon and provides spatial queries.
    """

    boundary: np.ndarray  # Nx2 array of boundary vertices (local coords)
    projector: Projector
    name: str = ""
    chart: object | None = None

    @classmethod
    def from_wgs84_polygon(
        cls,
        boundary_wgs84: np.ndarray,
        projector: Projector,
        name: str = "",
    ) -> "WaterwayMap":
        """Create map from WGS84 boundary polygon.

        Args:
            boundary_wgs84: Nx2 array of (lon, lat) vertices
            projector: Coordinate projector
            name: Optional name for the waterway
        """
        # Project to local coordinates
        boundary_local = np.zeros_like(boundary_wgs84)
        for i in range(len(boundary_wgs84)):
            x, y = projector.to_local(boundary_wgs84[i, 0], boundary_wgs84[i, 1])
            boundary_local[i] = [x, y]

        return cls(boundary=boundary_local, projector=projector, name=name)

    def is_navigable(self, position: Position) -> bool:
        """Check if position is within navigable area.

        Args:
            position: Position in local coordinates

        Returns:
            True if position is inside the navigable boundary
        """
        if self.chart:
            context = self.chart.describe((position.x, position.y))
            if context["on_land"] or not context["in_extent"]:
                return False
        return point_in_polygon(position.x, position.y, self.boundary)

    def distance_to_boundary(self, position: Position) -> float:
        """Compute distance to nearest boundary.

        Args:
            position: Position in local coordinates

        Returns:
            Distance in meters. Positive if inside, negative if outside.
        """
        dist = distance_point_to_polygon_boundary(position.x, position.y, self.boundary)
        # Convention: positive inside, negative outside
        if self.chart:
            context = self.chart.describe((position.x, position.y))
            margin = context["land_distance_m"]
            return min(-dist, -margin if context["on_land"] else margin)
        return -dist

    def get_boundary_points(self) -> np.ndarray:
        """Get boundary vertices for visualization."""
        return self.boundary.copy()

    def get_bounding_box(self) -> tuple[float, float, float, float]:
        """Get bounding box of the waterway.

        Returns:
            (min_x, min_y, max_x, max_y)
        """
        return (
            float(np.min(self.boundary[:, 0])),
            float(np.min(self.boundary[:, 1])),
            float(np.max(self.boundary[:, 0])),
            float(np.max(self.boundary[:, 1])),
        )


class RouteTracker:
    """Tracks progress along a route."""

    def __init__(self, route: Route):
        """Initialize route tracker.

        Args:
            route: The route to track
        """
        self.route = route
        self._waypoints = np.array([[wp.position.x, wp.position.y] for wp in route.waypoints])
        self._total_length = route.total_length

        # Precompute segment lengths
        self._segment_lengths = []
        self._cumulative_lengths = [0.0]
        for i in range(len(self._waypoints) - 1):
            seg_len = np.linalg.norm(self._waypoints[i + 1] - self._waypoints[i])
            self._segment_lengths.append(seg_len)
            self._cumulative_lengths.append(self._cumulative_lengths[-1] + seg_len)

    def compute_progress(self, position: Position) -> EgoProgress:
        """Compute progress information for a position.

        Args:
            position: Current position

        Returns:
            EgoProgress with progress metrics
        """
        # Find closest point on route
        dist, seg_idx, closest_x, closest_y = distance_point_to_polyline(
            position.x, position.y, self._waypoints
        )

        # Compute cross-track error (signed)
        # Positive = right of route, negative = left
        cross_track = self._compute_cross_track_error(position, seg_idx)

        # Compute along-track distance
        seg_start = self._waypoints[seg_idx]
        along_seg = np.sqrt((closest_x - seg_start[0]) ** 2 + (closest_y - seg_start[1]) ** 2)
        along_track = self._cumulative_lengths[seg_idx] + along_seg

        # Progress fraction
        progress = along_track / self._total_length if self._total_length > 0 else 0.0
        progress = np.clip(progress, 0.0, 1.0)

        # Distance to next waypoint
        next_wp_idx = min(seg_idx + 1, len(self._waypoints) - 1)
        dist_to_next = np.sqrt(
            (self._waypoints[next_wp_idx, 0] - position.x) ** 2
            + (self._waypoints[next_wp_idx, 1] - position.y) ** 2
        )

        return EgoProgress(
            current_waypoint_idx=next_wp_idx,
            distance_to_next=float(dist_to_next),
            cross_track_error=float(cross_track),
            along_track_distance=float(along_track),
            progress_fraction=float(progress),
        )

    def _compute_cross_track_error(
        self,
        position: Position,
        segment_idx: int,
    ) -> float:
        """Compute signed cross-track error.

        Positive = starboard (right) of route
        Negative = port (left) of route
        """
        if segment_idx >= len(self._waypoints) - 1:
            segment_idx = len(self._waypoints) - 2

        p1 = self._waypoints[segment_idx]
        p2 = self._waypoints[segment_idx + 1]

        # Route direction vector
        route_dx = p2[0] - p1[0]
        route_dy = p2[1] - p1[1]
        route_len = np.sqrt(route_dx**2 + route_dy**2)

        if route_len < 1e-6:
            return 0.0

        # Position relative to segment start
        rel_x = position.x - p1[0]
        rel_y = position.y - p1[1]

        # Cross product gives signed perpendicular distance
        # Positive if position is to the right of the route direction
        cross = (rel_x * route_dy - rel_y * route_dx) / route_len

        return float(cross)

    def get_waypoint_heading(self, waypoint_idx: int) -> float:
        """Get heading from one waypoint to the next.

        Args:
            waypoint_idx: Index of starting waypoint

        Returns:
            Heading in degrees (0=North, clockwise)
        """
        if waypoint_idx >= len(self._waypoints) - 1:
            waypoint_idx = len(self._waypoints) - 2

        p1 = self._waypoints[waypoint_idx]
        p2 = self._waypoints[waypoint_idx + 1]

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        heading = np.degrees(np.arctan2(dx, dy))
        return float(heading % 360.0)

    def get_remaining_distance(self, position: Position) -> float:
        """Get remaining distance to goal."""
        progress = self.compute_progress(position)
        return self._total_length - progress.along_track_distance


def create_route_from_waypoints(
    waypoints: list[tuple[float, float]],
    name: str = "",
) -> Route:
    """Create a route from a list of (x, y) waypoints.

    Args:
        waypoints: List of (x, y) tuples in local coordinates
        name: Optional route name

    Returns:
        Route object
    """
    return Route(
        waypoints=[RouteWaypoint(Position(x, y)) for x, y in waypoints],
        name=name,
    )


def generate_route_along_waterway(
    waterway: WaterwayMap,
    start_position: Position,
    end_position: Position,
    n_waypoints: int = 5,
) -> Route:
    """Generate a simple route along the waterway.

    Creates waypoints by linear interpolation between start and end,
    staying within the navigable area.

    Args:
        waterway: The waterway map
        start_position: Starting position
        end_position: Ending position
        n_waypoints: Number of waypoints including start and end

    Returns:
        Generated route
    """
    waypoints = []

    for i in range(n_waypoints):
        t = i / (n_waypoints - 1) if n_waypoints > 1 else 0
        x = start_position.x + t * (end_position.x - start_position.x)
        y = start_position.y + t * (end_position.y - start_position.y)

        # Check if inside navigable area
        pos = Position(x, y)
        if not waterway.is_navigable(pos):
            # Try to adjust toward center
            center_x = np.mean(waterway.boundary[:, 0])
            center_y = np.mean(waterway.boundary[:, 1])
            x = 0.8 * x + 0.2 * center_x
            y = 0.8 * y + 0.2 * center_y

        waypoints.append(RouteWaypoint(Position(x, y)))

    return Route(waypoints=waypoints, name="generated_route")
