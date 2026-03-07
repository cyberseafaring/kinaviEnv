"""Fast spatial indexing for real-time collision avoidance queries.

Implements grid-based spatial index for O(1) neighbor queries.
Optimized for dynamic ship positions with frequent updates.
"""

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class GridSpatialIndex:
    """Grid-based spatial index for fast range queries.

    Uses uniform grid cells for O(1) insertion/deletion and O(k) range queries,
    where k is the number of objects in the query range.

    Much faster than R-tree for dynamic scenarios with frequent updates.
    """

    def __init__(
        self,
        bounds: tuple[float, float, float, float],
        cell_size: float = 500.0,
    ):
        """Initialize grid spatial index.

        Args:
            bounds: (min_x, min_y, max_x, max_y) in meters (local coordinates)
            cell_size: Grid cell size in meters (default 500m)
        """
        self.min_x, self.min_y, self.max_x, self.max_y = bounds
        self.cell_size = cell_size

        # Compute grid dimensions
        self.width = self.max_x - self.min_x
        self.height = self.max_y - self.min_y
        self.cols = int(np.ceil(self.width / cell_size))
        self.rows = int(np.ceil(self.height / cell_size))

        # Grid storage: dict of (row, col) -> list of objects
        self.grid: dict[tuple[int, int], list[Any]] = {}

        # Object -> cell mapping for fast updates
        self.object_cells: dict[int, tuple[int, int]] = {}

        logger.info(
            f"GridSpatialIndex initialized: "
            f"{self.cols}x{self.rows} cells, cell_size={cell_size}m"
        )

    def _get_cell(self, x: float, y: float) -> tuple[int, int]:
        """Get grid cell for position.

        Args:
            x, y: Position in meters (local coordinates)

        Returns:
            (row, col) tuple
        """
        col = int((x - self.min_x) / self.cell_size)
        row = int((y - self.min_y) / self.cell_size)

        # Clamp to grid bounds
        col = max(0, min(col, self.cols - 1))
        row = max(0, min(row, self.rows - 1))

        return (row, col)

    def insert(self, obj_id: int, x: float, y: float, data: Any = None) -> None:
        """Insert object into spatial index.

        Args:
            obj_id: Unique object identifier
            x, y: Position in meters
            data: Optional object data to store
        """
        cell = self._get_cell(x, y)

        # Remove from old cell if exists
        if obj_id in self.object_cells:
            old_cell = self.object_cells[obj_id]
            if old_cell in self.grid:
                self.grid[old_cell] = [
                    obj for obj in self.grid[old_cell] if obj[0] != obj_id
                ]
                if not self.grid[old_cell]:
                    del self.grid[old_cell]

        # Add to new cell
        if cell not in self.grid:
            self.grid[cell] = []

        self.grid[cell].append((obj_id, x, y, data))
        self.object_cells[obj_id] = cell

    def remove(self, obj_id: int) -> None:
        """Remove object from spatial index.

        Args:
            obj_id: Object identifier
        """
        if obj_id not in self.object_cells:
            return

        cell = self.object_cells[obj_id]
        if cell in self.grid:
            self.grid[cell] = [obj for obj in self.grid[cell] if obj[0] != obj_id]
            if not self.grid[cell]:
                del self.grid[cell]

        del self.object_cells[obj_id]

    def query_range(
        self,
        x: float,
        y: float,
        radius: float,
    ) -> list[tuple[int, float, float, Any]]:
        """Query objects within radius of position.

        Args:
            x, y: Query position in meters
            radius: Query radius in meters

        Returns:
            List of (obj_id, x, y, data) tuples within radius
        """
        # Determine cells to search
        cell_radius = int(np.ceil(radius / self.cell_size))
        center_cell = self._get_cell(x, y)

        results = []
        radius_sq = radius * radius

        # Search neighboring cells
        for dr in range(-cell_radius, cell_radius + 1):
            for dc in range(-cell_radius, cell_radius + 1):
                row = center_cell[0] + dr
                col = center_cell[1] + dc

                # Check bounds
                if row < 0 or row >= self.rows or col < 0 or col >= self.cols:
                    continue

                cell = (row, col)
                if cell not in self.grid:
                    continue

                # Check objects in cell
                for obj_id, obj_x, obj_y, data in self.grid[cell]:
                    dx = obj_x - x
                    dy = obj_y - y
                    dist_sq = dx * dx + dy * dy

                    if dist_sq <= radius_sq:
                        results.append((obj_id, obj_x, obj_y, data))

        return results

    def query_k_nearest(
        self,
        x: float,
        y: float,
        k: int = 10,
        max_radius: float = 10000.0,
    ) -> list[tuple[int, float, float, Any, float]]:
        """Query k nearest objects.

        Args:
            x, y: Query position in meters
            k: Number of nearest neighbors
            max_radius: Maximum search radius in meters

        Returns:
            List of (obj_id, x, y, data, distance) tuples, sorted by distance
        """
        # Query range
        candidates = self.query_range(x, y, max_radius)

        if not candidates:
            return []

        # Compute distances
        with_distances = []
        for obj_id, obj_x, obj_y, data in candidates:
            dx = obj_x - x
            dy = obj_y - y
            dist = np.sqrt(dx * dx + dy * dy)
            with_distances.append((obj_id, obj_x, obj_y, data, dist))

        # Sort by distance and take k nearest
        with_distances.sort(key=lambda item: item[4])
        return with_distances[:k]

    def clear(self) -> None:
        """Clear all objects from index."""
        self.grid.clear()
        self.object_cells.clear()

    def get_stats(self) -> dict[str, Any]:
        """Get index statistics.

        Returns:
            Statistics dictionary
        """
        num_objects = len(self.object_cells)
        num_cells = len(self.grid)
        objects_per_cell = num_objects / num_cells if num_cells > 0 else 0

        return {
            "num_objects": num_objects,
            "num_cells": num_cells,
            "total_cells": self.rows * self.cols,
            "occupancy_rate": num_cells / (self.rows * self.cols),
            "avg_objects_per_cell": objects_per_cell,
        }


class CircularBuffer:
    """Circular buffer for efficient viewport history tracking.

    Keeps track of recent positions for predictive loading.
    """

    def __init__(self, capacity: int = 100):
        """Initialize circular buffer.

        Args:
            capacity: Maximum number of positions to store
        """
        self.capacity = capacity
        self.buffer = np.zeros((capacity, 2), dtype=np.float32)
        self.size = 0
        self.index = 0

    def push(self, x: float, y: float) -> None:
        """Add position to buffer.

        Args:
            x, y: Position in meters
        """
        self.buffer[self.index] = [x, y]
        self.index = (self.index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def get_recent(self, n: int = 10) -> np.ndarray:
        """Get n most recent positions.

        Args:
            n: Number of positions to retrieve

        Returns:
            Array of shape (min(n, size), 2)
        """
        n = min(n, self.size)
        if n == 0:
            return np.zeros((0, 2), dtype=np.float32)

        # Get positions in reverse order (most recent first)
        indices = [(self.index - 1 - i) % self.capacity for i in range(n)]
        return self.buffer[indices]

    def estimate_velocity(self) -> tuple[float, float]:
        """Estimate current velocity from recent positions.

        Returns:
            (vx, vy) in m/s, or (0, 0) if insufficient data
        """
        if self.size < 2:
            return (0.0, 0.0)

        # Use last 5 positions for smoothing
        recent = self.get_recent(min(5, self.size))

        # Simple finite difference
        if len(recent) >= 2:
            # Assume 0.1s between updates (10 Hz)
            dt = 0.1 * (len(recent) - 1)
            dx = recent[0, 0] - recent[-1, 0]
            dy = recent[0, 1] - recent[-1, 1]
            return (dx / dt, dy / dt)

        return (0.0, 0.0)


class ViewportPredictor:
    """Predict future viewport for prefetching data.

    Uses velocity estimation to prefetch data ahead of ship movement.
    """

    def __init__(self, lookahead_time: float = 5.0):
        """Initialize viewport predictor.

        Args:
            lookahead_time: How far ahead to predict (seconds)
        """
        self.lookahead_time = lookahead_time
        self.position_buffer = CircularBuffer(capacity=100)

    def update(self, x: float, y: float) -> None:
        """Update with new position.

        Args:
            x, y: Current position in meters
        """
        self.position_buffer.push(x, y)

    def predict_viewport(
        self,
        current_x: float,
        current_y: float,
        viewport_radius: float,
    ) -> tuple[float, float, float]:
        """Predict future viewport center and radius.

        Args:
            current_x, current_y: Current position
            viewport_radius: Current viewport radius

        Returns:
            (predicted_x, predicted_y, expanded_radius) tuple
        """
        # Estimate velocity
        vx, vy = self.position_buffer.estimate_velocity()

        # Predict position
        predicted_x = current_x + vx * self.lookahead_time
        predicted_y = current_y + vy * self.lookahead_time

        # Expand radius to cover movement
        movement_dist = np.sqrt(vx * vx + vy * vy) * self.lookahead_time
        expanded_radius = viewport_radius + movement_dist

        return (predicted_x, predicted_y, expanded_radius)
