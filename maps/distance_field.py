"""Fast distance field for ENC boundary queries.

Pre-computes signed distance field (SDF) for O(1) boundary distance queries.
Critical for real-time collision avoidance without geometry computation overhead.
"""

import logging
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

logger = logging.getLogger(__name__)


class DistanceField:
    """Signed distance field for fast boundary distance queries.

    Pre-computes distance to navigable boundary on a uniform grid.
    Provides O(1) bilinear interpolation queries.

    Positive distance = inside navigable area
    Negative distance = outside navigable area (collision zone)
    """

    def __init__(
        self,
        bounds: tuple[float, float, float, float],
        resolution: float = 10.0,
    ):
        """Initialize distance field.

        Args:
            bounds: (min_x, min_y, max_x, max_y) in meters (local coordinates)
            resolution: Grid resolution in meters (default 10m)
        """
        self.min_x, self.min_y, self.max_x, self.max_y = bounds
        self.resolution = resolution

        # Compute grid dimensions
        self.width = self.max_x - self.min_x
        self.height = self.max_y - self.min_y
        self.cols = int(np.ceil(self.width / resolution))
        self.rows = int(np.ceil(self.height / resolution))

        # Distance field grid (to be computed)
        self.distance_grid: np.ndarray | None = None

        logger.info(
            f"DistanceField initialized: "
            f"{self.cols}x{self.rows} grid, resolution={resolution}m"
        )

    def compute_from_polygon(self, boundary_polygon: np.ndarray) -> None:
        """Compute distance field from navigable boundary polygon.

        Args:
            boundary_polygon: Polygon vertices (N, 2) in local coordinates (meters)
        """
        logger.info("Computing distance field from boundary polygon...")

        # Create binary mask: 1 = inside navigable area, 0 = outside
        mask = self._rasterize_polygon(boundary_polygon)

        # Compute distance transforms
        dist_inside = distance_transform_edt(mask)
        dist_outside = distance_transform_edt(1 - mask)

        # Signed distance: positive inside, negative outside
        self.distance_grid = dist_inside - dist_outside
        self.distance_grid *= self.resolution  # Convert to meters

        logger.info(
            f"Distance field computed: "
            f"range [{self.distance_grid.min():.1f}, {self.distance_grid.max():.1f}]m"
        )

    def _rasterize_polygon(self, polygon: np.ndarray) -> np.ndarray:
        """Rasterize polygon to binary mask.

        Args:
            polygon: Polygon vertices (N, 2) in meters

        Returns:
            Binary mask (rows, cols) where 1 = inside polygon
        """
        from matplotlib.path import Path as MplPath

        # Create grid coordinates
        x_coords = np.linspace(self.min_x, self.max_x, self.cols)
        y_coords = np.linspace(self.min_y, self.max_y, self.rows)
        xx, yy = np.meshgrid(x_coords, y_coords)

        # Flatten grid
        points = np.c_[xx.ravel(), yy.ravel()]

        # Create polygon path
        path = MplPath(polygon)

        # Check if points are inside
        mask = path.contains_points(points)
        mask = mask.reshape((self.rows, self.cols))

        return mask.astype(np.uint8)

    def query_distance(self, x: float, y: float) -> float:
        """Query signed distance at position (bilinear interpolation).

        Args:
            x, y: Position in meters (local coordinates)

        Returns:
            Signed distance in meters:
            - Positive = inside navigable area
            - Negative = outside (collision zone)
            - Value indicates distance to nearest boundary
        """
        if self.distance_grid is None:
            raise ValueError("Distance field not computed. Call compute_from_polygon() first.")

        # Convert to grid coordinates
        grid_x = (x - self.min_x) / self.resolution
        grid_y = (y - self.min_y) / self.resolution

        # Clamp to grid bounds
        grid_x = np.clip(grid_x, 0, self.cols - 1)
        grid_y = np.clip(grid_y, 0, self.rows - 1)

        # Bilinear interpolation
        x0 = int(np.floor(grid_x))
        y0 = int(np.floor(grid_y))
        x1 = min(x0 + 1, self.cols - 1)
        y1 = min(y0 + 1, self.rows - 1)

        fx = grid_x - x0
        fy = grid_y - y0

        # Get values at corners
        c00 = self.distance_grid[y0, x0]
        c10 = self.distance_grid[y0, x1]
        c01 = self.distance_grid[y1, x0]
        c11 = self.distance_grid[y1, x1]

        # Bilinear interpolation
        c0 = c00 * (1 - fx) + c10 * fx
        c1 = c01 * (1 - fx) + c11 * fx
        distance = c0 * (1 - fy) + c1 * fy

        return float(distance)

    def query_batch(self, positions: np.ndarray) -> np.ndarray:
        """Query distances for multiple positions (vectorized).

        Args:
            positions: Array of shape (N, 2) in meters

        Returns:
            Distances array of shape (N,)
        """
        if self.distance_grid is None:
            raise ValueError("Distance field not computed.")

        # Convert to grid coordinates
        grid_coords = (positions - np.array([self.min_x, self.min_y])) / self.resolution

        # Clamp
        grid_coords[:, 0] = np.clip(grid_coords[:, 0], 0, self.cols - 1)
        grid_coords[:, 1] = np.clip(grid_coords[:, 1], 0, self.rows - 1)

        # Bilinear interpolation (vectorized)
        x0 = np.floor(grid_coords[:, 0]).astype(int)
        y0 = np.floor(grid_coords[:, 1]).astype(int)
        x1 = np.minimum(x0 + 1, self.cols - 1)
        y1 = np.minimum(y0 + 1, self.rows - 1)

        fx = grid_coords[:, 0] - x0
        fy = grid_coords[:, 1] - y0

        # Get corner values
        c00 = self.distance_grid[y0, x0]
        c10 = self.distance_grid[y0, x1]
        c01 = self.distance_grid[y1, x0]
        c11 = self.distance_grid[y1, x1]

        # Interpolate
        c0 = c00 * (1 - fx) + c10 * fx
        c1 = c01 * (1 - fx) + c11 * fx
        distances = c0 * (1 - fy) + c1 * fy

        return distances

    def is_navigable(self, x: float, y: float, safety_margin: float = 50.0) -> bool:
        """Check if position is in navigable area with safety margin.

        Args:
            x, y: Position in meters
            safety_margin: Minimum distance from boundary (meters)

        Returns:
            True if position is safely navigable
        """
        distance = self.query_distance(x, y)
        return distance >= safety_margin

    def save(self, filepath: str | Path) -> None:
        """Save distance field to file.

        Args:
            filepath: Path to save .npz file
        """
        if self.distance_grid is None:
            raise ValueError("Distance field not computed.")

        np.savez_compressed(
            filepath,
            distance_grid=self.distance_grid,
            bounds=np.array([self.min_x, self.min_y, self.max_x, self.max_y]),
            resolution=self.resolution,
        )

        logger.info(f"Distance field saved to {filepath}")

    @classmethod
    def load(cls, filepath: str | Path) -> "DistanceField":
        """Load distance field from file.

        Args:
            filepath: Path to .npz file

        Returns:
            Loaded DistanceField instance
        """
        data = np.load(filepath)

        bounds = tuple(data["bounds"])
        resolution = float(data["resolution"])

        df = cls(bounds=bounds, resolution=resolution)
        df.distance_grid = data["distance_grid"]

        logger.info(f"Distance field loaded from {filepath}")

        return df

    def get_gradient(self, x: float, y: float, epsilon: float = 1.0) -> tuple[float, float]:
        """Compute distance field gradient (direction to nearest boundary).

        Args:
            x, y: Position in meters
            epsilon: Finite difference step size

        Returns:
            (grad_x, grad_y) normalized gradient vector pointing towards boundary
        """
        # Finite difference
        d_center = self.query_distance(x, y)
        d_right = self.query_distance(x + epsilon, y)
        d_up = self.query_distance(x, y + epsilon)

        grad_x = (d_right - d_center) / epsilon
        grad_y = (d_up - d_center) / epsilon

        # Normalize
        magnitude = np.sqrt(grad_x * grad_x + grad_y * grad_y)
        if magnitude > 1e-6:
            grad_x /= magnitude
            grad_y /= magnitude

        return (grad_x, grad_y)

    def visualize(self, output_path: str | None = None) -> None:
        """Visualize distance field.

        Args:
            output_path: Optional path to save figure
        """
        if self.distance_grid is None:
            raise ValueError("Distance field not computed.")

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 8))

        # Show distance field
        extent = [self.min_x, self.max_x, self.min_y, self.max_y]
        im = ax.imshow(
            self.distance_grid,
            extent=extent,
            origin="lower",
            cmap="RdYlGn",
            vmin=-200,
            vmax=200,
        )

        # Contour lines
        x_coords = np.linspace(self.min_x, self.max_x, self.cols)
        y_coords = np.linspace(self.min_y, self.max_y, self.rows)
        contours = ax.contour(
            x_coords,
            y_coords,
            self.distance_grid,
            levels=[-100, -50, 0, 50, 100],
            colors="black",
            linewidths=0.5,
        )
        ax.clabel(contours, inline=True, fontsize=8)

        plt.colorbar(im, ax=ax, label="Signed Distance (m)")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title("ENC Boundary Distance Field")
        ax.grid(True, alpha=0.3)

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Visualization saved to {output_path}")
        else:
            plt.show()
