"""ENC data loader with database backend and local caching.

Provides loading of Electronic Navigational Chart (ENC) data from:
1. PostgreSQL/PostGIS database backend (primary)
2. Local cache files (.npz format) for offline use

The store manages:
- Navigable area boundaries
- Static obstacles (if available)
- Area metadata (bbox, name, etc.)
"""

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class ENCStore:
    """ENC data loading and caching.

    Example:
        # From database
        store = ENCStore(backend="db", db_config={"host": "localhost"})
        data = store.load_area("area_09")

        # From cache
        store = ENCStore(backend="cache")
        data = store.load_area("area_09")
    """

    def __init__(
        self,
        backend: str = "db",
        db_config: dict[str, Any] | None = None,
        cache_dir: str | Path | None = None,
    ):
        """Initialize ENC store.

        Args:
            backend: Backend type - "db" for database, "cache" for local files
            db_config: Database configuration (host, port, user, password, database)
            cache_dir: Directory for cached .npz files (default: ~/.cache/waterway_env/enc_pack_v1)
        """
        self.backend_type = backend
        self.db_config = db_config or {}

        # Setup cache directory
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "waterway_env" / "enc_pack_v1"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Backend instance (lazy initialization)
        self._backend = None

        logger.info(f"ENCStore initialized with backend={backend}, cache_dir={self.cache_dir}")

    def _get_backend(self):
        """Get or create backend instance."""
        if self._backend is None:
            if self.backend_type == "db":
                from ..backends import create_db_backend

                self._backend = create_db_backend(**self.db_config)
                if not self._backend.connect():
                    raise ConnectionError(
                        f"Failed to connect to database. Config: {self.db_config}"
                    )
                logger.info("Connected to ENC database backend")
            elif self.backend_type == "cache":
                # Cache-only mode, no backend needed
                logger.info("Using cache-only mode (no database connection)")
            else:
                raise ValueError(f"Unknown backend type: {self.backend_type}")

        return self._backend

    def load_area(self, area_id: str, use_cache: bool = True) -> dict[str, Any]:
        """Load ENC data for specified area.

        Args:
            area_id: Training area identifier (e.g., "area_09")
            use_cache: Try to load from cache first, fallback to database

        Returns:
            Dictionary containing:
            - boundary: np.ndarray of shape (N, 2) in WGS84 (lon, lat)
            - obstacles: list of np.ndarray (currently empty, future feature)
            - metadata: dict with area info (area_id, bbox, name, etc.)

        Raises:
            ValueError: If area not found
            ConnectionError: If database connection fails
        """
        # Try cache first if enabled
        if use_cache:
            cached_data = self._load_from_cache(area_id)
            if cached_data is not None:
                logger.info(f"Loaded ENC data for {area_id} from cache")
                return cached_data

        # Load from database
        if self.backend_type == "cache":
            raise ValueError(
                f"Area {area_id} not found in cache and backend is cache-only. "
                "Use backend='db' to load from database."
            )

        logger.info(f"Loading ENC data for {area_id} from database")
        backend = self._get_backend()

        # Get area info
        areas = backend.get_training_areas(area_id=area_id)
        if not areas:
            raise ValueError(f"Training area {area_id} not found in database")

        area_info = areas[0]

        # Get ENC boundary
        enc_boundary = backend.get_enc_boundary(area_id)
        if enc_boundary is None:
            logger.warning(
                f"No ENC boundary found for {area_id}. "
                "Using training area bbox as fallback."
            )
            # Fallback: create boundary from bbox
            boundary_wgs84 = self._bbox_to_boundary(area_info.bbox_wgs84)
        else:
            # Convert shapely geometry to numpy array
            boundary_wgs84 = self._geometry_to_array(enc_boundary.boundary_wgs84)

        # Prepare result
        data = {
            "boundary": boundary_wgs84,
            "obstacles": self._load_obstacles(area_id),
            "metadata": {
                "area_id": area_info.area_id,
                "name": area_info.name,
                "bbox_wgs84": area_info.bbox_wgs84,
                "split": area_info.split,
                "description": area_info.description,
            },
        }

        # Save to cache
        self._save_to_cache(area_id, data)

        return data

    def get_navigable_polygon(self, area_id: str) -> np.ndarray:
        """Get navigable area boundary polygon.

        Args:
            area_id: Training area identifier

        Returns:
            np.ndarray of shape (N, 2) in WGS84 (lon, lat)
        """
        data = self.load_area(area_id)
        return data["boundary"]

    def _load_from_cache(self, area_id: str) -> dict[str, Any] | None:
        """Load ENC data from local cache.

        Args:
            area_id: Training area identifier

        Returns:
            Cached data dict or None if not found
        """
        cache_path = self.cache_dir / f"{area_id}.npz"

        if not cache_path.exists():
            return None

        try:
            with np.load(cache_path, allow_pickle=True) as f:
                data = {
                    "boundary": f["boundary"],
                    "obstacles": list(f["obstacles"]) if "obstacles" in f else [],
                    "metadata": f["metadata"].item() if "metadata" in f else {},
                }
            return data
        except Exception as e:
            logger.warning(f"Failed to load cache for {area_id}: {e}")
            return None

    def _save_to_cache(self, area_id: str, data: dict[str, Any]) -> None:
        """Save ENC data to local cache.

        Args:
            area_id: Training area identifier
            data: Data dict to cache
        """
        cache_path = self.cache_dir / f"{area_id}.npz"

        try:
            # Convert obstacles list to array for npz saving
            obstacles = np.array(data["obstacles"], dtype=object) if data["obstacles"] else np.array([])

            np.savez_compressed(
                cache_path,
                boundary=data["boundary"],
                obstacles=obstacles,
                metadata=data["metadata"],
            )
            logger.info(f"Saved ENC data for {area_id} to cache: {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to save cache for {area_id}: {e}")

    def _bbox_to_boundary(self, bbox: tuple[float, float, float, float]) -> np.ndarray:
        """Convert bounding box to boundary polygon.

        Args:
            bbox: (min_lon, min_lat, max_lon, max_lat) in WGS84

        Returns:
            np.ndarray of shape (5, 2) - closed rectangle
        """
        min_lon, min_lat, max_lon, max_lat = bbox
        boundary = np.array([
            [min_lon, min_lat],
            [max_lon, min_lat],
            [max_lon, max_lat],
            [min_lon, max_lat],
            [min_lon, min_lat],  # Close the polygon
        ])
        return boundary

    def _geometry_to_array(self, geometry) -> np.ndarray:
        """Convert shapely geometry to numpy array.

        Args:
            geometry: Shapely Polygon or MultiPolygon

        Returns:
            np.ndarray of shape (N, 2) with WGS84 coordinates

        Note:
            For MultiPolygon, uses the largest polygon
        """
        try:
            from shapely.geometry import MultiPolygon, Polygon
        except ImportError:
            logger.error("shapely is required for geometry conversion")
            raise

        if isinstance(geometry, Polygon):
            coords = np.array(geometry.exterior.coords)
        elif isinstance(geometry, MultiPolygon):
            # Use the largest polygon
            largest = max(geometry.geoms, key=lambda p: p.area)
            coords = np.array(largest.exterior.coords)
            logger.info(f"MultiPolygon detected, using largest polygon ({len(geometry.geoms)} total)")
        else:
            raise TypeError(f"Unsupported geometry type: {type(geometry)}")

        return coords

    def _load_obstacles(self, area_id: str) -> list[dict]:
        """Load obstacles from database backend.

        Retrieves S-57 obstacles including land areas, shallow waters,
        and point hazards (rocks, wrecks, obstructions).

        Args:
            area_id: Training area identifier

        Returns:
            List of obstacle dicts, each containing:
            - 'geometry': np.ndarray of coordinates (for polygons)
            - 'position': (lon, lat) tuple (for point hazards)
            - 'type': obstacle type string
            - 'layer': S-57 layer name
        """
        if self.backend_type != "db":
            # No obstacles available in cache-only mode
            logger.debug(f"Obstacles not available in cache-only mode for {area_id}")
            return []

        try:
            backend = self._get_backend()
            all_obstacles = backend.get_all_obstacles(
                area_id,
                include_land=True,
                include_shallow=True,
                include_hazards=True,
                shallow_threshold=3.0,
            )

            # Flatten into single list
            obstacles = []
            obstacles.extend(all_obstacles.get("land", []))
            obstacles.extend(all_obstacles.get("shallow", []))
            obstacles.extend(all_obstacles.get("hazards", []))

            logger.info(
                f"Loaded {len(obstacles)} obstacles for {area_id}: "
                f"{len(all_obstacles.get('land', []))} land, "
                f"{len(all_obstacles.get('shallow', []))} shallow, "
                f"{len(all_obstacles.get('hazards', []))} hazards"
            )

            return obstacles

        except Exception as e:
            logger.warning(f"Failed to load obstacles for {area_id}: {e}")
            return []

    def compute_cache_hash(self, area_id: str) -> str | None:
        """Compute SHA256 hash of cached data.

        Args:
            area_id: Training area identifier

        Returns:
            Hex digest of cache file or None if not cached
        """
        cache_path = self.cache_dir / f"{area_id}.npz"

        if not cache_path.exists():
            return None

        sha256 = hashlib.sha256()
        with open(cache_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)

        return sha256.hexdigest()

    def list_cached_areas(self) -> list[str]:
        """List all cached area IDs.

        Returns:
            List of area_id strings
        """
        cached = []
        for cache_file in self.cache_dir.glob("*.npz"):
            area_id = cache_file.stem
            cached.append(area_id)

        return sorted(cached)

    def clear_cache(self, area_id: str | None = None) -> None:
        """Clear cached ENC data.

        Args:
            area_id: Specific area to clear, or None to clear all
        """
        if area_id is None:
            # Clear all
            for cache_file in self.cache_dir.glob("*.npz"):
                cache_file.unlink()
            logger.info(f"Cleared all ENC cache in {self.cache_dir}")
        else:
            cache_path = self.cache_dir / f"{area_id}.npz"
            if cache_path.exists():
                cache_path.unlink()
                logger.info(f"Cleared cache for {area_id}")
            else:
                logger.warning(f"No cache found for {area_id}")
