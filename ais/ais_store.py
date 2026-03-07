"""AIS trajectory data loader with database backend and local caching.

Provides loading of historical AIS (Automatic Identification System) data from:
1. PostgreSQL database backend (primary)
2. Local cache files (.npz format) for offline use

The store manages:
- Historical ship trajectories (position, SOG, COG)
- Time-windowed trajectory queries
- Trajectory cleaning and interpolation
- Area-based spatial filtering
"""

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class AISStore:
    """AIS trajectory loading and caching.

    Example:
        # From database
        store = AISStore(backend="db", db_config={"host": "localhost"})
        trajs = store.load_trajectories(
            area_id="area_09",
            start_time_ms=0,
            end_time_ms=3600000,  # 1 hour
        )

        # From cache
        store = AISStore(backend="cache")
        trajs = store.load_trajectories("area_09", 0, 3600000)
    """

    def __init__(
        self,
        backend: str = "db",
        db_config: dict[str, Any] | None = None,
        cache_dir: str | Path | None = None,
    ):
        """Initialize AIS store.

        Args:
            backend: Backend type - "db" for database, "cache" for local files
            db_config: Database configuration (host, port, user, password, database)
            cache_dir: Directory for cached .npz files (default: ~/.cache/waterway_env/ais_pack_v1)
        """
        self.backend_type = backend
        self.db_config = db_config or {}

        # Setup cache directory
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "waterway_env" / "ais_pack_v1"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Backend instance (lazy initialization)
        self._backend = None

        logger.info(f"AISStore initialized with backend={backend}, cache_dir={self.cache_dir}")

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
                logger.info("Connected to AIS database backend")
            elif self.backend_type == "cache":
                # Cache-only mode, no backend needed
                logger.info("Using cache-only mode (no database connection)")
            else:
                raise ValueError(f"Unknown backend type: {self.backend_type}")

        return self._backend

    def load_trajectories(
        self,
        area_id: str,
        start_time_ms: int,
        end_time_ms: int,
        bbox: tuple[float, float, float, float] | None = None,
        use_cache: bool = True,
        min_points: int = 10,
    ) -> list[dict[str, Any]]:
        """Load AIS trajectories for specified time window.

        Args:
            area_id: Training area identifier
            start_time_ms: Start timestamp (milliseconds since epoch)
            end_time_ms: End timestamp (milliseconds since epoch)
            bbox: Optional spatial filter (min_lon, min_lat, max_lon, max_lat)
            use_cache: Try to load from cache first
            min_points: Minimum trajectory points (shorter trajectories filtered out)

        Returns:
            List of trajectory dictionaries, each containing:
            - mmsi: int - Ship MMSI identifier
            - timestamps_ms: np.ndarray - Timestamps (N,)
            - positions: np.ndarray - Positions (N, 2) in WGS84 (lon, lat)
            - sog: np.ndarray - Speed over ground in m/s (N,)
            - cog: np.ndarray - Course over ground in degrees (N,)
            - heading: np.ndarray - True heading in degrees (N,)
            - ship_length: float - Ship length in meters
            - ship_width: float - Ship width in meters
            - ship_type: int - Ship type code
            - ship_name: str | None - Ship name

        Raises:
            ValueError: If area or time window invalid
            ConnectionError: If database connection fails
        """
        # Try cache first if enabled
        if use_cache:
            cached_data = self._load_from_cache(area_id, start_time_ms, end_time_ms)
            if cached_data is not None:
                logger.info(
                    f"Loaded {len(cached_data)} trajectories for {area_id} from cache"
                )
                return cached_data

        # Load from database
        if self.backend_type == "cache":
            raise ValueError(
                f"No cached data found for {area_id} [{start_time_ms}-{end_time_ms}] "
                "and backend is cache-only. Use backend='db' to load from database."
            )

        logger.info(
            f"Loading AIS data for {area_id} "
            f"from {start_time_ms} to {end_time_ms} (duration: {(end_time_ms - start_time_ms) / 1000:.0f}s)"
        )

        backend = self._get_backend()

        # Get AIS records from database
        records = backend.get_ais_records(
            area_id=area_id,
            start_time_ms=start_time_ms,
            end_time_ms=end_time_ms,
            bbox=bbox,
        )

        if not records:
            logger.warning(f"No AIS records found for {area_id} in time window")
            return []

        logger.info(f"Retrieved {len(records)} AIS records from database")

        # Group records by MMSI
        trajectories_by_mmsi = self._group_by_mmsi(records)

        # Convert to trajectory format
        trajectories = []
        for mmsi, mmsi_records in trajectories_by_mmsi.items():
            if len(mmsi_records) < min_points:
                continue

            traj = self._records_to_trajectory(mmsi_records)
            trajectories.append(traj)

        logger.info(
            f"Extracted {len(trajectories)} trajectories from {len(trajectories_by_mmsi)} ships"
        )

        # Save to cache
        self._save_to_cache(area_id, start_time_ms, end_time_ms, trajectories)

        return trajectories

    def _group_by_mmsi(self, records: list) -> dict[int, list]:
        """Group AIS records by MMSI.

        Args:
            records: List of AISRecord objects

        Returns:
            Dictionary mapping MMSI to list of records
        """
        trajectories = {}
        for record in records:
            mmsi = record.mmsi
            if mmsi not in trajectories:
                trajectories[mmsi] = []
            trajectories[mmsi].append(record)

        # Sort each trajectory by timestamp
        for mmsi in trajectories:
            trajectories[mmsi].sort(key=lambda r: r.timestamp_ms)

        return trajectories

    def _records_to_trajectory(self, records: list) -> dict[str, Any]:
        """Convert AIS records to trajectory dictionary.

        Args:
            records: List of AISRecord objects (sorted by time)

        Returns:
            Trajectory dictionary
        """
        # Extract arrays
        timestamps = np.array([r.timestamp_ms for r in records])
        positions = np.array([[r.longitude, r.latitude] for r in records])

        # SOG: convert from knots to m/s (1 knot = 0.514444 m/s)
        sog_knots = np.array([r.sog if r.sog is not None else 0.0 for r in records])
        sog = sog_knots * 0.514444

        # COG and heading
        cog = np.array([r.cog if r.cog is not None else 0.0 for r in records])
        heading = np.array([r.heading if r.heading is not None else 0.0 for r in records])

        # Ship metadata (use first record)
        first_record = records[0]

        return {
            "mmsi": first_record.mmsi,
            "timestamps_ms": timestamps,
            "positions": positions,
            "sog": sog,
            "cog": cog,
            "heading": heading,
            "ship_length": first_record.ship_length or 50.0,  # Default 50m
            "ship_width": first_record.ship_width or 10.0,  # Default 10m
            "ship_type": first_record.ship_type or 0,
            "ship_name": first_record.ship_name,
        }

    def _get_cache_key(self, area_id: str, start_time_ms: int, end_time_ms: int) -> str:
        """Generate cache key for time window.

        Args:
            area_id: Training area identifier
            start_time_ms: Start timestamp
            end_time_ms: End timestamp

        Returns:
            Cache filename (without extension)
        """
        # Round to hour boundaries for better cache reuse
        start_hour = start_time_ms // 3600000 * 3600000
        end_hour = (end_time_ms + 3599999) // 3600000 * 3600000

        return f"{area_id}_{start_hour}_{end_hour}"

    def _load_from_cache(
        self, area_id: str, start_time_ms: int, end_time_ms: int
    ) -> list[dict[str, Any]] | None:
        """Load trajectories from local cache.

        Args:
            area_id: Training area identifier
            start_time_ms: Start timestamp
            end_time_ms: End timestamp

        Returns:
            List of trajectories or None if not found
        """
        cache_key = self._get_cache_key(area_id, start_time_ms, end_time_ms)
        cache_path = self.cache_dir / f"{cache_key}.npz"

        if not cache_path.exists():
            return None

        try:
            with np.load(cache_path, allow_pickle=True) as f:
                trajectories = f["trajectories"].tolist()
            return trajectories
        except Exception as e:
            logger.warning(f"Failed to load cache {cache_key}: {e}")
            return None

    def _save_to_cache(
        self,
        area_id: str,
        start_time_ms: int,
        end_time_ms: int,
        trajectories: list[dict[str, Any]],
    ) -> None:
        """Save trajectories to local cache.

        Args:
            area_id: Training area identifier
            start_time_ms: Start timestamp
            end_time_ms: End timestamp
            trajectories: List of trajectory dicts
        """
        cache_key = self._get_cache_key(area_id, start_time_ms, end_time_ms)
        cache_path = self.cache_dir / f"{cache_key}.npz"

        try:
            # Convert to array for npz saving
            trajectories_array = np.array(trajectories, dtype=object)

            np.savez_compressed(
                cache_path,
                trajectories=trajectories_array,
                area_id=area_id,
                start_time_ms=start_time_ms,
                end_time_ms=end_time_ms,
            )
            logger.info(f"Saved {len(trajectories)} trajectories to cache: {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to save cache {cache_key}: {e}")

    def compute_cache_hash(
        self, area_id: str, start_time_ms: int, end_time_ms: int
    ) -> str | None:
        """Compute SHA256 hash of cached data.

        Args:
            area_id: Training area identifier
            start_time_ms: Start timestamp
            end_time_ms: End timestamp

        Returns:
            Hex digest of cache file or None if not cached
        """
        cache_key = self._get_cache_key(area_id, start_time_ms, end_time_ms)
        cache_path = self.cache_dir / f"{cache_key}.npz"

        if not cache_path.exists():
            return None

        sha256 = hashlib.sha256()
        with open(cache_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)

        return sha256.hexdigest()

    def list_cached_trajectories(self) -> list[dict[str, Any]]:
        """List all cached trajectory time windows.

        Returns:
            List of dicts with area_id, start_time_ms, end_time_ms, cache_file
        """
        cached = []
        for cache_file in self.cache_dir.glob("*.npz"):
            # Parse filename: area_id_start_end.npz
            parts = cache_file.stem.split("_")
            if len(parts) >= 3:
                area_id = "_".join(parts[:-2])
                start_time_ms = int(parts[-2])
                end_time_ms = int(parts[-1])

                cached.append({
                    "area_id": area_id,
                    "start_time_ms": start_time_ms,
                    "end_time_ms": end_time_ms,
                    "cache_file": cache_file,
                    "file_size": cache_file.stat().st_size,
                })

        return sorted(cached, key=lambda x: (x["area_id"], x["start_time_ms"]))

    def clear_cache(
        self,
        area_id: str | None = None,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> None:
        """Clear cached AIS data.

        Args:
            area_id: Specific area to clear, or None to clear all
            start_time_ms: Start time (if area_id specified)
            end_time_ms: End time (if area_id specified)
        """
        if area_id is None:
            # Clear all
            for cache_file in self.cache_dir.glob("*.npz"):
                cache_file.unlink()
            logger.info(f"Cleared all AIS cache in {self.cache_dir}")
        elif start_time_ms is not None and end_time_ms is not None:
            # Clear specific time window
            cache_key = self._get_cache_key(area_id, start_time_ms, end_time_ms)
            cache_path = self.cache_dir / f"{cache_key}.npz"
            if cache_path.exists():
                cache_path.unlink()
                logger.info(f"Cleared cache for {cache_key}")
            else:
                logger.warning(f"No cache found for {cache_key}")
        else:
            # Clear all for area
            pattern = f"{area_id}_*.npz"
            count = 0
            for cache_file in self.cache_dir.glob(pattern):
                cache_file.unlink()
                count += 1
            logger.info(f"Cleared {count} cache files for {area_id}")

    def get_trajectory_statistics(
        self, trajectories: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Compute statistics for loaded trajectories.

        Args:
            trajectories: List of trajectory dicts

        Returns:
            Statistics dictionary
        """
        if not trajectories:
            return {
                "num_trajectories": 0,
                "total_points": 0,
                "avg_points_per_traj": 0.0,
                "avg_duration_seconds": 0.0,
                "unique_mmsi": 0,
            }

        total_points = sum(len(t["timestamps_ms"]) for t in trajectories)
        durations = [
            (t["timestamps_ms"][-1] - t["timestamps_ms"][0]) / 1000.0
            for t in trajectories
        ]
        unique_mmsi = len(set(t["mmsi"] for t in trajectories))

        return {
            "num_trajectories": len(trajectories),
            "total_points": total_points,
            "avg_points_per_traj": total_points / len(trajectories),
            "avg_duration_seconds": np.mean(durations),
            "max_duration_seconds": np.max(durations),
            "min_duration_seconds": np.min(durations),
            "unique_mmsi": unique_mmsi,
        }
