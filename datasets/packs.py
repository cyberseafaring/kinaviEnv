"""Data pack definitions and management.

This module provides functionality for:
- Managing data pack locations
- Validating pack integrity
- Loading sample pack data
- Loading training pack data for DRL environments
- Detecting available packs
"""

import bisect
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

# Default cache directory
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "waterway_env"

# Sample pack location (relative to package root)
SAMPLE_PACK_DIR = Path(__file__).parent.parent / "data" / "sample_pack"

# Training pack location (relative to package root)
TRAINING_PACK_DIR = Path(__file__).parent.parent / "data" / "training_pack"

# Default local-pack areas
SAMPLE_AREAS = [
    "area_03",
    "area_04",
    "area_07",
    "area_09",
    "area_10",
    "area_11",
    "area_12",
    "area_14",
    "area_15",
    "area_16",
]

# Available data packs (excluding 'toy' which is generated)
AVAILABLE_PACKS: dict[str, dict[str, Any]] = {
    "enc_pack_v1": {
        "name": "enc_pack_v1",
        "version": "1.0.0",
        "description": "ENC data pack version 1",
        "url": None,  # To be configured
        "hash": None,
        "size": None,
    },
    "ais_pack_v1": {
        "name": "ais_pack_v1",
        "version": "1.0.0",
        "description": "AIS data pack version 1",
        "url": None,
        "hash": None,
        "size": None,
    },
}


def get_cache_dir() -> Path:
    """Get the cache directory for waterway_env data."""
    cache_dir = os.environ.get("WATERWAY_ENV_CACHE", str(DEFAULT_CACHE_DIR))
    return Path(cache_dir)


def get_pack_cache_dir(pack_name: str) -> Path:
    """Get the cache directory for a specific data pack."""
    return get_cache_dir() / "packs" / pack_name


def get_sample_pack_dir() -> Path:
    """Get the sample pack directory.

    Returns:
        Path to sample pack directory, or None if not found
    """
    if SAMPLE_PACK_DIR.exists():
        return SAMPLE_PACK_DIR

    # Also check environment variable
    env_path = os.environ.get("WATERWAY_SAMPLE_PACK")
    if env_path:
        path = Path(env_path)
        if path.exists():
            return path

    return SAMPLE_PACK_DIR


def sample_pack_exists() -> bool:
    """Check if sample pack is available.

    Returns:
        True if sample pack exists and has manifest
    """
    pack_dir = get_sample_pack_dir()
    manifest_path = pack_dir / "manifest.json"
    return manifest_path.exists()


def get_sample_pack_manifest() -> dict[str, Any] | None:
    """Load sample pack manifest.

    Returns:
        Manifest dictionary, or None if not found
    """
    if not sample_pack_exists():
        return None

    manifest_path = get_sample_pack_dir() / "manifest.json"
    try:
        with open(manifest_path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def get_sample_pack_areas() -> list[str]:
    """Get list of areas in sample pack.

    Returns:
        List of area IDs
    """
    manifest = get_sample_pack_manifest()
    if manifest:
        return list(manifest.get("areas", {}).keys())
    return []


def _compute_file_hash(filepath: Path) -> str:
    """Compute SHA256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return f"sha256:{hasher.hexdigest()}"


def _compute_pack_checksum(areas_dir: Path) -> str:
    """Compute combined checksum for all files in pack."""
    hasher = hashlib.sha256()

    files = sorted(areas_dir.rglob("*"))
    for filepath in files:
        if filepath.is_file():
            rel_path = filepath.relative_to(areas_dir)
            hasher.update(str(rel_path).encode())
            with open(filepath, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    hasher.update(chunk)

    return f"sha256:{hasher.hexdigest()}"


def validate_sample_pack() -> tuple[bool, list[str]]:
    """Validate sample pack integrity.

    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors = []
    pack_dir = get_sample_pack_dir()

    if not pack_dir.exists():
        return False, ["Sample pack directory not found"]

    manifest_path = pack_dir / "manifest.json"
    if not manifest_path.exists():
        return False, ["manifest.json not found"]

    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except json.JSONDecodeError as e:
        return False, [f"Invalid manifest.json: {e}"]

    # Verify required fields
    required_fields = ["pack_name", "pack_version", "schema_version", "areas", "checksums"]
    for field in required_fields:
        if field not in manifest:
            errors.append(f"Missing required field: {field}")

    if errors:
        return False, errors

    # Verify areas directory
    areas_dir = pack_dir / "areas"
    if not areas_dir.exists():
        errors.append("areas/ directory not found")
        return False, errors

    # Verify each area (unified schema preferred, legacy supported)
    for area_id, area_meta in manifest.get("areas", {}).items():
        area_dir = areas_dir / area_id

        if not area_dir.exists():
            errors.append(f"Area directory not found: {area_id}")
            continue

        # Verify ENC boundary file
        enc_path = area_dir / "enc_boundary.npz"
        if not enc_path.exists():
            errors.append(f"{area_id}: enc_boundary.npz not found")
        elif "enc_hash" in area_meta:
            actual_hash = _compute_file_hash(enc_path)
            if actual_hash != area_meta["enc_hash"]:
                errors.append(f"{area_id}: ENC hash mismatch")

        # Unified schema
        traj_path = area_dir / "trajectories.parquet"
        ships_path = area_dir / "ships.parquet"
        time_path = area_dir / "time_index.parquet"

        if traj_path.exists():
            if not ships_path.exists():
                errors.append(f"{area_id}: ships.parquet not found")
            if not time_path.exists():
                errors.append(f"{area_id}: time_index.parquet not found")

            if "trajectories_hash" in area_meta:
                actual_hash = _compute_file_hash(traj_path)
                if actual_hash != area_meta["trajectories_hash"]:
                    errors.append(f"{area_id}: trajectories_hash mismatch")
            if ships_path.exists() and "ships_hash" in area_meta:
                actual_hash = _compute_file_hash(ships_path)
                if actual_hash != area_meta["ships_hash"]:
                    errors.append(f"{area_id}: ships_hash mismatch")
            if time_path.exists() and "time_index_hash" in area_meta:
                actual_hash = _compute_file_hash(time_path)
                if actual_hash != area_meta["time_index_hash"]:
                    errors.append(f"{area_id}: time_index_hash mismatch")
        else:
            # Legacy schema fallback
            ais_path = area_dir / "ais_records.parquet"
            if not ais_path.exists():
                errors.append(
                    f"{area_id}: missing AIS file "
                    "(expected trajectories.parquet or ais_records.parquet)"
                )
            elif "ais_hash" in area_meta:
                actual_hash = _compute_file_hash(ais_path)
                if actual_hash != area_meta["ais_hash"]:
                    errors.append(f"{area_id}: AIS hash mismatch")

    # Verify overall checksum
    if "sha256" in manifest.get("checksums", {}):
        actual_checksum = _compute_pack_checksum(areas_dir)
        if actual_checksum != manifest["checksums"]["sha256"]:
            errors.append("Pack checksum mismatch")

    return len(errors) == 0, errors


def validate_training_pack() -> tuple[bool, list[str]]:
    """Validate training pack integrity.

    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors = []
    pack_dir = get_training_pack_dir()

    if not pack_dir.exists():
        return False, ["Training pack directory not found"]

    manifest_path = pack_dir / "manifest.json"
    if not manifest_path.exists():
        return False, ["manifest.json not found"]

    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except json.JSONDecodeError as e:
        return False, [f"Invalid manifest.json: {e}"]

    # Verify required fields
    required_fields = ["pack_name", "pack_version", "schema_version", "pack_type", "areas", "checksums"]
    for field in required_fields:
        if field not in manifest:
            errors.append(f"Missing required field: {field}")

    if manifest.get("pack_type") != "training":
        errors.append("pack_type must be 'training'")

    if errors:
        return False, errors

    # Verify areas directory
    areas_dir = pack_dir / "areas"
    if not areas_dir.exists():
        errors.append("areas/ directory not found")
        return False, errors

    # Verify each area
    for area_id, area_meta in manifest.get("areas", {}).items():
        area_dir = areas_dir / area_id

        if not area_dir.exists():
            errors.append(f"Area directory not found: {area_id}")
            continue

        required_files = {
            "enc_boundary.npz": "enc_hash",
            "trajectories.parquet": "trajectories_hash",
            "ships.parquet": "ships_hash",
            "time_index.parquet": "time_index_hash",
            "metadata.json": None,
        }

        for filename, hash_field in required_files.items():
            filepath = area_dir / filename
            if not filepath.exists():
                errors.append(f"{area_id}: {filename} not found")
                continue

            if hash_field and hash_field in area_meta:
                actual_hash = _compute_file_hash(filepath)
                if actual_hash != area_meta[hash_field]:
                    errors.append(f"{area_id}: {hash_field} mismatch")

        # Optional ENC cache for web visualization
        enc_cache_path = area_dir / "enc_cache.geojson"
        if "enc_cache_hash" in area_meta:
            if not enc_cache_path.exists():
                errors.append(f"{area_id}: enc_cache.geojson not found")
            else:
                actual_hash = _compute_file_hash(enc_cache_path)
                if actual_hash != area_meta["enc_cache_hash"]:
                    errors.append(f"{area_id}: enc_cache_hash mismatch")

    # Verify overall checksum
    if "sha256" in manifest.get("checksums", {}):
        actual_checksum = _compute_pack_checksum(areas_dir)
        if actual_checksum != manifest["checksums"]["sha256"]:
            errors.append("Pack checksum mismatch")

    return len(errors) == 0, errors


def load_sample_enc_data(area_id: str) -> dict[str, Any] | None:
    """Load ENC boundary data from sample pack.

    Args:
        area_id: Training area ID

    Returns:
        Dictionary with ENC data, or None if not found
    """
    pack_dir = get_sample_pack_dir()
    enc_path = pack_dir / "areas" / area_id / "enc_boundary.npz"

    if not enc_path.exists():
        return None

    try:
        data = np.load(enc_path, allow_pickle=True)
        return {
            "area_id": str(data.get("area_id", area_id)),
            "name": str(data.get("name", area_id)),
            "bbox": data["bbox"].tolist() if "bbox" in data else None,
            "area_geom": str(data.get("area_geom", "")),
            "boundary_geom": str(data.get("boundary_geom", "")),
        }
    except Exception:
        return None


def load_sample_ais_data(area_id: str) -> Any | None:
    """Load AIS data from sample pack as pandas DataFrame.

    Args:
        area_id: Training area ID

    Returns:
        pandas DataFrame with AIS records, or None if not found
    """
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return None

    pack_dir = get_sample_pack_dir()
    area_dir = pack_dir / "areas" / area_id
    legacy_path = area_dir / "ais_records.parquet"
    traj_path = area_dir / "trajectories.parquet"
    ships_path = area_dir / "ships.parquet"

    try:
        if legacy_path.exists():
            return pq.read_table(legacy_path).to_pandas()

        if traj_path.exists() and ships_path.exists():
            traj_df = pq.read_table(traj_path).to_pandas()
            ships_df = pq.read_table(
                ships_path,
                columns=["mmsi", "ship_length", "ship_width", "ship_type"],
            ).to_pandas()
            ships_df = ships_df.drop_duplicates(subset=["mmsi"], keep="first")
            merged = traj_df.merge(ships_df, on="mmsi", how="left")
            return merged

        return None
    except Exception:
        return None


def get_area_metadata(area_id: str) -> dict[str, Any] | None:
    """Get metadata for an area from sample pack.

    Args:
        area_id: Training area ID

    Returns:
        Area metadata dictionary, or None if not found
    """
    manifest = get_sample_pack_manifest()
    if not manifest:
        return None

    return manifest.get("areas", {}).get(area_id)


def list_available_areas() -> list[dict[str, Any]]:
    """List all available areas from sample pack.

    Returns:
        List of area info dictionaries
    """
    manifest = get_sample_pack_manifest()
    if not manifest:
        return []

    areas = []
    for area_id, meta in manifest.get("areas", {}).items():
        areas.append({
            "area_id": area_id,
            "name": meta.get("name", area_id),
            "split": meta.get("split", "train"),
            "bbox_wgs84": meta.get("bbox_wgs84"),
            "ais_records": meta.get("ais_records", 0),
            "unique_ships": meta.get("unique_ships", 0),
        })

    return areas


# =============================================================================
# Training Pack Functions (DRL-ready data format)
# =============================================================================


def get_training_pack_dir() -> Path:
    """Get the training pack directory.

    Returns:
        Path to training pack directory
    """
    if TRAINING_PACK_DIR.exists():
        return TRAINING_PACK_DIR

    # Also check environment variable
    env_path = os.environ.get("WATERWAY_TRAINING_PACK")
    if env_path:
        path = Path(env_path)
        if path.exists():
            return path

    return TRAINING_PACK_DIR


def training_pack_exists() -> bool:
    """Check if training pack is available.

    Returns:
        True if training pack exists and has manifest
    """
    pack_dir = get_training_pack_dir()
    manifest_path = pack_dir / "manifest.json"
    return manifest_path.exists()


def get_training_pack_manifest() -> dict[str, Any] | None:
    """Load training pack manifest.

    Returns:
        Manifest dictionary, or None if not found
    """
    if not training_pack_exists():
        return None

    manifest_path = get_training_pack_dir() / "manifest.json"
    try:
        with open(manifest_path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def get_training_pack_areas() -> list[str]:
    """Get list of areas in training pack.

    Returns:
        List of area IDs
    """
    manifest = get_training_pack_manifest()
    if manifest:
        return list(manifest.get("areas", {}).keys())
    return []


class TrainingDataLoader:
    """Loader for DRL training data.

    Provides efficient access to ship trajectory data for DRL environment
    interaction. Supports time-based queries to get ship states at any
    simulation timestamp.

    Data structure:
    - trajectories: All AIS records sorted by (timestamp_ms, mmsi)
    - ships: Static ship information (length, width, type)
    - time_index: Time-bucketed ship presence index

    Usage:
        loader = TrainingDataLoader("area_09")
        time_range = loader.get_time_range()

        # Get ships present at a specific time
        ships = loader.get_ships_at_time(1764520000000)

        # Get interpolated state for a specific ship
        state = loader.get_ship_state(mmsi=123456789, timestamp_ms=1764520000000)
    """

    def __init__(self, area_id: str, pack_dir: Path | None = None):
        """Initialize training data loader.

        Args:
            area_id: Training area ID
            pack_dir: Custom pack directory (default: TRAINING_PACK_DIR)
        """
        self.area_id = area_id
        self.pack_dir = pack_dir or get_training_pack_dir()
        self.area_dir = self.pack_dir / "areas" / area_id

        if not self.area_dir.exists():
            raise FileNotFoundError(f"Training data not found for area: {area_id}")

        # Load pack-level config
        self._pack_config = {}
        manifest_path = self.pack_dir / "manifest.json"
        if manifest_path.exists():
            with open(manifest_path) as f:
                manifest = json.load(f)
                self._pack_config = manifest.get("config", {})

        # Lazy loading
        self._trajectories = None
        self._ships = None
        self._time_index = None
        self._ship_trajectories: dict[int, dict] = {}  # Cache per-ship trajectories
        self._metadata = None

    def _load_trajectories(self):
        """Load trajectory data (lazy)."""
        if self._trajectories is not None:
            return

        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise ImportError("pyarrow required for training data loading")

        traj_path = self.area_dir / "trajectories.parquet"
        if not traj_path.exists():
            raise FileNotFoundError(f"trajectories.parquet not found in {self.area_dir}")

        table = pq.read_table(traj_path)
        self._trajectories = table.to_pandas()

    def _load_ships(self):
        """Load ship info data (lazy)."""
        if self._ships is not None:
            return

        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise ImportError("pyarrow required for training data loading")

        ships_path = self.area_dir / "ships.parquet"
        if not ships_path.exists():
            raise FileNotFoundError(f"ships.parquet not found in {self.area_dir}")

        table = pq.read_table(ships_path)
        df = table.to_pandas()
        # Convert to dict for fast MMSI lookup
        self._ships = {row['mmsi']: dict(row) for _, row in df.iterrows()}

    def _load_time_index(self):
        """Load time index data (lazy)."""
        if self._time_index is not None:
            return

        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise ImportError("pyarrow required for training data loading")

        time_path = self.area_dir / "time_index.parquet"
        if not time_path.exists():
            raise FileNotFoundError(f"time_index.parquet not found in {self.area_dir}")

        table = pq.read_table(time_path)
        df = table.to_pandas()

        # Convert to efficient lookup structure
        self._time_index = {
            "buckets": df["time_bucket"].tolist(),
            "ship_counts": df["ship_count"].tolist(),
            "mmsi_lists": df["mmsi_list"].tolist(),
        }

    def _load_metadata(self):
        """Load area metadata (lazy)."""
        if self._metadata is not None:
            return

        meta_path = self.area_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                self._metadata = json.load(f)
        else:
            self._metadata = {}

    def get_metadata(self) -> dict[str, Any]:
        """Get area metadata.

        Returns:
            Metadata dictionary
        """
        self._load_metadata()
        return self._metadata

    def get_time_range(self) -> tuple[int, int]:
        """Get available time range.

        Returns:
            Tuple of (min_timestamp_ms, max_timestamp_ms)
        """
        self._load_metadata()
        time_range = self._metadata.get("time_range_ms", [0, 0])
        return tuple(time_range)

    def get_ship_count(self) -> int:
        """Get total number of unique ships.

        Returns:
            Number of unique ships
        """
        self._load_ships()
        return len(self._ships)

    def get_ship_info(self, mmsi: int) -> dict[str, Any] | None:
        """Get static information for a ship.

        Args:
            mmsi: Ship MMSI

        Returns:
            Ship info dict with keys: mmsi, ship_length, ship_width, ship_type,
            first_seen, last_seen, record_count. None if not found.
        """
        self._load_ships()
        return self._ships.get(mmsi)

    def get_all_ships(self) -> list[int]:
        """Get list of all ship MMSIs.

        Returns:
            List of MMSI values
        """
        self._load_ships()
        return list(self._ships.keys())

    def get_ships_at_time(self, timestamp_ms: int) -> list[int]:
        """Get ships present at a specific timestamp.

        Uses time index for efficient lookup. Returns ships that were
        observed within the time bucket containing the given timestamp.

        Args:
            timestamp_ms: Timestamp in milliseconds

        Returns:
            List of MMSI values for ships present at that time
        """
        self._load_time_index()

        bucket_sec = self._pack_config.get("time_bucket_sec", 60)
        bucket_ms = bucket_sec * 1000

        # Find the time bucket
        target_bucket = (timestamp_ms // bucket_ms) * bucket_ms
        buckets = self._time_index["buckets"]

        # Binary search for the bucket
        idx = bisect.bisect_left(buckets, target_bucket)

        if idx < len(buckets) and buckets[idx] == target_bucket:
            return self._time_index["mmsi_lists"][idx]
        elif idx > 0:
            # Return previous bucket if exact match not found
            return self._time_index["mmsi_lists"][idx - 1]
        else:
            return []

    def _get_ship_trajectory(self, mmsi: int) -> dict[str, np.ndarray]:
        """Get cached trajectory for a specific ship.

        Args:
            mmsi: Ship MMSI

        Returns:
            Dict with arrays: timestamp_ms, longitude, latitude, sog, cog, heading
        """
        if mmsi in self._ship_trajectories:
            return self._ship_trajectories[mmsi]

        self._load_trajectories()

        # Filter trajectory for this ship
        ship_data = self._trajectories[self._trajectories["mmsi"] == mmsi]

        if len(ship_data) == 0:
            return {}

        traj = {
            "timestamp_ms": ship_data["timestamp_ms"].values,
            "longitude": ship_data["longitude"].values,
            "latitude": ship_data["latitude"].values,
            "sog": ship_data["sog"].values,
            "cog": ship_data["cog"].values,
            "heading": ship_data["heading"].values,
            "rot": ship_data["rot"].values if "rot" in ship_data.columns else np.zeros(len(ship_data)),
        }

        self._ship_trajectories[mmsi] = traj
        return traj

    def get_ship_state(
        self,
        mmsi: int,
        timestamp_ms: int,
        interpolate: bool = True,
        interpolation_method: str = "constrained",
        max_turn_rate_deg_s: float = 8.0,
        max_acceleration_mps2: float = 0.8,
    ) -> dict[str, Any] | None:
        """Get ship state at a specific timestamp.

        Can interpolate between AIS data points for smoother simulation.

        Args:
            mmsi: Ship MMSI
            timestamp_ms: Timestamp in milliseconds
            interpolate: Whether to interpolate between data points
            interpolation_method: "linear" or "constrained"
            max_turn_rate_deg_s: Turn-rate cap for constrained interpolation
            max_acceleration_mps2: Acceleration cap for constrained interpolation

        Returns:
            Ship state dict with keys: mmsi, longitude, latitude, sog, cog, heading,
            timestamp_ms. None if ship not found or not observed at that time.
        """
        traj = self._get_ship_trajectory(mmsi)
        if not traj:
            return None

        timestamps = traj["timestamp_ms"]

        if len(timestamps) == 0:
            return None

        # Check if timestamp is within range
        if timestamp_ms < timestamps[0] or timestamp_ms > timestamps[-1]:
            return None

        # Find position in trajectory
        idx = bisect.bisect_left(timestamps, timestamp_ms)

        if not interpolate or idx == 0 or idx >= len(timestamps):
            # Return nearest point
            actual_idx = min(idx, len(timestamps) - 1)
            return {
                "mmsi": mmsi,
                "longitude": float(traj["longitude"][actual_idx]),
                "latitude": float(traj["latitude"][actual_idx]),
                "sog": float(traj["sog"][actual_idx]),
                "cog": float(traj["cog"][actual_idx]),
                "heading": float(traj["heading"][actual_idx]),
                "rot": float(traj["rot"][actual_idx]),
                "timestamp_ms": int(timestamps[actual_idx]),
            }

        # Interpolate between two points
        t0, t1 = timestamps[idx - 1], timestamps[idx]
        alpha = (timestamp_ms - t0) / (t1 - t0) if t1 > t0 else 0.0
        dt_s = max(1e-6, float(t1 - t0) / 1000.0)

        def lerp(a, b, t):
            return a + (b - a) * t

        def angle_lerp(a: float, b: float, t: float) -> float:
            diff = (b - a + 180.0) % 360.0 - 180.0
            return float((a + diff * t) % 360.0)

        sog0 = float(traj["sog"][idx - 1])
        sog1 = float(traj["sog"][idx])
        cog0 = float(traj["cog"][idx - 1]) % 360.0
        cog1 = float(traj["cog"][idx]) % 360.0
        heading0 = float(traj["heading"][idx - 1]) % 360.0
        heading1 = float(traj["heading"][idx]) % 360.0
        rot0 = float(traj["rot"][idx - 1])
        rot1 = float(traj["rot"][idx])

        if interpolation_method == "constrained":
            max_delta_sog = float(max_acceleration_mps2) * dt_s
            delta_sog = float(np.clip(sog1 - sog0, -max_delta_sog, max_delta_sog))
            sog = float(max(0.0, sog0 + delta_sog * alpha))

            max_delta_heading = abs(float(max_turn_rate_deg_s)) * dt_s
            cog_diff = (cog1 - cog0 + 180.0) % 360.0 - 180.0
            heading_diff = (heading1 - heading0 + 180.0) % 360.0 - 180.0
            cog = float((cog0 + np.clip(cog_diff, -max_delta_heading, max_delta_heading) * alpha) % 360.0)
            heading = float(
                (heading0 + np.clip(heading_diff, -max_delta_heading, max_delta_heading) * alpha) % 360.0
            )
            rot = float(np.clip(lerp(rot0, rot1, alpha), -abs(max_turn_rate_deg_s), abs(max_turn_rate_deg_s)))
        else:
            sog = float(lerp(sog0, sog1, alpha))
            cog = angle_lerp(cog0, cog1, alpha)
            heading = angle_lerp(heading0, heading1, alpha)
            rot = float(lerp(rot0, rot1, alpha))

        return {
            "mmsi": mmsi,
            "longitude": lerp(traj["longitude"][idx - 1], traj["longitude"][idx], alpha),
            "latitude": lerp(traj["latitude"][idx - 1], traj["latitude"][idx], alpha),
            "sog": sog,
            "cog": cog,
            "heading": heading,
            "rot": rot,
            "timestamp_ms": timestamp_ms,
        }

    def get_snapshot(
        self,
        timestamp_ms: int,
        max_ships: int | None = None,
        interpolate: bool = True
    ) -> list[dict[str, Any]]:
        """Get states of all ships at a specific timestamp.

        This is the primary method for DRL environment rendering. Given a
        simulation timestamp, returns the states of all ships that would be
        visible at that moment.

        Args:
            timestamp_ms: Timestamp in milliseconds
            max_ships: Maximum number of ships to return (for performance)
            interpolate: Whether to interpolate positions

        Returns:
            List of ship state dicts, sorted by distance from area center
        """
        ship_mmsis = self.get_ships_at_time(timestamp_ms)

        if max_ships is not None:
            ship_mmsis = ship_mmsis[:max_ships]

        states = []
        for mmsi in ship_mmsis:
            state = self.get_ship_state(mmsi, timestamp_ms, interpolate)
            if state is not None:
                # Add ship static info
                info = self.get_ship_info(mmsi)
                if info:
                    state["ship_length"] = info.get("ship_length", 0.0)
                    state["ship_width"] = info.get("ship_width", 0.0)
                    state["ship_type"] = info.get("ship_type", 0)
                states.append(state)

        return states

    def iterate_time(
        self,
        start_ms: int | None = None,
        end_ms: int | None = None,
        step_ms: int = 1000
    ):
        """Iterate through time range yielding snapshots.

        Generator for stepping through the simulation time.

        Args:
            start_ms: Start timestamp (default: beginning of data)
            end_ms: End timestamp (default: end of data)
            step_ms: Time step in milliseconds

        Yields:
            Tuple of (timestamp_ms, list of ship states)
        """
        time_range = self.get_time_range()
        start = start_ms if start_ms is not None else time_range[0]
        end = end_ms if end_ms is not None else time_range[1]

        t = start
        while t <= end:
            yield t, self.get_snapshot(t)
            t += step_ms
