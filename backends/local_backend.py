"""Local file-based backend using parquet/npz data packs.

This backend enables running waterway-v0 without PostgreSQL/PostGIS.
Preferred unified schema per area:
    enc_boundary.npz + trajectories.parquet + ships.parquet + time_index.parquet

Legacy schema (still supported for compatibility):
    enc_boundary.npz + ais_records.parquet
"""

import json
import logging
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .base import AISRecord, Backend, TrainingAreaInfo

logger = logging.getLogger(__name__)


@dataclass
class _AreaCache:
    """Cached data for a single training area."""

    metadata: dict[str, Any]
    records_table: Any | None  # Optional in-memory pyarrow Table
    ships_meta: dict[int, dict[str, Any]]
    time_index: dict[str, list] | None
    schema: str  # "unified" | "legacy"
    enc_boundary: np.ndarray | None
    time_range: tuple[int, int]
    trajectories_path: Path | None = None
    legacy_path: Path | None = None


class LocalBackend(Backend):
    """File-based backend for local/no-DB runtime."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
    ):
        if data_dir is not None:
            self._data_dir = Path(data_dir)
        else:
            # Default: bundled sample_pack
            self._data_dir = (
                Path(__file__).resolve().parent.parent / "data" / "sample_pack"
            )

        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._manifest: dict[str, Any] | None = None
        self._area_caches: dict[str, _AreaCache] = {}
        self._connected: bool = False

    # ------------------------------------------------------------------
    # Backend interface
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """Verify data directory and load manifest."""
        manifest_path = self._data_dir / "manifest.json"
        if not manifest_path.exists():
            logger.warning(f"Manifest not found: {manifest_path}")
            return False

        try:
            with open(manifest_path) as f:
                self._manifest = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load manifest: {e}")
            return False

        areas_dir = self._data_dir / "areas"
        if not areas_dir.is_dir():
            logger.warning(f"Areas directory not found: {areas_dir}")
            return False

        self._connected = True
        n_areas = len(self._manifest.get("areas", {}))
        logger.info(f"LocalBackend connected: {self._data_dir} ({n_areas} areas)")
        return True

    def close(self) -> None:
        """Release cached data."""
        self._area_caches.clear()
        self._connected = False

    def get_training_areas(
        self, split: str | None = None
    ) -> list[TrainingAreaInfo]:
        """Get all training areas from manifest."""
        self._ensure_connected()
        areas = []
        for area_id, area_meta in self._manifest.get("areas", {}).items():
            info = self._meta_to_training_area_info(area_id, area_meta)
            if split is None or info.split == split:
                areas.append(info)
        return areas

    def get_training_area(self, area_id: str) -> TrainingAreaInfo | None:
        """Get a specific training area."""
        self._ensure_connected()
        area_meta = self._manifest.get("areas", {}).get(area_id)
        if area_meta is None:
            return None
        return self._meta_to_training_area_info(area_id, area_meta)

    def get_ais_records(
        self,
        area_id: str,
        t_start_ms: int,
        t_end_ms: int,
        mmsi_list: list[int] | None = None,
    ) -> list[AISRecord]:
        """Get AIS records filtered by time range and optionally by MMSI."""
        cache = self._ensure_area_loaded(area_id)
        if cache is None:
            return []

        filtered = self._query_records_table(
            cache=cache,
            t_start_ms=int(t_start_ms),
            t_end_ms=int(t_end_ms),
            mmsi_list=mmsi_list,
        )
        if filtered is None:
            return []

        has_ship_columns = {"ship_length", "ship_width", "ship_type"}.issubset(
            set(filtered.column_names)
        )
        has_rot_column = "rot" in set(filtered.column_names)

        # Convert to AISRecord list (attach ship meta for unified schema)
        records = []
        for i in range(filtered.num_rows):
            row = {col: filtered.column(col)[i].as_py() for col in filtered.column_names}
            mmsi = int(row["mmsi"])
            heading_val = row.get("heading")

            ship_meta = cache.ships_meta.get(mmsi, {})
            ship_length = row.get("ship_length") if has_ship_columns else ship_meta.get("ship_length")
            ship_width = row.get("ship_width") if has_ship_columns else ship_meta.get("ship_width")
            ship_type = row.get("ship_type") if has_ship_columns else ship_meta.get("ship_type")

            records.append(
                AISRecord(
                    mmsi=mmsi,
                    longitude=float(row["longitude"]),
                    latitude=float(row["latitude"]),
                    timestamp_ms=int(row["timestamp_ms"]),
                    sog=float(row["sog"]) if row.get("sog") is not None else None,
                    cog=float(row["cog"]) if row.get("cog") is not None else None,
                    heading=float(heading_val) if heading_val is not None else None,
                    rot=float(row["rot"]) if has_rot_column and row.get("rot") is not None else None,
                    ship_length=float(ship_length) if ship_length is not None else None,
                    ship_width=float(ship_width) if ship_width is not None else None,
                    ship_type=int(ship_type) if ship_type is not None else None,
                    ship_name=None,  # not in parquet
                )
            )

        # Sort by timestamp
        records.sort(key=lambda r: r.timestamp_ms)
        return records

    def _query_records_table(
        self,
        cache: _AreaCache,
        t_start_ms: int,
        t_end_ms: int,
        mmsi_list: list[int] | None = None,
    ):
        """Query records using in-memory table or streaming parquet filter."""
        import pyarrow as pa
        import pyarrow.compute as pc

        if cache.records_table is not None:
            table = cache.records_table
            mask = pc.and_(
                pc.greater_equal(table.column("timestamp_ms"), t_start_ms),
                pc.less_equal(table.column("timestamp_ms"), t_end_ms),
            )
            if mmsi_list is not None:
                mmsi_set = pa.array([int(m) for m in mmsi_list], type=pa.int64())
                mmsi_mask = pc.is_in(table.column("mmsi"), value_set=mmsi_set)
                mask = pc.and_(mask, mmsi_mask)
            return table.filter(mask)

        parquet_path = cache.trajectories_path if cache.schema == "unified" else cache.legacy_path
        if parquet_path is None or not parquet_path.exists():
            return None

        import pyarrow.dataset as ds

        dataset = ds.dataset(parquet_path, format="parquet")
        filter_expr = (ds.field("timestamp_ms") >= int(t_start_ms)) & (
            ds.field("timestamp_ms") <= int(t_end_ms)
        )
        if mmsi_list:
            filter_expr = filter_expr & ds.field("mmsi").isin([int(m) for m in mmsi_list])

        columns = [
            "timestamp_ms",
            "mmsi",
            "longitude",
            "latitude",
            "sog",
            "cog",
            "heading",
            "rot",
        ]
        if cache.schema == "legacy":
            columns.extend(["ship_length", "ship_width", "ship_type"])

        available = set(dataset.schema.names)
        columns = [c for c in columns if c in available]
        return dataset.to_table(columns=columns, filter=filter_expr)

    def get_ships_in_area(
        self,
        area_id: str,
        t_start_ms: int,
        t_end_ms: int,
    ) -> list[int]:
        """Get unique MMSI list for ships present in time range."""
        cache = self._ensure_area_loaded(area_id)
        if cache is None:
            return []

        # Preferred fast path: time buckets from unified schema
        if cache.time_index is not None:
            buckets = cache.time_index["time_bucket"]
            mmsi_lists = cache.time_index["mmsi_list"]
            left = bisect_left(buckets, int(t_start_ms))
            right = bisect_right(buckets, int(t_end_ms))
            ships: set[int] = set()
            for i in range(left, right):
                ships.update(int(m) for m in mmsi_lists[i])
            return sorted(ships)

        filtered = self._query_records_table(
            cache=cache,
            t_start_ms=int(t_start_ms),
            t_end_ms=int(t_end_ms),
        )
        if filtered is None or filtered.num_rows == 0:
            return []

        import pyarrow.compute as pc

        unique_mmsi = pc.unique(filtered.column("mmsi")).to_pylist()
        return sorted(int(m) for m in unique_mmsi if m is not None)

    def get_enc_boundary(self, area_id: str) -> np.ndarray | None:
        """Get navigable area boundary polygon (Nx2 lon/lat)."""
        cache = self._ensure_area_loaded(area_id)
        if cache is None:
            return None
        return cache.enc_boundary

    def get_time_range(self, area_id: str) -> tuple[int, int]:
        """Get (min, max) timestamp_ms for an area's AIS data."""
        cache = self._ensure_area_loaded(area_id)
        if cache is None:
            raise ValueError(f"No data for area: {area_id}")
        return cache.time_range

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_connected(self) -> None:
        if not self._connected:
            raise RuntimeError("LocalBackend not connected. Call connect() first.")

    def _ensure_area_loaded(self, area_id: str) -> _AreaCache | None:
        """Lazy-load area data into cache."""
        self._ensure_connected()

        if area_id in self._area_caches:
            return self._area_caches[area_id]

        area_dir = self._data_dir / "areas" / area_id
        if not area_dir.is_dir():
            logger.warning(f"Area directory not found: {area_dir}")
            return None

        # Load metadata
        meta_path = area_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                metadata = json.load(f)
        else:
            metadata = self._manifest.get("areas", {}).get(area_id, {})

        records_table = None
        ships_meta: dict[int, dict[str, Any]] = {}
        time_index: dict[str, list] | None = None
        schema = "legacy"
        time_range = (0, 0)
        trajectories_path: Path | None = None
        legacy_path: Path | None = None
        import pyarrow.parquet as pq

        # Unified schema
        traj_path = area_dir / "trajectories.parquet"
        ships_path = area_dir / "ships.parquet"
        time_path = area_dir / "time_index.parquet"

        if traj_path.exists() and ships_path.exists():
            schema = "unified"
            trajectories_path = traj_path

            ships_table = pq.read_table(
                ships_path,
                columns=["mmsi", "ship_length", "ship_width", "ship_type"],
            )
            for i in range(ships_table.num_rows):
                m = int(ships_table.column("mmsi")[i].as_py())
                ships_meta[m] = {
                    "ship_length": ships_table.column("ship_length")[i].as_py(),
                    "ship_width": ships_table.column("ship_width")[i].as_py(),
                    "ship_type": ships_table.column("ship_type")[i].as_py(),
                }

            if time_path.exists():
                time_table = pq.read_table(
                    time_path,
                    columns=["time_bucket", "mmsi_list"],
                )
                time_index = {
                    "time_bucket": [int(v.as_py()) for v in time_table.column("time_bucket")],
                    "mmsi_list": [
                        [int(x) for x in (lst.as_py() or [])]
                        for lst in time_table.column("mmsi_list")
                    ],
                }

            meta_time_range = metadata.get("time_range_ms")
            if isinstance(meta_time_range, list) and len(meta_time_range) == 2:
                time_range = (int(meta_time_range[0]), int(meta_time_range[1]))
            elif time_index and time_index["time_bucket"]:
                t_min = int(min(time_index["time_bucket"]))
                t_max = int(max(time_index["time_bucket"]))
                time_range = (t_min, t_max)
            else:
                ts_table = pq.read_table(traj_path, columns=["timestamp_ms"])
                if ts_table.num_rows > 0:
                    import pyarrow.compute as pc

                    ts_col = ts_table.column("timestamp_ms")
                    time_range = (int(pc.min(ts_col).as_py()), int(pc.max(ts_col).as_py()))
            logger.info(
                f"Loaded unified schema for {area_id}: "
                f"records=streaming, ships={len(ships_meta)}"
            )
        else:
            # Legacy schema fallback
            legacy_path = area_dir / "ais_records.parquet"
            if legacy_path.exists():
                ts_table = pq.read_table(legacy_path, columns=["timestamp_ms"])
                if ts_table.num_rows > 0:
                    import pyarrow.compute as pc

                    ts_col = ts_table.column("timestamp_ms")
                    time_range = (int(pc.min(ts_col).as_py()), int(pc.max(ts_col).as_py()))
                logger.info(
                    f"Loaded legacy schema for {area_id}: "
                    f"records=streaming"
                )
            else:
                logger.warning(
                    "No AIS data found for area %s "
                    "(expected unified or legacy schema files)",
                    area_id,
                )

        # Load ENC boundary
        enc_boundary = self._load_enc_boundary(area_dir, metadata)

        cache = _AreaCache(
            metadata=metadata,
            records_table=records_table,
            ships_meta=ships_meta,
            time_index=time_index,
            schema=schema,
            enc_boundary=enc_boundary,
            time_range=time_range,
            trajectories_path=trajectories_path,
            legacy_path=legacy_path,
        )
        self._area_caches[area_id] = cache
        return cache

    def _load_enc_boundary(
        self, area_dir: Path, metadata: dict
    ) -> np.ndarray | None:
        """Load ENC boundary from npz or construct from bbox."""
        npz_path = area_dir / "enc_boundary.npz"

        if npz_path.exists():
            try:
                data = np.load(npz_path, allow_pickle=True)

                # Try area_geom (GeoJSON string)
                area_geom = data.get("area_geom")
                if area_geom is not None:
                    geom_str = str(area_geom)
                    boundary = self._parse_geojson_polygon(geom_str)
                    if boundary is not None:
                        return boundary

                # Try boundary_geom
                boundary_geom = data.get("boundary_geom")
                if boundary_geom is not None and boundary_geom != np.array(None):
                    geom_str = str(boundary_geom)
                    boundary = self._parse_geojson_polygon(geom_str)
                    if boundary is not None:
                        return boundary

                # Try bbox
                bbox = data.get("bbox")
                if bbox is not None and len(bbox) == 4:
                    return self._bbox_to_polygon(bbox)

            except Exception as e:
                logger.warning(f"Failed to load enc_boundary.npz: {e}")

        # Fallback: construct from metadata bbox
        bbox = metadata.get("bbox_wgs84")
        if bbox and len(bbox) == 4:
            return self._bbox_to_polygon(bbox)

        return None

    @staticmethod
    def _parse_geojson_polygon(geojson_str: str) -> np.ndarray | None:
        """Parse GeoJSON Polygon to Nx2 (lon, lat) array."""
        try:
            geom = json.loads(geojson_str)
            if geom.get("type") == "Polygon":
                coords = geom["coordinates"][0]  # outer ring
                return np.array(coords, dtype=np.float64)[:, :2]
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
        return None

    @staticmethod
    def _bbox_to_polygon(bbox: np.ndarray | list) -> np.ndarray:
        """Convert [min_lon, min_lat, max_lon, max_lat] to polygon."""
        min_lon, min_lat, max_lon, max_lat = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        return np.array(
            [
                [min_lon, min_lat],
                [max_lon, min_lat],
                [max_lon, max_lat],
                [min_lon, max_lat],
                [min_lon, min_lat],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _meta_to_training_area_info(
        area_id: str, meta: dict
    ) -> TrainingAreaInfo:
        """Convert manifest/metadata dict to TrainingAreaInfo."""
        bbox = meta.get("bbox_wgs84", [0, 0, 0, 0])
        min_lon, min_lat = bbox[0], bbox[1]
        max_lon, max_lat = bbox[2], bbox[3]

        return TrainingAreaInfo(
            area_id=area_id,
            name=meta.get("name", area_id),
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            center_lon=(min_lon + max_lon) / 2.0,
            center_lat=(min_lat + max_lat) / 2.0,
            split=meta.get("split", "train"),
            total_ais_records=meta.get("ais_records", 0),
            total_ships=meta.get("unique_ships", 0),
        )
