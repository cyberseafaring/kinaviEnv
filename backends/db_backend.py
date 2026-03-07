"""PostgreSQL/PostGIS database backend for ENC and AIS data."""

import logging

import numpy as np

from .base import AISRecord, Backend, TrainingAreaInfo

logger = logging.getLogger(__name__)


class DBBackend(Backend):
    """Database backend using PostgreSQL/PostGIS.

    Connects to the ENC database containing:
    - training_areas: Training scenario regions from m_covr
    - ais_records: Historical AIS data
    - ENC geometry tables (m_covr, depare, etc.)
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5432,
        database: str = "enc",
        user: str = "postgres",
        password: str | None = None,
    ):
        """Initialize database backend.

        Args:
            host: Database host
            port: Database port
            database: Database name
            user: Database user
            password: Database password
        """
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password

        self._conn = None
        self._connected = False

    def connect(self) -> bool:
        """Establish database connection.

        Returns:
            True if connection successful, False otherwise.
        """
        try:
            import psycopg2

            self._conn = psycopg2.connect(
                host=self.host,
                port=self.port,
                database=self.database,
                user=self.user,
                password=self.password,
            )
            self._connected = True
            logger.info(f"Connected to database {self.database}@{self.host}:{self.port}")
            return True
        except ImportError:
            logger.error(
                "psycopg2 not installed. Install with:\n"
                "  pip install psycopg2-binary"
            )
            return False
        except Exception as e:
            logger.error(
                f"Failed to connect to database: {e}\n"
                f"Connection details: host={self.host}, port={self.port}, db={self.database}\n"
                "Troubleshooting:\n"
                "  1. Ensure PostgreSQL/PostGIS is running\n"
                "  2. Check credentials: WATERWAY_DB_USER, WATERWAY_DB_PASSWORD\n"
                "  3. Verify database exists: WATERWAY_DB_NAME\n"
                "  4. Use 'docker-compose up -d postgis' if using Docker setup\n"
                "  5. Use backend_type='local' for toy environment without database"
            )
            return False

    def close(self) -> None:
        """Close database connection."""
        if self._conn:
            self._conn.close()
            self._connected = False
            logger.info("Database connection closed")

    def _ensure_connected(self) -> None:
        """Ensure we have a valid connection."""
        if not self._connected or self._conn is None:
            if not self.connect():
                raise ConnectionError("Failed to connect to database")

    def get_training_areas(self, split: str | None = None) -> list[TrainingAreaInfo]:
        """Get list of training areas."""
        self._ensure_connected()

        query = """
            SELECT
                ta.area_id, ta.name,
                ta.min_lon, ta.min_lat, ta.max_lon, ta.max_lat,
                ta.center_lon, ta.center_lat,
                ta.split,
                COALESCE(s.total_ais_records, 0) as total_records,
                COALESCE(s.total_ships, 0) as total_ships
            FROM training_areas ta
            LEFT JOIN area_statistics s ON ta.area_id = s.area_id
        """
        params = []

        if split:
            query += " WHERE ta.split = %s"
            params.append(split)

        query += " ORDER BY ta.min_lon"

        with self._conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()

        areas = []
        for row in rows:
            areas.append(
                TrainingAreaInfo(
                    area_id=row[0],
                    name=row[1] or "",
                    min_lon=row[2],
                    min_lat=row[3],
                    max_lon=row[4],
                    max_lat=row[5],
                    center_lon=row[6] or (row[2] + row[4]) / 2,
                    center_lat=row[7] or (row[3] + row[5]) / 2,
                    split=row[8] or "train",
                    total_ais_records=row[9],
                    total_ships=row[10],
                )
            )

        return areas

    def get_training_area(self, area_id: str) -> TrainingAreaInfo | None:
        """Get a specific training area by ID."""
        self._ensure_connected()

        query = """
            SELECT
                ta.area_id, ta.name,
                ta.min_lon, ta.min_lat, ta.max_lon, ta.max_lat,
                ta.center_lon, ta.center_lat,
                ta.split,
                COALESCE(s.total_ais_records, 0) as total_records,
                COALESCE(s.total_ships, 0) as total_ships
            FROM training_areas ta
            LEFT JOIN area_statistics s ON ta.area_id = s.area_id
            WHERE ta.area_id = %s
        """

        with self._conn.cursor() as cur:
            cur.execute(query, (area_id,))
            row = cur.fetchone()

        if not row:
            return None

        return TrainingAreaInfo(
            area_id=row[0],
            name=row[1] or "",
            min_lon=row[2],
            min_lat=row[3],
            max_lon=row[4],
            max_lat=row[5],
            center_lon=row[6] or (row[2] + row[4]) / 2,
            center_lat=row[7] or (row[3] + row[5]) / 2,
            split=row[8] or "train",
            total_ais_records=row[9],
            total_ships=row[10],
        )

    def get_ais_records(
        self,
        area_id: str,
        t_start_ms: int,
        t_end_ms: int,
        mmsi_list: list[int] | None = None,
    ) -> list[AISRecord]:
        """Get AIS records for an area and time range."""
        self._ensure_connected()

        query = """
            SELECT
                mmsi, longitude, latitude, timestamp_ms,
                sog, cog, heading, rot,
                ship_length, ship_width, ship_type, ship_name
            FROM ais_records
            WHERE area_id = %s
              AND timestamp_ms >= %s
              AND timestamp_ms <= %s
        """
        # Convert numpy types to Python natives for psycopg2
        t_start_ms = int(t_start_ms)
        t_end_ms = int(t_end_ms)
        params = [area_id, t_start_ms, t_end_ms]

        if mmsi_list:
            query += " AND mmsi = ANY(%s)"
            params.append(mmsi_list)

        query += " ORDER BY timestamp_ms"

        with self._conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()

        records = []
        for row in rows:
            records.append(
                AISRecord(
                    mmsi=row[0],
                    longitude=row[1],
                    latitude=row[2],
                    timestamp_ms=row[3],
                    sog=row[4],
                    cog=row[5],
                    heading=row[6],
                    rot=row[7],
                    ship_length=row[8],
                    ship_width=row[9],
                    ship_type=row[10],
                    ship_name=row[11],
                )
            )

        return records

    def get_ships_in_area(
        self,
        area_id: str,
        t_start_ms: int,
        t_end_ms: int,
    ) -> list[int]:
        """Get list of ship MMSIs present in area during time range."""
        self._ensure_connected()

        query = """
            SELECT DISTINCT mmsi
            FROM ais_records
            WHERE area_id = %s
              AND timestamp_ms >= %s
              AND timestamp_ms <= %s
            ORDER BY mmsi
        """

        # Convert numpy types to Python natives for psycopg2
        t_start_ms = int(t_start_ms)
        t_end_ms = int(t_end_ms)

        with self._conn.cursor() as cur:
            cur.execute(query, (area_id, t_start_ms, t_end_ms))
            rows = cur.fetchall()

        return [row[0] for row in rows]

    def get_enc_boundary(self, area_id: str) -> np.ndarray | None:
        """Get navigable area boundary polygon for an area.

        Uses the m_covr table to get the coverage polygon.
        """
        self._ensure_connected()

        # First get the coverage_id for this training area
        query = """
            SELECT coverage_id FROM training_areas WHERE area_id = %s
        """
        with self._conn.cursor() as cur:
            cur.execute(query, (area_id,))
            row = cur.fetchone()

        if not row or row[0] is None:
            # Fall back to bounding box
            return self._get_area_bbox(area_id)

        coverage_id = row[0]

        # Get the polygon geometry
        query = """
            SELECT ST_AsText(ST_Transform(geom, 4326))
            FROM m_covr
            WHERE id = %s AND catcov = 1
        """
        with self._conn.cursor() as cur:
            cur.execute(query, (coverage_id,))
            row = cur.fetchone()

        if not row:
            return self._get_area_bbox(area_id)

        # Parse WKT polygon
        wkt = row[0]
        return self._parse_wkt_polygon(wkt)

    def _get_area_bbox(self, area_id: str) -> np.ndarray | None:
        """Get bounding box as polygon for an area."""
        area = self.get_training_area(area_id)
        if not area:
            return None

        # Create rectangle from bounding box
        return np.array(
            [
                [area.min_lon, area.min_lat],
                [area.max_lon, area.min_lat],
                [area.max_lon, area.max_lat],
                [area.min_lon, area.max_lat],
                [area.min_lon, area.min_lat],  # Close polygon
            ]
        )

    def _parse_wkt_polygon(self, wkt: str) -> np.ndarray:
        """Parse WKT POLYGON string to numpy array."""
        # Simple WKT parser for POLYGON((x1 y1, x2 y2, ...))
        try:
            # Extract coordinates string
            if wkt.startswith("POLYGON"):
                coords_str = wkt.replace("POLYGON((", "").replace("))", "")
            elif wkt.startswith("MULTIPOLYGON"):
                # Take first polygon - format: MULTIPOLYGON(((x1 y1, x2 y2, ...)))
                # Remove outer structure
                inner = wkt.replace("MULTIPOLYGON(((", "").split(")))")[0]
                # Take the first ring
                coords_str = inner.split("),(")[0]
            else:
                return None

            # Parse coordinate pairs
            points = []
            for pair in coords_str.split(","):
                parts = pair.strip().split()
                if len(parts) >= 2:
                    points.append([float(parts[0]), float(parts[1])])

            return np.array(points)
        except Exception as e:
            logger.warning(f"Failed to parse WKT: {e}")
            return None

    def get_time_range(self, area_id: str) -> tuple[int, int]:
        """Get earliest and latest timestamp for an area."""
        self._ensure_connected()

        query = """
            SELECT MIN(timestamp_ms), MAX(timestamp_ms)
            FROM ais_records
            WHERE area_id = %s
        """

        with self._conn.cursor() as cur:
            cur.execute(query, (area_id,))
            row = cur.fetchone()

        if row and row[0] and row[1]:
            return row[0], row[1]

        return 0, 0

    def get_ship_trajectory(
        self,
        area_id: str,
        mmsi: int,
        t_start_ms: int,
        t_end_ms: int,
    ) -> list[AISRecord]:
        """Get trajectory for a specific ship."""
        return self.get_ais_records(area_id, t_start_ms, t_end_ms, mmsi_list=[mmsi])

    def get_active_ships_at_time(
        self,
        area_id: str,
        timestamp_ms: int,
        time_window_ms: int = 60000,  # 1 minute window
    ) -> list[AISRecord]:
        """Get most recent position for each ship near a given time.

        Args:
            area_id: Training area ID
            timestamp_ms: Target timestamp
            time_window_ms: Time window to search for records

        Returns:
            List of most recent AIS record for each ship
        """
        self._ensure_connected()

        query = """
            SELECT DISTINCT ON (mmsi)
                mmsi, longitude, latitude, timestamp_ms,
                sog, cog, heading, rot,
                ship_length, ship_width, ship_type, ship_name
            FROM ais_records
            WHERE area_id = %s
              AND timestamp_ms >= %s
              AND timestamp_ms <= %s
            ORDER BY mmsi, timestamp_ms DESC
        """

        # Convert numpy types to Python natives for psycopg2
        timestamp_ms = int(timestamp_ms)
        time_window_ms = int(time_window_ms)
        t_start = timestamp_ms - time_window_ms
        t_end = timestamp_ms + time_window_ms

        with self._conn.cursor() as cur:
            cur.execute(query, (area_id, t_start, t_end))
            rows = cur.fetchall()

        records = []
        for row in rows:
            records.append(
                AISRecord(
                    mmsi=row[0],
                    longitude=row[1],
                    latitude=row[2],
                    timestamp_ms=row[3],
                    sog=row[4],
                    cog=row[5],
                    heading=row[6],
                    rot=row[7],
                    ship_length=row[8],
                    ship_width=row[9],
                    ship_type=row[10],
                    ship_name=row[11],
                )
            )

        return records

    # ========== S-57 ENC Obstacle Extraction ==========

    def get_land_areas(self, area_id: str) -> list[dict]:
        """Get land areas (LNDARE) that are obstacles for navigation.

        Args:
            area_id: Training area ID

        Returns:
            List of land area dicts with 'geometry' (numpy array) and 'type'
        """
        self._ensure_connected()

        # Get training area bounding box
        area = self.get_training_area(area_id)
        if not area:
            return []

        query = """
            SELECT ST_AsText(ST_Transform(geom, 4326)), objl
            FROM lndare
            WHERE ST_Intersects(
                geom,
                ST_Transform(
                    ST_MakeEnvelope(%s, %s, %s, %s, 4326),
                    ST_SRID(geom)
                )
            )
        """

        try:
            with self._conn.cursor() as cur:
                cur.execute(
                    query, (area.min_lon, area.min_lat, area.max_lon, area.max_lat)
                )
                rows = cur.fetchall()
        except Exception as e:
            logger.warning(f"Failed to query LNDARE: {e}")
            return []

        obstacles = []
        for row in rows:
            wkt = row[0]
            coords = self._parse_wkt_polygon(wkt)
            if coords is not None:
                obstacles.append({
                    "geometry": coords,
                    "type": "land",
                    "layer": "LNDARE",
                })

        return obstacles

    def get_depth_areas(
        self,
        area_id: str,
        min_depth: float = 0.0,
        max_depth: float = 3.0,
    ) -> list[dict]:
        """Get shallow depth areas (DEPARE) that may be hazardous.

        Args:
            area_id: Training area ID
            min_depth: Minimum depth threshold (meters)
            max_depth: Maximum depth threshold (meters) - areas shallower are returned

        Returns:
            List of depth area dicts with 'geometry', 'drval1', 'drval2'
        """
        self._ensure_connected()

        area = self.get_training_area(area_id)
        if not area:
            return []

        # DEPARE has drval1 (min depth) and drval2 (max depth)
        query = """
            SELECT ST_AsText(ST_Transform(geom, 4326)), drval1, drval2
            FROM depare
            WHERE drval1 >= %s AND drval1 <= %s
              AND ST_Intersects(
                  geom,
                  ST_Transform(
                      ST_MakeEnvelope(%s, %s, %s, %s, 4326),
                      ST_SRID(geom)
                  )
              )
        """

        try:
            with self._conn.cursor() as cur:
                cur.execute(
                    query,
                    (min_depth, max_depth, area.min_lon, area.min_lat, area.max_lon, area.max_lat),
                )
                rows = cur.fetchall()
        except Exception as e:
            logger.warning(f"Failed to query DEPARE: {e}")
            return []

        obstacles = []
        for row in rows:
            wkt = row[0]
            coords = self._parse_wkt_polygon(wkt)
            if coords is not None:
                obstacles.append({
                    "geometry": coords,
                    "type": "shallow",
                    "layer": "DEPARE",
                    "drval1": row[1],
                    "drval2": row[2],
                })

        return obstacles

    def get_underwater_hazards(self, area_id: str) -> list[dict]:
        """Get underwater/rock/wreck hazards from S-57 layers.

        Queries UWTROC (underwater rocks), WRECKS, and OBSTRN (obstructions).

        Args:
            area_id: Training area ID

        Returns:
            List of hazard dicts with 'position' (lon, lat), 'type', 'layer'
        """
        self._ensure_connected()

        area = self.get_training_area(area_id)
        if not area:
            return []

        hazards = []

        # Query underwater rocks (UWTROC)
        hazards.extend(self._query_point_hazards(
            "uwtroc", area, "underwater_rock", "UWTROC"
        ))

        # Query wrecks (WRECKS)
        hazards.extend(self._query_point_hazards(
            "wrecks", area, "wreck", "WRECKS"
        ))

        # Query obstructions (OBSTRN)
        hazards.extend(self._query_point_hazards(
            "obstrn", area, "obstruction", "OBSTRN"
        ))

        return hazards

    def _query_point_hazards(
        self,
        table_name: str,
        area: TrainingAreaInfo,
        hazard_type: str,
        layer_name: str,
    ) -> list[dict]:
        """Query point hazards from a specific S-57 table.

        Args:
            table_name: Database table name
            area: Training area info
            hazard_type: Type string for the hazard
            layer_name: S-57 layer name

        Returns:
            List of hazard dicts
        """
        query = f"""
            SELECT ST_X(ST_Transform(geom, 4326)), ST_Y(ST_Transform(geom, 4326))
            FROM {table_name}
            WHERE ST_Intersects(
                geom,
                ST_Transform(
                    ST_MakeEnvelope(%s, %s, %s, %s, 4326),
                    ST_SRID(geom)
                )
            )
        """

        try:
            with self._conn.cursor() as cur:
                cur.execute(
                    query, (area.min_lon, area.min_lat, area.max_lon, area.max_lat)
                )
                rows = cur.fetchall()
        except Exception as e:
            # Table may not exist in all ENC datasets
            logger.debug(f"Failed to query {table_name}: {e}")
            return []

        hazards = []
        for row in rows:
            hazards.append({
                "position": (row[0], row[1]),  # (lon, lat)
                "type": hazard_type,
                "layer": layer_name,
            })

        return hazards

    def get_all_obstacles(
        self,
        area_id: str,
        include_land: bool = True,
        include_shallow: bool = True,
        include_hazards: bool = True,
        shallow_threshold: float = 3.0,
    ) -> dict[str, list[dict]]:
        """Get all navigation obstacles for an area.

        Combines land areas, shallow waters, and point hazards.

        Args:
            area_id: Training area ID
            include_land: Include land areas (LNDARE)
            include_shallow: Include shallow depth areas (DEPARE)
            include_hazards: Include point hazards (rocks, wrecks, etc.)
            shallow_threshold: Depth threshold for shallow areas (meters)

        Returns:
            Dict with keys 'land', 'shallow', 'hazards', each containing list of obstacles
        """
        result = {
            "land": [],
            "shallow": [],
            "hazards": [],
        }

        if include_land:
            result["land"] = self.get_land_areas(area_id)
            logger.info(f"Found {len(result['land'])} land areas")

        if include_shallow:
            result["shallow"] = self.get_depth_areas(
                area_id, min_depth=0.0, max_depth=shallow_threshold
            )
            logger.info(f"Found {len(result['shallow'])} shallow areas")

        if include_hazards:
            result["hazards"] = self.get_underwater_hazards(area_id)
            logger.info(f"Found {len(result['hazards'])} hazards")

        return result
