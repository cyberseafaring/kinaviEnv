"""Coordinate projection utilities.

Handles conversion between WGS84 (geographic) and local plane (Cartesian) coordinates.
"""

from dataclasses import dataclass

import numpy as np

try:
    import pyproj

    HAS_PYPROJ = True
except ImportError:
    HAS_PYPROJ = False


@dataclass
class ProjectionInfo:
    """Information about a coordinate projection."""

    epsg_code: int  # EPSG code (e.g., 32650 for UTM zone 50N)
    origin_lon: float  # Origin longitude in WGS84
    origin_lat: float  # Origin latitude in WGS84
    description: str = ""


class Projector:
    """Coordinate projector for converting between WGS84 and local plane.

    Uses pyproj for accurate projection if available, otherwise falls back
    to a simple equirectangular approximation.
    """

    def __init__(
        self,
        origin_lon: float,
        origin_lat: float,
        epsg_code: int | None = None,
    ):
        """Initialize projector.

        Args:
            origin_lon: Origin longitude in WGS84 (degrees).
            origin_lat: Origin latitude in WGS84 (degrees).
            epsg_code: EPSG code for projection. If None, auto-selects UTM zone.
        """
        self.origin_lon = origin_lon
        self.origin_lat = origin_lat

        # Auto-select UTM zone if not specified
        if epsg_code is None:
            epsg_code = self._auto_select_utm_zone(origin_lon, origin_lat)
        self.epsg_code = epsg_code

        # Initialize pyproj transformers if available
        self._use_pyproj = HAS_PYPROJ
        if HAS_PYPROJ:
            self._init_pyproj()
        else:
            # Fallback: equirectangular approximation
            self._meters_per_deg_lon = 111320.0 * np.cos(np.radians(origin_lat))
            self._meters_per_deg_lat = 110540.0

        # Compute origin offset in projected coordinates
        if HAS_PYPROJ:
            self._origin_x, self._origin_y = self._proj_transformer.transform(
                origin_lon, origin_lat
            )
        else:
            self._origin_x = 0.0
            self._origin_y = 0.0

    def _init_pyproj(self) -> None:
        """Initialize pyproj transformers."""
        self._crs_wgs84 = pyproj.CRS.from_epsg(4326)
        self._crs_proj = pyproj.CRS.from_epsg(self.epsg_code)

        self._proj_transformer = pyproj.Transformer.from_crs(
            self._crs_wgs84, self._crs_proj, always_xy=True
        )
        self._inv_transformer = pyproj.Transformer.from_crs(
            self._crs_proj, self._crs_wgs84, always_xy=True
        )

    @staticmethod
    def _auto_select_utm_zone(lon: float, lat: float) -> int:
        """Auto-select appropriate UTM zone EPSG code.

        Args:
            lon: Longitude in degrees.
            lat: Latitude in degrees.

        Returns:
            EPSG code for the appropriate UTM zone.
        """
        # UTM zone number
        zone = int((lon + 180) / 6) + 1

        # EPSG code: 326XX for northern hemisphere, 327XX for southern
        if lat >= 0:
            return 32600 + zone
        else:
            return 32700 + zone

    def to_local(
        self,
        lon: float | np.ndarray,
        lat: float | np.ndarray,
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        """Convert WGS84 coordinates to local plane (x=east, y=north).

        Args:
            lon: Longitude in degrees.
            lat: Latitude in degrees.

        Returns:
            Tuple of (x, y) in meters, relative to origin.
        """
        if self._use_pyproj:
            x, y = self._proj_transformer.transform(lon, lat)
            return x - self._origin_x, y - self._origin_y
        else:
            # Equirectangular approximation
            x = (lon - self.origin_lon) * self._meters_per_deg_lon
            y = (lat - self.origin_lat) * self._meters_per_deg_lat
            return x, y

    def to_wgs84(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        """Convert local plane coordinates to WGS84.

        Args:
            x: Easting in meters (relative to origin).
            y: Northing in meters (relative to origin).

        Returns:
            Tuple of (longitude, latitude) in degrees.
        """
        if self._use_pyproj:
            lon, lat = self._inv_transformer.transform(x + self._origin_x, y + self._origin_y)
            return lon, lat
        else:
            # Equirectangular approximation
            lon = self.origin_lon + x / self._meters_per_deg_lon
            lat = self.origin_lat + y / self._meters_per_deg_lat
            return lon, lat

    def get_info(self) -> ProjectionInfo:
        """Get projection information."""
        return ProjectionInfo(
            epsg_code=self.epsg_code,
            origin_lon=self.origin_lon,
            origin_lat=self.origin_lat,
            description=f"UTM Zone {self.epsg_code - 32600 if self.epsg_code > 32600 and self.epsg_code < 32700 else self.epsg_code - 32700}",
        )


# Common projections for Chinese waters
def get_yangtze_projector() -> Projector:
    """Get projector for Yangtze River lower reaches (Nanjing to Shanghai).

    Uses UTM Zone 51N (EPSG:32651) with origin near Zhenjiang.
    """
    # Center of the waterway area
    return Projector(
        origin_lon=119.8,
        origin_lat=32.1,
        epsg_code=32651,
    )


def get_qingdao_projector() -> Projector:
    """Get projector for Qingdao port area.

    Uses UTM Zone 51N (EPSG:32651) with origin at Qingdao.
    """
    return Projector(
        origin_lon=120.3,
        origin_lat=36.0,
        epsg_code=32651,
    )


def distance_wgs84(
    lon1: float,
    lat1: float,
    lon2: float,
    lat2: float,
) -> float:
    """Compute approximate distance between two WGS84 points.

    Uses haversine formula for spherical Earth.

    Args:
        lon1, lat1: First point (degrees).
        lon2, lat2: Second point (degrees).

    Returns:
        Distance in meters.
    """
    R = 6371000.0  # Earth radius in meters

    lon1_rad = np.radians(lon1)
    lat1_rad = np.radians(lat1)
    lon2_rad = np.radians(lon2)
    lat2_rad = np.radians(lat2)

    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return float(R * c)


def bearing_wgs84(
    lon1: float,
    lat1: float,
    lon2: float,
    lat2: float,
) -> float:
    """Compute bearing from first point to second in WGS84.

    Args:
        lon1, lat1: First point (degrees).
        lon2, lat2: Second point (degrees).

    Returns:
        Bearing in degrees (0 = North, clockwise).
    """
    lon1_rad = np.radians(lon1)
    lat1_rad = np.radians(lat1)
    lon2_rad = np.radians(lon2)
    lat2_rad = np.radians(lat2)

    dlon = lon2_rad - lon1_rad

    x = np.sin(dlon) * np.cos(lat2_rad)
    y = np.cos(lat1_rad) * np.sin(lat2_rad) - np.sin(lat1_rad) * np.cos(lat2_rad) * np.cos(dlon)

    bearing = np.degrees(np.arctan2(x, y))
    return float(bearing % 360.0)
