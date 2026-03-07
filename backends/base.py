"""Backend base interface for data access."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class TrainingAreaInfo:
    """Information about a training area."""

    area_id: str
    name: str
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float
    center_lon: float
    center_lat: float
    split: str  # "train", "val", "test"
    total_ais_records: int = 0
    total_ships: int = 0


@dataclass
class AISRecord:
    """A single AIS record from the database."""

    mmsi: int
    longitude: float
    latitude: float
    timestamp_ms: int
    sog: float | None = None
    cog: float | None = None
    heading: float | None = None
    rot: float | None = None
    ship_length: float | None = None
    ship_width: float | None = None
    ship_type: int | None = None
    ship_name: str | None = None


@dataclass
class ENCBoundary:
    """Boundary polygon from ENC data."""

    polygon: np.ndarray  # Nx2 array of (x, y) coordinates
    boundary_type: str  # "navigable", "restricted", etc.


class Backend(ABC):
    """Abstract base class for data backends."""

    @abstractmethod
    def connect(self) -> bool:
        """Establish connection to data source."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Close connection."""
        pass

    @abstractmethod
    def get_training_areas(self, split: str | None = None) -> list[TrainingAreaInfo]:
        """Get list of training areas.

        Args:
            split: Optional filter by split ("train", "val", "test")
        """
        pass

    @abstractmethod
    def get_training_area(self, area_id: str) -> TrainingAreaInfo | None:
        """Get a specific training area by ID."""
        pass

    @abstractmethod
    def get_ais_records(
        self,
        area_id: str,
        t_start_ms: int,
        t_end_ms: int,
        mmsi_list: list[int] | None = None,
    ) -> list[AISRecord]:
        """Get AIS records for an area and time range.

        Args:
            area_id: Training area ID
            t_start_ms: Start timestamp (Unix ms)
            t_end_ms: End timestamp (Unix ms)
            mmsi_list: Optional list of specific MMSIs to query
        """
        pass

    @abstractmethod
    def get_ships_in_area(
        self,
        area_id: str,
        t_start_ms: int,
        t_end_ms: int,
    ) -> list[int]:
        """Get list of ship MMSIs present in area during time range."""
        pass

    @abstractmethod
    def get_enc_boundary(
        self,
        area_id: str,
    ) -> np.ndarray | None:
        """Get navigable area boundary polygon for an area.

        Returns:
            Nx2 array of boundary coordinates in WGS84, or None if not available.
        """
        pass

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
