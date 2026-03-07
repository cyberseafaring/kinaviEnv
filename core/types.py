"""Core data types for waterway_env.

This module defines the fundamental data structures used throughout the environment.
All types are immutable dataclasses for clarity and safety.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Position:
    """A 2D position in local plane coordinates (meters)."""

    x: float  # East direction (meters)
    y: float  # North direction (meters)

    def to_array(self) -> np.ndarray:
        """Convert to numpy array [x, y]."""
        return np.array([self.x, self.y], dtype=np.float32)

    def distance_to(self, other: "Position") -> float:
        """Calculate Euclidean distance to another position."""
        return float(np.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2))


@dataclass(frozen=True)
class GeoPosition:
    """A geographic position in WGS84 coordinates."""

    longitude: float  # degrees
    latitude: float  # degrees


@dataclass(frozen=True)
class Velocity:
    """A 2D velocity vector in local plane coordinates."""

    vx: float  # East velocity component (m/s)
    vy: float  # North velocity component (m/s)

    @property
    def speed(self) -> float:
        """Magnitude of velocity (m/s)."""
        return float(np.sqrt(self.vx**2 + self.vy**2))

    @property
    def course(self) -> float:
        """Course over ground in nautical convention (0=North, clockwise, degrees)."""
        if self.speed < 1e-6:
            return 0.0
        # atan2(vx, vy) gives angle from North
        angle = np.degrees(np.arctan2(self.vx, self.vy))
        return float(angle % 360.0)

    def to_array(self) -> np.ndarray:
        """Convert to numpy array [vx, vy]."""
        return np.array([self.vx, self.vy], dtype=np.float32)

    @classmethod
    def from_speed_course(cls, speed: float, course: float) -> "Velocity":
        """Create velocity from speed and course (nautical convention)."""
        course_rad = np.radians(course)
        vx = speed * np.sin(course_rad)
        vy = speed * np.cos(course_rad)
        return cls(vx=float(vx), vy=float(vy))


@dataclass(frozen=True)
class ShipDimensions:
    """Ship physical dimensions."""

    length: float  # meters
    width: float  # meters (beam)
    draught: float | None = None  # meters

    @property
    def safety_radius(self) -> float:
        """Approximate safety radius for collision detection."""
        return max(self.length, self.width) / 2.0


@dataclass
class ShipState:
    """Complete state of a ship at a given time.

    This is mutable to allow efficient updates during simulation.
    """

    position: Position
    velocity: Velocity
    heading: float  # True heading in degrees (0=North, clockwise)
    rot: float = 0.0  # Rate of turn (degrees/second)
    dimensions: ShipDimensions | None = None

    @property
    def speed(self) -> float:
        """Speed over ground (m/s)."""
        return self.velocity.speed

    @property
    def course(self) -> float:
        """Course over ground (degrees)."""
        return self.velocity.course

    def to_array(self) -> np.ndarray:
        """Convert to numpy array [x, y, vx, vy, heading, rot]."""
        return np.array(
            [
                self.position.x,
                self.position.y,
                self.velocity.vx,
                self.velocity.vy,
                self.heading,
                self.rot,
            ],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class TargetShip:
    """A target (other) ship observed in the environment."""

    mmsi: int  # Maritime Mobile Service Identity
    state: ShipState
    ship_type: int = 0  # AIS ship type code
    nav_status: int = 15  # Navigation status (15 = undefined)
    ship_name: str | None = None

    @property
    def position(self) -> Position:
        return self.state.position

    @property
    def velocity(self) -> Velocity:
        return self.state.velocity


@dataclass(frozen=True)
class CPAInfo:
    """Closest Point of Approach information for a target."""

    target_mmsi: int
    cpa: float  # Distance at CPA (meters)
    tcpa: float  # Time to CPA (seconds), negative if already passed
    cpa_position_ego: Position  # Ego position at CPA
    cpa_position_target: Position  # Target position at CPA
    is_dangerous: bool  # True if CPA < safe threshold


@dataclass(frozen=True)
class RouteWaypoint:
    """A single waypoint on a route."""

    position: Position
    required_heading: float | None = None  # Required heading at waypoint (degrees)
    speed_limit: float | None = None  # Speed limit at this point (m/s)


@dataclass
class Route:
    """A navigation route defined by waypoints."""

    waypoints: list[RouteWaypoint]
    name: str | None = None

    def __len__(self) -> int:
        return len(self.waypoints)

    @property
    def total_length(self) -> float:
        """Total route length in meters."""
        if len(self.waypoints) < 2:
            return 0.0
        total = 0.0
        for i in range(len(self.waypoints) - 1):
            total += self.waypoints[i].position.distance_to(self.waypoints[i + 1].position)
        return total


@dataclass(frozen=True)
class EgoProgress:
    """Progress information for ego ship along route."""

    current_waypoint_idx: int  # Index of next waypoint to reach
    distance_to_next: float  # Distance to next waypoint (meters)
    cross_track_error: float  # Perpendicular distance from route line (meters)
    along_track_distance: float  # Distance traveled along route (meters)
    progress_fraction: float  # 0.0 to 1.0


@dataclass
class StateSnapshot:
    """Complete environment state at a single timestep.

    Used for observation building and reward computation.
    """

    time_s: float  # Current simulation time (seconds)
    ego: ShipState
    targets: list[TargetShip]
    ego_progress: EgoProgress | None = None
    cpa_infos: list[CPAInfo] = field(default_factory=list)

    # Derived quantities (computed lazily or cached)
    distance_to_boundary: float | None = None
    is_in_navigable_area: bool = True


@dataclass(frozen=True)
class StepInfo:
    """Information returned with each step.

    This provides detailed diagnostic information for debugging and analysis.
    """

    # Time information
    time_s: float
    dt: float

    # Ego state
    ego_position: tuple[float, float]  # (x, y)
    ego_velocity: tuple[float, float]  # (vx, vy)
    ego_heading: float
    ego_speed: float

    # Progress
    route_progress: float  # 0.0 to 1.0
    cross_track_error: float
    distance_to_goal: float

    # Safety
    min_cpa: float
    min_distance_to_target: float
    distance_to_boundary: float
    n_dangerous_targets: int

    # Reward breakdown
    reward_terms: dict[str, float]

    # Termination flags
    terminated: bool
    truncated: bool
    termination_reason: str | None

    # Version info for reproducibility
    api_version: str
    env_version: str


@dataclass(frozen=True)
class ScenarioConfig:
    """Configuration for a single scenario."""

    scenario_id: str
    area_id: str
    t0_utc: str  # ISO format timestamp
    duration_s: float
    dt_s: float
    projection_epsg: int
    projection_origin: tuple[float, float]  # (lon, lat) in WGS84
    route_waypoints: list[tuple[float, float]]  # [(x, y), ...] in local coords
    ego_init_position: tuple[float, float]  # (x, y)
    ego_init_heading: float
    ego_init_speed: float
    split: str = "train"  # "train", "val", "test"

    # Data pack references
    enc_pack: str | None = None
    ais_pack: str | None = None
    enc_hash: str | None = None
    ais_hash: str | None = None
