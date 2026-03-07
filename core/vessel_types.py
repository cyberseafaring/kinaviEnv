"""
Vessel type definitions for waterway environments.

Defines different vessel types with their physical characteristics,
SVG rendering parameters, and dynamic properties.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class VesselCategory(str, Enum):
    """Major vessel categories based on AIS ship type codes."""

    CARGO = "cargo"  # 70-79: Cargo ships
    TANKER = "tanker"  # 80-89: Tankers
    PASSENGER = "passenger"  # 60-69: Passenger ships
    TUG = "tug"  # 31-32: Tug boats
    BARGE = "barge"  # 非自航驳船
    FISHING = "fishing"  # 30: Fishing
    SAILING = "sailing"  # 36: Sailing vessels
    PLEASURE = "pleasure"  # 37: Pleasure craft
    HSC = "hsc"  # 40-49: High speed craft
    PILOT = "pilot"  # 50: Pilot vessel
    SAR = "sar"  # 51: Search and rescue
    MILITARY = "military"  # 35: Military ops
    OTHER = "other"  # Default/unknown


@dataclass
class VesselShape:
    """
    SVG shape parameters for vessel rendering.

    All dimensions are relative to a unit size (scaled during rendering).
    Ship points upward (bow at -y) in local coordinates before rotation.
    """

    # Shape points as list of [x, y] relative coordinates
    # Bow should be at negative y (pointing up before rotation)
    points: list[list[float]] = field(default_factory=list)

    # Length-to-width ratio (for scaling)
    length_ratio: float = 2.5

    # Default fill and stroke colors
    fill_color: str = "#888888"
    stroke_color: str = "#666666"
    stroke_width: float = 1.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "points": self.points,
            "length_ratio": self.length_ratio,
            "fill_color": self.fill_color,
            "stroke_color": self.stroke_color,
            "stroke_width": self.stroke_width,
        }


@dataclass
class VesselDynamics:
    """
    Dynamic/maneuvering properties of a vessel type.

    These parameters affect simulation and can be used for
    different fidelity models (kinematic, simplified Nomoto, etc.)
    """

    # Speed limits (m/s)
    max_speed: float = 10.0
    cruise_speed: float = 5.0
    min_speed: float = 0.0

    # Acceleration limits (m/s²)
    max_acceleration: float = 0.5
    max_deceleration: float = 1.0

    # Turning limits
    max_turn_rate: float = 0.1  # rad/s
    turn_time_constant: float = 30.0  # seconds (for Nomoto model)

    # Stopping distance at cruise speed (meters)
    stopping_distance: float = 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_speed": self.max_speed,
            "cruise_speed": self.cruise_speed,
            "min_speed": self.min_speed,
            "max_acceleration": self.max_acceleration,
            "max_deceleration": self.max_deceleration,
            "max_turn_rate": self.max_turn_rate,
            "turn_time_constant": self.turn_time_constant,
            "stopping_distance": self.stopping_distance,
        }


@dataclass
class VesselType:
    """
    Complete vessel type definition.

    Combines category, shape, dynamics, and metadata for a vessel type.
    """

    id: str
    name: str
    name_cn: str  # Chinese name
    category: VesselCategory
    shape: VesselShape
    dynamics: VesselDynamics

    # Physical dimensions (for collision detection)
    typical_length: float = 100.0  # meters
    typical_beam: float = 15.0  # meters

    # AIS type code range (if applicable)
    ais_type_codes: list[int] = field(default_factory=list)

    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "name_cn": self.name_cn,
            "category": self.category.value,
            "shape": self.shape.to_dict(),
            "dynamics": self.dynamics.to_dict(),
            "typical_length": self.typical_length,
            "typical_beam": self.typical_beam,
            "ais_type_codes": self.ais_type_codes,
            "description": self.description,
        }


# =============================================================================
# Predefined Vessel Types
# =============================================================================

# Shape definitions (normalized, ship points up before rotation)
# Format: [[x, y], ...] where bow is at top (-y), stern at bottom (+y)

# 货船形状 - 船首较尖
CARGO_SHAPE = VesselShape(
    points=[
        [0.0, -1.0],       # Bow (sharp)
        [0.35, -0.5],      # Starboard bow
        [0.4, 0.3],        # Starboard midship
        [0.35, 0.8],       # Starboard quarter
        [-0.35, 0.8],      # Port quarter
        [-0.4, 0.3],       # Port midship
        [-0.35, -0.5],     # Port bow
    ],
    length_ratio=2.8,
    fill_color="#4A90D9",  # Blue
    stroke_color="#2E5A8C",
    stroke_width=2.0,
)

# 驳船形状 - 细长、船首平直
BARGE_SHAPE = VesselShape(
    points=[
        [-0.25, -1.0],     # Bow port (flat bow)
        [0.25, -1.0],      # Bow starboard (flat bow)
        [0.3, -0.7],       # Starboard bow corner
        [0.3, 0.9],        # Starboard stern
        [-0.3, 0.9],       # Port stern
        [-0.3, -0.7],      # Port bow corner
    ],
    length_ratio=4.0,  # Very elongated
    fill_color="#8B6914",  # Brown/tan
    stroke_color="#5C4A0F",
    stroke_width=1.5,
)

# 拖轮形状 - 短粗、机动性强
TUG_SHAPE = VesselShape(
    points=[
        [0.0, -0.8],       # Bow
        [0.4, -0.3],       # Starboard bow
        [0.45, 0.4],       # Starboard midship
        [0.35, 0.7],       # Starboard stern
        [-0.35, 0.7],      # Port stern
        [-0.45, 0.4],      # Port midship
        [-0.4, -0.3],      # Port bow
    ],
    length_ratio=1.8,  # Short and wide
    fill_color="#D94A4A",  # Red
    stroke_color="#8C2E2E",
    stroke_width=2.0,
)

# 油轮形状 - 大型、船首圆润
TANKER_SHAPE = VesselShape(
    points=[
        [0.0, -1.0],       # Bow
        [0.3, -0.6],       # Starboard bow
        [0.4, 0.0],        # Starboard midship
        [0.4, 0.7],        # Starboard quarter
        [0.3, 0.9],        # Starboard stern
        [-0.3, 0.9],       # Port stern
        [-0.4, 0.7],       # Port quarter
        [-0.4, 0.0],       # Port midship
        [-0.3, -0.6],      # Port bow
    ],
    length_ratio=3.0,
    fill_color="#1A1A1A",  # Black
    stroke_color="#444444",
    stroke_width=2.0,
)

# 客船形状 - 优雅流线型
PASSENGER_SHAPE = VesselShape(
    points=[
        [0.0, -1.0],       # Bow (sharp)
        [0.25, -0.6],      # Starboard bow
        [0.35, 0.0],       # Starboard midship
        [0.35, 0.6],       # Starboard quarter
        [0.2, 0.85],       # Starboard stern
        [-0.2, 0.85],      # Port stern
        [-0.35, 0.6],      # Port quarter
        [-0.35, 0.0],      # Port midship
        [-0.25, -0.6],     # Port bow
    ],
    length_ratio=3.5,
    fill_color="#FFFFFF",  # White
    stroke_color="#333333",
    stroke_width=2.0,
)

# 渔船形状 - 小型、船首尖
FISHING_SHAPE = VesselShape(
    points=[
        [0.0, -1.0],       # Bow
        [0.35, -0.3],      # Starboard bow
        [0.4, 0.5],        # Starboard stern
        [-0.4, 0.5],       # Port stern
        [-0.35, -0.3],     # Port bow
    ],
    length_ratio=2.0,
    fill_color="#228B22",  # Forest green
    stroke_color="#145214",
    stroke_width=1.5,
)

# 集装箱船形状 - 大型方形
CONTAINER_SHAPE = VesselShape(
    points=[
        [0.0, -1.0],       # Bow
        [0.38, -0.6],      # Starboard bow
        [0.42, 0.2],       # Starboard midship
        [0.42, 0.85],      # Starboard stern
        [-0.42, 0.85],     # Port stern
        [-0.42, 0.2],      # Port midship
        [-0.38, -0.6],     # Port bow
    ],
    length_ratio=3.2,
    fill_color="#FF6B35",  # Orange
    stroke_color="#CC4400",
    stroke_width=2.0,
)

# 默认/其他船型
DEFAULT_SHAPE = VesselShape(
    points=[
        [0.0, -1.0],       # Bow
        [0.35, -0.4],      # Starboard bow
        [0.35, 0.7],       # Starboard stern
        [-0.35, 0.7],      # Port stern
        [-0.35, -0.4],     # Port bow
    ],
    length_ratio=2.5,
    fill_color="#888888",  # Gray
    stroke_color="#555555",
    stroke_width=1.5,
)

# Ego ship shape (controlled agent) - distinctive green
EGO_SHAPE = VesselShape(
    points=[
        [0.0, -1.2],       # Bow (sharp, extended)
        [0.35, -0.4],      # Starboard bow
        [0.4, 0.3],        # Starboard midship
        [0.3, 0.7],        # Starboard stern
        [-0.3, 0.7],       # Port stern
        [-0.4, 0.3],       # Port midship
        [-0.35, -0.4],     # Port bow
    ],
    length_ratio=2.5,
    fill_color="#00FF88",  # Bright green
    stroke_color="#00AA55",
    stroke_width=2.5,
)


# =============================================================================
# Vessel Type Registry
# =============================================================================

# Standard vessel types
VESSEL_TYPES: dict[str, VesselType] = {
    "ego": VesselType(
        id="ego",
        name="Ego Ship",
        name_cn="本船",
        category=VesselCategory.OTHER,
        shape=EGO_SHAPE,
        dynamics=VesselDynamics(
            max_speed=10.0,
            cruise_speed=5.0,
            max_acceleration=0.5,
            max_turn_rate=0.1,
        ),
        description="Controlled agent ship",
    ),
    "cargo": VesselType(
        id="cargo",
        name="Cargo Ship",
        name_cn="货船",
        category=VesselCategory.CARGO,
        shape=CARGO_SHAPE,
        dynamics=VesselDynamics(
            max_speed=12.0,
            cruise_speed=8.0,
            max_acceleration=0.3,
            max_turn_rate=0.05,
            stopping_distance=300.0,
        ),
        typical_length=150.0,
        typical_beam=25.0,
        ais_type_codes=list(range(70, 80)),
        description="General cargo vessel",
    ),
    "barge": VesselType(
        id="barge",
        name="Barge",
        name_cn="驳船",
        category=VesselCategory.BARGE,
        shape=BARGE_SHAPE,
        dynamics=VesselDynamics(
            max_speed=6.0,
            cruise_speed=4.0,
            max_acceleration=0.1,
            max_deceleration=0.2,
            max_turn_rate=0.02,  # Very slow turning
            stopping_distance=200.0,
        ),
        typical_length=80.0,
        typical_beam=12.0,
        description="River barge (common on Yangtze River)",
    ),
    "tug": VesselType(
        id="tug",
        name="Tug Boat",
        name_cn="拖轮",
        category=VesselCategory.TUG,
        shape=TUG_SHAPE,
        dynamics=VesselDynamics(
            max_speed=14.0,
            cruise_speed=8.0,
            max_acceleration=1.0,
            max_deceleration=2.0,
            max_turn_rate=0.2,  # Very maneuverable
            stopping_distance=30.0,
        ),
        typical_length=30.0,
        typical_beam=10.0,
        ais_type_codes=[31, 32],
        description="Tugboat, highly maneuverable",
    ),
    "tanker": VesselType(
        id="tanker",
        name="Tanker",
        name_cn="油轮",
        category=VesselCategory.TANKER,
        shape=TANKER_SHAPE,
        dynamics=VesselDynamics(
            max_speed=10.0,
            cruise_speed=6.0,
            max_acceleration=0.2,
            max_deceleration=0.3,
            max_turn_rate=0.03,  # Slow turning
            stopping_distance=500.0,
        ),
        typical_length=200.0,
        typical_beam=35.0,
        ais_type_codes=list(range(80, 90)),
        description="Oil/chemical tanker",
    ),
    "passenger": VesselType(
        id="passenger",
        name="Passenger Ship",
        name_cn="客船",
        category=VesselCategory.PASSENGER,
        shape=PASSENGER_SHAPE,
        dynamics=VesselDynamics(
            max_speed=18.0,
            cruise_speed=12.0,
            max_acceleration=0.4,
            max_turn_rate=0.08,
            stopping_distance=200.0,
        ),
        typical_length=180.0,
        typical_beam=28.0,
        ais_type_codes=list(range(60, 70)),
        description="Passenger/cruise vessel",
    ),
    "fishing": VesselType(
        id="fishing",
        name="Fishing Vessel",
        name_cn="渔船",
        category=VesselCategory.FISHING,
        shape=FISHING_SHAPE,
        dynamics=VesselDynamics(
            max_speed=12.0,
            cruise_speed=6.0,
            max_acceleration=0.8,
            max_turn_rate=0.15,
            stopping_distance=40.0,
        ),
        typical_length=25.0,
        typical_beam=7.0,
        ais_type_codes=[30],
        description="Fishing vessel",
    ),
    "container": VesselType(
        id="container",
        name="Container Ship",
        name_cn="集装箱船",
        category=VesselCategory.CARGO,
        shape=CONTAINER_SHAPE,
        dynamics=VesselDynamics(
            max_speed=14.0,
            cruise_speed=10.0,
            max_acceleration=0.25,
            max_deceleration=0.4,
            max_turn_rate=0.04,
            stopping_distance=400.0,
        ),
        typical_length=250.0,
        typical_beam=32.0,
        ais_type_codes=[71, 72, 73, 74],
        description="Container cargo vessel",
    ),
    "default": VesselType(
        id="default",
        name="Unknown Vessel",
        name_cn="未知船舶",
        category=VesselCategory.OTHER,
        shape=DEFAULT_SHAPE,
        dynamics=VesselDynamics(),
        description="Default vessel type for unknown ships",
    ),
}


def get_vessel_type(type_id: str) -> VesselType:
    """Get vessel type by ID, returns default if not found."""
    return VESSEL_TYPES.get(type_id, VESSEL_TYPES["default"])


def get_vessel_type_by_ais_code(ais_code: int) -> VesselType:
    """Get vessel type based on AIS ship type code."""
    for vessel_type in VESSEL_TYPES.values():
        if ais_code in vessel_type.ais_type_codes:
            return vessel_type
    return VESSEL_TYPES["default"]


def get_all_vessel_types() -> dict[str, VesselType]:
    """Get all registered vessel types."""
    return VESSEL_TYPES.copy()
