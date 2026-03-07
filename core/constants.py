"""Constants and conventions for waterway_env.

All units and conventions are documented here for consistency across the codebase.
"""

import math

# =============================================================================
# Coordinate System Conventions
# =============================================================================

# Heading convention: 0° = North, clockwise positive (nautical convention)
# Mathematical angle: 0° = East, counter-clockwise positive
# Conversion: math_angle = 90 - heading

# Coordinate systems:
# - WGS84 (EPSG:4326): longitude/latitude in degrees
# - Local plane: x = east, y = north, origin at scenario center

# =============================================================================
# Units
# =============================================================================

# Speed
KNOTS_TO_MPS = 0.514444  # 1 knot = 0.514444 m/s
MPS_TO_KNOTS = 1.0 / KNOTS_TO_MPS

# Angle
DEG_TO_RAD = math.pi / 180.0
RAD_TO_DEG = 180.0 / math.pi

# Distance
NM_TO_M = 1852.0  # 1 nautical mile = 1852 meters
M_TO_NM = 1.0 / NM_TO_M

# =============================================================================
# Default Thresholds and Parameters
# =============================================================================

# Safety distances (meters)
DEFAULT_SAFE_DISTANCE = 200.0  # Minimum safe distance for CPA
DEFAULT_COLLISION_DISTANCE = 50.0  # Collision threshold
DEFAULT_BOUNDARY_SAFE_DISTANCE = 100.0  # Safe distance to waterway boundary

# Time thresholds (seconds)
DEFAULT_TCPA_HORIZON = 900.0  # 15 minutes - maximum TCPA to consider
DEFAULT_DT = 1.0  # Default simulation timestep
DEFAULT_MAX_EPISODE_STEPS = 1800  # 30 minutes at dt=1s

# Speed limits (m/s)
DEFAULT_MIN_SPEED = 0.5  # Minimum speed for valid motion
DEFAULT_MAX_SPEED = 15.0  # Maximum speed (~30 knots)
LOW_SPEED_THRESHOLD = 0.1  # Below this, vessel is considered stationary

# Heading/ROT limits
DEFAULT_MAX_ROT = 10.0  # Maximum rate of turn (deg/s)
HEADING_TOLERANCE = 0.1  # Degrees - tolerance for heading comparison

# =============================================================================
# Observation Space Parameters
# =============================================================================

# Top-K targets for observation
DEFAULT_TOP_K_TARGETS = 10
MAX_TOP_K_TARGETS = 20

# Observation feature ranges (for normalization)
MAX_RELATIVE_DISTANCE = 5000.0  # meters
MAX_RELATIVE_SPEED = 30.0  # m/s
MAX_CPA = 5000.0  # meters
MAX_TCPA = 900.0  # seconds

# =============================================================================
# AIS Data Parameters
# =============================================================================

# AIS message intervals (typical)
AIS_CLASS_A_INTERVAL = 2.0  # seconds (underway, high speed)
AIS_CLASS_B_INTERVAL = 30.0  # seconds

# Data quality thresholds
MAX_AIS_GAP = 300.0  # Maximum gap before trajectory split (5 minutes)
MAX_AIS_SPEED_CHANGE = 5.0  # m/s per second - reject outliers
MAX_AIS_HEADING_CHANGE = 45.0  # deg per second - reject outliers

# =============================================================================
# Ship Type Codes (ITU-R M.1371)
# =============================================================================

# Common ship types
SHIP_TYPE_CARGO = 70
SHIP_TYPE_TANKER = 80
SHIP_TYPE_TUG = 52
SHIP_TYPE_PASSENGER = 60
SHIP_TYPE_FISHING = 30
SHIP_TYPE_SAILING = 36
SHIP_TYPE_PLEASURE = 37
SHIP_TYPE_NOT_SPECIFIED = 0

# Ship type categories
SHIP_TYPES_LARGE = {SHIP_TYPE_CARGO, SHIP_TYPE_TANKER, SHIP_TYPE_PASSENGER}
SHIP_TYPES_MANEUVERABLE = {SHIP_TYPE_TUG, SHIP_TYPE_FISHING, SHIP_TYPE_SAILING}

# =============================================================================
# Navigation Status Codes (ITU-R M.1371)
# =============================================================================

NAV_STATUS_UNDERWAY_ENGINE = 0
NAV_STATUS_AT_ANCHOR = 1
NAV_STATUS_NOT_UNDER_COMMAND = 2
NAV_STATUS_RESTRICTED_MANEUVERING = 3
NAV_STATUS_CONSTRAINED_DRAUGHT = 4
NAV_STATUS_MOORED = 5
NAV_STATUS_AGROUND = 6
NAV_STATUS_FISHING = 7
NAV_STATUS_UNDERWAY_SAILING = 8
NAV_STATUS_RESERVED = 9
NAV_STATUS_RESERVED_10 = 10
NAV_STATUS_TOWING_ASTERN = 11
NAV_STATUS_PUSHING_ALONGSIDE = 12
NAV_STATUS_RESERVED_13 = 13
NAV_STATUS_AIS_SART = 14
NAV_STATUS_UNDEFINED = 15

# Stationary navigation statuses
NAV_STATUS_STATIONARY = {
    NAV_STATUS_AT_ANCHOR,
    NAV_STATUS_MOORED,
    NAV_STATUS_AGROUND,
}

# =============================================================================
# Reward Function Parameters (Default)
# =============================================================================

# Reward weights (can be overridden in config)
DEFAULT_REWARD_COLLISION = -100.0
DEFAULT_REWARD_BOUNDARY_VIOLATION = -50.0
DEFAULT_REWARD_GOAL_REACHED = 50.0
DEFAULT_REWARD_STEP = -0.1  # Small negative to encourage efficiency
DEFAULT_REWARD_CPA_PENALTY_SCALE = 1.0
DEFAULT_REWARD_HEADING_SMOOTH_SCALE = 0.1
DEFAULT_REWARD_PROGRESS_SCALE = 1.0

# =============================================================================
# Rendering Parameters
# =============================================================================

DEFAULT_RENDER_WIDTH = 800
DEFAULT_RENDER_HEIGHT = 600
DEFAULT_RENDER_DPI = 100
DEFAULT_RENDER_SCALE = 100.0  # meters per screen unit
