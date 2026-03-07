"""Core utilities and types for waterway_env."""

from .config import (
    ActionConfig,
    BackendConfig,
    EgoConfig,
    EnvConfig,
    ObservationConfig,
    RenderConfig,
    RewardConfig,
    SimulationConfig,
    TerminationConfig,
    get_default_config,
    get_toy_config,
)
from .config_loader import (
    config_from_dict,
    get_preset_config,
    list_presets,
    load_config_from_yaml,
    make_config,
    save_config_to_yaml,
)
from .constants import (
    DEFAULT_BOUNDARY_SAFE_DISTANCE,
    DEFAULT_COLLISION_DISTANCE,
    DEFAULT_DT,
    DEFAULT_MAX_EPISODE_STEPS,
    # Thresholds
    DEFAULT_SAFE_DISTANCE,
    DEFAULT_TOP_K_TARGETS,
    DEG_TO_RAD,
    # Units
    KNOTS_TO_MPS,
    M_TO_NM,
    MPS_TO_KNOTS,
    NM_TO_M,
    RAD_TO_DEG,
)
from .rng import (
    RNGManager,
    derive_seeds,
    get_default_rng,
    get_seeding_tuple,
    set_global_seed,
)
from .spatial_index import CircularBuffer, GridSpatialIndex, ViewportPredictor
from .types import (
    CPAInfo,
    EgoProgress,
    GeoPosition,
    Position,
    Route,
    RouteWaypoint,
    ScenarioConfig,
    ShipDimensions,
    ShipState,
    StateSnapshot,
    StepInfo,
    TargetShip,
    Velocity,
)

__all__ = [
    # Config
    "EnvConfig",
    "SimulationConfig",
    "EgoConfig",
    "ActionConfig",
    "ObservationConfig",
    "RewardConfig",
    "TerminationConfig",
    "RenderConfig",
    "BackendConfig",
    "get_default_config",
    "get_toy_config",
    # Config loader
    "load_config_from_yaml",
    "save_config_to_yaml",
    "config_from_dict",
    "get_preset_config",
    "list_presets",
    "make_config",
    # Constants
    "KNOTS_TO_MPS",
    "MPS_TO_KNOTS",
    "DEG_TO_RAD",
    "RAD_TO_DEG",
    "NM_TO_M",
    "M_TO_NM",
    "DEFAULT_SAFE_DISTANCE",
    "DEFAULT_COLLISION_DISTANCE",
    "DEFAULT_BOUNDARY_SAFE_DISTANCE",
    "DEFAULT_DT",
    "DEFAULT_MAX_EPISODE_STEPS",
    "DEFAULT_TOP_K_TARGETS",
    # Types
    "Position",
    "GeoPosition",
    "Velocity",
    "ShipDimensions",
    "ShipState",
    "TargetShip",
    "CPAInfo",
    "RouteWaypoint",
    "Route",
    "EgoProgress",
    "StateSnapshot",
    "StepInfo",
    "ScenarioConfig",
    # RNG
    "RNGManager",
    "get_default_rng",
    "set_global_seed",
    "derive_seeds",
    "get_seeding_tuple",
    # Spatial Index
    "GridSpatialIndex",
    "CircularBuffer",
    "ViewportPredictor",
]
