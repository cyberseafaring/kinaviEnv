"""AIS data processing module."""

from .ais_store import AISStore
from .cleaning import (
    CleaningConfig,
    CleaningStats,
    clean_ais_records,
    compute_trajectory_quality,
    segment_trajectory,
    smooth_trajectory_spline,
)
from .interpolation import (
    InterpolatedState,
    interpolate_ais_records,
    interpolate_trajectory,
)
from .target_manager import (
    ShipTrajectory,
    TargetManager,
    select_top_k_targets,
)
from .viewport_manager import AdaptiveViewport, ViewportManager

__all__ = [
    "AISStore",
    # Cleaning
    "CleaningConfig",
    "CleaningStats",
    "clean_ais_records",
    "segment_trajectory",
    "smooth_trajectory_spline",
    "compute_trajectory_quality",
    # Interpolation
    "InterpolatedState",
    "interpolate_ais_records",
    "interpolate_trajectory",
    # Target management
    "ShipTrajectory",
    "TargetManager",
    "select_top_k_targets",
    # Viewport
    "ViewportManager",
    "AdaptiveViewport",
]
