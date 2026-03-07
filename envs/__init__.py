"""Environment classes for waterway navigation."""

from waterway_env.envs.waterway_v0 import WaterwayEnvV0

# Wrappers
from waterway_env.envs.wrappers import (
    NormalizeObservation,
    NormalizeReward,
    ClipAction,
    ScaleAction,
    FrameStack,
    TimeLimit,
    RecordEpisodeStatistics,
    make_vec_env,
    make_training_env,
)

__all__ = [
    # Environments
    "WaterwayEnvV0",
    # Wrappers
    "NormalizeObservation",
    "NormalizeReward",
    "ClipAction",
    "ScaleAction",
    "FrameStack",
    "TimeLimit",
    "RecordEpisodeStatistics",
    # Utilities
    "make_vec_env",
    "make_training_env",
]
