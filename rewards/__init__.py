"""Reward computation module for waterway environment.

Provides modular, composable reward functions for ship navigation training.
"""

from .reward import (
    CPAInfo,
    RouteProgress,
    RewardTerm,
    RewardComposer,
    StepPenaltyTerm,
    ProgressRewardTerm,
    CrossTrackPenaltyTerm,
    CPAPenaltyTerm,
    BoundaryPenaltyTerm,
    SmoothnessPenaltyTerm,
    CollisionPenaltyTerm,
    BoundaryViolationPenaltyTerm,
    GoalReachedRewardTerm,
    compute_reward,
    create_default_composer,
)

__all__ = [
    "CPAInfo",
    "RouteProgress",
    "RewardTerm",
    "RewardComposer",
    "StepPenaltyTerm",
    "ProgressRewardTerm",
    "CrossTrackPenaltyTerm",
    "CPAPenaltyTerm",
    "BoundaryPenaltyTerm",
    "SmoothnessPenaltyTerm",
    "CollisionPenaltyTerm",
    "BoundaryViolationPenaltyTerm",
    "GoalReachedRewardTerm",
    "compute_reward",
    "create_default_composer",
]
