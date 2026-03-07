"""Termination condition module for waterway environment.

Provides modular, composable termination conditions for ship navigation.
"""

from .termination import (
    TerminationResult,
    TerminationCondition,
    TerminationChecker,
    CollisionCondition,
    BoundaryViolationCondition,
    GoalReachedCondition,
    TimeoutCondition,
    OutOfBoundsCondition,
    check_termination,
    create_default_checker,
    get_termination_flags,
)

__all__ = [
    "TerminationResult",
    "TerminationCondition",
    "TerminationChecker",
    "CollisionCondition",
    "BoundaryViolationCondition",
    "GoalReachedCondition",
    "TimeoutCondition",
    "OutOfBoundsCondition",
    "check_termination",
    "create_default_checker",
    "get_termination_flags",
]
