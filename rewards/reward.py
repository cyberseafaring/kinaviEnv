"""Reward computation module for waterway environment.

This module provides modular, composable reward functions for ship navigation training.
Includes individual reward terms and a composer for combining them.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import numpy as np

from ..core.config import RewardConfig


class StateProtocol(Protocol):
    """Protocol for state objects that can be used in reward computation."""

    @property
    def position(self) -> Any: ...

    @property
    def velocity(self) -> Any: ...

    @property
    def heading(self) -> float: ...

    @property
    def rot(self) -> float: ...


@dataclass
class CPAInfo:
    """Closest Point of Approach information."""

    cpa: float  # Distance at CPA (meters)
    tcpa: float  # Time to CPA (seconds)
    target_id: str | int | None = None


@dataclass
class RouteProgress:
    """Route progress information."""

    progress_fraction: float  # 0.0 to 1.0
    cross_track_error: float  # meters, signed
    distance_to_next: float  # meters
    current_waypoint_idx: int = 0


class RewardTerm(ABC):
    """Abstract base class for individual reward terms.

    Each reward term computes a single component of the total reward.
    Terms can be enabled/disabled and weighted independently.
    """

    def __init__(self, name: str, weight: float = 1.0, enabled: bool = True):
        """Initialize reward term.

        Args:
            name: Unique identifier for this term
            weight: Multiplier applied to computed reward
            enabled: Whether this term is active
        """
        self.name = name
        self.weight = weight
        self.enabled = enabled

    @abstractmethod
    def compute(self, state: Any, **kwargs: Any) -> float:
        """Compute the reward value for this term.

        Args:
            state: Current environment state (ego state, targets, etc.)
            **kwargs: Additional context (config, route progress, etc.)

        Returns:
            Reward value (before weight is applied)
        """
        pass

    def __call__(self, state: Any, **kwargs: Any) -> float:
        """Compute weighted reward if enabled."""
        if not self.enabled:
            return 0.0
        return self.weight * self.compute(state, **kwargs)


class StepPenaltyTerm(RewardTerm):
    """Constant penalty applied each step to encourage efficiency."""

    def __init__(self, penalty: float = -0.01, **kwargs: Any):
        super().__init__(name="step", **kwargs)
        self.penalty = penalty

    def compute(self, state: Any, **kwargs: Any) -> float:
        return self.penalty


class ProgressRewardTerm(RewardTerm):
    """Reward for making progress along the route."""

    def __init__(self, scale: float = 1.0, **kwargs: Any):
        super().__init__(name="progress", **kwargs)
        self.scale = scale

    def compute(self, state: Any, **kwargs: Any) -> float:
        route_progress: RouteProgress | None = kwargs.get("route_progress")
        if route_progress is None:
            return 0.0
        return route_progress.progress_fraction * self.scale * 0.5


class CrossTrackPenaltyTerm(RewardTerm):
    """Penalty for deviation from planned route."""

    def __init__(self, scale: float = 0.1, max_error: float = 200.0, **kwargs: Any):
        super().__init__(name="cross_track", **kwargs)
        self.scale = scale
        self.max_error = max_error

    def compute(self, state: Any, **kwargs: Any) -> float:
        route_progress: RouteProgress | None = kwargs.get("route_progress")
        if route_progress is None:
            return 0.0
        penalty = abs(route_progress.cross_track_error) / self.max_error * self.scale
        return -penalty


class CPAPenaltyTerm(RewardTerm):
    """Penalty for close encounters with other vessels."""

    def __init__(
        self,
        scale: float = 1.0,
        safe_threshold: float = 200.0,
        danger_threshold: float = 50.0,
        **kwargs: Any,
    ):
        super().__init__(name="cpa_penalty", **kwargs)
        self.scale = scale
        self.safe_threshold = safe_threshold
        self.danger_threshold = danger_threshold

    def compute(self, state: Any, **kwargs: Any) -> float:
        cpa_infos: list[CPAInfo] | None = kwargs.get("cpa_infos")
        if not cpa_infos:
            return 0.0

        min_cpa = min(info.cpa for info in cpa_infos)
        if min_cpa >= self.safe_threshold:
            return 0.0

        penalty = (self.safe_threshold - min_cpa) / self.safe_threshold * self.scale
        return -penalty


class BoundaryPenaltyTerm(RewardTerm):
    """Penalty for approaching waterway boundaries."""

    def __init__(
        self,
        scale: float = 0.5,
        threshold: float = 100.0,
        **kwargs: Any,
    ):
        super().__init__(name="boundary", **kwargs)
        self.scale = scale
        self.threshold = threshold

    def compute(self, state: Any, **kwargs: Any) -> float:
        dist_to_boundary: float | None = kwargs.get("dist_to_boundary")
        if dist_to_boundary is None or dist_to_boundary >= self.threshold:
            return 0.0

        penalty = (self.threshold - dist_to_boundary) / self.threshold * self.scale
        return -penalty


class SmoothnessPenaltyTerm(RewardTerm):
    """Penalty for aggressive heading changes."""

    def __init__(
        self,
        scale: float = 0.1,
        max_rot: float = 10.0,
        **kwargs: Any,
    ):
        super().__init__(name="smoothness", **kwargs)
        self.scale = scale
        self.max_rot = max_rot

    def compute(self, state: Any, **kwargs: Any) -> float:
        if not hasattr(state, "rot"):
            return 0.0
        rot = abs(state.rot)
        if rot <= 0:
            return 0.0
        penalty = rot / self.max_rot * self.scale
        return -penalty


class CollisionPenaltyTerm(RewardTerm):
    """Large penalty for collision events."""

    def __init__(self, penalty: float = -100.0, **kwargs: Any):
        super().__init__(name="collision", **kwargs)
        self.penalty = penalty

    def compute(self, state: Any, **kwargs: Any) -> float:
        collision: bool = kwargs.get("collision", False)
        return self.penalty if collision else 0.0


class BoundaryViolationPenaltyTerm(RewardTerm):
    """Penalty for leaving navigable area."""

    def __init__(self, penalty: float = -50.0, **kwargs: Any):
        super().__init__(name="boundary_violation", **kwargs)
        self.penalty = penalty

    def compute(self, state: Any, **kwargs: Any) -> float:
        boundary_violation: bool = kwargs.get("boundary_violation", False)
        return self.penalty if boundary_violation else 0.0


class GoalReachedRewardTerm(RewardTerm):
    """Large reward for reaching the goal."""

    def __init__(self, reward: float = 100.0, **kwargs: Any):
        super().__init__(name="goal_reached", **kwargs)
        self.reward = reward

    def compute(self, state: Any, **kwargs: Any) -> float:
        goal_reached: bool = kwargs.get("goal_reached", False)
        return self.reward if goal_reached else 0.0


class RewardComposer:
    """Combines multiple reward terms into a total reward.

    Supports adding, removing, and configuring reward terms dynamically.
    """

    def __init__(self):
        """Initialize empty reward composer."""
        self._terms: dict[str, RewardTerm] = {}

    def add_term(
        self,
        name: str,
        compute_fn: Callable[[Any], float],
        weight: float = 1.0,
        enabled: bool = True,
    ) -> None:
        """Add a reward term using a callable.

        Args:
            name: Unique identifier for the term
            compute_fn: Function that computes the reward value
            weight: Multiplier for the reward
            enabled: Whether the term is active
        """

        class FunctionalTerm(RewardTerm):
            def __init__(self, fn: Callable[[Any], float], **kwargs: Any):
                super().__init__(**kwargs)
                self._fn = fn

            def compute(self, state: Any, **kwargs: Any) -> float:
                return self._fn(state)

        self._terms[name] = FunctionalTerm(compute_fn, name=name, weight=weight, enabled=enabled)

    def add_reward_term(self, term: RewardTerm) -> None:
        """Add a RewardTerm instance.

        Args:
            term: RewardTerm instance to add
        """
        self._terms[term.name] = term

    def remove_term(self, name: str) -> bool:
        """Remove a reward term by name.

        Args:
            name: Term identifier

        Returns:
            True if term was removed, False if not found
        """
        if name in self._terms:
            del self._terms[name]
            return True
        return False

    def set_weight(self, name: str, weight: float) -> bool:
        """Set the weight of a term.

        Args:
            name: Term identifier
            weight: New weight value

        Returns:
            True if term was updated, False if not found
        """
        if name in self._terms:
            self._terms[name].weight = weight
            return True
        return False

    def set_enabled(self, name: str, enabled: bool) -> bool:
        """Enable or disable a term.

        Args:
            name: Term identifier
            enabled: New enabled state

        Returns:
            True if term was updated, False if not found
        """
        if name in self._terms:
            self._terms[name].enabled = enabled
            return True
        return False

    def compute(self, state: Any, **kwargs: Any) -> tuple[float, dict[str, float]]:
        """Compute total reward from all terms.

        Args:
            state: Environment state
            **kwargs: Additional context passed to terms

        Returns:
            Tuple of (total_reward, dict of individual term values)
        """
        terms: dict[str, float] = {}
        total = 0.0

        for name, term in self._terms.items():
            value = term(state, **kwargs)
            if value != 0.0:
                terms[name] = value
                total += value

        return total, terms

    @property
    def term_names(self) -> list[str]:
        """Get list of all term names."""
        return list(self._terms.keys())


def create_default_composer(config: RewardConfig) -> RewardComposer:
    """Create a reward composer with default terms from config.

    Args:
        config: Reward configuration

    Returns:
        Configured RewardComposer instance
    """
    composer = RewardComposer()

    # Step penalty
    composer.add_reward_term(StepPenaltyTerm(penalty=config.step_penalty))

    # Progress reward
    composer.add_reward_term(ProgressRewardTerm(scale=config.progress_scale))

    # Cross-track penalty
    composer.add_reward_term(CrossTrackPenaltyTerm(scale=0.1))

    # CPA penalty
    composer.add_reward_term(
        CPAPenaltyTerm(
            scale=config.cpa_penalty_scale,
            safe_threshold=config.safe_cpa_threshold,
            danger_threshold=config.danger_cpa_threshold,
        )
    )

    # Boundary proximity penalty
    composer.add_reward_term(BoundaryPenaltyTerm(scale=0.5, threshold=100.0))

    # Smoothness penalty
    composer.add_reward_term(SmoothnessPenaltyTerm(scale=config.heading_smooth_scale))

    # Terminal rewards
    composer.add_reward_term(CollisionPenaltyTerm(penalty=config.collision_penalty))
    composer.add_reward_term(
        BoundaryViolationPenaltyTerm(penalty=config.boundary_violation_penalty)
    )
    composer.add_reward_term(GoalReachedRewardTerm(reward=config.goal_reached_reward))

    return composer


def compute_reward(
    ego_state: Any,
    targets: list[Any] | None = None,
    route_progress: RouteProgress | None = None,
    config: RewardConfig | None = None,
    cpa_infos: list[CPAInfo] | None = None,
    dist_to_boundary: float | None = None,
    collision: bool = False,
    boundary_violation: bool = False,
    goal_reached: bool = False,
) -> tuple[float, dict[str, float]]:
    """Compute reward for current state.

    This is the main entry point for reward computation, providing a simple
    functional interface that matches the expected test API.

    Args:
        ego_state: Current ego ship state
        targets: List of target ships (optional)
        route_progress: Route progress information
        config: Reward configuration (uses defaults if None)
        cpa_infos: List of CPA information for targets
        dist_to_boundary: Distance to nearest boundary
        collision: Whether collision occurred
        boundary_violation: Whether boundary was violated
        goal_reached: Whether goal was reached

    Returns:
        Tuple of (total_reward, dict of individual term values)
    """
    if config is None:
        config = RewardConfig()

    composer = create_default_composer(config)

    return composer.compute(
        ego_state,
        route_progress=route_progress,
        cpa_infos=cpa_infos,
        dist_to_boundary=dist_to_boundary,
        collision=collision,
        boundary_violation=boundary_violation,
        goal_reached=goal_reached,
    )
