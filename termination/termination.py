"""Termination condition module for waterway environment.

This module provides modular, composable termination conditions for ship navigation.
Supports both natural episode endings (collision, goal) and artificial truncation (timeout).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import numpy as np

from ..core.config import TerminationConfig


class PositionProtocol(Protocol):
    """Protocol for position objects."""

    @property
    def x(self) -> float: ...

    @property
    def y(self) -> float: ...

    def distance_to(self, other: Any) -> float: ...


class StateProtocol(Protocol):
    """Protocol for state objects used in termination checks."""

    @property
    def position(self) -> PositionProtocol: ...


@dataclass
class TerminationResult:
    """Result of termination check.

    Attributes:
        terminated: True if episode ended naturally (collision, goal, boundary)
        truncated: True if episode ended artificially (timeout)
        reason: String describing why episode ended, or None if continuing
    """

    terminated: bool
    truncated: bool
    reason: str | None


class TerminationCondition(ABC):
    """Abstract base class for individual termination conditions.

    Each condition checks a single criterion for episode termination.
    """

    def __init__(
        self,
        name: str,
        is_truncation: bool = False,
        priority: int = 0,
        enabled: bool = True,
    ):
        """Initialize termination condition.

        Args:
            name: Unique identifier for this condition
            is_truncation: If True, this is a truncation (not termination)
            priority: Higher priority conditions are checked first
            enabled: Whether this condition is active
        """
        self.name = name
        self.is_truncation = is_truncation
        self.priority = priority
        self.enabled = enabled

    @abstractmethod
    def check(self, state: Any, **kwargs: Any) -> bool:
        """Check if this termination condition is met.

        Args:
            state: Current environment state
            **kwargs: Additional context

        Returns:
            True if condition is met (episode should end)
        """
        pass

    def __call__(self, state: Any, **kwargs: Any) -> bool:
        """Check condition if enabled."""
        if not self.enabled:
            return False
        return self.check(state, **kwargs)


class CollisionCondition(TerminationCondition):
    """Check for collision with target vessels."""

    def __init__(self, collision_distance: float = 50.0, **kwargs: Any):
        super().__init__(name="collision", is_truncation=False, priority=100, **kwargs)
        self.collision_distance = collision_distance

    def check(self, state: Any, **kwargs: Any) -> bool:
        targets: list[Any] | None = kwargs.get("targets")
        if not targets or state is None:
            return False

        ego_pos = state.position
        for target in targets:
            target_pos = target.position if hasattr(target, "position") else target
            if hasattr(ego_pos, "distance_to"):
                dist = ego_pos.distance_to(target_pos)
            else:
                # Fallback to manual distance calculation
                dx = ego_pos.x - target_pos.x
                dy = ego_pos.y - target_pos.y
                dist = np.sqrt(dx * dx + dy * dy)

            if dist < self.collision_distance:
                return True
        return False


class BoundaryViolationCondition(TerminationCondition):
    """Check for leaving navigable waterway area."""

    def __init__(self, **kwargs: Any):
        super().__init__(
            name="boundary_violation", is_truncation=False, priority=90, **kwargs
        )

    def check(self, state: Any, **kwargs: Any) -> bool:
        waterway_map: Any | None = kwargs.get("waterway_map")
        if waterway_map is None or state is None:
            return False

        return not waterway_map.is_navigable(state.position)


class GoalReachedCondition(TerminationCondition):
    """Check for reaching the route goal."""

    def __init__(self, goal_threshold: float = 50.0, **kwargs: Any):
        super().__init__(name="goal_reached", is_truncation=False, priority=50, **kwargs)
        self.goal_threshold = goal_threshold

    def check(self, state: Any, **kwargs: Any) -> bool:
        route_tracker: Any | None = kwargs.get("route_tracker")
        route: Any | None = kwargs.get("route")

        if route_tracker is None or route is None or state is None:
            return False

        remaining = route_tracker.get_remaining_distance(state.position)
        return remaining < self.goal_threshold


class TimeoutCondition(TerminationCondition):
    """Check for episode timeout (step limit)."""

    def __init__(self, max_steps: int = 1000, **kwargs: Any):
        super().__init__(name="timeout", is_truncation=True, priority=0, **kwargs)
        self.max_steps = max_steps

    def check(self, state: Any, **kwargs: Any) -> bool:
        current_step: int = kwargs.get("current_step", 0)
        return current_step >= self.max_steps


class OutOfBoundsCondition(TerminationCondition):
    """Check for ship going outside allowed area bounds."""

    def __init__(
        self,
        bounds: tuple[float, float, float, float] | None = None,
        **kwargs: Any,
    ):
        super().__init__(name="out_of_bounds", is_truncation=False, priority=85, **kwargs)
        self.bounds = bounds  # (min_x, min_y, max_x, max_y)

    def check(self, state: Any, **kwargs: Any) -> bool:
        if self.bounds is None or state is None:
            return False

        min_x, min_y, max_x, max_y = self.bounds
        pos = state.position
        return pos.x < min_x or pos.x > max_x or pos.y < min_y or pos.y > max_y


class TerminationChecker:
    """Combines multiple termination conditions with priority ordering.

    Checks conditions in priority order (highest first) and returns
    the first triggered condition.
    """

    def __init__(self):
        """Initialize empty termination checker."""
        self._conditions: dict[str, TerminationCondition] = {}

    def add_condition(
        self,
        name: str,
        check_fn: Callable[[Any], bool],
        is_truncation: bool = False,
        priority: int = 0,
        enabled: bool = True,
    ) -> None:
        """Add a condition using a callable.

        Args:
            name: Unique identifier for the condition
            check_fn: Function that returns True if condition is met
            is_truncation: If True, this is a truncation (not termination)
            priority: Higher priority conditions are checked first
            enabled: Whether the condition is active
        """

        class FunctionalCondition(TerminationCondition):
            def __init__(self, fn: Callable[[Any], bool], **kwargs: Any):
                super().__init__(**kwargs)
                self._fn = fn

            def check(self, state: Any, **kwargs: Any) -> bool:
                return self._fn(state)

        self._conditions[name] = FunctionalCondition(
            fn=check_fn,
            name=name,
            is_truncation=is_truncation,
            priority=priority,
            enabled=enabled,
        )

    def add_termination_condition(self, condition: TerminationCondition) -> None:
        """Add a TerminationCondition instance.

        Args:
            condition: TerminationCondition instance to add
        """
        self._conditions[condition.name] = condition

    def remove_condition(self, name: str) -> bool:
        """Remove a condition by name.

        Args:
            name: Condition identifier

        Returns:
            True if condition was removed, False if not found
        """
        if name in self._conditions:
            del self._conditions[name]
            return True
        return False

    def set_enabled(self, name: str, enabled: bool) -> bool:
        """Enable or disable a condition.

        Args:
            name: Condition identifier
            enabled: New enabled state

        Returns:
            True if condition was updated, False if not found
        """
        if name in self._conditions:
            self._conditions[name].enabled = enabled
            return True
        return False

    def check(self, state: Any, **kwargs: Any) -> tuple[bool, bool, str | None]:
        """Check all conditions in priority order.

        Args:
            state: Environment state
            **kwargs: Additional context passed to conditions

        Returns:
            Tuple of (terminated, truncated, reason)
        """
        # Sort by priority (highest first)
        sorted_conditions = sorted(
            self._conditions.values(),
            key=lambda c: c.priority,
            reverse=True,
        )

        for condition in sorted_conditions:
            if condition(state, **kwargs):
                if condition.is_truncation:
                    return False, True, condition.name
                else:
                    return True, False, condition.name

        return False, False, None

    @property
    def condition_names(self) -> list[str]:
        """Get list of all condition names."""
        return list(self._conditions.keys())


def create_default_checker(config: TerminationConfig) -> TerminationChecker:
    """Create a termination checker with default conditions from config.

    Args:
        config: Termination configuration

    Returns:
        Configured TerminationChecker instance
    """
    checker = TerminationChecker()

    # Collision (highest priority among terminations)
    if config.terminate_on_collision:
        checker.add_termination_condition(
            CollisionCondition(collision_distance=config.collision_distance)
        )

    # Boundary violation
    if config.terminate_on_boundary_violation:
        checker.add_termination_condition(BoundaryViolationCondition())

    # Goal reached
    if config.terminate_on_goal_reached:
        checker.add_termination_condition(
            GoalReachedCondition(goal_threshold=config.goal_distance_threshold)
        )

    # Timeout (truncation, lowest priority)
    if config.truncate_on_timeout:
        checker.add_termination_condition(
            TimeoutCondition(max_steps=config.max_episode_steps)
        )

    return checker


def check_termination(
    ego_state: Any,
    targets: list[Any] | None = None,
    waterway_map: Any | None = None,
    route_tracker: Any | None = None,
    route: Any | None = None,
    current_step: int = 0,
    config: TerminationConfig | None = None,
) -> tuple[bool, bool, str | None]:
    """Check for episode termination.

    This is the main entry point for termination checking, providing a simple
    functional interface that matches the expected test API.

    Args:
        ego_state: Current ego ship state
        targets: List of target ships
        waterway_map: Waterway boundary map
        route_tracker: Route progress tracker
        route: Current route
        current_step: Current episode step
        config: Termination configuration (uses defaults if None)

    Returns:
        Tuple of (terminated, truncated, reason)
    """
    if config is None:
        config = TerminationConfig()

    checker = create_default_checker(config)

    return checker.check(
        ego_state,
        targets=targets,
        waterway_map=waterway_map,
        route_tracker=route_tracker,
        route=route,
        current_step=current_step,
    )


def get_termination_flags(reason: str | None) -> dict[str, bool]:
    """Convert termination reason to flags dictionary.

    Args:
        reason: Termination reason string

    Returns:
        Dictionary of boolean flags for each termination type
    """
    return {
        "goal_reached": reason == "goal_reached",
        "target_collision": reason == "collision",
        "obstacle_collision": reason == "obstacle_collision",
        "boundary_collision": reason == "boundary_violation",
        "timeout": reason == "timeout",
        "out_of_bounds": reason == "out_of_bounds",
    }
