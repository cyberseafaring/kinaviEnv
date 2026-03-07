"""
Feature extraction for waterway environment observations.

Provides utilities for extracting and computing features from
environment state for use in observations.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class EgoFeatures:
    """Features extracted from ego ship state."""

    position: np.ndarray  # [x, y] in meters
    heading: float  # radians (math convention: 0=East)
    speed: float  # m/s
    velocity: np.ndarray  # [vx, vy] in m/s

    def to_array(self, normalized: bool = False) -> np.ndarray:
        """Convert to observation array."""
        return np.array(
            [
                self.position[0],
                self.position[1],
                self.heading,
                self.speed,
            ],
            dtype=np.float32,
        )


@dataclass
class GoalFeatures:
    """Features for goal/waypoint."""

    relative_position: np.ndarray  # [dx, dy] relative to ego
    distance: float  # meters
    bearing: float  # radians relative to ego heading

    def to_array(self) -> np.ndarray:
        """Convert to observation array."""
        return np.array(
            [
                self.relative_position[0],
                self.relative_position[1],
                self.distance,
                self.bearing,
            ],
            dtype=np.float32,
        )


@dataclass
class BoundaryFeatures:
    """Features for boundary/channel limits."""

    dist_left: float  # meters to left boundary
    dist_right: float  # meters to right boundary
    dist_ahead: float | None = None  # meters to ahead boundary (if applicable)

    @property
    def min_distance(self) -> float:
        """Minimum distance to any boundary."""
        distances = [self.dist_left, self.dist_right]
        if self.dist_ahead is not None:
            distances.append(self.dist_ahead)
        return min(distances)

    def to_array(self) -> np.ndarray:
        """Convert to observation array."""
        return np.array(
            [self.dist_left, self.dist_right], dtype=np.float32
        )


@dataclass
class TargetFeatures:
    """Features for a single target ship."""

    id: int
    relative_position: np.ndarray  # [dx, dy]
    relative_velocity: np.ndarray  # [dvx, dvy]
    distance: float  # meters
    bearing: float  # radians relative to ego heading
    cpa: float  # Closest Point of Approach
    tcpa: float  # Time to CPA
    risk_score: float = 0.0  # Computed collision risk

    def to_array(self, include_risk: bool = True) -> np.ndarray:
        """Convert to observation array."""
        features = [
            self.relative_position[0],
            self.relative_position[1],
            self.relative_velocity[0],
            self.relative_velocity[1],
            self.distance,
            self.cpa,
            self.tcpa,
        ]
        if include_risk:
            features.append(self.risk_score)
        return np.array(features, dtype=np.float32)


def extract_ego_features(
    position: np.ndarray,
    heading: float,
    speed: float,
) -> EgoFeatures:
    """
    Extract ego ship features.

    Args:
        position: Ego position [x, y] in meters
        heading: Heading in radians
        speed: Speed in m/s

    Returns:
        EgoFeatures instance
    """
    vx = speed * np.cos(heading)
    vy = speed * np.sin(heading)

    return EgoFeatures(
        position=position.copy(),
        heading=float(heading),
        speed=float(speed),
        velocity=np.array([vx, vy], dtype=np.float32),
    )


def extract_goal_features(
    goal_position: np.ndarray,
    ego_position: np.ndarray,
    ego_heading: float,
) -> GoalFeatures:
    """
    Extract goal/waypoint features relative to ego.

    Args:
        goal_position: Goal position [x, y] in meters
        ego_position: Ego position [x, y] in meters
        ego_heading: Ego heading in radians

    Returns:
        GoalFeatures instance
    """
    rel_pos = goal_position - ego_position
    distance = float(np.linalg.norm(rel_pos))

    # Bearing relative to ego heading
    global_bearing = np.arctan2(rel_pos[1], rel_pos[0])
    relative_bearing = global_bearing - ego_heading

    # Normalize to [-pi, pi]
    while relative_bearing > np.pi:
        relative_bearing -= 2 * np.pi
    while relative_bearing < -np.pi:
        relative_bearing += 2 * np.pi

    return GoalFeatures(
        relative_position=rel_pos.astype(np.float32),
        distance=distance,
        bearing=float(relative_bearing),
    )


def extract_boundary_features(
    ego_position: np.ndarray,
    channel_width: float,
    channel_length: float | None = None,
) -> BoundaryFeatures:
    """
    Extract boundary features for simple channel.

    Args:
        ego_position: Ego position [x, y] in meters
        channel_width: Channel width in meters
        channel_length: Channel length in meters (optional)

    Returns:
        BoundaryFeatures instance
    """
    # Channel centered at y=0
    dist_left = channel_width / 2 + ego_position[1]
    dist_right = channel_width / 2 - ego_position[1]

    dist_ahead = None
    if channel_length is not None:
        dist_ahead = channel_length - ego_position[0]

    return BoundaryFeatures(
        dist_left=float(dist_left),
        dist_right=float(dist_right),
        dist_ahead=float(dist_ahead) if dist_ahead is not None else None,
    )


def extract_target_features(
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    ego_heading: float,
    target_id: int = 0,
) -> TargetFeatures:
    """
    Extract target ship features.

    Args:
        target_pos: Target position [x, y]
        target_vel: Target velocity [vx, vy]
        ego_pos: Ego position [x, y]
        ego_vel: Ego velocity [vx, vy]
        ego_heading: Ego heading in radians
        target_id: Target identifier

    Returns:
        TargetFeatures instance
    """
    from waterway_env.obs.selectors import compute_cpa_tcpa, compute_collision_risk

    rel_pos = target_pos - ego_pos
    rel_vel = target_vel - ego_vel
    distance = float(np.linalg.norm(rel_pos))

    # Bearing relative to ego heading
    global_bearing = np.arctan2(rel_pos[1], rel_pos[0])
    relative_bearing = global_bearing - ego_heading

    # Normalize to [-pi, pi]
    while relative_bearing > np.pi:
        relative_bearing -= 2 * np.pi
    while relative_bearing < -np.pi:
        relative_bearing += 2 * np.pi

    # CPA/TCPA
    cpa, tcpa = compute_cpa_tcpa(ego_pos, ego_vel, target_pos, target_vel)

    # Risk score
    risk = compute_collision_risk(distance, cpa, tcpa)

    return TargetFeatures(
        id=target_id,
        relative_position=rel_pos.astype(np.float32),
        relative_velocity=rel_vel.astype(np.float32),
        distance=distance,
        bearing=float(relative_bearing),
        cpa=cpa,
        tcpa=tcpa,
        risk_score=risk,
    )


def compute_bearing(
    from_pos: np.ndarray, to_pos: np.ndarray, reference_heading: float = 0.0
) -> float:
    """
    Compute bearing from one position to another.

    Args:
        from_pos: Starting position [x, y]
        to_pos: Target position [x, y]
        reference_heading: Reference heading in radians (default 0)

    Returns:
        Bearing in radians, normalized to [-pi, pi]
    """
    rel_pos = to_pos - from_pos
    global_bearing = np.arctan2(rel_pos[1], rel_pos[0])
    relative_bearing = global_bearing - reference_heading

    while relative_bearing > np.pi:
        relative_bearing -= 2 * np.pi
    while relative_bearing < -np.pi:
        relative_bearing += 2 * np.pi

    return float(relative_bearing)
