"""
Observation normalization utilities for waterway environments.

Provides normalization functions to map raw observations to standard ranges
suitable for DRL training (typically [-1, 1] or [0, 1]).
"""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class NormalizationConfig:
    """Configuration for observation normalization."""

    # Position normalization (meters)
    position_scale: float = 1000.0  # Channel length scale

    # Speed normalization (m/s)
    max_speed: float = 15.0

    # Distance normalization (meters)
    distance_scale: float = 500.0

    # Boundary distance normalization (meters)
    boundary_scale: float = 100.0

    # Angle normalization (already in [-pi, pi], map to [-1, 1])
    angle_scale: float = np.pi

    # CPA/TCPA normalization
    cpa_scale: float = 200.0  # meters
    tcpa_scale: float = 300.0  # seconds

    def to_dict(self) -> dict[str, float]:
        return {
            "position_scale": self.position_scale,
            "max_speed": self.max_speed,
            "distance_scale": self.distance_scale,
            "boundary_scale": self.boundary_scale,
            "angle_scale": self.angle_scale,
            "cpa_scale": self.cpa_scale,
            "tcpa_scale": self.tcpa_scale,
        }


def normalize_position(
    position: np.ndarray, scale: float = 1000.0
) -> np.ndarray:
    """
    Normalize position to [-1, 1] range.

    Args:
        position: Position array [x, y] in meters
        scale: Scale factor (typically channel length)

    Returns:
        Normalized position array
    """
    return np.clip(position / scale, -1.0, 1.0)


def normalize_angle(angle: float) -> float:
    """
    Normalize angle from [-pi, pi] to [-1, 1].

    Args:
        angle: Angle in radians

    Returns:
        Normalized angle value
    """
    return np.clip(angle / np.pi, -1.0, 1.0)


def normalize_speed(speed: float, max_speed: float = 15.0) -> float:
    """
    Normalize speed to [0, 1] range.

    Args:
        speed: Speed in m/s
        max_speed: Maximum expected speed

    Returns:
        Normalized speed value
    """
    return np.clip(speed / max_speed, 0.0, 1.0)


def normalize_distance(
    distance: float, scale: float = 500.0, clip_max: float = 1.0
) -> float:
    """
    Normalize distance to [0, clip_max] range.

    Args:
        distance: Distance in meters
        scale: Scale factor
        clip_max: Maximum clipped value

    Returns:
        Normalized distance value
    """
    return np.clip(distance / scale, 0.0, clip_max)


def normalize_relative_position(
    rel_pos: np.ndarray, scale: float = 500.0
) -> np.ndarray:
    """
    Normalize relative position to [-1, 1] range.

    Args:
        rel_pos: Relative position [dx, dy] in meters
        scale: Scale factor

    Returns:
        Normalized relative position
    """
    return np.clip(rel_pos / scale, -1.0, 1.0)


def normalize_relative_velocity(
    rel_vel: np.ndarray, max_speed: float = 15.0
) -> np.ndarray:
    """
    Normalize relative velocity to [-1, 1] range.

    Args:
        rel_vel: Relative velocity [dvx, dvy] in m/s
        max_speed: Maximum expected relative speed

    Returns:
        Normalized relative velocity
    """
    max_rel_speed = max_speed * 2  # Relative can be up to 2x
    return np.clip(rel_vel / max_rel_speed, -1.0, 1.0)


def normalize_boundary_distance(
    distance: float, scale: float = 100.0
) -> float:
    """
    Normalize boundary distance to [0, 1] range.

    Small distances (dangerous) map to values near 0.
    Large distances (safe) map to values near 1.

    Args:
        distance: Distance to boundary in meters
        scale: Scale factor (half channel width typically)

    Returns:
        Normalized boundary distance
    """
    return np.clip(distance / scale, 0.0, 1.0)


def normalize_cpa_tcpa(
    cpa: float,
    tcpa: float,
    cpa_scale: float = 200.0,
    tcpa_scale: float = 300.0,
) -> tuple[float, float]:
    """
    Normalize CPA and TCPA values.

    Args:
        cpa: Closest Point of Approach in meters
        tcpa: Time to CPA in seconds
        cpa_scale: CPA scale factor
        tcpa_scale: TCPA scale factor

    Returns:
        Tuple of (normalized_cpa, normalized_tcpa)
    """
    # CPA: smaller is more dangerous, normalize to [0, 1]
    norm_cpa = np.clip(cpa / cpa_scale, 0.0, 1.0)

    # TCPA: negative means passed, positive means approaching
    # Normalize to [-1, 1], where negative means passed
    norm_tcpa = np.clip(tcpa / tcpa_scale, -1.0, 1.0)

    return norm_cpa, norm_tcpa


class ObservationNormalizer:
    """
    Normalizer for converting raw observations to normalized space.

    This class provides consistent normalization across the environment,
    making it easier to train DRL agents with stable input ranges.
    """

    def __init__(self, config: NormalizationConfig | None = None):
        """
        Initialize normalizer with configuration.

        Args:
            config: Normalization configuration, uses defaults if None
        """
        self.config = config or NormalizationConfig()

    def normalize_ego_state(
        self,
        position: np.ndarray,
        heading: float,
        speed: float,
    ) -> np.ndarray:
        """
        Normalize ego ship state.

        Args:
            position: Ego position [x, y] in meters
            heading: Heading in radians
            speed: Speed in m/s

        Returns:
            Normalized state array [norm_x, norm_y, norm_heading, norm_speed]
        """
        norm_pos = normalize_position(position, self.config.position_scale)
        norm_heading = normalize_angle(heading)
        norm_speed = normalize_speed(speed, self.config.max_speed)

        return np.array(
            [norm_pos[0], norm_pos[1], norm_heading, norm_speed],
            dtype=np.float32,
        )

    def normalize_goal(
        self,
        relative_position: np.ndarray,
        distance: float,
    ) -> np.ndarray:
        """
        Normalize goal information.

        Args:
            relative_position: Goal position relative to ego [dx, dy]
            distance: Distance to goal in meters

        Returns:
            Normalized goal array [norm_dx, norm_dy, norm_distance]
        """
        norm_rel = normalize_relative_position(
            relative_position, self.config.distance_scale
        )
        norm_dist = normalize_distance(distance, self.config.distance_scale)

        return np.array(
            [norm_rel[0], norm_rel[1], norm_dist], dtype=np.float32
        )

    def normalize_boundary(
        self,
        dist_left: float,
        dist_right: float,
    ) -> np.ndarray:
        """
        Normalize boundary distances.

        Args:
            dist_left: Distance to left boundary in meters
            dist_right: Distance to right boundary in meters

        Returns:
            Normalized boundary array [norm_left, norm_right]
        """
        norm_left = normalize_boundary_distance(
            dist_left, self.config.boundary_scale
        )
        norm_right = normalize_boundary_distance(
            dist_right, self.config.boundary_scale
        )

        return np.array([norm_left, norm_right], dtype=np.float32)

    def normalize_target(
        self,
        relative_position: np.ndarray,
        relative_velocity: np.ndarray,
        distance: float,
        cpa: float | None = None,
        tcpa: float | None = None,
    ) -> np.ndarray:
        """
        Normalize target ship information.

        Args:
            relative_position: Target position relative to ego [dx, dy]
            relative_velocity: Target velocity relative to ego [dvx, dvy]
            distance: Distance to target in meters
            cpa: Closest Point of Approach in meters (optional)
            tcpa: Time to CPA in seconds (optional)

        Returns:
            Normalized target array
        """
        norm_rel_pos = normalize_relative_position(
            relative_position, self.config.distance_scale
        )
        norm_rel_vel = normalize_relative_velocity(
            relative_velocity, self.config.max_speed
        )
        norm_dist = normalize_distance(distance, self.config.distance_scale)

        features = [
            norm_rel_pos[0],
            norm_rel_pos[1],
            norm_rel_vel[0],
            norm_rel_vel[1],
            norm_dist,
        ]

        if cpa is not None and tcpa is not None:
            norm_cpa, norm_tcpa = normalize_cpa_tcpa(
                cpa, tcpa, self.config.cpa_scale, self.config.tcpa_scale
            )
            features.extend([norm_cpa, norm_tcpa])

        return np.array(features, dtype=np.float32)
