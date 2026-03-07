"""
Observation builder for waterway environments.

Provides a unified interface for constructing observations from
environment state, with support for normalization and variable targets.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from gymnasium import spaces

from waterway_env.obs.features import (
    EgoFeatures,
    GoalFeatures,
    BoundaryFeatures,
    TargetFeatures,
    extract_ego_features,
    extract_goal_features,
    extract_boundary_features,
    extract_target_features,
)
from waterway_env.obs.normalization import (
    NormalizationConfig,
    ObservationNormalizer,
)
from waterway_env.obs.selectors import (
    TargetInfo,
    TargetSelector,
    SelectionStrategy,
)
from waterway_env.obs.masks import (
    create_target_mask,
    ObservationMaskBuilder,
)


@dataclass
class ObservationConfig:
    """Configuration for observation space construction."""

    # Normalization
    normalize: bool = True
    normalization_config: NormalizationConfig = field(
        default_factory=NormalizationConfig
    )

    # Target selection
    max_targets: int = 3
    target_selection_strategy: SelectionStrategy = SelectionStrategy.RISK
    features_per_target: int = 5  # rel_pos(2) + rel_vel(2) + distance(1)

    # Feature dimensions
    ego_features: int = 4  # pos(2) + heading(1) + speed(1)
    goal_features: int = 3  # rel_pos(2) + distance(1)
    boundary_features: int = 2  # dist_left + dist_right

    # Optional features
    include_velocity: bool = True  # Include velocity in ego features
    include_cpa_tcpa: bool = False  # Include CPA/TCPA for targets (adds 2 per target)
    include_risk: bool = False  # Include risk score for targets (adds 1 per target)

    @property
    def total_target_features(self) -> int:
        """Total features per target."""
        n = self.features_per_target
        if self.include_cpa_tcpa:
            n += 2
        if self.include_risk:
            n += 1
        return n

    @property
    def observation_dim(self) -> int:
        """Total observation dimension."""
        return (
            self.ego_features
            + self.goal_features
            + self.boundary_features
            + self.max_targets * self.total_target_features
        )


class ObservationBuilder:
    """
    Builds observations from environment state.

    This class provides a standardized way to construct observations
    for both toy and full environments, supporting normalization and
    flexible target selection.

    Example:
        >>> config = ObservationConfig(normalize=True, max_targets=3)
        >>> builder = ObservationBuilder(config)
        >>> obs = builder.build(ego_pos, ego_heading, ego_speed, goal_pos, targets, channel_width)
    """

    def __init__(self, config: ObservationConfig | None = None):
        """
        Initialize observation builder.

        Args:
            config: Observation configuration
        """
        self.config = config or ObservationConfig()

        # Initialize normalizer if needed
        self.normalizer = None
        if self.config.normalize:
            self.normalizer = ObservationNormalizer(
                self.config.normalization_config
            )

        # Initialize target selector
        self.target_selector = TargetSelector(
            max_targets=self.config.max_targets,
            strategy=self.config.target_selection_strategy,
        )

    def get_observation_space(self) -> spaces.Box:
        """
        Get the Gymnasium observation space.

        Returns:
            Box space with appropriate bounds
        """
        dim = self.config.observation_dim

        if self.config.normalize:
            # Normalized observations are in [-1, 1]
            low = np.full(dim, -1.0, dtype=np.float32)
            high = np.full(dim, 1.0, dtype=np.float32)
        else:
            # Use large bounds for unnormalized
            low = np.full(dim, -1e6, dtype=np.float32)
            high = np.full(dim, 1e6, dtype=np.float32)

        return spaces.Box(low=low, high=high, dtype=np.float32)

    def build(
        self,
        ego_pos: np.ndarray,
        ego_heading: float,
        ego_speed: float,
        goal_pos: np.ndarray,
        targets: list[dict[str, Any]],
        channel_width: float,
        channel_length: float | None = None,
    ) -> np.ndarray:
        """
        Build observation from environment state.

        Args:
            ego_pos: Ego position [x, y] in meters
            ego_heading: Ego heading in radians
            ego_speed: Ego speed in m/s
            goal_pos: Goal position [x, y] in meters
            targets: List of target dicts with 'pos' and 'vel' keys
            channel_width: Channel width in meters
            channel_length: Channel length in meters (optional)

        Returns:
            Observation array of shape (observation_dim,)
        """
        # Compute ego velocity
        ego_vel = np.array([
            ego_speed * np.cos(ego_heading),
            ego_speed * np.sin(ego_heading),
        ], dtype=np.float32)

        # Build observation parts
        ego_obs = self._build_ego_obs(ego_pos, ego_heading, ego_speed)
        goal_obs = self._build_goal_obs(goal_pos, ego_pos, ego_heading)
        boundary_obs = self._build_boundary_obs(ego_pos, channel_width)
        target_obs = self._build_target_obs(
            targets, ego_pos, ego_vel, ego_heading
        )

        # Concatenate all parts
        obs = np.concatenate([ego_obs, goal_obs, boundary_obs, target_obs])

        return obs.astype(np.float32)

    def _build_ego_obs(
        self,
        position: np.ndarray,
        heading: float,
        speed: float,
    ) -> np.ndarray:
        """Build ego state observation."""
        if self.normalizer:
            return self.normalizer.normalize_ego_state(position, heading, speed)
        else:
            return np.array(
                [position[0], position[1], heading, speed],
                dtype=np.float32,
            )

    def _build_goal_obs(
        self,
        goal_pos: np.ndarray,
        ego_pos: np.ndarray,
        ego_heading: float,
    ) -> np.ndarray:
        """Build goal observation."""
        rel_pos = goal_pos - ego_pos
        distance = float(np.linalg.norm(rel_pos))

        if self.normalizer:
            return self.normalizer.normalize_goal(rel_pos, distance)
        else:
            return np.array(
                [rel_pos[0], rel_pos[1], distance],
                dtype=np.float32,
            )

    def _build_boundary_obs(
        self,
        ego_pos: np.ndarray,
        channel_width: float,
    ) -> np.ndarray:
        """Build boundary observation."""
        dist_left = channel_width / 2 + ego_pos[1]
        dist_right = channel_width / 2 - ego_pos[1]

        if self.normalizer:
            return self.normalizer.normalize_boundary(dist_left, dist_right)
        else:
            return np.array([dist_left, dist_right], dtype=np.float32)

    def _build_target_obs(
        self,
        targets: list[dict[str, Any]],
        ego_pos: np.ndarray,
        ego_vel: np.ndarray,
        ego_heading: float,
    ) -> np.ndarray:
        """Build target observations with selection and padding."""
        features_per = self.config.total_target_features
        max_targets = self.config.max_targets

        # Initialize with zeros (padding)
        obs = np.zeros(max_targets * features_per, dtype=np.float32)

        if not targets:
            return obs

        # Convert to TargetInfo for selection
        target_infos = []
        for i, t in enumerate(targets):
            pos = np.array(t["pos"], dtype=np.float32)
            vel = np.array(t["vel"], dtype=np.float32)
            distance = float(np.linalg.norm(pos - ego_pos))
            bearing = np.arctan2(pos[1] - ego_pos[1], pos[0] - ego_pos[0])

            target_infos.append(
                TargetInfo(
                    id=i,
                    position=pos,
                    velocity=vel,
                    distance=distance,
                    bearing=bearing,
                    vessel_type=t.get("vessel_type", "default"),
                )
            )

        # Select targets
        selected = self.target_selector.select(target_infos, ego_pos, ego_vel)

        # Build observation for each selected target
        for i, target in enumerate(selected):
            rel_pos = target.relative_position
            rel_vel = target.relative_velocity

            if self.normalizer:
                cpa = target.cpa if self.config.include_cpa_tcpa else None
                tcpa = target.tcpa if self.config.include_cpa_tcpa else None
                target_features = self.normalizer.normalize_target(
                    rel_pos, rel_vel, target.distance, cpa, tcpa
                )
            else:
                target_features = [
                    rel_pos[0],
                    rel_pos[1],
                    rel_vel[0],
                    rel_vel[1],
                    target.distance,
                ]

                if self.config.include_cpa_tcpa:
                    target_features.extend([target.cpa or 0, target.tcpa or 0])

                if self.config.include_risk:
                    risk = getattr(target, "_risk_score", 0.0)
                    target_features.append(risk)

                target_features = np.array(target_features, dtype=np.float32)

            start_idx = i * features_per
            end_idx = start_idx + len(target_features)
            obs[start_idx:end_idx] = target_features[:features_per]

        return obs

    def build_with_mask(
        self,
        ego_pos: np.ndarray,
        ego_heading: float,
        ego_speed: float,
        goal_pos: np.ndarray,
        targets: list[dict[str, Any]],
        channel_width: float,
        channel_length: float | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """
        Build observation with attention masks.

        Returns:
            Tuple of (observation, mask_dict)
        """
        obs = self.build(
            ego_pos, ego_heading, ego_speed,
            goal_pos, targets, channel_width, channel_length
        )

        mask = ObservationMaskBuilder(
            max_targets=self.config.max_targets,
            features_per_target=self.config.total_target_features,
        ).add_ego_mask(True).add_goal_mask(True).add_boundary_mask(True).add_target_masks(
            num_valid=min(len(targets), self.config.max_targets)
        ).build()

        return obs, mask


def create_standard_observation_space(
    max_targets: int = 3,
    normalize: bool = True,
) -> spaces.Box:
    """
    Create a standard observation space for waterway environments.

    Args:
        max_targets: Maximum number of targets
        normalize: Whether observations will be normalized

    Returns:
        Gymnasium Box observation space
    """
    config = ObservationConfig(
        normalize=normalize,
        max_targets=max_targets,
    )
    builder = ObservationBuilder(config)
    return builder.get_observation_space()
