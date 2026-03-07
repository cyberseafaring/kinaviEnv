"""
Observation building and processing for waterway environments.

This module provides tools for constructing, normalizing, and managing
observations in waterway navigation environments.

Key components:
- ObservationBuilder: Main class for building observations
- ObservationNormalizer: Normalizes raw values to standard ranges
- TargetSelector: Selects most relevant targets for fixed-size observation
- Feature extractors: Extract features from environment state
- Masks: Attention masks for variable-length observations
"""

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
    normalize_position,
    normalize_angle,
    normalize_speed,
    normalize_distance,
)

from waterway_env.obs.selectors import (
    SelectionStrategy,
    TargetInfo,
    TargetSelector,
    compute_cpa_tcpa,
    compute_collision_risk,
    create_target_observations,
    create_target_mask,
)

from waterway_env.obs.observation import (
    ObservationConfig,
    ObservationBuilder,
    create_standard_observation_space,
)

from waterway_env.obs.masks import (
    create_observation_mask,
    apply_mask_to_targets,
    ObservationMaskBuilder,
)

__all__ = [
    # Features
    "EgoFeatures",
    "GoalFeatures",
    "BoundaryFeatures",
    "TargetFeatures",
    "extract_ego_features",
    "extract_goal_features",
    "extract_boundary_features",
    "extract_target_features",
    # Normalization
    "NormalizationConfig",
    "ObservationNormalizer",
    "normalize_position",
    "normalize_angle",
    "normalize_speed",
    "normalize_distance",
    # Selectors
    "SelectionStrategy",
    "TargetInfo",
    "TargetSelector",
    "compute_cpa_tcpa",
    "compute_collision_risk",
    "create_target_observations",
    "create_target_mask",
    # Observation
    "ObservationConfig",
    "ObservationBuilder",
    "create_standard_observation_space",
    # Masks
    "create_observation_mask",
    "apply_mask_to_targets",
    "ObservationMaskBuilder",
]
