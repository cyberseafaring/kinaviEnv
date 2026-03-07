"""
Observation masking utilities for waterway environments.

Provides attention masks and validity indicators for variable-length
observations, particularly useful for transformer-based policies.
"""

import numpy as np


def create_target_mask(
    num_targets: int,
    max_targets: int = 3,
) -> np.ndarray:
    """
    Create attention mask for targets.

    Args:
        num_targets: Actual number of targets
        max_targets: Maximum targets in observation space

    Returns:
        Boolean mask array of shape (max_targets,)
        True for valid targets, False for padding
    """
    mask = np.zeros(max_targets, dtype=bool)
    mask[: min(num_targets, max_targets)] = True
    return mask


def create_observation_mask(
    ego_valid: bool = True,
    goal_valid: bool = True,
    boundary_valid: bool = True,
    num_targets: int = 0,
    max_targets: int = 3,
) -> dict[str, np.ndarray]:
    """
    Create comprehensive observation mask.

    Args:
        ego_valid: Whether ego state is valid
        goal_valid: Whether goal is defined
        boundary_valid: Whether boundary info is valid
        num_targets: Number of valid targets
        max_targets: Maximum targets in observation

    Returns:
        Dictionary of masks for each observation component
    """
    return {
        "ego": np.array([ego_valid], dtype=bool),
        "goal": np.array([goal_valid], dtype=bool),
        "boundary": np.array([boundary_valid], dtype=bool),
        "targets": create_target_mask(num_targets, max_targets),
    }


def apply_mask_to_targets(
    target_obs: np.ndarray,
    mask: np.ndarray,
    features_per_target: int = 5,
    mask_value: float = 0.0,
) -> np.ndarray:
    """
    Apply mask to target observations.

    Sets masked (invalid) target features to mask_value.

    Args:
        target_obs: Target observation array of shape (max_targets * features_per_target,)
        mask: Boolean mask of shape (max_targets,)
        features_per_target: Number of features per target
        mask_value: Value to use for masked features

    Returns:
        Masked observation array
    """
    result = target_obs.copy()
    max_targets = len(mask)

    for i in range(max_targets):
        if not mask[i]:
            start_idx = i * features_per_target
            end_idx = start_idx + features_per_target
            result[start_idx:end_idx] = mask_value

    return result


def create_action_mask(
    at_boundary: bool = False,
    at_goal: bool = False,
    collision_imminent: bool = False,
) -> np.ndarray:
    """
    Create action mask for constrained actions.

    This is a simple action validity mask. More sophisticated
    implementations might constrain specific action dimensions.

    Args:
        at_boundary: Whether ego is near boundary
        at_goal: Whether ego has reached goal
        collision_imminent: Whether collision is imminent

    Returns:
        Boolean mask indicating action validity
    """
    # For now, all actions are valid
    # Future: could constrain heading when at boundary, etc.
    return np.array([True, True], dtype=bool)


class ObservationMaskBuilder:
    """Builder for observation masks in complex scenarios."""

    def __init__(self, max_targets: int = 3, features_per_target: int = 5):
        self.max_targets = max_targets
        self.features_per_target = features_per_target
        self._masks: dict[str, np.ndarray] = {}

    def add_ego_mask(self, valid: bool = True) -> "ObservationMaskBuilder":
        """Add ego state mask."""
        self._masks["ego"] = np.array([valid], dtype=bool)
        return self

    def add_goal_mask(self, valid: bool = True) -> "ObservationMaskBuilder":
        """Add goal mask."""
        self._masks["goal"] = np.array([valid], dtype=bool)
        return self

    def add_boundary_mask(self, valid: bool = True) -> "ObservationMaskBuilder":
        """Add boundary mask."""
        self._masks["boundary"] = np.array([valid], dtype=bool)
        return self

    def add_target_masks(
        self, num_valid: int, risks: list[float] | None = None
    ) -> "ObservationMaskBuilder":
        """
        Add target masks with optional risk-based weighting.

        Args:
            num_valid: Number of valid targets
            risks: Optional list of risk scores for attention weighting
        """
        self._masks["targets"] = create_target_mask(num_valid, self.max_targets)

        if risks is not None:
            # Create soft attention mask based on risk
            attention = np.zeros(self.max_targets, dtype=np.float32)
            for i, risk in enumerate(risks[: self.max_targets]):
                if i < num_valid:
                    attention[i] = risk
            self._masks["target_attention"] = attention

        return self

    def build(self) -> dict[str, np.ndarray]:
        """Build and return the complete mask dictionary."""
        return self._masks.copy()

    def get_flat_mask(self, obs_structure: dict[str, int]) -> np.ndarray:
        """
        Create flat boolean mask matching observation structure.

        Args:
            obs_structure: Dict mapping component names to feature counts
                e.g., {"ego": 4, "goal": 3, "boundary": 2, "targets": 15}

        Returns:
            Flat boolean mask array
        """
        mask_parts = []

        for name, size in obs_structure.items():
            if name == "targets":
                # Expand target mask
                target_mask = self._masks.get("targets", np.ones(self.max_targets, dtype=bool))
                expanded = np.repeat(target_mask, self.features_per_target)
                mask_parts.append(expanded[:size])
            else:
                # Component is valid or invalid as a whole
                component_valid = self._masks.get(name, np.array([True]))[0]
                mask_parts.append(np.full(size, component_valid, dtype=bool))

        return np.concatenate(mask_parts)
