"""
Target selection strategies for waterway environments.

Provides methods for selecting the most relevant targets from a set,
supporting fixed-size observation spaces required by DRL.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class SelectionStrategy(str, Enum):
    """Target selection strategy types."""

    NEAREST = "nearest"  # Select by distance
    RISK = "risk"  # Select by collision risk (CPA/TCPA based)
    SECTOR = "sector"  # Select from different sectors around ego
    COMBINED = "combined"  # Weighted combination


@dataclass
class TargetInfo:
    """Information about a target ship for selection."""

    id: int
    position: np.ndarray  # Absolute position
    velocity: np.ndarray  # Absolute velocity
    distance: float  # Distance to ego
    bearing: float  # Bearing from ego (radians)
    cpa: float | None = None  # Closest Point of Approach
    tcpa: float | None = None  # Time to CPA
    vessel_type: str = "default"

    @property
    def relative_position(self) -> np.ndarray:
        """Relative position (must be set externally)."""
        return getattr(self, "_relative_position", self.position)

    @relative_position.setter
    def relative_position(self, value: np.ndarray):
        self._relative_position = value

    @property
    def relative_velocity(self) -> np.ndarray:
        """Relative velocity (must be set externally)."""
        return getattr(self, "_relative_velocity", self.velocity)

    @relative_velocity.setter
    def relative_velocity(self, value: np.ndarray):
        self._relative_velocity = value


def compute_cpa_tcpa(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    target_pos: np.ndarray,
    target_vel: np.ndarray,
) -> tuple[float, float]:
    """
    Compute CPA and TCPA for a target.

    Args:
        ego_pos: Ego position [x, y]
        ego_vel: Ego velocity [vx, vy]
        target_pos: Target position [x, y]
        target_vel: Target velocity [vx, vy]

    Returns:
        Tuple of (CPA in meters, TCPA in seconds)
        TCPA is negative if closest point has passed
    """
    # Relative position and velocity
    rel_pos = target_pos - ego_pos
    rel_vel = target_vel - ego_vel

    # Relative speed squared
    rel_speed_sq = np.dot(rel_vel, rel_vel)

    if rel_speed_sq < 1e-6:
        # Targets moving parallel or stationary
        return float(np.linalg.norm(rel_pos)), 0.0

    # TCPA
    tcpa = -np.dot(rel_pos, rel_vel) / rel_speed_sq

    # Position at TCPA
    rel_pos_at_cpa = rel_pos + rel_vel * tcpa

    # CPA
    cpa = float(np.linalg.norm(rel_pos_at_cpa))

    return cpa, float(tcpa)


def compute_collision_risk(
    distance: float,
    cpa: float,
    tcpa: float,
    safe_distance: float = 50.0,
    tcpa_horizon: float = 300.0,
) -> float:
    """
    Compute collision risk score for a target.

    Higher score = higher risk.

    Args:
        distance: Current distance to target
        cpa: Closest Point of Approach
        tcpa: Time to CPA
        safe_distance: Safety threshold in meters
        tcpa_horizon: Time horizon for risk consideration

    Returns:
        Risk score in [0, 1], higher is more dangerous
    """
    # Distance risk: closer = higher risk
    dist_risk = max(0, 1 - distance / (safe_distance * 4))

    # CPA risk: smaller CPA = higher risk
    cpa_risk = max(0, 1 - cpa / safe_distance)

    # TCPA risk: imminent approach = higher risk
    if tcpa < 0:
        # Target has passed, low risk
        tcpa_risk = 0.0
    elif tcpa < tcpa_horizon:
        # Approaching within horizon
        tcpa_risk = 1 - tcpa / tcpa_horizon
    else:
        tcpa_risk = 0.0

    # Combined risk (weighted)
    risk = 0.3 * dist_risk + 0.4 * cpa_risk + 0.3 * tcpa_risk

    return float(np.clip(risk, 0, 1))


class TargetSelector:
    """
    Selects the most relevant targets for observation space.

    Supports multiple selection strategies and fixed-size output
    with padding for missing targets.
    """

    def __init__(
        self,
        max_targets: int = 3,
        strategy: SelectionStrategy = SelectionStrategy.RISK,
        safe_distance: float = 50.0,
        tcpa_horizon: float = 300.0,
    ):
        """
        Initialize target selector.

        Args:
            max_targets: Maximum number of targets to include
            strategy: Selection strategy
            safe_distance: Safety distance threshold in meters
            tcpa_horizon: Time horizon for TCPA consideration
        """
        self.max_targets = max_targets
        self.strategy = strategy
        self.safe_distance = safe_distance
        self.tcpa_horizon = tcpa_horizon

    def select(
        self,
        targets: list[TargetInfo],
        ego_pos: np.ndarray,
        ego_vel: np.ndarray,
    ) -> list[TargetInfo]:
        """
        Select the most relevant targets.

        Args:
            targets: List of all target ships
            ego_pos: Ego ship position
            ego_vel: Ego ship velocity

        Returns:
            List of selected targets (up to max_targets)
        """
        if not targets:
            return []

        # Compute relative info and risk for all targets
        for target in targets:
            target.relative_position = target.position - ego_pos
            target.relative_velocity = target.velocity - ego_vel

            if target.cpa is None or target.tcpa is None:
                target.cpa, target.tcpa = compute_cpa_tcpa(
                    ego_pos, ego_vel, target.position, target.velocity
                )

        if self.strategy == SelectionStrategy.NEAREST:
            return self._select_nearest(targets)
        elif self.strategy == SelectionStrategy.RISK:
            return self._select_by_risk(targets)
        elif self.strategy == SelectionStrategy.SECTOR:
            return self._select_by_sector(targets, ego_pos)
        elif self.strategy == SelectionStrategy.COMBINED:
            return self._select_combined(targets, ego_pos)
        else:
            return self._select_nearest(targets)

    def _select_nearest(self, targets: list[TargetInfo]) -> list[TargetInfo]:
        """Select targets by distance."""
        sorted_targets = sorted(targets, key=lambda t: t.distance)
        return sorted_targets[: self.max_targets]

    def _select_by_risk(self, targets: list[TargetInfo]) -> list[TargetInfo]:
        """Select targets by collision risk."""
        # Compute risk scores
        for target in targets:
            target._risk_score = compute_collision_risk(
                target.distance,
                target.cpa or float("inf"),
                target.tcpa or float("inf"),
                self.safe_distance,
                self.tcpa_horizon,
            )

        # Sort by risk (descending)
        sorted_targets = sorted(
            targets, key=lambda t: getattr(t, "_risk_score", 0), reverse=True
        )
        return sorted_targets[: self.max_targets]

    def _select_by_sector(
        self, targets: list[TargetInfo], ego_pos: np.ndarray
    ) -> list[TargetInfo]:
        """
        Select targets from different sectors around ego.

        Divides space into sectors and selects nearest from each.
        """
        num_sectors = min(self.max_targets, 4)  # Up to 4 sectors
        sector_angle = 2 * np.pi / num_sectors

        # Group targets by sector
        sectors: dict[int, list[TargetInfo]] = {i: [] for i in range(num_sectors)}

        for target in targets:
            # Compute bearing from ego
            bearing = np.arctan2(
                target.relative_position[1], target.relative_position[0]
            )
            # Normalize to [0, 2*pi)
            bearing = (bearing + 2 * np.pi) % (2 * np.pi)
            sector_idx = int(bearing / sector_angle) % num_sectors
            sectors[sector_idx].append(target)

        # Select nearest from each sector
        selected = []
        for sector_targets in sectors.values():
            if sector_targets:
                nearest = min(sector_targets, key=lambda t: t.distance)
                selected.append(nearest)

        # If we need more, add remaining by distance
        if len(selected) < self.max_targets:
            remaining = [t for t in targets if t not in selected]
            remaining.sort(key=lambda t: t.distance)
            selected.extend(remaining[: self.max_targets - len(selected)])

        return selected[: self.max_targets]

    def _select_combined(
        self, targets: list[TargetInfo], ego_pos: np.ndarray
    ) -> list[TargetInfo]:
        """
        Combined strategy: risk-weighted with sector diversity.

        Selects most risky targets while ensuring some sector coverage.
        """
        # Get risk-based selection
        risk_selected = self._select_by_risk(targets)

        # If we have room, add targets from underrepresented sectors
        if len(risk_selected) < self.max_targets:
            sector_selected = self._select_by_sector(targets, ego_pos)
            for t in sector_selected:
                if t not in risk_selected and len(risk_selected) < self.max_targets:
                    risk_selected.append(t)

        return risk_selected[: self.max_targets]


def create_target_observations(
    targets: list[TargetInfo],
    features_per_target: int = 5,
    max_targets: int = 3,
    normalizer: Any = None,
) -> np.ndarray:
    """
    Create fixed-size target observation array with padding.

    Args:
        targets: List of selected targets
        features_per_target: Number of features per target
        max_targets: Maximum number of targets (for padding)
        normalizer: Optional normalizer for target features

    Returns:
        Flat array of shape (max_targets * features_per_target,)
        Padded with zeros for missing targets
    """
    obs = np.zeros(max_targets * features_per_target, dtype=np.float32)

    for i, target in enumerate(targets[:max_targets]):
        if normalizer is not None:
            target_obs = normalizer.normalize_target(
                target.relative_position,
                target.relative_velocity,
                target.distance,
                target.cpa,
                target.tcpa,
            )
        else:
            # Raw features
            target_obs = np.array(
                [
                    target.relative_position[0],
                    target.relative_position[1],
                    target.relative_velocity[0],
                    target.relative_velocity[1],
                    target.distance,
                ],
                dtype=np.float32,
            )

        start_idx = i * features_per_target
        end_idx = start_idx + min(features_per_target, len(target_obs))
        obs[start_idx:end_idx] = target_obs[: features_per_target]

    return obs


def create_target_mask(
    num_targets: int, max_targets: int = 3
) -> np.ndarray:
    """
    Create attention mask for targets.

    Args:
        num_targets: Actual number of targets
        max_targets: Maximum targets in observation

    Returns:
        Boolean mask array of shape (max_targets,)
        True for valid targets, False for padding
    """
    mask = np.zeros(max_targets, dtype=bool)
    mask[: min(num_targets, max_targets)] = True
    return mask
