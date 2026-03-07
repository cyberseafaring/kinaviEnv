"""
Evaluation metrics for waterway navigation environments.

This module provides episode-level and aggregate metrics for evaluating
navigation policies, similar to HighwayEnv's evaluation system.

Metrics include:
- Collision rate (target, obstacle, boundary)
- Success rate (goal reached)
- CPA (Closest Point of Approach) statistics
- Episode length and reward statistics
- Safety metrics (time in danger zone, etc.)
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EpisodeMetrics:
    """Metrics collected during a single episode."""

    # Basic episode info
    episode_id: int = 0
    seed: int | None = None
    scenario_id: str | None = None

    # Outcome
    goal_reached: bool = False
    collision_target: bool = False
    collision_obstacle: bool = False
    collision_boundary: bool = False
    timeout: bool = False
    out_of_bounds: bool = False

    # Performance
    total_reward: float = 0.0
    episode_length: int = 0
    distance_to_goal_final: float = float("inf")
    distance_traveled: float = 0.0

    # Safety metrics
    min_cpa: float = float("inf")  # Minimum CPA during episode
    min_tcpa_positive: float = float("inf")  # Minimum positive TCPA during episode
    min_target_distance: float = float("inf")  # Minimum distance to any target
    min_boundary_distance: float = float("inf")  # Minimum distance to boundary
    time_in_danger_zone: int = 0  # Steps with CPA < threshold
    num_close_encounters: int = 0  # Number of close encounters (CPA < threshold)
    colreg_violation_steps: int = 0  # Steps violating coarse COLREG expectation
    comfort_violation_steps: int = 0  # Steps with aggressive maneuvering

    # CPA tracking
    cpa_values: list[float] = field(default_factory=list)
    tcpa_values: list[float] = field(default_factory=list)
    comfort_values: list[float] = field(default_factory=list)

    # Episode-level comfort summaries
    comfort_mean: float = 0.0
    comfort_max: float = 0.0

    # Trajectory data (optional, for visualization)
    trajectory: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "episode_id": self.episode_id,
            "seed": self.seed,
            "scenario_id": self.scenario_id,
            "goal_reached": self.goal_reached,
            "collision_target": self.collision_target,
            "collision_obstacle": self.collision_obstacle,
            "collision_boundary": self.collision_boundary,
            "timeout": self.timeout,
            "out_of_bounds": self.out_of_bounds,
            "total_reward": float(self.total_reward),
            "episode_length": self.episode_length,
            "distance_to_goal_final": float(self.distance_to_goal_final),
            "distance_traveled": float(self.distance_traveled),
            "min_cpa": float(self.min_cpa) if self.min_cpa != float("inf") else None,
            "min_tcpa_positive": float(self.min_tcpa_positive)
            if self.min_tcpa_positive != float("inf")
            else None,
            "min_target_distance": float(self.min_target_distance)
            if self.min_target_distance != float("inf")
            else None,
            "min_boundary_distance": float(self.min_boundary_distance)
            if self.min_boundary_distance != float("inf")
            else None,
            "time_in_danger_zone": self.time_in_danger_zone,
            "num_close_encounters": self.num_close_encounters,
            "colreg_violation_steps": self.colreg_violation_steps,
            "colreg_violation_rate": (
                self.colreg_violation_steps / self.episode_length if self.episode_length > 0 else 0.0
            ),
            "comfort_mean": float(self.comfort_mean),
            "comfort_max": float(self.comfort_max),
            "comfort_violation_steps": self.comfort_violation_steps,
            "comfort_violation_rate": (
                self.comfort_violation_steps / self.episode_length if self.episode_length > 0 else 0.0
            ),
        }


@dataclass
class AggregateMetrics:
    """Aggregate metrics across multiple episodes."""

    num_episodes: int = 0

    # Success/failure rates
    success_rate: float = 0.0
    collision_rate: float = 0.0
    collision_target_rate: float = 0.0
    collision_obstacle_rate: float = 0.0
    collision_boundary_rate: float = 0.0
    timeout_rate: float = 0.0
    out_of_bounds_rate: float = 0.0

    # Reward statistics
    reward_mean: float = 0.0
    reward_std: float = 0.0
    reward_min: float = 0.0
    reward_max: float = 0.0
    reward_median: float = 0.0

    # Episode length statistics
    length_mean: float = 0.0
    length_std: float = 0.0
    length_min: int = 0
    length_max: int = 0

    # CPA statistics
    cpa_mean: float = 0.0
    cpa_std: float = 0.0
    cpa_min: float = 0.0
    cpa_5th_percentile: float = 0.0  # Lower is more dangerous
    cpa_median: float = 0.0
    tcpa_mean_positive: float = 0.0
    tcpa_min_positive: float = 0.0

    # Safety statistics
    mean_time_in_danger: float = 0.0
    mean_close_encounters: float = 0.0
    danger_zone_episode_rate: float = 0.0  # Episodes with any danger zone entry
    colreg_violation_rate: float = 0.0  # Step-level violation ratio
    colreg_episode_rate: float = 0.0  # Episodes with any COLREG violation

    # Distance statistics
    distance_to_goal_mean: float = 0.0
    distance_traveled_mean: float = 0.0
    comfort_mean: float = 0.0
    comfort_max_mean: float = 0.0
    comfort_violation_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "num_episodes": self.num_episodes,
            "success_rate": float(self.success_rate),
            "collision_rate": float(self.collision_rate),
            "collision_target_rate": float(self.collision_target_rate),
            "collision_obstacle_rate": float(self.collision_obstacle_rate),
            "collision_boundary_rate": float(self.collision_boundary_rate),
            "timeout_rate": float(self.timeout_rate),
            "out_of_bounds_rate": float(self.out_of_bounds_rate),
            "reward_mean": float(self.reward_mean),
            "reward_std": float(self.reward_std),
            "reward_min": float(self.reward_min),
            "reward_max": float(self.reward_max),
            "reward_median": float(self.reward_median),
            "length_mean": float(self.length_mean),
            "length_std": float(self.length_std),
            "length_min": self.length_min,
            "length_max": self.length_max,
            "cpa_mean": float(self.cpa_mean),
            "cpa_std": float(self.cpa_std),
            "cpa_min": float(self.cpa_min),
            "cpa_5th_percentile": float(self.cpa_5th_percentile),
            "cpa_median": float(self.cpa_median),
            "tcpa_mean_positive": float(self.tcpa_mean_positive),
            "tcpa_min_positive": float(self.tcpa_min_positive),
            "mean_time_in_danger": float(self.mean_time_in_danger),
            "mean_close_encounters": float(self.mean_close_encounters),
            "danger_zone_episode_rate": float(self.danger_zone_episode_rate),
            "colreg_violation_rate": float(self.colreg_violation_rate),
            "colreg_episode_rate": float(self.colreg_episode_rate),
            "distance_to_goal_mean": float(self.distance_to_goal_mean),
            "distance_traveled_mean": float(self.distance_traveled_mean),
            "comfort_mean": float(self.comfort_mean),
            "comfort_max_mean": float(self.comfort_max_mean),
            "comfort_violation_rate": float(self.comfort_violation_rate),
        }


class MetricsCollector:
    """Collects and computes evaluation metrics."""

    # Safety thresholds (meters)
    DANGER_ZONE_CPA = 50.0  # CPA below this is considered dangerous
    CLOSE_ENCOUNTER_CPA = 100.0  # CPA below this counts as close encounter
    DANGER_BOUNDARY_DIST = 30.0  # Distance to boundary below this is dangerous

    def __init__(
        self,
        danger_zone_cpa: float = DANGER_ZONE_CPA,
        close_encounter_cpa: float = CLOSE_ENCOUNTER_CPA,
    ):
        """Initialize metrics collector.

        Args:
            danger_zone_cpa: CPA threshold for danger zone (meters)
            close_encounter_cpa: CPA threshold for close encounter (meters)
        """
        self.danger_zone_cpa = danger_zone_cpa
        self.close_encounter_cpa = close_encounter_cpa
        self.episodes: list[EpisodeMetrics] = []
        self._current_episode: EpisodeMetrics | None = None
        self._last_pos: np.ndarray | None = None

    def start_episode(
        self,
        episode_id: int,
        seed: int | None = None,
        scenario_id: str | None = None,
    ) -> None:
        """Start collecting metrics for a new episode."""
        self._current_episode = EpisodeMetrics(
            episode_id=episode_id,
            seed=seed,
            scenario_id=scenario_id,
        )
        self._last_pos = None

    def update(self, info: dict[str, Any], reward: float, obs: np.ndarray | None = None) -> None:
        """Update metrics with step information.

        Args:
            info: Info dict from environment step
            reward: Reward received this step
            obs: Observation (optional, for trajectory tracking)
        """
        if self._current_episode is None:
            return

        ep = self._current_episode
        ep.total_reward += reward
        ep.episode_length += 1

        # Track position for trajectory and distance traveled
        if "ego_pos" in info:
            pos = np.array(info["ego_pos"])
            ep.trajectory.append((float(pos[0]), float(pos[1])))
            if self._last_pos is not None:
                ep.distance_traveled += float(np.linalg.norm(pos - self._last_pos))
            self._last_pos = pos.copy()

        # Distance to goal
        if "distance_to_goal" in info:
            ep.distance_to_goal_final = info["distance_to_goal"]

        # Boundary distance
        if "min_boundary_distance" in info and info["min_boundary_distance"] is not None:
            ep.min_boundary_distance = min(
                ep.min_boundary_distance, info["min_boundary_distance"]
            )

        # Target distance
        if "min_target_distance" in info and info["min_target_distance"] is not None:
            ep.min_target_distance = min(ep.min_target_distance, info["min_target_distance"])

        # CPA tracking
        if "nearest_cpa" in info and info["nearest_cpa"] is not None:
            cpa = info["nearest_cpa"]
            ep.cpa_values.append(cpa)
            ep.min_cpa = min(ep.min_cpa, cpa)

            # Track danger zone time
            if cpa < self.danger_zone_cpa:
                ep.time_in_danger_zone += 1

            # Track close encounters
            if cpa < self.close_encounter_cpa:
                # Only count as new encounter if previous step was not close
                if len(ep.cpa_values) <= 1 or ep.cpa_values[-2] >= self.close_encounter_cpa:
                    ep.num_close_encounters += 1

        if "nearest_tcpa" in info and info["nearest_tcpa"] is not None:
            tcpa = float(info["nearest_tcpa"])
            ep.tcpa_values.append(tcpa)
            if tcpa > 0:
                ep.min_tcpa_positive = min(ep.min_tcpa_positive, tcpa)

        if info.get("colreg_violation"):
            ep.colreg_violation_steps += 1

        if "comfort_cost" in info and info["comfort_cost"] is not None:
            ep.comfort_values.append(float(info["comfort_cost"]))

        if info.get("comfort_violation"):
            ep.comfort_violation_steps += 1

    def end_episode(self, info: dict[str, Any]) -> EpisodeMetrics:
        """End the current episode and record final state.

        Args:
            info: Final info dict from environment

        Returns:
            Completed episode metrics
        """
        if self._current_episode is None:
            raise RuntimeError("No episode in progress")

        ep = self._current_episode

        # Check termination flags
        if "termination_flags" in info:
            flags = info["termination_flags"]
            ep.goal_reached = flags.get("goal_reached", False)
            ep.collision_target = flags.get("target_collision", False)
            ep.collision_obstacle = flags.get("obstacle_collision", False)
            ep.collision_boundary = flags.get("boundary_collision", False)
            ep.timeout = flags.get("timeout", False)
            ep.out_of_bounds = flags.get("out_of_bounds", False)

        if ep.comfort_values:
            ep.comfort_mean = float(np.mean(ep.comfort_values))
            ep.comfort_max = float(np.max(ep.comfort_values))
        else:
            ep.comfort_mean = 0.0
            ep.comfort_max = 0.0

        self.episodes.append(ep)
        self._current_episode = None
        self._last_pos = None

        return ep

    def compute_aggregate(self) -> AggregateMetrics:
        """Compute aggregate metrics across all collected episodes.

        Returns:
            AggregateMetrics with statistics across all episodes
        """
        if not self.episodes:
            return AggregateMetrics()

        n = len(self.episodes)
        agg = AggregateMetrics(num_episodes=n)

        # Success/failure rates
        agg.success_rate = sum(1 for e in self.episodes if e.goal_reached) / n
        agg.collision_rate = (
            sum(
                1
                for e in self.episodes
                if e.collision_target or e.collision_obstacle or e.collision_boundary
            )
            / n
        )
        agg.collision_target_rate = sum(1 for e in self.episodes if e.collision_target) / n
        agg.collision_obstacle_rate = sum(1 for e in self.episodes if e.collision_obstacle) / n
        agg.collision_boundary_rate = sum(1 for e in self.episodes if e.collision_boundary) / n
        agg.timeout_rate = sum(1 for e in self.episodes if e.timeout) / n
        agg.out_of_bounds_rate = sum(1 for e in self.episodes if e.out_of_bounds) / n

        # Reward statistics
        rewards = [e.total_reward for e in self.episodes]
        agg.reward_mean = float(np.mean(rewards))
        agg.reward_std = float(np.std(rewards))
        agg.reward_min = float(np.min(rewards))
        agg.reward_max = float(np.max(rewards))
        agg.reward_median = float(np.median(rewards))

        # Episode length statistics
        lengths = [e.episode_length for e in self.episodes]
        agg.length_mean = float(np.mean(lengths))
        agg.length_std = float(np.std(lengths))
        agg.length_min = int(np.min(lengths))
        agg.length_max = int(np.max(lengths))

        # CPA statistics (collect all CPA values)
        all_cpas = []
        for e in self.episodes:
            all_cpas.extend(e.cpa_values)
        if all_cpas:
            agg.cpa_mean = float(np.mean(all_cpas))
            agg.cpa_std = float(np.std(all_cpas))
            agg.cpa_min = float(np.min(all_cpas))
            agg.cpa_5th_percentile = float(np.percentile(all_cpas, 5))
            agg.cpa_median = float(np.median(all_cpas))

        all_positive_tcpa = []
        for e in self.episodes:
            all_positive_tcpa.extend([t for t in e.tcpa_values if t > 0])
        if all_positive_tcpa:
            agg.tcpa_mean_positive = float(np.mean(all_positive_tcpa))
            agg.tcpa_min_positive = float(np.min(all_positive_tcpa))

        # Safety statistics
        danger_times = [e.time_in_danger_zone for e in self.episodes]
        close_encounters = [e.num_close_encounters for e in self.episodes]
        agg.mean_time_in_danger = float(np.mean(danger_times))
        agg.mean_close_encounters = float(np.mean(close_encounters))
        agg.danger_zone_episode_rate = sum(1 for t in danger_times if t > 0) / n
        total_steps = sum(max(1, e.episode_length) for e in self.episodes)
        total_colreg_steps = sum(e.colreg_violation_steps for e in self.episodes)
        agg.colreg_violation_rate = float(total_colreg_steps / total_steps) if total_steps > 0 else 0.0
        agg.colreg_episode_rate = (
            sum(1 for e in self.episodes if e.colreg_violation_steps > 0) / n
        )

        # Distance statistics
        goal_distances = [
            e.distance_to_goal_final
            for e in self.episodes
            if e.distance_to_goal_final != float("inf")
        ]
        if goal_distances:
            agg.distance_to_goal_mean = float(np.mean(goal_distances))

        traveled = [e.distance_traveled for e in self.episodes]
        agg.distance_traveled_mean = float(np.mean(traveled))
        agg.comfort_mean = float(np.mean([e.comfort_mean for e in self.episodes]))
        agg.comfort_max_mean = float(np.mean([e.comfort_max for e in self.episodes]))
        comfort_violation_steps = sum(e.comfort_violation_steps for e in self.episodes)
        agg.comfort_violation_rate = (
            float(comfort_violation_steps / total_steps) if total_steps > 0 else 0.0
        )

        return agg

    def reset(self) -> None:
        """Reset all collected episodes."""
        self.episodes = []
        self._current_episode = None
        self._last_pos = None


def compute_metrics_from_episodes(
    episode_data: list[dict[str, Any]],
) -> tuple[list[EpisodeMetrics], AggregateMetrics]:
    """Compute metrics from a list of episode data dicts.

    This is useful for computing metrics from saved evaluation results.

    Args:
        episode_data: List of episode data dictionaries

    Returns:
        Tuple of (episode_metrics_list, aggregate_metrics)
    """
    episodes = []
    for i, data in enumerate(episode_data):
        ep = EpisodeMetrics(
            episode_id=i,
            seed=data.get("seed"),
            scenario_id=data.get("scenario_id"),
            goal_reached=data.get("goal_reached", False),
            collision_target=data.get("collision_target", False),
            collision_obstacle=data.get("collision_obstacle", False),
            collision_boundary=data.get("collision_boundary", False),
            timeout=data.get("timeout", False),
            out_of_bounds=data.get("out_of_bounds", False),
            total_reward=data.get("total_reward", data.get("reward", 0.0)),
            episode_length=data.get("episode_length", data.get("steps", 0)),
            distance_to_goal_final=data.get("distance_to_goal_final", float("inf")),
            distance_traveled=data.get("distance_traveled", 0.0),
            min_cpa=data.get("min_cpa", float("inf")) or float("inf"),
            min_tcpa_positive=data.get("min_tcpa_positive", float("inf")) or float("inf"),
            min_target_distance=data.get("min_target_distance", float("inf")) or float("inf"),
            min_boundary_distance=data.get("min_boundary_distance", float("inf")) or float("inf"),
            time_in_danger_zone=data.get("time_in_danger_zone", 0),
            num_close_encounters=data.get("num_close_encounters", 0),
            colreg_violation_steps=data.get("colreg_violation_steps", 0),
            comfort_violation_steps=data.get("comfort_violation_steps", 0),
            comfort_mean=data.get("comfort_mean", 0.0),
            comfort_max=data.get("comfort_max", 0.0),
        )
        episodes.append(ep)

    # Compute aggregate
    collector = MetricsCollector()
    collector.episodes = episodes
    aggregate = collector.compute_aggregate()

    return episodes, aggregate
