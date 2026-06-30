"""
Evaluation protocol for waterway navigation benchmarks.

This module defines the evaluation protocol that ensures fair and reproducible
comparisons between different navigation policies. It locks key configuration
parameters during evaluation to prevent cheating.

The protocol specifies:
- Fixed seed sequences for reproducibility
- Locked environment configurations
- Required evaluation scenarios
- Result file format with integrity signatures
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from typing import Any

from waterway_env.version import api_version, env_version, protocol_version


@dataclass
class EvalConfig:
    """Evaluation configuration with locked parameters.

    These parameters are fixed during evaluation and cannot be modified
    by the policy being evaluated.
    """

    # Environment settings
    env_id: str = "waterway-v0"
    env_kwargs: dict[str, Any] = field(default_factory=dict)

    # Evaluation settings
    num_episodes: int = 100
    base_seed: int = 42
    max_episode_steps: int | None = None  # None = use env default

    # Scenario settings
    scenario_ids: list[str] | None = None  # None = random scenarios
    split: str = "test"  # train/val/test

    # Area settings for multi-area evaluation
    area_ids: list[str] | None = None  # List of training area IDs
    area_split: dict[str, list[str]] | None = None  # Fixed split definition
    area_rotation: str = "sequential"  # "sequential", "random", or "fixed"
    seed_matrix: list[dict[str, Any]] | None = None  # Optional fixed episode matrix

    # Reproducibility
    deterministic_actions: bool = True  # Force deterministic policy actions

    def get_seed_sequence(self) -> list[int]:
        """Get the seed sequence for all episodes."""
        return [self.base_seed + i for i in range(self.num_episodes)]

    def get_area_pool(self) -> list[str]:
        """Get area pool resolved from explicit area_ids or area_split."""
        if self.area_ids:
            return list(self.area_ids)
        if self.area_split:
            split_ids = self.area_split.get(self.split, [])
            if split_ids:
                return list(split_ids)
        return []

    def get_hash(self) -> str:
        """Compute hash of evaluation configuration for integrity check."""
        payload = {
            "env_id": self.env_id,
            "env_kwargs": self.env_kwargs,
            "num_episodes": self.num_episodes,
            "base_seed": self.base_seed,
            "max_episode_steps": self.max_episode_steps,
            "scenario_ids": self.scenario_ids,
            "split": self.split,
            "deterministic_actions": self.deterministic_actions,
            "area_ids": self.area_ids,
            "area_split": self.area_split,
            "area_rotation": self.area_rotation,
            "seed_matrix": self.seed_matrix,
        }
        config_str = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return sha256(config_str.encode()).hexdigest()[:16]

    def get_area_for_episode(self, episode_idx: int) -> str | None:
        """Get area_id for a specific episode based on rotation strategy.

        Args:
            episode_idx: Episode index

        Returns:
            area_id or None if no areas configured
        """
        pool = self.get_area_pool()
        if not pool:
            return None

        if self.area_rotation == "fixed":
            # Always use first area
            return pool[0]
        elif self.area_rotation == "random":
            # Use seed-based random selection
            import random
            rng = random.Random(self.base_seed + episode_idx)
            return rng.choice(pool)
        else:  # sequential
            return pool[episode_idx % len(pool)]

    def get_episode_plan(self) -> list[dict[str, Any]]:
        """Build deterministic per-episode plan (seed/area/scenario)."""
        plan: list[dict[str, Any]] = []
        seeds = self.get_seed_sequence()
        scenarios = self.scenario_ids or []
        scenario_cycle = (scenarios * (len(seeds) // len(scenarios) + 1))[: len(seeds)] if scenarios else None

        if self.seed_matrix:
            for i in range(min(len(self.seed_matrix), self.num_episodes)):
                row = self.seed_matrix[i]
                plan.append(
                    {
                        "episode_idx": i,
                        "seed": int(row.get("seed", seeds[i])),
                        "area_id": row.get("area_id", self.get_area_for_episode(i)),
                        "scenario_id": row.get(
                            "scenario_id",
                            scenario_cycle[i] if scenario_cycle is not None else None,
                        ),
                    }
                )

        for i in range(len(plan), self.num_episodes):
            plan.append(
                {
                    "episode_idx": i,
                    "seed": int(seeds[i]),
                    "area_id": self.get_area_for_episode(i),
                    "scenario_id": scenario_cycle[i] if scenario_cycle is not None else None,
                }
            )

        return plan


@dataclass
class EvalResult:
    """Evaluation result with integrity information."""

    # Configuration
    config: EvalConfig
    config_hash: str

    # Version information
    env_version: str
    api_version: str
    protocol_version: str

    # Policy information
    policy_name: str
    policy_config: dict[str, Any] = field(default_factory=dict)

    # Timing
    start_time: str = ""
    end_time: str = ""
    total_duration_seconds: float = 0.0

    # Episode results (list of dicts)
    episodes: list[dict[str, Any]] = field(default_factory=list)

    # Aggregate metrics
    summary: dict[str, Any] = field(default_factory=dict)

    # Integrity
    result_hash: str = ""

    def compute_result_hash(self) -> str:
        """Compute hash of results for integrity verification."""
        # Hash includes config and all episode outcomes (not trajectory details)
        episode_outcomes = [
            (e.get("seed"), e.get("goal_reached"), e.get("collision_target"),
             e.get("total_reward"), e.get("episode_length"))
            for e in self.episodes
        ]
        result_str = f"{self.config_hash}|{episode_outcomes}"
        return sha256(result_str.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "config": {
                "env_id": self.config.env_id,
                "env_kwargs": self.config.env_kwargs,
                "num_episodes": self.config.num_episodes,
                "base_seed": self.config.base_seed,
                "max_episode_steps": self.config.max_episode_steps,
                "scenario_ids": self.config.scenario_ids,
                "split": self.config.split,
                "area_ids": self.config.area_ids,
                "area_split": self.config.area_split,
                "area_rotation": self.config.area_rotation,
                "seed_matrix": self.config.seed_matrix,
                "deterministic_actions": self.config.deterministic_actions,
            },
            "config_hash": self.config_hash,
            "version": {
                "env_version": self.env_version,
                "api_version": self.api_version,
                "protocol_version": self.protocol_version,
            },
            "policy": {
                "name": self.policy_name,
                "config": self.policy_config,
            },
            "timing": {
                "start_time": self.start_time,
                "end_time": self.end_time,
                "total_duration_seconds": self.total_duration_seconds,
            },
            "episodes": self.episodes,
            "summary": self.summary,
            "result_hash": self.result_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalResult":
        """Create EvalResult from dictionary."""
        config_data = data.get("config", {})
        config = EvalConfig(
            env_id=config_data.get("env_id", "waterway-v0"),
            env_kwargs=config_data.get("env_kwargs", {}),
            num_episodes=config_data.get("num_episodes", 100),
            base_seed=config_data.get("base_seed", 42),
            max_episode_steps=config_data.get("max_episode_steps"),
            scenario_ids=config_data.get("scenario_ids"),
            split=config_data.get("split", "test"),
            area_ids=config_data.get("area_ids"),
            area_split=config_data.get("area_split"),
            area_rotation=config_data.get("area_rotation", "sequential"),
            seed_matrix=config_data.get("seed_matrix"),
            deterministic_actions=config_data.get("deterministic_actions", True),
        )

        version_data = data.get("version", {})
        policy_data = data.get("policy", {})
        timing_data = data.get("timing", {})

        return cls(
            config=config,
            config_hash=data.get("config_hash", ""),
            env_version=version_data.get("env_version", ""),
            api_version=version_data.get("api_version", ""),
            protocol_version=version_data.get("protocol_version", ""),
            policy_name=policy_data.get("name", "unknown"),
            policy_config=policy_data.get("config", {}),
            start_time=timing_data.get("start_time", ""),
            end_time=timing_data.get("end_time", ""),
            total_duration_seconds=timing_data.get("total_duration_seconds", 0.0),
            episodes=data.get("episodes", []),
            summary=data.get("summary", {}),
            result_hash=data.get("result_hash", ""),
        )

    def verify_integrity(self) -> bool:
        """Verify result integrity."""
        expected_config_hash = self.config.get_hash()
        expected_result_hash = self.compute_result_hash()
        return (
            self.config_hash == expected_config_hash
            and self.result_hash == expected_result_hash
        )


def create_seed_matrix(
    area_ids: list[str],
    num_episodes: int,
    base_seed: int = 42,
    scenario_ids: list[str] | None = None,
    area_rotation: str = "sequential",
) -> list[dict[str, Any]]:
    """Create deterministic episode matrix for benchmark reproducibility."""
    matrix: list[dict[str, Any]] = []
    scenarios = scenario_ids or []
    scenario_cycle = (
        (scenarios * (num_episodes // len(scenarios) + 1))[:num_episodes]
        if scenarios
        else [None] * num_episodes
    )

    pool: list[Any] = list(area_ids) if area_ids else [None]

    for i in range(num_episodes):
        if area_rotation == "fixed":
            area_id = pool[0]
        elif area_rotation == "random":
            import random

            area_id = random.Random(base_seed + i).choice(pool)
        else:
            area_id = pool[i % len(pool)]

        matrix.append(
            {
                "episode_idx": i,
                "seed": int(base_seed + i),
                "area_id": area_id,
                "scenario_id": scenario_cycle[i],
            }
        )
    return matrix


# Fixed split for 10-area real-data benchmark.
REAL_AREA_SPLIT_V1: dict[str, list[str]] = {
    "train": ["area_03", "area_04", "area_07", "area_09", "area_10", "area_11"],
    "val": ["area_12", "area_14"],
    "test": ["area_15", "area_16"],
}

REAL_ALL_AREAS_V1: list[str] = (
    REAL_AREA_SPLIT_V1["train"] + REAL_AREA_SPLIT_V1["val"] + REAL_AREA_SPLIT_V1["test"]
)

REAL_LONG_VOYAGE_ENV_KWARGS: dict[str, Any] = {
    "episode_duration_s": 1200.0,
    "benchmark_mode": "real_data_long_voyage",
    "episode_candidate_windows": 64,
    "episode_encounter_probe_top_k": 8,
    "route_min_distance_m": 6000.0,
    "route_waypoint_count": 7,
    "route_candidate_goals": 96,
    "target_sliding_window_ms": 900000,
    "target_ttl_ms": 1500000,
}


# Standard evaluation protocols
PROTOCOLS = {
    # Quick testing protocols
    "toy-quick": EvalConfig(
        env_id="waterway-v0",
        num_episodes=10,
        base_seed=42,
    ),
    # Standard benchmark protocols
    "toy-standard": EvalConfig(
        env_id="waterway-v0",
        num_episodes=100,
        base_seed=42,
    ),
    # Full benchmark with all scenarios
    "toy-full": EvalConfig(
        env_id="waterway-v0",
        num_episodes=500,
        base_seed=42,
        scenario_ids=[
            "toy/straight",
            "toy/head_on",
            "toy/crossing_starboard",
            "toy/crossing_port",
            "toy/overtaking",
            "toy/being_overtaken",
            "toy/multi_encounter",
            "toy/busy_channel",
            "toy/narrow_overtake",
        ],
    ),
    # Real data standard benchmark
    "real-standard": EvalConfig(
        env_id="waterway-v0",
        env_kwargs=dict(REAL_LONG_VOYAGE_ENV_KWARGS),
        num_episodes=100,
        base_seed=42,
        max_episode_steps=1200,
        split="test",
        area_split=REAL_AREA_SPLIT_V1,
        area_ids=REAL_AREA_SPLIT_V1["test"],
        seed_matrix=create_seed_matrix(
            REAL_AREA_SPLIT_V1["test"],
            num_episodes=100,
            base_seed=42,
            area_rotation="sequential",
        ),
    ),
    # Real data multi-area benchmark (sequential rotation)
    "real-multiarea": EvalConfig(
        env_id="waterway-v0",
        env_kwargs=dict(REAL_LONG_VOYAGE_ENV_KWARGS),
        num_episodes=200,
        base_seed=42,
        max_episode_steps=1200,
        split="test",
        area_split=REAL_AREA_SPLIT_V1,
        area_ids=["area_03", "area_04", "area_07", "area_09", "area_10"],
        area_rotation="sequential",
        seed_matrix=create_seed_matrix(
            ["area_03", "area_04", "area_07", "area_09", "area_10"],
            num_episodes=200,
            base_seed=42,
            area_rotation="sequential",
        ),
    ),
    # Real data comprehensive benchmark
    "real-full": EvalConfig(
        env_id="waterway-v0",
        env_kwargs=dict(REAL_LONG_VOYAGE_ENV_KWARGS),
        num_episodes=500,
        base_seed=42,
        max_episode_steps=1200,
        split="test",
        area_split=REAL_AREA_SPLIT_V1,
        area_ids=REAL_ALL_AREAS_V1,
        area_rotation="sequential",
        seed_matrix=create_seed_matrix(
            REAL_ALL_AREAS_V1,
            num_episodes=500,
            base_seed=42,
            area_rotation="sequential",
        ),
    ),
    # Fixed benchmark protocol for reproducible reporting (recommended).
    "real-benchmark-v1": EvalConfig(
        env_id="waterway-v0",
        env_kwargs=dict(REAL_LONG_VOYAGE_ENV_KWARGS),
        num_episodes=200,
        base_seed=2026,
        max_episode_steps=1200,
        split="test",
        area_split=REAL_AREA_SPLIT_V1,
        area_ids=REAL_AREA_SPLIT_V1["test"],
        area_rotation="sequential",
        seed_matrix=create_seed_matrix(
            REAL_AREA_SPLIT_V1["test"],
            num_episodes=200,
            base_seed=2026,
            area_rotation="sequential",
        ),
    ),
    # All-area long-voyage protocol for world-model dataset generation and stress training.
    "real-world-model-v1": EvalConfig(
        env_id="waterway-v0",
        env_kwargs={
            **REAL_LONG_VOYAGE_ENV_KWARGS,
            "benchmark_mode": "real_data_world_model_long_voyage",
            "episode_duration_s": 1800.0,
        },
        num_episodes=300,
        base_seed=20260305,
        max_episode_steps=1800,
        split="test",
        area_split=REAL_AREA_SPLIT_V1,
        area_ids=REAL_ALL_AREAS_V1,
        area_rotation="sequential",
        seed_matrix=create_seed_matrix(
            REAL_ALL_AREAS_V1,
            num_episodes=300,
            base_seed=20260305,
            area_rotation="sequential",
        ),
    ),
}


def get_protocol(name: str) -> EvalConfig:
    """Get a predefined evaluation protocol by name.

    Args:
        name: Protocol name (toy-quick, toy-standard, toy-full, real-standard)

    Returns:
        EvalConfig for the specified protocol
    """
    if name not in PROTOCOLS:
        available = ", ".join(PROTOCOLS.keys())
        raise ValueError(f"Unknown protocol: {name}. Available: {available}")
    return PROTOCOLS[name]


def list_protocols() -> dict[str, dict[str, Any]]:
    """List all available protocols with their configurations.

    Returns:
        Dict mapping protocol names to their configurations
    """
    return {
        name: {
            "env_id": config.env_id,
            "env_kwargs": config.env_kwargs,
            "num_episodes": config.num_episodes,
            "base_seed": config.base_seed,
            "max_episode_steps": config.max_episode_steps,
            "scenario_ids": config.scenario_ids,
            "area_ids": config.area_ids,
            "area_split": config.area_split,
            "area_rotation": config.area_rotation,
            "seed_matrix_len": len(config.seed_matrix) if config.seed_matrix else 0,
            "split": config.split,
        }
        for name, config in PROTOCOLS.items()
    }


def create_area_protocol(
    area_ids: list[str],
    num_episodes_per_area: int = 20,
    base_seed: int = 42,
    split: str = "test",
    rotation: str = "sequential",
) -> EvalConfig:
    """Create a custom multi-area evaluation protocol.

    Args:
        area_ids: List of area IDs to evaluate on
        num_episodes_per_area: Number of episodes per area
        base_seed: Base random seed
        split: Dataset split (train/val/test)
        rotation: Area rotation strategy (sequential/random/fixed)

    Returns:
        EvalConfig for multi-area evaluation
    """
    total_episodes = len(area_ids) * num_episodes_per_area
    return EvalConfig(
        env_id="waterway-v0",
        num_episodes=total_episodes,
        base_seed=base_seed,
        split=split,
        area_ids=area_ids,
        area_rotation=rotation,
        seed_matrix=create_seed_matrix(
            area_ids=area_ids,
            num_episodes=total_episodes,
            base_seed=base_seed,
            area_rotation=rotation,
        ),
    )


def create_eval_result(
    config: EvalConfig,
    policy_name: str,
    policy_config: dict[str, Any] | None = None,
) -> EvalResult:
    """Create a new evaluation result container.

    Args:
        config: Evaluation configuration
        policy_name: Name of the policy being evaluated
        policy_config: Optional policy configuration dict

    Returns:
        EvalResult ready to collect episode data
    """
    return EvalResult(
        config=config,
        config_hash=config.get_hash(),
        env_version=env_version,
        api_version=api_version,
        protocol_version=protocol_version,
        policy_name=policy_name,
        policy_config=policy_config or {},
        start_time=datetime.now().isoformat(),
    )


def finalize_eval_result(result: EvalResult) -> EvalResult:
    """Finalize evaluation result with timing and hash.

    Args:
        result: EvalResult with all episodes collected

    Returns:
        Finalized EvalResult with computed hash
    """
    result.end_time = datetime.now().isoformat()

    # Compute duration from timestamps
    try:
        start = datetime.fromisoformat(result.start_time)
        end = datetime.fromisoformat(result.end_time)
        result.total_duration_seconds = (end - start).total_seconds()
    except (ValueError, TypeError):
        pass

    result.result_hash = result.compute_result_hash()
    return result
