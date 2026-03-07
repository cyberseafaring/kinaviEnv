"""Configuration management for waterway_env.

Provides structured configuration with validation and override support.
"""

import copy
from dataclasses import asdict, dataclass, field
from typing import Any

from .constants import (
    DEFAULT_BOUNDARY_SAFE_DISTANCE,
    DEFAULT_COLLISION_DISTANCE,
    DEFAULT_DT,
    DEFAULT_MAX_EPISODE_STEPS,
    DEFAULT_MAX_ROT,
    DEFAULT_MAX_SPEED,
    DEFAULT_RENDER_HEIGHT,
    DEFAULT_RENDER_WIDTH,
    DEFAULT_REWARD_BOUNDARY_VIOLATION,
    DEFAULT_REWARD_COLLISION,
    DEFAULT_REWARD_CPA_PENALTY_SCALE,
    DEFAULT_REWARD_GOAL_REACHED,
    DEFAULT_REWARD_HEADING_SMOOTH_SCALE,
    DEFAULT_REWARD_PROGRESS_SCALE,
    DEFAULT_REWARD_STEP,
    DEFAULT_SAFE_DISTANCE,
    DEFAULT_TOP_K_TARGETS,
)


@dataclass
class SimulationConfig:
    """Configuration for simulation parameters."""

    dt: float = DEFAULT_DT  # Timestep in seconds
    max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS
    use_real_time: bool = False  # If True, sync with wall clock


@dataclass
class EgoConfig:
    """Configuration for ego ship dynamics."""

    # Initial state (can be overridden by scenario)
    init_speed: float = 5.0  # m/s
    init_heading: float = 0.0  # degrees

    # Dynamics limits
    max_speed: float = DEFAULT_MAX_SPEED
    min_speed: float = 0.0
    max_rot: float = DEFAULT_MAX_ROT  # degrees/second
    max_acceleration: float = 1.0  # m/s^2
    max_deceleration: float = 2.0  # m/s^2
    max_rot_acceleration: float = 2.0  # deg/s^2

    # Ship dimensions
    length: float = 100.0  # meters
    width: float = 20.0  # meters

    # Dynamics model selection:
    # - "kinematic": Instant response (no dynamics, fastest)
    # - "lag": First-order lag dynamics (balanced realism, default for training)
    # - "nomoto": First-order Nomoto model (standard ship maneuvering model)
    # - "nomoto2": Second-order Nomoto model (more accurate turning dynamics)
    dynamics_model: str = "kinematic"

    # Time constants for lag/Nomoto dynamics
    # Larger values = slower response, more "ship-like" behavior
    speed_time_constant_s: float = 10.0  # seconds, typical 5-15s for ships
    turn_time_constant_s: float = 20.0  # seconds, typical 10-30s for ships
    rudder_time_constant_s: float = 3.0  # seconds, typical 1-5s for steering gear


@dataclass
class ActionConfig:
    """Configuration for action space."""

    action_type: str = "continuous"  # "continuous" or "discrete"

    # Continuous action ranges
    speed_range: tuple[float, float] = (0.0, 15.0)  # m/s
    heading_rate_range: tuple[float, float] = (-10.0, 10.0)  # deg/s

    # Discrete action options (if action_type == "discrete")
    discrete_speeds: list[float] = field(default_factory=lambda: [0.0, 3.0, 6.0, 9.0, 12.0])
    discrete_heading_rates: list[float] = field(
        default_factory=lambda: [-10.0, -5.0, 0.0, 5.0, 10.0]
    )


@dataclass
class ObservationConfig:
    """Configuration for observation space."""

    top_k_targets: int = DEFAULT_TOP_K_TARGETS
    include_route_info: bool = True
    include_boundary_info: bool = True
    include_cpa_features: bool = True

    # Feature normalization
    normalize_observations: bool = True
    normalize_positions: bool = True
    normalize_velocities: bool = True

    # Maximum ranges for normalization
    max_distance: float = 5000.0  # meters
    max_speed: float = 30.0  # m/s
    max_heading_rate: float = 15.0  # deg/s


@dataclass
class RewardConfig:
    """Configuration for reward function."""

    # Penalty/reward values
    collision_penalty: float = DEFAULT_REWARD_COLLISION
    boundary_violation_penalty: float = DEFAULT_REWARD_BOUNDARY_VIOLATION
    goal_reached_reward: float = DEFAULT_REWARD_GOAL_REACHED
    step_penalty: float = DEFAULT_REWARD_STEP

    # Scaling factors
    cpa_penalty_scale: float = DEFAULT_REWARD_CPA_PENALTY_SCALE
    heading_smooth_scale: float = DEFAULT_REWARD_HEADING_SMOOTH_SCALE
    progress_scale: float = DEFAULT_REWARD_PROGRESS_SCALE

    # Safety thresholds
    safe_cpa_threshold: float = DEFAULT_SAFE_DISTANCE
    danger_cpa_threshold: float = DEFAULT_COLLISION_DISTANCE


@dataclass
class TerminationConfig:
    """Configuration for termination conditions."""

    # Collision
    collision_distance: float = DEFAULT_COLLISION_DISTANCE
    terminate_on_collision: bool = True

    # Boundary violation
    boundary_safe_distance: float = DEFAULT_BOUNDARY_SAFE_DISTANCE
    terminate_on_boundary_violation: bool = True

    # Goal reached
    goal_distance_threshold: float = 50.0  # meters
    terminate_on_goal_reached: bool = True

    # Timeout
    max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS
    truncate_on_timeout: bool = True


@dataclass
class RenderConfig:
    """Configuration for rendering."""

    width: int = DEFAULT_RENDER_WIDTH
    height: int = DEFAULT_RENDER_HEIGHT
    show_trajectory: bool = True
    trajectory_length: int = 100  # Number of past positions to show
    show_cpa_lines: bool = True
    show_velocity_vectors: bool = True
    show_route: bool = True
    show_boundary: bool = True


@dataclass
class BackendConfig:
    """Configuration for data backend.

    Attributes:
        backend_type: Backend selection mode.
            - "db": Use DBBackend (PostgreSQL/PostGIS)
            - "auto": Alias of "db" (kept for compatibility)
    """

    backend_type: str = "db"  # "db" (or "auto" for compatibility)

    # Local backend
    data_dir: str | None = None
    cache_dir: str | None = None

    # HTTP backend
    api_url: str | None = None
    api_key: str | None = None

    # DB backend
    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "enc"
    db_user: str = "postgres"
    db_password: str = ""


@dataclass
class EnvConfig:
    """Complete environment configuration."""

    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    ego: EgoConfig = field(default_factory=EgoConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    termination: TerminationConfig = field(default_factory=TerminationConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnvConfig":
        """Create from dictionary."""
        config = cls()
        config.update(data)
        return config

    def update(self, overrides: dict[str, Any]) -> None:
        """Update configuration with overrides.

        Supports nested keys like {"simulation.dt": 0.5}
        """
        for key, value in overrides.items():
            parts = key.split(".")
            if len(parts) == 1:
                # Top-level override
                if hasattr(self, key):
                    sub_config = getattr(self, key)
                    if isinstance(value, dict):
                        for k, v in value.items():
                            if hasattr(sub_config, k):
                                setattr(sub_config, k, v)
                    else:
                        setattr(self, key, value)
            elif len(parts) == 2:
                # Nested override
                section, param = parts
                if hasattr(self, section):
                    sub_config = getattr(self, section)
                    if hasattr(sub_config, param):
                        setattr(sub_config, param, value)

    def copy(self) -> "EnvConfig":
        """Create a deep copy of the configuration."""
        return copy.deepcopy(self)

    def validate(self) -> list[str]:
        """Validate configuration, return list of error messages."""
        errors = []

        # Simulation
        if self.simulation.dt <= 0:
            errors.append("simulation.dt must be positive")
        if self.simulation.max_episode_steps <= 0:
            errors.append("simulation.max_episode_steps must be positive")

        # Ego
        if self.ego.max_speed <= self.ego.min_speed:
            errors.append("ego.max_speed must be greater than ego.min_speed")
        if self.ego.max_rot <= 0:
            errors.append("ego.max_rot must be positive")
        if self.ego.max_acceleration <= 0:
            errors.append("ego.max_acceleration must be positive")
        if self.ego.max_deceleration <= 0:
            errors.append("ego.max_deceleration must be positive")
        if self.ego.max_rot_acceleration <= 0:
            errors.append("ego.max_rot_acceleration must be positive")
        if self.ego.speed_time_constant_s < 0:
            errors.append("ego.speed_time_constant_s must be >= 0")
        if self.ego.turn_time_constant_s < 0:
            errors.append("ego.turn_time_constant_s must be >= 0")
        if self.ego.rudder_time_constant_s < 0:
            errors.append("ego.rudder_time_constant_s must be >= 0")
        valid_dynamics_models = ("kinematic", "lag", "nomoto", "nomoto2")
        if self.ego.dynamics_model not in valid_dynamics_models:
            errors.append(
                f"ego.dynamics_model must be one of {valid_dynamics_models}"
            )

        # Action
        if self.action.action_type not in ("continuous", "discrete"):
            errors.append("action.action_type must be 'continuous' or 'discrete'")
        if self.action.speed_range[0] > self.action.speed_range[1]:
            errors.append("action.speed_range must be (min, max)")

        # Observation
        if self.observation.top_k_targets <= 0:
            errors.append("observation.top_k_targets must be positive")

        # Reward
        if self.reward.safe_cpa_threshold <= self.reward.danger_cpa_threshold:
            errors.append("reward.safe_cpa_threshold must be > danger_cpa_threshold")

        # Backend
        if self.backend.backend_type not in ("auto", "local", "http", "db"):
            errors.append("backend.backend_type must be 'auto', 'local', 'http', or 'db'")

        return errors


def get_default_config() -> EnvConfig:
    """Get default environment configuration."""
    return EnvConfig()


def get_toy_config() -> EnvConfig:
    """Get configuration for toy environment (minimal, fast)."""
    config = EnvConfig()
    config.simulation.max_episode_steps = 500
    config.observation.top_k_targets = 5
    config.backend.backend_type = "local"
    config.render.width = 600
    config.render.height = 400
    return config
