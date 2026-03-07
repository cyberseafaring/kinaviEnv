"""
Environment specification definitions.

This module defines the contracts for observation, action, and info spaces,
ensuring consistent API across versions and enabling validation.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from waterway_env.version import api_version, env_version


@dataclass
class FeatureSpec:
    """Specification for a single feature in the observation."""

    name: str
    description: str
    shape: tuple[int, ...]
    dtype: str = "float32"
    low: float | None = None
    high: float | None = None
    unit: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class ObservationSpec:
    """Specification for the observation space."""

    shape: tuple[int, ...]
    dtype: str = "float32"
    features: list[FeatureSpec] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "shape": self.shape,
            "dtype": self.dtype,
            "description": self.description,
            "features": [f.to_dict() for f in self.features],
        }


@dataclass
class ActionSpec:
    """Specification for the action space."""

    shape: tuple[int, ...]
    dtype: str = "float32"
    low: list[float] = field(default_factory=list)
    high: list[float] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    units: list[str] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class InfoSpec:
    """Specification for the info dictionary returned by reset/step."""

    required_fields: list[str] = field(default_factory=list)
    optional_fields: list[str] = field(default_factory=list)
    field_descriptions: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class EnvSpec:
    """Complete environment specification."""

    env_id: str
    env_version: str
    api_version: str
    observation: ObservationSpec
    action: ActionSpec
    info: InfoSpec

    # Conventions
    heading_convention: str = "0=North, clockwise positive"
    coordinate_system: str = "X=North, Y=East, meters"
    time_step: float = 1.0  # seconds

    # Additional metadata
    max_episode_steps: int = 1000
    reward_range: tuple[float, float] = (-float("inf"), float("inf"))
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "env_id": self.env_id,
            "env_version": self.env_version,
            "api_version": self.api_version,
            "observation": self.observation.to_dict(),
            "action": self.action.to_dict(),
            "info": self.info.to_dict(),
            "heading_convention": self.heading_convention,
            "coordinate_system": self.coordinate_system,
            "time_step": self.time_step,
            "max_episode_steps": self.max_episode_steps,
            "reward_range": self.reward_range,
            "description": self.description,
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


# Pre-defined specifications for registered environments


def _create_v0_spec() -> EnvSpec:
    """Create specification for waterway-v0 environment (ENC + AIS)."""
    # Must match waterway_env/envs/base.py::_create_observation_space default config:
    # ego(6) + targets(8 * top_k) + route(4) + map(1)
    default_top_k_targets = 10
    observation_dim = 6 + 8 * default_top_k_targets + 4 + 1

    observation = ObservationSpec(
        shape=(observation_dim,),
        dtype="float32",
        description=(
            "Flat vector observation: ego(6) + targets(8*top_k) + route(4) + boundary(1). "
            "Dimension depends on top_k_targets (default 10)."
        ),
        features=[],
    )

    action = ActionSpec(
        shape=(2,),
        dtype="float32",
        low=[0.0, -10.0],
        high=[15.0, 10.0],
        names=["speed_command", "heading_rate_deg_s"],
        units=["m/s", "deg/s"],
        description="Continuous action: speed command and heading rate (deg/s)",
    )

    info = InfoSpec(
        required_fields=[
            "time_s",
            "step",
            "ego_position",
            "ego_heading",
            "ego_speed",
            "n_targets",
            "terminated",
            "truncated",
            "api_version",
            "env_version",
        ],
        optional_fields=[
            "reward_terms",
            "termination_reason",
        ],
        field_descriptions={
            "time_s": "Simulation time in seconds",
            "step": "Current step count",
            "ego_position": "Ego position tuple (x, y) in local meters",
            "ego_heading": "Ego heading in radians",
            "ego_speed": "Ego speed in m/s",
            "n_targets": "Number of active target ships",
            "terminated": "Episode terminated flag",
            "truncated": "Episode truncated flag",
            "reward_terms": "Dictionary of individual reward components",
            "termination_reason": "Optional termination reason string",
        },
    )

    return EnvSpec(
        env_id="waterway-v0",
        env_version=env_version,
        api_version=api_version,
        observation=observation,
        action=action,
        info=info,
        heading_convention="0=North, clockwise positive",
        coordinate_system="X=North, Y=East, meters",
        time_step=1.0,
        max_episode_steps=2000,
        reward_range=(-float("inf"), float("inf")),
        description="Full waterway environment using ENC boundaries and historical AIS traffic",
    )


# Registry of environment specifications
_ENV_SPECS: dict[str, EnvSpec] = {}


def _register_specs():
    """Register all environment specifications."""
    global _ENV_SPECS
    _ENV_SPECS["waterway-v0"] = _create_v0_spec()


# Initialize specs on module load
_register_specs()


def get_env_spec(env_id: str) -> EnvSpec:
    """
    Get the specification for a registered environment.

    Args:
        env_id: The environment ID (e.g., "waterway-v0")

    Returns:
        EnvSpec for the environment

    Raises:
        ValueError: If environment is not registered
    """
    if env_id not in _ENV_SPECS:
        available = ", ".join(_ENV_SPECS.keys())
        raise ValueError(f"Unknown environment: {env_id}. Available: {available}")
    return _ENV_SPECS[env_id]


def list_registered_envs() -> list[str]:
    """Return list of registered environment IDs."""
    return list(_ENV_SPECS.keys())
