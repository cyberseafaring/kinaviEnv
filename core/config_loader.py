"""YAML configuration loader for waterway_env.

Provides HighwayEnv-style configuration loading from YAML files,
with support for environment presets and configuration inheritance.
"""

import logging
from pathlib import Path
from typing import Any

from .config import (
    ActionConfig,
    BackendConfig,
    EgoConfig,
    EnvConfig,
    ObservationConfig,
    RenderConfig,
    RewardConfig,
    SimulationConfig,
    TerminationConfig,
)

logger = logging.getLogger(__name__)

# Try to import yaml, provide fallback message if not available
try:
    import yaml

    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    yaml = None


def _deep_update(base: dict, updates: dict) -> dict:
    """Recursively update a dictionary.

    Args:
        base: Base dictionary to update
        updates: Updates to apply

    Returns:
        Updated dictionary (modifies base in place)
    """
    for key, value in updates.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config_from_yaml(path: str | Path) -> EnvConfig:
    """Load environment configuration from YAML file.

    Args:
        path: Path to YAML configuration file

    Returns:
        EnvConfig object with loaded settings

    Raises:
        ImportError: If PyYAML is not installed
        FileNotFoundError: If config file doesn't exist
        ValueError: If config file is invalid

    Example YAML format:
        ```yaml
        # Inherit from preset (optional)
        preset: default  # or "toy", "real"

        simulation:
          dt: 1.0
          max_episode_steps: 1000

        ego:
          init_speed: 5.0
          max_speed: 15.0

        observation:
          top_k_targets: 10
          max_distance: 5000.0

        backend:
          backend_type: db
          db_host: localhost
          db_port: 5432
        ```
    """
    if not YAML_AVAILABLE:
        raise ImportError(
            "PyYAML is required for YAML config loading. "
            "Install with: pip install pyyaml"
        )

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        data = {}

    return config_from_dict(data)


def config_from_dict(data: dict[str, Any]) -> EnvConfig:
    """Create EnvConfig from dictionary.

    Supports:
    - Preset inheritance ("preset" key)
    - Nested configuration sections
    - Dot-notation keys ("simulation.dt")

    Args:
        data: Configuration dictionary

    Returns:
        EnvConfig object
    """
    # Handle preset inheritance
    preset = data.pop("preset", None)
    if preset:
        base_config = get_preset_config(preset)
    else:
        base_config = EnvConfig()

    # Convert config to dict for updating
    config_dict = base_config.to_dict()

    # Apply overrides section by section
    for section in [
        "simulation",
        "ego",
        "action",
        "observation",
        "reward",
        "termination",
        "render",
        "backend",
    ]:
        if section in data:
            if section in config_dict:
                _deep_update(config_dict[section], data[section])
            else:
                config_dict[section] = data[section]

    # Handle dot-notation keys
    for key, value in data.items():
        if "." in key:
            parts = key.split(".", 1)
            section, param = parts
            if section in config_dict and isinstance(config_dict[section], dict):
                config_dict[section][param] = value

    # Reconstruct config object
    return _dict_to_config(config_dict)


def _dict_to_config(data: dict[str, Any]) -> EnvConfig:
    """Convert dictionary to EnvConfig object.

    Args:
        data: Configuration dictionary

    Returns:
        EnvConfig object
    """
    config = EnvConfig()

    if "simulation" in data:
        config.simulation = SimulationConfig(**_filter_valid_fields(data["simulation"], SimulationConfig))

    if "ego" in data:
        config.ego = EgoConfig(**_filter_valid_fields(data["ego"], EgoConfig))

    if "action" in data:
        config.action = ActionConfig(**_filter_valid_fields(data["action"], ActionConfig))

    if "observation" in data:
        config.observation = ObservationConfig(**_filter_valid_fields(data["observation"], ObservationConfig))

    if "reward" in data:
        config.reward = RewardConfig(**_filter_valid_fields(data["reward"], RewardConfig))

    if "termination" in data:
        config.termination = TerminationConfig(**_filter_valid_fields(data["termination"], TerminationConfig))

    if "render" in data:
        config.render = RenderConfig(**_filter_valid_fields(data["render"], RenderConfig))

    if "backend" in data:
        config.backend = BackendConfig(**_filter_valid_fields(data["backend"], BackendConfig))

    return config


def _filter_valid_fields(data: dict, dataclass_type: type) -> dict:
    """Filter dictionary to only include valid dataclass fields.

    Args:
        data: Input dictionary
        dataclass_type: Target dataclass type

    Returns:
        Filtered dictionary with only valid fields
    """
    from dataclasses import fields

    valid_fields = {f.name for f in fields(dataclass_type)}
    return {k: v for k, v in data.items() if k in valid_fields}


def get_preset_config(preset: str) -> EnvConfig:
    """Get a preset configuration.

    Available presets:
    - "default": Standard configuration
    - "toy": Minimal configuration for testing
    - "real": Full configuration for real ENC/AIS data
    - "fast": Optimized for training speed
    - "safe": Conservative safety thresholds

    Args:
        preset: Preset name

    Returns:
        EnvConfig for the preset

    Raises:
        ValueError: If preset is unknown
    """
    if preset == "default":
        return EnvConfig()

    elif preset == "toy":
        config = EnvConfig()
        config.simulation.max_episode_steps = 500
        config.observation.top_k_targets = 5
        config.observation.max_distance = 2000.0
        config.backend.backend_type = "local"
        config.render.width = 600
        config.render.height = 400
        return config

    elif preset == "real":
        config = EnvConfig()
        config.simulation.max_episode_steps = 2000
        config.observation.top_k_targets = 15
        config.observation.max_distance = 8000.0
        config.backend.backend_type = "db"
        config.ego.length = 150.0
        config.ego.width = 25.0
        return config

    elif preset == "fast":
        config = EnvConfig()
        config.simulation.dt = 2.0  # Larger timestep
        config.simulation.max_episode_steps = 300
        config.observation.top_k_targets = 5
        config.observation.max_distance = 3000.0
        config.render.width = 400
        config.render.height = 300
        return config

    elif preset == "safe":
        config = EnvConfig()
        config.reward.safe_cpa_threshold = 500.0  # Larger safety distance
        config.reward.cpa_penalty_scale = 2.0  # Stronger penalty
        config.termination.collision_distance = 100.0
        config.termination.boundary_safe_distance = 100.0
        return config

    else:
        raise ValueError(
            f"Unknown preset: {preset}. "
            f"Available: default, toy, real, fast, safe"
        )


def save_config_to_yaml(config: EnvConfig, path: str | Path) -> None:
    """Save environment configuration to YAML file.

    Args:
        config: EnvConfig to save
        path: Output file path
    """
    if not YAML_AVAILABLE:
        raise ImportError(
            "PyYAML is required for YAML config saving. "
            "Install with: pip install pyyaml"
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = config.to_dict()

    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    logger.info(f"Saved configuration to {path}")


def list_presets() -> list[str]:
    """List available configuration presets.

    Returns:
        List of preset names
    """
    return ["default", "toy", "real", "fast", "safe"]


# Convenience function for gym.make compatibility
def make_config(**kwargs) -> EnvConfig:
    """Create EnvConfig from keyword arguments.

    Supports both flat and nested specifications:
        make_config(preset="toy", top_k_targets=10)
        make_config(observation={"top_k_targets": 10})

    Args:
        **kwargs: Configuration parameters

    Returns:
        EnvConfig object
    """
    return config_from_dict(kwargs)
