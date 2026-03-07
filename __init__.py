"""
waterwayEnv - Deep Reinforcement Learning Environment for Ship Collision Avoidance

This package provides a Gymnasium-compatible environment for training and evaluating
ship collision avoidance algorithms using real ENC (Electronic Navigational Chart) data
and historical AIS (Automatic Identification System) data.

Usage:
    import gymnasium as gym
    import waterway_env  # This registers the environments

    # Or use the make_env factory for more control
    from waterway_env.api.make import make_env
    env = make_env("waterway-v0", seed=42)
"""

from gymnasium.envs.registration import register

from waterway_env.version import (
    __version__,
    api_version,
    env_version,
    get_version_info,
)

__all__ = [
    "__version__",
    "env_version",
    "api_version",
    "get_version_info",
    "register_envs",
]


def register_envs():
    """Register all waterway environments with Gymnasium.

    This function is called automatically when the package is imported,
    and can also be used as an entry point for gymnasium.envs.
    """
    # Full environment - requires ENC and AIS data (PostGIS or cached packs)
    register(
        id="waterway-v0",
        entry_point="waterway_env.envs:WaterwayEnvV0",
        max_episode_steps=2000,
        kwargs={},
    )


# Auto-register environments on import
register_envs()
