"""
Factory function for creating waterway environments.

This module provides the make_env function which offers more control
over environment creation than gym.make().
"""

from typing import TYPE_CHECKING, Any

import gymnasium as gym

if TYPE_CHECKING:
    from waterway_env.core.config import BackendConfig


def make_env(
    env_id: str,
    scenario_id: str | None = None,
    seed: int | None = None,
    backend: str = "db",
    backend_config: "BackendConfig | None" = None,
    render_mode: str | None = None,
    config_overrides: dict[str, Any] | None = None,
) -> gym.Env:
    """
    Create a waterway environment with full configuration.

    This factory function provides more control than gym.make() by handling:
    - Scenario selection
    - Backend selection (auto, local, database)
    - Configuration overrides
    - Seed handling

    Args:
        env_id: Environment ID (e.g., "waterway-v0")
        scenario_id: Optional scenario ID or scenario JSON file path
        seed: Random seed for reproducibility
        backend: Data backend type: "db", "auto", or "local"
        backend_config: Optional BackendConfig for advanced configuration.
            If provided, overrides the `backend` parameter.
        render_mode: Render mode ("rgb_array", "human", "web_payload", None)
        config_overrides: Dictionary of configuration overrides

    Returns:
        Gymnasium environment instance

    Raises:
        ValueError: If env_id is not registered

    Example:
        >>> from waterway_env.api.make import make_env
        >>> env = make_env("waterway-v0", seed=42)
        >>> obs, info = env.reset()

        >>> # With explicit backend
        >>> env = make_env("waterway-v0", backend="db")

        >>> # With custom backend config
        >>> from waterway_env.core.config import BackendConfig
        >>> config = BackendConfig(db_host="mydb.local", db_port=5432)
        >>> env = make_env("waterway-v0", backend_config=config)
    """
    import waterway_env  # noqa: F401 - ensures environments are registered
    from waterway_env.backends.factory import create_backend
    from waterway_env.core.config import BackendConfig

    # Validate env_id
    registered_envs = ["waterway-v0"]
    if env_id not in registered_envs:
        raise ValueError(f"Unknown environment: {env_id}. Available: {registered_envs}")

    # Build backend config
    if backend_config is None:
        backend_config = BackendConfig(backend_type=backend)
    elif backend != "auto":
        # If user provided both backend_config and backend, use backend param
        backend_config.backend_type = backend

    # Get backend instance (DB-only)
    _backend = create_backend(backend_config, fallback=False, env_id=env_id)

    # Build kwargs for gym.make
    kwargs = {}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    if scenario_id is not None:
        kwargs["scenario_id"] = scenario_id

    # Apply config overrides if provided
    if config_overrides:
        kwargs.update(config_overrides)

    # Create environment
    env = gym.make(env_id, **kwargs)

    # Store backend reference for environments that support it
    if hasattr(env.unwrapped, "_backend"):
        env.unwrapped._backend = _backend

    # Reset with seed if provided
    if seed is not None:
        env.reset(seed=seed)

    return env
