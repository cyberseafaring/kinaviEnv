"""Backend factory for database backend selection.

This module provides factory functions for creating backend instances based
on configuration and environment variables.
"""

import logging
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from waterway_env.core.config import BackendConfig

from .base import Backend

logger = logging.getLogger(__name__)


class BackendConnectionError(Exception):
    """Raised when backend connection fails and no fallback is available."""

    pass


def create_backend(
    config: "BackendConfig | None" = None,
    fallback: bool = False,
    env_id: str | None = None,
) -> Backend:
    """
    Create a backend instance based on configuration.

    Args:
        config: Backend configuration. If None, uses defaults from env vars.
        fallback: Unused (kept for backward compatibility; always False).
        env_id: Optional environment ID (unused; kept for compatibility).

    Returns:
        Connected Backend instance.

    Raises:
        BackendConnectionError: If connection fails and fallback=False.
        ValueError: If backend_type is invalid.

    Example:
        >>> from waterway_env.backends.factory import create_backend
        >>> backend = create_backend()  # Uses env vars or defaults
    """
    from waterway_env.core.config import BackendConfig

    if config is None:
        config = backend_config_from_env()

    backend_type = config.backend_type

    if backend_type not in ("db", "auto", "local"):
        raise ValueError(
            f"Unknown backend_type: '{backend_type}'. Valid options are: 'db', 'auto', 'local'"
        )

    if backend_type == "local":
        return _create_local_backend(config)

    if backend_type == "auto":
        # Try DB first; fall back to local sample_pack if unavailable
        try:
            return _create_db_backend(config)
        except BackendConnectionError:
            logger.info("Database unavailable, falling back to LocalBackend (sample_pack)")
            return _create_local_backend(config)

    return _create_db_backend(config)


def _create_db_backend(
    config: "BackendConfig",
) -> Backend:
    """Create DBBackend (strict)."""
    from .db_backend import DBBackend

    backend = DBBackend(
        host=config.db_host,
        port=config.db_port,
        database=config.db_name,
        user=config.db_user,
        password=config.db_password,
    )

    if backend.connect():
        logger.info(
            f"Successfully connected to DBBackend at {config.db_host}:{config.db_port}"
        )
        return backend

    raise BackendConnectionError(
        f"Failed to connect to database at {config.db_host}:{config.db_port}.\n"
        "Troubleshooting:\n"
        "  1. Ensure PostgreSQL/PostGIS is running\n"
        "  2. Check connection parameters: WATERWAY_DB_HOST, WATERWAY_DB_PORT, etc.\n"
        "  3. Use 'docker-compose up -d postgis' if using Docker setup\n"
        "  4. Confirm ENC/AIS schemas and data are imported\n"
    )


def _create_local_backend(
    config: "BackendConfig",
) -> Backend:
    """Create LocalBackend from sample_pack data."""
    from .local_backend import LocalBackend

    backend = LocalBackend(
        data_dir=config.data_dir,
        cache_dir=config.cache_dir,
    )

    if backend.connect():
        return backend

    raise BackendConnectionError(
        "Failed to initialize LocalBackend.\n"
        "Ensure sample_pack data exists in waterway_env/data/sample_pack/\n"
        "or set WATERWAY_DATA_DIR to a valid data directory."
    )


def backend_config_from_env() -> "BackendConfig":
    """
    Create BackendConfig from environment variables.

    Environment variables:
        WATERWAY_BACKEND: Backend type ("auto", "db", "local")
        WATERWAY_DB_HOST: Database host (default: "localhost")
        WATERWAY_DB_PORT: Database port (default: 5432)
        WATERWAY_DB_NAME: Database name (default: "enc")
        WATERWAY_DB_USER: Database user (default: "postgres")
        WATERWAY_DB_PASSWORD: Database password (default: "")
        WATERWAY_DATA_DIR: Local data directory
        WATERWAY_CACHE_DIR: Cache directory

    Returns:
        BackendConfig populated from environment variables.

    Example:
        >>> import os
        >>> os.environ["WATERWAY_BACKEND"] = "db"
        >>> os.environ["WATERWAY_DB_HOST"] = "mydb.example.com"
        >>> config = backend_config_from_env()
        >>> config.backend_type
        'db'
        >>> config.db_host
        'mydb.example.com'
    """
    from waterway_env.core.config import BackendConfig

    return BackendConfig(
        backend_type=os.getenv("WATERWAY_BACKEND", "auto"),
        db_host=os.getenv("WATERWAY_DB_HOST", "localhost"),
        db_port=int(os.getenv("WATERWAY_DB_PORT", "5432")),
        db_name=os.getenv("WATERWAY_DB_NAME", "enc"),
        db_user=os.getenv("WATERWAY_DB_USER", "postgres"),
        db_password=os.getenv("WATERWAY_DB_PASSWORD", ""),
        data_dir=os.getenv("WATERWAY_DATA_DIR"),
        cache_dir=os.getenv("WATERWAY_CACHE_DIR"),
    )
