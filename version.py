"""Version information for waterway_env package."""

# Package version (SemVer)
__version__ = "0.2.0"

# Environment version - tracks environment behavior changes
# Increment when observation/action/reward logic changes
env_version = "0.2.0"
ENV_VERSION = env_version  # Uppercase alias for consistency

# API version - tracks the contract (obs/action/info schema)
# Increment major when breaking changes occur
api_version = "1.1"
API_VERSION = api_version  # Uppercase alias for consistency

# Protocol version - tracks evaluation protocol
protocol_version = "1.0"
PROTOCOL_VERSION = protocol_version  # Uppercase alias for consistency


def get_version_info() -> dict:
    """Return all version information as a dictionary."""
    return {
        "package_version": __version__,
        "env_version": env_version,
        "api_version": api_version,
        "protocol_version": protocol_version,
    }
