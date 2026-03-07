"""SAC algorithm configuration and utilities for WaterwayEnv.

Provides pre-tuned hyperparameter configurations for SAC training.
"""

from typing import Any

# Pre-tuned hyperparameter configurations
HYPERPARAMS = {
    "default": {
        "description": "Default SAC hyperparameters for WaterwayEnv",
        "learning_rate": 3e-4,
        "buffer_size": 100000,
        "learning_starts": 1000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "ent_coef": "auto",
        "target_update_interval": 1,
        "policy_kwargs": dict(
            net_arch=dict(pi=[256, 256], qf=[256, 256]),
        ),
    },
    "fast": {
        "description": "Fast training configuration (smaller buffer, networks)",
        "learning_rate": 1e-3,
        "buffer_size": 50000,
        "learning_starts": 500,
        "batch_size": 128,
        "tau": 0.01,
        "gamma": 0.99,
        "train_freq": 4,
        "gradient_steps": 1,
        "ent_coef": "auto",
        "policy_kwargs": dict(
            net_arch=dict(pi=[128, 128], qf=[128, 128]),
        ),
    },
    "tuned": {
        "description": "Tuned hyperparameters for better sample efficiency",
        "learning_rate": 7.3e-4,
        "buffer_size": 300000,
        "learning_starts": 10000,
        "batch_size": 512,
        "tau": 0.02,
        "gamma": 0.995,
        "train_freq": 1,
        "gradient_steps": 2,
        "ent_coef": "auto_0.1",
        "target_update_interval": 1,
        "policy_kwargs": dict(
            net_arch=dict(pi=[400, 300], qf=[400, 300]),
        ),
    },
    "exploration": {
        "description": "Higher exploration for complex scenarios",
        "learning_rate": 3e-4,
        "buffer_size": 200000,
        "learning_starts": 5000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "ent_coef": "auto_0.2",  # Higher entropy for more exploration
        "target_update_interval": 1,
        "policy_kwargs": dict(
            net_arch=dict(pi=[256, 256], qf=[256, 256]),
        ),
    },
}


def get_hyperparams(preset: str = "default") -> dict[str, Any]:
    """Get SAC hyperparameters by preset name.

    Args:
        preset: Preset name (default, fast, tuned, exploration)

    Returns:
        Hyperparameters dictionary

    Raises:
        ValueError: If preset not found
    """
    if preset not in HYPERPARAMS:
        available = ", ".join(HYPERPARAMS.keys())
        raise ValueError(f"Unknown preset: {preset}. Available: {available}")

    hp = HYPERPARAMS[preset].copy()
    hp.pop("description", None)
    return hp


def list_presets() -> list[str]:
    """List available hyperparameter presets."""
    return list(HYPERPARAMS.keys())


def describe_preset(preset: str) -> str:
    """Get description of a preset."""
    if preset not in HYPERPARAMS:
        return f"Unknown preset: {preset}"
    return HYPERPARAMS[preset].get("description", "No description")
