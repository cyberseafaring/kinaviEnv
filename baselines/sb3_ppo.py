"""PPO algorithm configuration and utilities for WaterwayEnv.

Provides pre-tuned hyperparameter configurations for PPO training.
"""

from typing import Any

# Pre-tuned hyperparameter configurations
HYPERPARAMS = {
    "default": {
        "description": "Default PPO hyperparameters for WaterwayEnv",
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy_kwargs": dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
        ),
    },
    "fast": {
        "description": "Fast training configuration (smaller networks, fewer epochs)",
        "learning_rate": 1e-3,
        "n_steps": 1024,
        "batch_size": 128,
        "n_epochs": 5,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
        "policy_kwargs": dict(
            net_arch=dict(pi=[128, 128], vf=[128, 128]),
        ),
    },
    "tuned": {
        "description": "Tuned hyperparameters for better performance (longer training)",
        "learning_rate": 2.5e-4,
        "n_steps": 4096,
        "batch_size": 256,
        "n_epochs": 20,
        "gamma": 0.995,
        "gae_lambda": 0.98,
        "clip_range": 0.15,
        "ent_coef": 0.005,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy_kwargs": dict(
            net_arch=dict(pi=[512, 256, 128], vf=[512, 256, 128]),
        ),
    },
    "colreg_focused": {
        "description": "Configuration emphasizing safety (lower entropy for more deterministic actions)",
        "learning_rate": 1e-4,
        "n_steps": 4096,
        "batch_size": 128,
        "n_epochs": 15,
        "gamma": 0.995,
        "gae_lambda": 0.95,
        "clip_range": 0.1,
        "ent_coef": 0.001,  # Lower entropy for more deterministic
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy_kwargs": dict(
            net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
        ),
    },
}


def get_hyperparams(preset: str = "default") -> dict[str, Any]:
    """Get PPO hyperparameters by preset name.

    Args:
        preset: Preset name (default, fast, tuned, colreg_focused)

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
