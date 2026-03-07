"""
Validation utilities for environment observations, actions, and info.

These validators help ensure that environment outputs conform to the
specified API contract, useful for debugging wrappers and custom environments.
"""

from typing import Any

import numpy as np

from waterway_env.api.spec import EnvSpec, get_env_spec


class ValidationError(Exception):
    """Raised when validation fails."""

    pass


def validate_observation(
    obs: np.ndarray,
    spec: EnvSpec,
    step_num: int | None = None,
) -> list[str]:
    """
    Validate an observation against the environment specification.

    Args:
        obs: Observation array to validate
        spec: Environment specification
        step_num: Optional step number for error messages

    Returns:
        List of validation warnings (empty if all checks pass)

    Raises:
        ValidationError: If critical validation fails
    """
    warnings = []
    step_str = f" at step {step_num}" if step_num is not None else ""

    # Check type
    if not isinstance(obs, np.ndarray):
        raise ValidationError(f"Observation must be numpy array, got {type(obs)}{step_str}")

    # Check shape
    expected_shape = spec.observation.shape
    if obs.shape != expected_shape:
        raise ValidationError(
            f"Observation shape mismatch{step_str}: expected {expected_shape}, got {obs.shape}"
        )

    # Check dtype
    expected_dtype = np.dtype(spec.observation.dtype)
    if obs.dtype != expected_dtype:
        warnings.append(
            f"Observation dtype mismatch{step_str}: expected {expected_dtype}, got {obs.dtype}"
        )

    # Check for NaN
    if np.any(np.isnan(obs)):
        nan_indices = np.where(np.isnan(obs))[0].tolist()
        raise ValidationError(f"Observation contains NaN at indices {nan_indices}{step_str}")

    # Check for Inf
    if np.any(np.isinf(obs)):
        inf_indices = np.where(np.isinf(obs))[0].tolist()
        raise ValidationError(f"Observation contains Inf at indices {inf_indices}{step_str}")

    # Check value ranges if features have bounds
    for i, feature in enumerate(spec.observation.features):
        if i >= len(obs):
            break
        value = obs[i]
        if feature.low is not None and value < feature.low:
            warnings.append(
                f"Feature '{feature.name}' value {value} below min {feature.low}{step_str}"
            )
        if feature.high is not None and value > feature.high:
            warnings.append(
                f"Feature '{feature.name}' value {value} above max {feature.high}{step_str}"
            )

    return warnings


def validate_info(
    info: dict[str, Any],
    spec: EnvSpec,
    is_reset: bool = False,
) -> list[str]:
    """
    Validate an info dictionary against the environment specification.

    Args:
        info: Info dictionary to validate
        spec: Environment specification
        is_reset: Whether this is from reset() (True) or step() (False)

    Returns:
        List of validation warnings (empty if all checks pass)

    Raises:
        ValidationError: If critical validation fails
    """
    warnings = []
    context = "reset" if is_reset else "step"

    # Check type
    if not isinstance(info, dict):
        raise ValidationError(f"Info must be dict, got {type(info)} from {context}")

    # Check required fields
    for field in spec.info.required_fields:
        if field not in info:
            warnings.append(f"Missing required info field '{field}' in {context}")

    # Check env_version and api_version if present
    if "env_version" in info:
        if info["env_version"] != spec.env_version:
            warnings.append(
                f"Info env_version mismatch: expected {spec.env_version}, got {info['env_version']}"
            )

    if "api_version" in info:
        if info["api_version"] != spec.api_version:
            warnings.append(
                f"Info api_version mismatch: expected {spec.api_version}, got {info['api_version']}"
            )

    return warnings


def validate_reset(
    result: tuple[np.ndarray, dict[str, Any]],
    env_id: str,
) -> list[str]:
    """
    Validate the result of env.reset().

    Args:
        result: Tuple of (observation, info) from reset()
        env_id: Environment ID for specification lookup

    Returns:
        List of validation warnings

    Raises:
        ValidationError: If critical validation fails
    """
    spec = get_env_spec(env_id)
    warnings = []

    # Check result is tuple of correct length
    if not isinstance(result, tuple) or len(result) != 2:
        raise ValidationError(f"reset() must return (obs, info) tuple, got {type(result)}")

    obs, info = result

    # Validate observation
    warnings.extend(validate_observation(obs, spec))

    # Validate info
    warnings.extend(validate_info(info, spec, is_reset=True))

    return warnings


def validate_step(
    result: tuple[np.ndarray, float, bool, bool, dict[str, Any]],
    env_id: str,
    step_num: int | None = None,
) -> list[str]:
    """
    Validate the result of env.step().

    Args:
        result: Tuple of (obs, reward, terminated, truncated, info) from step()
        env_id: Environment ID for specification lookup
        step_num: Optional step number for error messages

    Returns:
        List of validation warnings

    Raises:
        ValidationError: If critical validation fails
    """
    spec = get_env_spec(env_id)
    warnings = []
    step_str = f" at step {step_num}" if step_num is not None else ""

    # Check result is tuple of correct length
    if not isinstance(result, tuple) or len(result) != 5:
        raise ValidationError(
            f"step() must return (obs, reward, terminated, truncated, info) tuple{step_str}, "
            f"got {type(result)}"
        )

    obs, reward, terminated, truncated, info = result

    # Validate observation
    warnings.extend(validate_observation(obs, spec, step_num))

    # Validate reward
    if not isinstance(reward, (int, float, np.integer, np.floating)):
        raise ValidationError(f"Reward must be numeric{step_str}, got {type(reward)}")

    if np.isnan(reward):
        raise ValidationError(f"Reward is NaN{step_str}")

    if np.isinf(reward):
        warnings.append(f"Reward is infinite{step_str}: {reward}")

    # Validate terminated and truncated
    if not isinstance(terminated, (bool, np.bool_)):
        raise ValidationError(f"terminated must be bool{step_str}, got {type(terminated)}")

    if not isinstance(truncated, (bool, np.bool_)):
        raise ValidationError(f"truncated must be bool{step_str}, got {type(truncated)}")

    # Validate info
    warnings.extend(validate_info(info, spec, is_reset=False))

    # Check reward_terms if present
    if "reward_terms" in info:
        if not isinstance(info["reward_terms"], dict):
            warnings.append(f"reward_terms should be dict{step_str}")

    return warnings


def validate_action(
    action: np.ndarray,
    env_id: str,
) -> list[str]:
    """
    Validate an action against the environment specification.

    Args:
        action: Action array to validate
        env_id: Environment ID for specification lookup

    Returns:
        List of validation warnings

    Raises:
        ValidationError: If critical validation fails
    """
    spec = get_env_spec(env_id)
    warnings = []

    # Check type
    if not isinstance(action, np.ndarray):
        raise ValidationError(f"Action must be numpy array, got {type(action)}")

    # Check shape
    expected_shape = spec.action.shape
    if action.shape != expected_shape:
        raise ValidationError(
            f"Action shape mismatch: expected {expected_shape}, got {action.shape}"
        )

    # Check bounds
    for i, (low, high) in enumerate(zip(spec.action.low, spec.action.high)):
        if action[i] < low:
            warnings.append(f"Action[{i}] = {action[i]} below min {low}")
        if action[i] > high:
            warnings.append(f"Action[{i}] = {action[i]} above max {high}")

    return warnings
