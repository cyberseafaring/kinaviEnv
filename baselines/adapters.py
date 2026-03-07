"""
Policy adapters for standardized policy interface.

This module provides a unified policy interface that can wrap:
- Stable-Baselines3 models
- Simple callable functions
- Rule-based policies
- Custom neural network policies

All policies are adapted to a common interface compatible with the Evaluator.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BasePolicy(ABC):
    """Abstract base class for all policies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Policy name for identification."""
        pass

    @abstractmethod
    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, Any]:
        """Predict action from observation.

        Args:
            observation: Current observation from environment
            deterministic: Whether to use deterministic (greedy) actions

        Returns:
            Tuple of (action, state) where state is optional internal state
        """
        pass

    def reset(self) -> None:
        """Reset policy internal state (if any)."""
        pass

    def get_config(self) -> dict[str, Any]:
        """Get policy configuration for logging."""
        return {"name": self.name}


class RandomPolicy(BasePolicy):
    """Random action policy (baseline)."""

    def __init__(self, action_space: Any, seed: int | None = None):
        """Initialize random policy.

        Args:
            action_space: Gymnasium action space
            seed: Random seed for reproducibility
        """
        self._action_space = action_space
        self._rng = np.random.default_rng(seed)
        self._seed = seed

    @property
    def name(self) -> str:
        return "random"

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, None]:
        """Return random action."""
        # Sample from action space
        if hasattr(self._action_space, "sample"):
            # Use our RNG for reproducibility
            low = self._action_space.low
            high = self._action_space.high
            action = self._rng.uniform(low, high).astype(np.float32)
        else:
            action = self._action_space.sample()
        return action, None

    def get_config(self) -> dict[str, Any]:
        return {"name": self.name, "seed": self._seed}


class ConstantPolicy(BasePolicy):
    """Policy that always returns a constant action."""

    def __init__(self, action: np.ndarray, name: str = "constant"):
        """Initialize constant policy.

        Args:
            action: Fixed action to return
            name: Policy name
        """
        self._action = np.asarray(action, dtype=np.float32)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, None]:
        return self._action.copy(), None

    def get_config(self) -> dict[str, Any]:
        return {"name": self.name, "action": self._action.tolist()}


class StraightPolicy(ConstantPolicy):
    """Policy that goes straight ahead (no steering, constant speed)."""

    def __init__(self):
        # Action: [heading_rate=0, acceleration=0]
        super().__init__(np.array([0.0, 0.0]), name="straight")


class CallablePolicy(BasePolicy):
    """Adapter for simple callable policies."""

    def __init__(
        self,
        func: Any,  # Callable[[np.ndarray], np.ndarray]
        name: str = "callable",
    ):
        """Initialize callable policy adapter.

        Args:
            func: Function that takes observation and returns action
            name: Policy name
        """
        self._func = func
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, None]:
        action = self._func(observation)
        return np.asarray(action, dtype=np.float32), None


class SB3PolicyAdapter(BasePolicy):
    """Adapter for Stable-Baselines3 models."""

    def __init__(self, model: Any, name: str | None = None):
        """Initialize SB3 policy adapter.

        Args:
            model: Stable-Baselines3 model (PPO, SAC, etc.)
            name: Optional name override
        """
        self._model = model
        self._name = name or f"sb3_{type(model).__name__.lower()}"

    @property
    def name(self) -> str:
        return self._name

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, Any]:
        return self._model.predict(observation, deterministic=deterministic)

    def get_config(self) -> dict[str, Any]:
        config = {"name": self.name}

        # Try to extract model parameters
        if hasattr(self._model, "policy"):
            policy = self._model.policy
            if hasattr(policy, "net_arch"):
                config["net_arch"] = str(policy.net_arch)
        if hasattr(self._model, "learning_rate"):
            lr = self._model.learning_rate
            config["learning_rate"] = lr(1.0) if callable(lr) else lr
        if hasattr(self._model, "gamma"):
            config["gamma"] = self._model.gamma

        return config


def create_policy_adapter(policy: Any, name: str | None = None) -> BasePolicy:
    """Create appropriate policy adapter for given policy.

    Args:
        policy: Policy object (SB3 model, callable, or BasePolicy)
        name: Optional name override

    Returns:
        BasePolicy adapter wrapping the given policy
    """
    # Already a BasePolicy
    if isinstance(policy, BasePolicy):
        return policy

    # Check for SB3 model (has predict method with specific signature)
    if hasattr(policy, "predict") and hasattr(policy, "policy"):
        return SB3PolicyAdapter(policy, name)

    # Callable
    if callable(policy):
        return CallablePolicy(policy, name or "callable")

    raise TypeError(f"Cannot create policy adapter for type: {type(policy)}")


def load_sb3_policy(path: str, algorithm: str = "PPO") -> SB3PolicyAdapter:
    """Load a Stable-Baselines3 model from file.

    Args:
        path: Path to saved model file
        algorithm: Algorithm name (PPO, SAC, A2C, TD3, DQN)

    Returns:
        SB3PolicyAdapter wrapping the loaded model
    """
    try:
        if algorithm.upper() == "PPO":
            from stable_baselines3 import PPO

            model = PPO.load(path)
        elif algorithm.upper() == "SAC":
            from stable_baselines3 import SAC

            model = SAC.load(path)
        elif algorithm.upper() == "A2C":
            from stable_baselines3 import A2C

            model = A2C.load(path)
        elif algorithm.upper() == "TD3":
            from stable_baselines3 import TD3

            model = TD3.load(path)
        elif algorithm.upper() == "DQN":
            from stable_baselines3 import DQN

            model = DQN.load(path)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        return SB3PolicyAdapter(model, name=f"sb3_{algorithm.lower()}")

    except ImportError as e:
        raise ImportError(
            f"Failed to load {algorithm} model. Install stable-baselines3: "
            "pip install stable-baselines3"
        ) from e
