"""DRL Trainer supporting multiple algorithms.

Supports:
- PPO (Proximal Policy Optimization)
- A2C (Advantage Actor Critic)
- SAC (Soft Actor Critic)
- TD3 (Twin Delayed DDPG)
- DQN (Deep Q-Network) - for discrete action version
- Random (baseline)
"""

import logging
from enum import Enum
from typing import Any, Callable

import gymnasium as gym
import numpy as np

logger = logging.getLogger(__name__)


class TrainingMode(str, Enum):
    """Training mode - train or evaluate."""

    TRAIN = "train"
    EVAL = "eval"
    RANDOM = "random"


class DRLTrainer:
    """DRL trainer supporting multiple algorithms.

    Example:
        trainer = DRLTrainer(
            env=env,
            algorithm="PPO",
            total_timesteps=10000,
            mode=TrainingMode.TRAIN,
        )
        trainer.train(step_callback=callback)
    """

    SUPPORTED_ALGORITHMS = ["PPO", "A2C", "SAC", "TD3", "DQN", "Random"]

    def __init__(
        self,
        env: gym.Env,
        algorithm: str = "PPO",
        total_timesteps: int = 10000,
        mode: TrainingMode = TrainingMode.TRAIN,
        model_path: str | None = None,
        learning_rate: float = 3e-4,
        **kwargs,
    ):
        """Initialize trainer.

        Args:
            env: Gymnasium environment
            algorithm: Algorithm name (PPO, A2C, SAC, TD3, DQN, Random)
            total_timesteps: Total training timesteps
            mode: Training mode (train/eval/random)
            model_path: Path to load/save model
            learning_rate: Learning rate
            **kwargs: Algorithm-specific parameters
        """
        self.env = env
        self.algorithm = algorithm.upper()  # Normalize to uppercase
        self.total_timesteps = total_timesteps
        self.mode = mode
        self.model_path = model_path
        self.learning_rate = learning_rate
        self.kwargs = kwargs

        # Normalize algorithm name
        if self.algorithm == "RANDOM":
            self.algorithm = "Random"  # Keep original casing for Random

        if self.algorithm not in self.SUPPORTED_ALGORITHMS:
            raise ValueError(
                f"Unsupported algorithm: {algorithm}. "
                f"Supported: {self.SUPPORTED_ALGORITHMS}"
            )

        self.model = None
        self._create_model()

    def _create_model(self):
        """Create or load model."""
        if self.mode == TrainingMode.RANDOM:
            logger.info("Using random policy (no model)")
            return

        # Try to import stable-baselines3
        try:
            from stable_baselines3 import A2C, DQN, PPO, SAC, TD3
        except ImportError as e:
            raise ImportError(
                "stable-baselines3 is required for DRL training. "
                "Install with: pip install stable-baselines3"
            ) from e

        algo_map = {
            "PPO": PPO,
            "A2C": A2C,
            "SAC": SAC,
            "TD3": TD3,
            "DQN": DQN,
        }

        if self.model_path and self.mode == TrainingMode.EVAL:
            # Load existing model
            logger.info(f"Loading {self.algorithm} model from {self.model_path}")
            AlgoClass = algo_map[self.algorithm]
            self.model = AlgoClass.load(self.model_path, env=self.env)
        else:
            # Create new model
            logger.info(f"Creating new {self.algorithm} model")
            AlgoClass = algo_map[self.algorithm]

            # Default hyperparameters
            model_kwargs = {
                "learning_rate": self.learning_rate,
                "verbose": 0,
            }

            # Merge with user-provided kwargs
            model_kwargs.update(self.kwargs)

            self.model = AlgoClass("MlpPolicy", self.env, **model_kwargs)

    def train(
        self,
        step_callback: Callable[[dict], None] | None = None,
    ) -> dict[str, Any]:
        """Train the model.

        Args:
            step_callback: Callback function called after each step
                with dict containing: step, reward, action, obs, done, info

        Returns:
            Training results dict
        """
        if self.mode == TrainingMode.RANDOM:
            return self._run_random_policy(step_callback)
        elif self.mode == TrainingMode.EVAL:
            return self._run_evaluation(step_callback)
        else:
            return self._run_training(step_callback)

    def _run_training(
        self,
        step_callback: Callable[[dict], None] | None = None,
    ) -> dict[str, Any]:
        """Run training with SB3."""
        if self.model is None:
            raise ValueError("Model not initialized")

        logger.info(f"Starting {self.algorithm} training for {self.total_timesteps} steps")

        # Create custom callback for step-level updates
        if step_callback:
            from stable_baselines3.common.callbacks import BaseCallback

            class StepCallback(BaseCallback):
                def __init__(self, callback_fn):
                    super().__init__()
                    self.callback_fn = callback_fn
                    self.step_count = 0

                def _on_step(self) -> bool:
                    self.step_count += 1
                    # Get latest transition
                    obs = self.locals.get("obs_tensor")
                    action = self.locals.get("actions")
                    reward = self.locals.get("rewards")
                    done = self.locals.get("dones")

                    if obs is not None and action is not None:
                        self.callback_fn(
                            {
                                "step": self.step_count,
                                "action": action,
                                "reward": reward,
                                "done": done,
                                "obs": obs,
                            }
                        )
                    return True

            callback = StepCallback(step_callback)
        else:
            callback = None

        # Train
        self.model.learn(
            total_timesteps=self.total_timesteps,
            callback=callback,
            progress_bar=False,
        )

        # Save if path provided
        if self.model_path:
            logger.info(f"Saving model to {self.model_path}")
            self.model.save(self.model_path)

        return {"status": "completed", "total_timesteps": self.total_timesteps}

    def _run_evaluation(
        self,
        step_callback: Callable[[dict], None] | None = None,
    ) -> dict[str, Any]:
        """Run evaluation (deterministic policy)."""
        if self.mode == TrainingMode.RANDOM or self.algorithm == "Random":
            # For Random, eval mode is same as random mode
            logger.warning("Random policy doesn't have eval mode, using random actions")
            return self._run_random_policy(step_callback)

        if self.model is None:
            raise ValueError("Model not initialized")

        logger.info(f"Running evaluation with {self.algorithm} model")

        obs, info = self.env.reset()
        total_reward = 0.0
        steps = 0

        while steps < self.total_timesteps:
            # Predict action (deterministic)
            action, _states = self.model.predict(obs, deterministic=True)

            # Step environment
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            steps += 1

            # Callback
            if step_callback:
                step_callback(
                    {
                        "step": steps,
                        "action": action,
                        "reward": reward,
                        "done": terminated or truncated,
                        "obs": obs,
                        "info": info,
                    }
                )

            if terminated or truncated:
                obs, info = self.env.reset()

        return {
            "status": "completed",
            "total_reward": total_reward,
            "steps": steps,
        }

    def _run_random_policy(
        self,
        step_callback: Callable[[dict], None] | None = None,
    ) -> dict[str, Any]:
        """Run random policy (baseline)."""
        logger.info("Running random policy")

        obs, info = self.env.reset()
        total_reward = 0.0
        steps = 0

        while steps < self.total_timesteps:
            # Random action
            action = self.env.action_space.sample()

            # Step environment
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            steps += 1

            # Callback
            if step_callback:
                step_callback(
                    {
                        "step": steps,
                        "action": action,
                        "reward": reward,
                        "done": terminated or truncated,
                        "obs": obs,
                        "info": info,
                    }
                )

            if terminated or truncated:
                obs, info = self.env.reset()

        return {
            "status": "completed",
            "total_reward": total_reward,
            "steps": steps,
        }

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Predict action for given observation.

        Args:
            obs: Observation array
            deterministic: Use deterministic policy

        Returns:
            Action array
        """
        if self.mode == TrainingMode.RANDOM or self.model is None:
            return self.env.action_space.sample()

        action, _states = self.model.predict(obs, deterministic=deterministic)
        return action
