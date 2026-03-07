"""
Environment wrappers for waterway environments.

Provides standard wrappers for DRL training including:
- Normalization wrappers
- Time limit wrappers
- Frame stacking
- Action scaling
- Monitoring and logging
"""

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class NormalizeObservation(gym.ObservationWrapper):
    """
    Wrapper that normalizes observations using running statistics.

    This wrapper maintains running mean and variance of observations
    and normalizes them to approximately zero mean and unit variance.

    Useful for training with algorithms that are sensitive to observation scale.
    """

    def __init__(
        self,
        env: gym.Env,
        epsilon: float = 1e-8,
        clip: float = 10.0,
    ):
        """
        Initialize normalization wrapper.

        Args:
            env: Environment to wrap
            epsilon: Small constant for numerical stability
            clip: Clip normalized observations to [-clip, clip]
        """
        super().__init__(env)
        self.epsilon = epsilon
        self.clip = clip

        self.obs_rms = RunningMeanStd(shape=self.observation_space.shape)
        self._update_stats = True

    def observation(self, observation: np.ndarray) -> np.ndarray:
        """Normalize observation."""
        if self._update_stats:
            self.obs_rms.update(observation)

        normalized = (observation - self.obs_rms.mean) / np.sqrt(
            self.obs_rms.var + self.epsilon
        )
        return np.clip(normalized, -self.clip, self.clip).astype(np.float32)

    def set_update_stats(self, update: bool):
        """Enable/disable statistics updates (disable during evaluation)."""
        self._update_stats = update


class NormalizeReward(gym.RewardWrapper):
    """
    Wrapper that normalizes rewards using running statistics.

    Maintains a running estimate of reward variance and scales rewards
    to have approximately unit variance.
    """

    def __init__(
        self,
        env: gym.Env,
        gamma: float = 0.99,
        epsilon: float = 1e-8,
        clip: float = 10.0,
    ):
        """
        Initialize reward normalization wrapper.

        Args:
            env: Environment to wrap
            gamma: Discount factor for return normalization
            epsilon: Small constant for numerical stability
            clip: Clip normalized rewards to [-clip, clip]
        """
        super().__init__(env)
        self.gamma = gamma
        self.epsilon = epsilon
        self.clip = clip

        self.return_rms = RunningMeanStd(shape=())
        self._returns = 0.0
        self._update_stats = True

    def reward(self, reward: SupportsFloat) -> SupportsFloat:
        """Normalize reward."""
        reward = float(reward)

        if self._update_stats:
            self._returns = self._returns * self.gamma + reward
            self.return_rms.update(np.array([self._returns]))

        normalized = reward / np.sqrt(self.return_rms.var + self.epsilon)
        return np.clip(normalized, -self.clip, self.clip)

    def reset(self, **kwargs):
        """Reset environment and return accumulator."""
        self._returns = 0.0
        return self.env.reset(**kwargs)

    def set_update_stats(self, update: bool):
        """Enable/disable statistics updates (disable during evaluation)."""
        self._update_stats = update


class ClipAction(gym.ActionWrapper):
    """
    Wrapper that clips actions to the action space bounds.

    Ensures all actions are valid by clipping them to the defined
    action space boundaries.
    """

    def action(self, action: np.ndarray) -> np.ndarray:
        """Clip action to valid range."""
        return np.clip(action, self.action_space.low, self.action_space.high)


class ScaleAction(gym.ActionWrapper):
    """
    Wrapper that scales actions from [-1, 1] to action space bounds.

    Useful when using algorithms that output actions in [-1, 1] range
    (common for continuous control).
    """

    def __init__(self, env: gym.Env):
        """Initialize action scaling wrapper."""
        super().__init__(env)
        self.low = self.action_space.low
        self.high = self.action_space.high

        # Create new action space in [-1, 1]
        self.action_space = spaces.Box(
            low=-np.ones_like(self.low),
            high=np.ones_like(self.high),
            dtype=np.float32,
        )

    def action(self, action: np.ndarray) -> np.ndarray:
        """Scale action from [-1, 1] to actual range."""
        action = np.clip(action, -1.0, 1.0)
        return self.low + (action + 1.0) * 0.5 * (self.high - self.low)


class FrameStack(gym.Wrapper):
    """
    Wrapper that stacks multiple consecutive observations.

    Useful for providing temporal information to policies that
    don't have recurrent components.
    """

    def __init__(self, env: gym.Env, num_frames: int = 4):
        """
        Initialize frame stacking wrapper.

        Args:
            env: Environment to wrap
            num_frames: Number of frames to stack
        """
        super().__init__(env)
        self.num_frames = num_frames

        # Update observation space for stacked frames
        obs_shape = self.observation_space.shape
        self.observation_space = spaces.Box(
            low=np.tile(self.observation_space.low, num_frames),
            high=np.tile(self.observation_space.high, num_frames),
            dtype=np.float32,
        )

        self._frames: list[np.ndarray] = []

    def reset(self, **kwargs):
        """Reset environment and initialize frame buffer."""
        obs, info = self.env.reset(**kwargs)
        self._frames = [obs.copy() for _ in range(self.num_frames)]
        return self._get_observation(), info

    def step(self, action):
        """Step environment and update frame buffer."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._frames.pop(0)
        self._frames.append(obs.copy())
        return self._get_observation(), reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """Get stacked observation."""
        return np.concatenate(self._frames)


class TimeLimit(gym.Wrapper):
    """
    Wrapper that limits episode length.

    Truncates episodes after a maximum number of steps.
    """

    def __init__(self, env: gym.Env, max_episode_steps: int = 500):
        """
        Initialize time limit wrapper.

        Args:
            env: Environment to wrap
            max_episode_steps: Maximum steps per episode
        """
        super().__init__(env)
        self.max_episode_steps = max_episode_steps
        self._elapsed_steps = 0

    def reset(self, **kwargs):
        """Reset environment and step counter."""
        self._elapsed_steps = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        """Step environment and check time limit."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._elapsed_steps += 1

        if self._elapsed_steps >= self.max_episode_steps:
            truncated = True
            info["TimeLimit.truncated"] = True
            info.setdefault("termination_flags", {})["timeout"] = True

        return obs, reward, terminated, truncated, info


class RecordEpisodeStatistics(gym.Wrapper):
    """
    Wrapper that records episode statistics.

    Records cumulative reward, episode length, and success rate.
    Statistics are available in the info dict at episode end.
    """

    def __init__(self, env: gym.Env, buffer_length: int = 100):
        """
        Initialize statistics recording wrapper.

        Args:
            env: Environment to wrap
            buffer_length: Number of recent episodes to track
        """
        super().__init__(env)
        self.buffer_length = buffer_length

        self._episode_reward = 0.0
        self._episode_length = 0
        self._episode_count = 0

        # Circular buffers for recent episodes
        self._reward_buffer: list[float] = []
        self._length_buffer: list[int] = []
        self._success_buffer: list[bool] = []

    def reset(self, **kwargs):
        """Reset environment and episode accumulators."""
        self._episode_reward = 0.0
        self._episode_length = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        """Step environment and accumulate statistics."""
        obs, reward, terminated, truncated, info = self.env.step(action)

        self._episode_reward += float(reward)
        self._episode_length += 1

        if terminated or truncated:
            self._episode_count += 1

            # Check for success (goal reached)
            termination_flags = info.get("termination_flags", {})
            success = termination_flags.get("goal_reached", False)

            # Update buffers
            self._reward_buffer.append(self._episode_reward)
            self._length_buffer.append(self._episode_length)
            self._success_buffer.append(success)

            # Keep buffer size limited
            if len(self._reward_buffer) > self.buffer_length:
                self._reward_buffer.pop(0)
                self._length_buffer.pop(0)
                self._success_buffer.pop(0)

            # Add statistics to info
            info["episode"] = {
                "r": self._episode_reward,
                "l": self._episode_length,
                "success": success,
            }

            # Add aggregate statistics
            if len(self._reward_buffer) > 0:
                info["episode_stats"] = {
                    "mean_reward": np.mean(self._reward_buffer),
                    "mean_length": np.mean(self._length_buffer),
                    "success_rate": np.mean(self._success_buffer),
                    "episode_count": self._episode_count,
                }

        return obs, reward, terminated, truncated, info


class RunningMeanStd:
    """
    Running mean and standard deviation calculation.

    Uses Welford's online algorithm for numerical stability.
    """

    def __init__(self, shape: tuple = (), epsilon: float = 1e-4):
        """Initialize running statistics."""
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray):
        """Update statistics with new observation."""
        batch_mean = np.mean(x, axis=0) if x.ndim > len(self.mean.shape) else x
        batch_var = np.var(x, axis=0) if x.ndim > len(self.mean.shape) else 0
        batch_count = x.shape[0] if x.ndim > len(self.mean.shape) else 1

        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ):
        """Update using batch statistics."""
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count

        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count


def make_vec_env(
    env_id: str,
    n_envs: int = 4,
    seed: int | None = None,
    wrapper_class: type[gym.Wrapper] | None = None,
    wrapper_kwargs: dict[str, Any] | None = None,
    env_kwargs: dict[str, Any] | None = None,
) -> gym.vector.VectorEnv:
    """
    Create a vectorized environment.

    Args:
        env_id: Environment ID
        n_envs: Number of parallel environments
        seed: Random seed
        wrapper_class: Optional wrapper to apply
        wrapper_kwargs: Kwargs for wrapper
        env_kwargs: Kwargs for environment creation

    Returns:
        Vectorized environment
    """
    env_kwargs = env_kwargs or {}
    wrapper_kwargs = wrapper_kwargs or {}

    def make_env(env_seed: int):
        def _init():
            env = gym.make(env_id, **env_kwargs)
            if wrapper_class is not None:
                env = wrapper_class(env, **wrapper_kwargs)
            env.reset(seed=env_seed)
            return env
        return _init

    seeds = [seed + i if seed is not None else None for i in range(n_envs)]
    envs = [make_env(s) for s in seeds]

    return gym.vector.SyncVectorEnv(envs)


def make_training_env(
    env_id: str = "waterway-v0",
    n_envs: int = 1,
    seed: int | None = None,
    normalize_obs: bool = True,
    normalize_reward: bool = True,
    max_episode_steps: int = 2000,
    record_stats: bool = True,
    use_normalized_obs: bool = True,
) -> gym.Env | gym.vector.VectorEnv:
    """
    Create a training-ready environment with standard wrappers.

    Args:
        env_id: Environment ID
        n_envs: Number of parallel environments (1 for single env)
        seed: Random seed
        normalize_obs: Whether to normalize observations
        normalize_reward: Whether to normalize rewards
        max_episode_steps: Maximum steps per episode
        record_stats: Whether to record episode statistics
        use_normalized_obs: Use env's built-in normalized obs (preferred)

    Returns:
        Wrapped environment ready for training
    """
    env_kwargs = {}
    if use_normalized_obs:
        env_kwargs["use_normalized_obs"] = True

    if n_envs > 1:
        # Vectorized environment
        env = make_vec_env(
            env_id,
            n_envs=n_envs,
            seed=seed,
            env_kwargs=env_kwargs,
        )
    else:
        # Single environment with wrappers
        env = gym.make(env_id, **env_kwargs)

        if seed is not None:
            env.reset(seed=seed)

        # Apply wrappers in order
        env = TimeLimit(env, max_episode_steps=max_episode_steps)

        if normalize_obs and not use_normalized_obs:
            env = NormalizeObservation(env)

        if normalize_reward:
            env = NormalizeReward(env)

        if record_stats:
            env = RecordEpisodeStatistics(env)

    return env
