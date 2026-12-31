"""Base environment class for waterway environments.

Provides common functionality for all waterway environment variants.
"""

from abc import ABC, abstractmethod
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..core import (
    EnvConfig,
    Position,
    Route,
    ShipState,
    StateSnapshot,
    TargetShip,
    Velocity,
    get_seeding_tuple,
)
from ..vessels.dynamics import (
    DynamicsParams,
    ShipDynamicsModel,
    ShipState as DynamicsShipState,
    create_dynamics_model,
)
from ..version import API_VERSION, ENV_VERSION


class WaterwayEnvBase(gym.Env, ABC):
    """Base class for waterway environments.

    This class handles:
    - Gymnasium interface (observation_space, action_space, reset, step, render)
    - Time management and episode control
    - Seed handling and reproducibility
    - Common configuration

    Subclasses must implement:
    - _build_observation(): Construct observation from state
    - _compute_reward(): Calculate reward
    - _check_termination(): Check for episode end conditions
    - _initialize_scenario(): Set up the scenario on reset
    """

    metadata = {
        "render_modes": ["rgb_array", "human", "web_payload"],
        "render_fps": 10,
    }

    def __init__(
        self,
        config: EnvConfig | None = None,
        render_mode: str | None = None,
        **kwargs: Any,
    ):
        """Initialize base environment.

        Args:
            config: Environment configuration. If None, uses defaults.
            render_mode: Rendering mode ("rgb_array", "human", or None).
            **kwargs: Additional configuration overrides.
        """
        super().__init__()

        # Configuration - handle dict or EnvConfig
        if config is None:
            self.config = EnvConfig()
        elif isinstance(config, dict):
            # Convert dict to EnvConfig
            self.config = EnvConfig()
            self.config.update(config)
        else:
            self.config = config

        if kwargs:
            self.config.update(kwargs)

        # Validate config
        errors = self.config.validate()
        if errors:
            raise ValueError(f"Invalid config: {errors}")

        # Rendering
        self.render_mode = render_mode

        # Time management
        self.dt = self.config.simulation.dt
        self.max_episode_steps = self.config.simulation.max_episode_steps
        self._current_step = 0
        self._current_time = 0.0

        # Random state
        self._seed: int | None = None
        self._rng: np.random.Generator | None = None

        # State
        self._ego_state: ShipState | None = None
        self._targets: list[TargetShip] = []
        self._all_render_targets: list[TargetShip] = []
        self._route: Route | None = None
        self._state_snapshot: StateSnapshot | None = None

        # Episode tracking
        self._episode_count = 0
        self._total_reward = 0.0
        self._trajectory: list[tuple[float, float]] = []
        self._last_reward: float = 0.0  # For web_payload render mode
        self._last_action: np.ndarray | None = None  # Track last action for rendering

        # Initialize dynamics model
        self._dynamics_model = self._create_dynamics_model()

        # Define spaces (to be set by subclass)
        self.observation_space: spaces.Space = self._create_observation_space()
        self.action_space: spaces.Space = self._create_action_space()

    def _create_observation_space(self) -> spaces.Space:
        """Create observation space.

        Override in subclass for custom observation structure.
        """
        obs_config = self.config.observation
        top_k = obs_config.top_k_targets

        # Ego features: x, y, vx, vy, heading, speed (6)
        # Target features per target: rel_x, rel_y, rel_vx, rel_vy, cpa, tcpa, dist, valid (8)
        # Route features: progress, cross_track, heading_to_wp, dist_to_wp (4)
        # Map features: dist_to_boundary (1)

        ego_dim = 6
        target_dim = 8 * top_k
        route_dim = 4
        map_dim = 1

        total_dim = ego_dim + target_dim + route_dim + map_dim

        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(total_dim,),
            dtype=np.float32,
        )

    def _create_action_space(self) -> spaces.Space:
        """Create action space.

        Override in subclass for custom action structure.
        """
        action_config = self.config.action

        if action_config.action_type == "continuous":
            # [speed_command, heading_rate]
            return spaces.Box(
                low=np.array(
                    [
                        action_config.speed_range[0],
                        action_config.heading_rate_range[0],
                    ],
                    dtype=np.float32,
                ),
                high=np.array(
                    [
                        action_config.speed_range[1],
                        action_config.heading_rate_range[1],
                    ],
                    dtype=np.float32,
                ),
                dtype=np.float32,
            )
        else:
            # Discrete: n_speeds * n_heading_rates
            n_speeds = len(action_config.discrete_speeds)
            n_headings = len(action_config.discrete_heading_rates)
            return spaces.Discrete(n_speeds * n_headings)

    def _create_dynamics_model(self) -> ShipDynamicsModel:
        """Create dynamics model based on configuration.

        Returns:
            ShipDynamicsModel instance configured for this environment.
        """
        ego_config = self.config.ego

        # Build dynamics parameters from ego config
        params = DynamicsParams(
            max_speed=ego_config.max_speed,
            min_speed=ego_config.min_speed,
            max_rot=ego_config.max_rot,
            max_acceleration=ego_config.max_acceleration,
            max_deceleration=ego_config.max_deceleration,
            max_rot_acceleration=ego_config.max_rot_acceleration,
            tau_speed=ego_config.speed_time_constant_s,
            tau_rot=ego_config.turn_time_constant_s,
            # For Nomoto models, use turn_time_constant as T
            T=ego_config.turn_time_constant_s,
            T3=ego_config.rudder_time_constant_s,
            T_speed=ego_config.speed_time_constant_s,
        )

        return create_dynamics_model(ego_config.dynamics_model, params)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment.

        Args:
            seed: Random seed for reproducibility.
            options: Additional reset options (e.g., scenario_id).

        Returns:
            Tuple of (observation, info).
        """
        # Handle seeding
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed
        self._seed, self._rng = get_seeding_tuple(self._seed)

        # Reset time
        self._current_step = 0
        self._current_time = 0.0

        # Reset episode tracking
        self._episode_count += 1
        self._total_reward = 0.0
        self._trajectory = []
        self._last_action = None

        # Reset dynamics model if it has internal state (e.g., SecondOrderNomoto)
        if hasattr(self._dynamics_model, 'reset'):
            self._dynamics_model.reset()

        # Initialize scenario (implemented by subclass)
        self._initialize_scenario(options)

        # Build initial observation
        obs = self._build_observation()
        info = self._build_info()

        return obs, info

    def step(
        self,
        action: np.ndarray | int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one environment step.

        Args:
            action: Action to execute.

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        # Validate action
        if not self.action_space.contains(action):
            # Clip continuous actions to valid range
            if isinstance(self.action_space, spaces.Box):
                action = np.clip(action, self.action_space.low, self.action_space.high)
            else:
                raise ValueError(f"Invalid action: {action}")

        # Apply action to ego ship
        self._apply_action(action)

        # Keep historical v0 timing reproducible. In as-of mode both
        # vessels must refer to the post-action timestamp.
        aligned = getattr(self, "replay_mode", "legacy") == "asof"
        if not aligned:
            self._update_targets()
        self._current_step += 1
        self._current_time += self.dt
        if aligned:
            self._update_targets()

        # Record trajectory
        if self._ego_state:
            self._trajectory.append((self._ego_state.position.x, self._ego_state.position.y))

        # Build state snapshot for observation/reward computation
        self._update_state_snapshot()

        # Check termination
        terminated, truncated, termination_reason = self._check_termination()

        # Compute reward
        reward, reward_terms = self._compute_reward()
        self._total_reward += reward
        self._last_reward = reward  # Track for web_payload render mode

        # Build observation and info
        obs = self._build_observation()
        info = self._build_info(
            reward_terms=reward_terms,
            termination_reason=termination_reason if (terminated or truncated) else None,
        )

        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | dict | None:
        """Render the environment.

        Returns:
            - None if render_mode is None
            - numpy array (H, W, 3) if render_mode is "rgb_array"
            - dict (JSON-serializable) if render_mode is "web_payload"
        """
        if self.render_mode is None:
            return None

        if self.render_mode == "web_payload":
            return self._render_web_payload()
        elif self.render_mode == "rgb_array":
            return self._render_rgb_array()
        elif self.render_mode == "human":
            self._render_human()
            return None

        return None

    def close(self) -> None:
        """Clean up environment resources."""
        pass

    # ==========================================================================
    # Abstract methods to be implemented by subclasses
    # ==========================================================================

    @abstractmethod
    def _initialize_scenario(self, options: dict[str, Any] | None) -> None:
        """Initialize or reset the scenario.

        Must set up:
        - self._ego_state
        - self._targets
        - self._route (optional)
        """
        pass

    @abstractmethod
    def _build_observation(self) -> np.ndarray:
        """Build observation array from current state."""
        pass

    @abstractmethod
    def _compute_reward(self) -> tuple[float, dict[str, float]]:
        """Compute reward for current step.

        Returns:
            Tuple of (total_reward, reward_terms_dict).
        """
        pass

    @abstractmethod
    def _check_termination(self) -> tuple[bool, bool, str | None]:
        """Check for episode termination.

        Returns:
            Tuple of (terminated, truncated, reason).
        """
        pass

    # ==========================================================================
    # Protected methods with default implementations
    # ==========================================================================

    def _apply_action(self, action: np.ndarray | int) -> None:
        """Apply action to update ego ship state.

        Uses the configured dynamics model to advance the ship state.
        Supported models: 'kinematic', 'lag', 'nomoto', 'nomoto2'

        Default implementation handles continuous [speed, heading_rate] actions.
        """
        if self._ego_state is None:
            return

        action_config = self.config.action

        if action_config.action_type == "continuous":
            speed_cmd = float(action[0])
            heading_rate_cmd = float(action[1])
        else:
            # Decode discrete action
            n_headings = len(action_config.discrete_heading_rates)
            speed_idx = action // n_headings
            heading_idx = action % n_headings
            speed_cmd = action_config.discrete_speeds[speed_idx]
            heading_rate_cmd = action_config.discrete_heading_rates[heading_idx]

        # Store action for rendering/logging
        self._last_action = np.array([heading_rate_cmd, speed_cmd])

        # Convert core.ShipState to dynamics.ShipState
        dyn_state = DynamicsShipState(
            x=self._ego_state.position.x,
            y=self._ego_state.position.y,
            heading=self._ego_state.heading,
            speed=self._ego_state.speed,
            rot=self._ego_state.rot,
        )

        # Step dynamics model
        new_dyn_state = self._dynamics_model.step(
            state=dyn_state,
            speed_cmd=speed_cmd,
            rot_cmd=heading_rate_cmd,
            dt=self.dt,
        )

        # Compute velocity from speed and heading (for core.ShipState)
        from ..core.math import velocity_from_speed_heading
        vx, vy = velocity_from_speed_heading(new_dyn_state.speed, new_dyn_state.heading)

        # Update ego state
        self._ego_state = ShipState(
            position=Position(new_dyn_state.x, new_dyn_state.y),
            velocity=Velocity(vx, vy),
            heading=new_dyn_state.heading,
            rot=new_dyn_state.rot,
            dimensions=self._ego_state.dimensions,
        )

    def _update_targets(self) -> None:
        """Update target ship states.

        Default implementation does nothing (targets are static).
        Override for AIS playback.
        """
        pass

    def _update_state_snapshot(self) -> None:
        """Update the state snapshot for observation/reward computation."""
        from ..core import CPAInfo
        from ..core.math import compute_cpa_tcpa

        if self._ego_state is None:
            return

        # Compute CPA info for each target
        cpa_infos = []
        for target in self._targets:
            result = compute_cpa_tcpa(
                self._ego_state.position.x,
                self._ego_state.position.y,
                self._ego_state.velocity.vx,
                self._ego_state.velocity.vy,
                target.position.x,
                target.position.y,
                target.velocity.vx,
                target.velocity.vy,
            )
            cpa_info = CPAInfo(
                target_mmsi=target.mmsi,
                cpa=result.cpa,
                tcpa=result.tcpa,
                cpa_position_ego=Position(*result.own_position_at_cpa),
                cpa_position_target=Position(*result.target_position_at_cpa),
                is_dangerous=result.cpa < self.config.reward.safe_cpa_threshold,
            )
            cpa_infos.append(cpa_info)

        self._state_snapshot = StateSnapshot(
            time_s=self._current_time,
            ego=self._ego_state,
            targets=self._targets,
            cpa_infos=cpa_infos,
        )

    def _build_info(
        self,
        reward_terms: dict[str, float] | None = None,
        termination_reason: str | None = None,
    ) -> dict[str, Any]:
        """Build info dictionary."""
        info = {
            "time_s": self._current_time,
            "step": self._current_step,
            "ego_position": (
                (self._ego_state.position.x, self._ego_state.position.y)
                if self._ego_state
                else (0.0, 0.0)
            ),
            "ego_heading": self._ego_state.heading if self._ego_state else 0.0,
            "ego_speed": self._ego_state.speed if self._ego_state else 0.0,
            "n_targets": len(self._all_render_targets) if self._all_render_targets else len(self._targets),
            "terminated": False,
            "truncated": False,
            "api_version": API_VERSION,
            "env_version": ENV_VERSION,
        }

        if reward_terms:
            info["reward_terms"] = reward_terms

        if termination_reason:
            info["termination_reason"] = termination_reason

        return info

    def _render_rgb_array(self) -> np.ndarray:
        """Render environment to RGB array.

        Uses the lightweight Pillow-based renderer.
        """
        from ..render import render_rgb_array

        width = int(self.config.render.width)
        height = int(self.config.render.height)
        view_radius = float(self.config.observation.max_distance) * 0.35

        return render_rgb_array(
            self,
            width=width,
            height=height,
            view_radius_m=view_radius,
            show_trajectory=bool(self.config.render.show_trajectory),
        )

    def _render_human(self) -> None:
        """Render environment to screen.

        Default implementation does nothing.
        """
        pass

    def _render_web_payload(self) -> dict[str, Any]:
        """Render environment to web-compatible JSON payload.

        Returns:
            JSON-serializable dict with environment state.
        """
        from ..render.web_payload import create_web_payload

        # Convert trajectory to list of numpy arrays for create_web_payload
        trajectory_history = [np.array(pos) for pos in self._trajectory]

        # Get projector if available (full env has _projector)
        projector = getattr(self, "_projector", None)

        return create_web_payload(
            self,
            trajectory_history=trajectory_history,
            include_metrics=True,
            last_reward=self._last_reward,
            projector=projector,
        )
