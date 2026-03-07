"""Ship dynamics models for waterway environments.

Provides multiple fidelity levels for ship motion simulation:

- KinematicModel: Instant response (for fast training/testing)
- FirstOrderLagModel: Simple first-order lag dynamics (balanced realism)
- NomotoModel: Standard ship maneuvering model (realistic turning)
- SecondOrderNomotoModel: More accurate turning dynamics

All models share a common interface through the ShipDynamicsModel base class,
making it easy to switch between models without changing the environment code.

Model Selection Guide:
---------------------
- kinematic: Fastest, no dynamics. Good for algorithm debugging.
- lag: Simple and stable. Good for basic training.
- nomoto: Industry standard. Good for realistic ship behavior.
- nomoto2: More accurate but needs more parameters. For high-fidelity simulation.

References:
-----------
- Nomoto, K., et al. (1957). "On the steering qualities of ships."
- Fossen, T. I. (2011). "Handbook of Marine Craft Hydrodynamics and Motion Control."
- IMO MSC.137(76): "Standards for Ship Manoeuvrability"
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ShipState:
    """Current state of the ship for dynamics computation.

    Attributes:
        x: Position x (east) in meters
        y: Position y (north) in meters
        heading: Heading angle in degrees (0=North, clockwise positive)
        speed: Speed over ground in m/s
        rot: Rate of turn in deg/s (positive = turning starboard/clockwise)
        u: Surge velocity (forward) in m/s (for advanced models)
        v: Sway velocity (lateral) in m/s (for advanced models)
    """

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed: float = 0.0
    rot: float = 0.0
    u: float = 0.0  # Surge velocity (body frame)
    v: float = 0.0  # Sway velocity (body frame)


@dataclass
class DynamicsParams:
    """Parameters for ship dynamics models.

    These parameters can be derived from vessel type properties or
    specified directly for custom ship characteristics.

    Attributes:
        max_speed: Maximum speed in m/s
        min_speed: Minimum speed in m/s (usually 0)
        max_rot: Maximum rate of turn in deg/s
        max_acceleration: Maximum longitudinal acceleration in m/s²
        max_deceleration: Maximum deceleration in m/s²

        # First-order lag parameters
        tau_speed: Time constant for speed response in seconds
        tau_rot: Time constant for rotation rate response in seconds

        # Nomoto model parameters
        K: Nomoto gain (turning rate per unit rudder angle, 1/s)
        T: Nomoto time constant in seconds (first-order)
        T1: Nomoto time constant 1 for second-order model
        T2: Nomoto time constant 2 for second-order model
        T3: Nomoto time constant 3 (rudder response)

        # Speed dynamics (Nomoto-like for surge)
        K_speed: Speed gain (acceleration per unit command)
        T_speed: Speed time constant in seconds
    """

    # Basic limits
    max_speed: float = 15.0
    min_speed: float = 0.0
    max_rot: float = 10.0  # deg/s
    max_acceleration: float = 1.0  # m/s²
    max_deceleration: float = 2.0  # m/s²
    max_rot_acceleration: float = 2.0  # deg/s²

    # First-order lag time constants
    tau_speed: float = 10.0  # seconds
    tau_rot: float = 20.0  # seconds

    # Nomoto model parameters (typical values for cargo ship)
    K: float = 0.05  # 1/s, turning rate per deg rudder
    T: float = 30.0  # seconds, first-order time constant
    T1: float = 60.0  # seconds, second-order
    T2: float = 10.0  # seconds, second-order
    T3: float = 3.0  # seconds, rudder lag

    # Speed dynamics
    K_speed: float = 0.1  # acceleration per unit command
    T_speed: float = 15.0  # seconds

    @classmethod
    def from_vessel_dynamics(cls, vessel_dynamics: Any) -> "DynamicsParams":
        """Create DynamicsParams from VesselDynamics object.

        Args:
            vessel_dynamics: VesselDynamics instance from vessel_types

        Returns:
            DynamicsParams with appropriate values
        """
        return cls(
            max_speed=vessel_dynamics.max_speed,
            min_speed=vessel_dynamics.min_speed,
            max_rot=np.degrees(vessel_dynamics.max_turn_rate),  # Convert rad/s to deg/s
            max_acceleration=vessel_dynamics.max_acceleration,
            max_deceleration=vessel_dynamics.max_deceleration,
            tau_rot=vessel_dynamics.turn_time_constant,
            T=vessel_dynamics.turn_time_constant,
        )

    @classmethod
    def for_ship_type(cls, ship_type: str) -> "DynamicsParams":
        """Get typical parameters for common ship types.

        Args:
            ship_type: One of 'cargo', 'tanker', 'tug', 'barge', 'passenger', 'container'

        Returns:
            DynamicsParams with typical values for the ship type
        """
        presets = {
            "cargo": cls(
                max_speed=12.0, max_rot=5.0, tau_speed=12.0, tau_rot=25.0,
                K=0.04, T=35.0, T1=70.0, T2=12.0
            ),
            "tanker": cls(
                max_speed=10.0, max_rot=3.0, tau_speed=20.0, tau_rot=40.0,
                K=0.02, T=60.0, T1=120.0, T2=20.0
            ),
            "tug": cls(
                max_speed=14.0, max_rot=20.0, tau_speed=5.0, tau_rot=8.0,
                K=0.15, T=10.0, T1=15.0, T2=5.0
            ),
            "barge": cls(
                max_speed=6.0, max_rot=2.0, tau_speed=25.0, tau_rot=50.0,
                K=0.015, T=80.0, T1=150.0, T2=30.0
            ),
            "passenger": cls(
                max_speed=18.0, max_rot=8.0, tau_speed=8.0, tau_rot=18.0,
                K=0.08, T=25.0, T1=50.0, T2=10.0
            ),
            "container": cls(
                max_speed=14.0, max_rot=4.0, tau_speed=15.0, tau_rot=30.0,
                K=0.035, T=40.0, T1=80.0, T2=15.0
            ),
            "fishing": cls(
                max_speed=12.0, max_rot=15.0, tau_speed=6.0, tau_rot=10.0,
                K=0.12, T=12.0, T1=20.0, T2=6.0
            ),
            "default": cls(),
        }
        return presets.get(ship_type, presets["default"])


class ShipDynamicsModel(ABC):
    """Abstract base class for ship dynamics models.

    All dynamics models must implement the `step` method which advances
    the ship state by one timestep given control commands.

    The control interface uses:
    - speed_cmd: Desired speed in m/s (or throttle command)
    - rot_cmd: Desired rotation rate in deg/s (or rudder command)

    This abstraction allows the environment to switch between different
    dynamics models without changing the control interface.
    """

    def __init__(self, params: DynamicsParams | None = None):
        """Initialize dynamics model.

        Args:
            params: Dynamics parameters. If None, uses defaults.
        """
        self.params = params or DynamicsParams()

    @abstractmethod
    def step(
        self,
        state: ShipState,
        speed_cmd: float,
        rot_cmd: float,
        dt: float,
    ) -> ShipState:
        """Advance ship state by one timestep.

        Args:
            state: Current ship state
            speed_cmd: Commanded speed in m/s
            rot_cmd: Commanded rotation rate in deg/s
            dt: Timestep in seconds

        Returns:
            New ship state after applying dynamics
        """
        pass

    def _clamp_state(self, state: ShipState) -> ShipState:
        """Clamp state values to valid ranges.

        Args:
            state: Ship state to clamp

        Returns:
            Clamped ship state
        """
        return ShipState(
            x=state.x,
            y=state.y,
            heading=_wrap_angle_deg(state.heading),
            speed=np.clip(state.speed, self.params.min_speed, self.params.max_speed),
            rot=np.clip(state.rot, -self.params.max_rot, self.params.max_rot),
            u=state.u,
            v=state.v,
        )

    def _apply_speed_rate_limits(
        self,
        prev_speed: float,
        target_speed: float,
        dt: float,
    ) -> float:
        """Apply physical acceleration/deceleration limits."""
        if dt <= 0:
            return target_speed
        max_up = max(0.0, self.params.max_acceleration) * dt
        max_down = max(0.0, self.params.max_deceleration) * dt
        delta = target_speed - prev_speed
        if delta > max_up:
            delta = max_up
        elif delta < -max_down:
            delta = -max_down
        return prev_speed + delta

    def _apply_rot_rate_limits(
        self,
        prev_rot: float,
        target_rot: float,
        dt: float,
    ) -> float:
        """Apply yaw-rate change limit (rudder/ship inertia proxy)."""
        if dt <= 0:
            return target_rot
        max_delta = max(0.0, self.params.max_rot_acceleration) * dt
        delta = np.clip(target_rot - prev_rot, -max_delta, max_delta)
        return prev_rot + delta

    @property
    def name(self) -> str:
        """Return model name for logging/display."""
        return self.__class__.__name__


class KinematicModel(ShipDynamicsModel):
    """Kinematic model with instant response.

    The simplest model where speed and rotation rate instantly
    match the commanded values. No dynamics or lag.

    Use cases:
    - Algorithm debugging
    - Fast prototyping
    - Baseline comparisons
    """

    def step(
        self,
        state: ShipState,
        speed_cmd: float,
        rot_cmd: float,
        dt: float,
    ) -> ShipState:
        """Advance state with instant response to commands."""
        # Clamp commands to limits
        speed_cmd = np.clip(speed_cmd, self.params.min_speed, self.params.max_speed)
        rot_cmd = np.clip(rot_cmd, -self.params.max_rot, self.params.max_rot)

        # Instant response
        new_speed = speed_cmd
        new_rot = rot_cmd

        # Update heading
        new_heading = _wrap_angle_deg(state.heading + new_rot * dt)

        # Compute velocity from speed and heading (nautical convention)
        vx, vy = _velocity_from_speed_heading(new_speed, new_heading)

        # Update position
        new_x = state.x + vx * dt
        new_y = state.y + vy * dt

        return ShipState(
            x=new_x,
            y=new_y,
            heading=new_heading,
            speed=new_speed,
            rot=new_rot,
            u=new_speed,
            v=0.0,
        )


class FirstOrderLagModel(ShipDynamicsModel):
    """First-order lag dynamics model.

    Both speed and rotation rate follow first-order dynamics:
        dx/dt = (x_cmd - x) / tau

    This creates smooth, gradual responses to command changes,
    avoiding instantaneous jumps while remaining simple and stable.

    Use cases:
    - Basic training with realistic feel
    - When Nomoto parameters are unknown
    - Balanced realism vs. computation
    """

    def step(
        self,
        state: ShipState,
        speed_cmd: float,
        rot_cmd: float,
        dt: float,
    ) -> ShipState:
        """Advance state with first-order lag dynamics."""
        # Clamp commands to limits
        speed_cmd = np.clip(speed_cmd, self.params.min_speed, self.params.max_speed)
        rot_cmd = np.clip(rot_cmd, -self.params.max_rot, self.params.max_rot)

        # First-order lag update
        tau_v = self.params.tau_speed
        tau_r = self.params.tau_rot

        # Compute alpha factors (for stability, limit to 1.0)
        alpha_v = min(1.0, dt / tau_v) if tau_v > 0 else 1.0
        alpha_r = min(1.0, dt / tau_r) if tau_r > 0 else 1.0

        # Update speed and rotation rate
        new_speed = state.speed + alpha_v * (speed_cmd - state.speed)
        new_rot = state.rot + alpha_r * (rot_cmd - state.rot)

        # Apply physical rate limits
        new_speed = self._apply_speed_rate_limits(state.speed, new_speed, dt)
        new_rot = self._apply_rot_rate_limits(state.rot, new_rot, dt)

        # Clamp to absolute limits
        new_speed = np.clip(new_speed, self.params.min_speed, self.params.max_speed)
        new_rot = np.clip(new_rot, -self.params.max_rot, self.params.max_rot)

        # Update heading using the lagged rotation rate
        new_heading = _wrap_angle_deg(state.heading + new_rot * dt)

        # Compute velocity from speed and heading
        vx, vy = _velocity_from_speed_heading(new_speed, new_heading)

        # Update position
        new_x = state.x + vx * dt
        new_y = state.y + vy * dt

        return ShipState(
            x=new_x,
            y=new_y,
            heading=new_heading,
            speed=new_speed,
            rot=new_rot,
            u=new_speed,
            v=0.0,
        )


class NomotoModel(ShipDynamicsModel):
    """First-order Nomoto model for ship maneuvering.

    The Nomoto model is the standard mathematical model for ship
    steering dynamics, relating rudder angle to rate of turn:

        T * dr/dt + r = K * delta

    Where:
    - r: rate of turn (deg/s)
    - delta: rudder angle (or equivalent command)
    - K: gain (turning rate per unit command)
    - T: time constant (seconds)

    The model captures the essential lag in ship turning response
    while remaining computationally efficient.

    For speed, a similar first-order model is used:
        T_speed * du/dt + u = K_speed * speed_cmd

    Use cases:
    - Realistic ship behavior simulation
    - When physical fidelity matters
    - Training policies that transfer to real ships
    """

    def __init__(self, params: DynamicsParams | None = None):
        super().__init__(params)
        # Internal rudder-equivalent state for actuator lag.
        self._delta_eq: float = 0.0

    def reset(self) -> None:
        """Reset internal state."""
        self._delta_eq = 0.0

    def step(
        self,
        state: ShipState,
        speed_cmd: float,
        rot_cmd: float,
        dt: float,
    ) -> ShipState:
        """Advance state using first-order Nomoto model.

        Note: rot_cmd is interpreted as the desired turning rate, not
        rudder angle. The model computes the equivalent rudder angle
        internally: delta = r_cmd / K
        """
        # Clamp commands
        speed_cmd = np.clip(speed_cmd, self.params.min_speed, self.params.max_speed)
        rot_cmd = np.clip(rot_cmd, -self.params.max_rot, self.params.max_rot)

        K = self.params.K
        T = self.params.T
        T3 = self.params.T3
        T_speed = self.params.T_speed

        # Model rudder/actuator lag: command does not instantly reach hull.
        if T3 > 0:
            alpha_delta = min(1.0, dt / T3)
            self._delta_eq += alpha_delta * (rot_cmd - self._delta_eq)
        else:
            self._delta_eq = rot_cmd
        r_target = self._delta_eq

        # Nomoto first-order: T * dr/dt + r = K * delta = r_target
        # Discretized: r[k+1] = r[k] + dt/T * (r_target - r[k])
        if T > 0:
            alpha_r = min(1.0, dt / T)
            new_rot = state.rot + alpha_r * (r_target - state.rot)
        else:
            new_rot = r_target

        # Speed dynamics (similar first-order)
        if T_speed > 0:
            alpha_v = min(1.0, dt / T_speed)
            new_speed = state.speed + alpha_v * (speed_cmd - state.speed)
        else:
            new_speed = speed_cmd

        # Apply physical rate limits
        new_speed = self._apply_speed_rate_limits(state.speed, new_speed, dt)
        new_rot = self._apply_rot_rate_limits(state.rot, new_rot, dt)

        # Clamp to absolute limits
        new_speed = np.clip(new_speed, self.params.min_speed, self.params.max_speed)
        new_rot = np.clip(new_rot, -self.params.max_rot, self.params.max_rot)

        # Update heading
        new_heading = _wrap_angle_deg(state.heading + new_rot * dt)

        # Compute velocity
        vx, vy = _velocity_from_speed_heading(new_speed, new_heading)

        # Update position
        new_x = state.x + vx * dt
        new_y = state.y + vy * dt

        return ShipState(
            x=new_x,
            y=new_y,
            heading=new_heading,
            speed=new_speed,
            rot=new_rot,
            u=new_speed,
            v=0.0,
        )


class SecondOrderNomotoModel(ShipDynamicsModel):
    """Second-order Nomoto model for more accurate turning dynamics.

    The second-order Nomoto model provides better accuracy for
    large ships and extreme maneuvers:

        T1*T2 * d²r/dt² + (T1+T2) * dr/dt + r = K * (delta + T3 * d_delta/dt)

    This captures:
    - Overshoot in turn response
    - More realistic settling behavior
    - Rudder rate effects

    The model is discretized using state-space form for stability.

    Use cases:
    - High-fidelity simulation
    - Large vessel dynamics
    - When overshoot behavior matters
    """

    def __init__(self, params: DynamicsParams | None = None):
        super().__init__(params)
        # Internal state for second-order dynamics
        self._r_dot: float = 0.0  # Rate of change of rotation rate
        self._last_delta_eq: float = 0.0  # For computing d_delta/dt
        self._last_rot_cmd: float = 0.0  # Backward-compatible debug/test hook

    def reset(self) -> None:
        """Reset internal state."""
        self._r_dot = 0.0
        self._last_delta_eq = 0.0
        self._last_rot_cmd = 0.0

    def step(
        self,
        state: ShipState,
        speed_cmd: float,
        rot_cmd: float,
        dt: float,
    ) -> ShipState:
        """Advance state using second-order Nomoto model."""
        # Clamp commands
        speed_cmd = np.clip(speed_cmd, self.params.min_speed, self.params.max_speed)
        rot_cmd = np.clip(rot_cmd, -self.params.max_rot, self.params.max_rot)

        T1 = self.params.T1
        T2 = self.params.T2
        T3 = self.params.T3
        K = self.params.K
        T_speed = self.params.T_speed

        # Second-order Nomoto in state space form:
        # Let x1 = r, x2 = dr/dt
        # dx1/dt = x2
        # dx2/dt = (1/(T1*T2)) * [K*(delta + T3*d_delta/dt) - x1 - (T1+T2)*x2]

        r = state.rot
        r_dot = self._r_dot

        # Rudder-equivalent command lag (servo dynamics).
        self._last_rot_cmd = rot_cmd
        if T3 > 0:
            alpha_delta = min(1.0, dt / T3)
            delta_cmd = self._last_delta_eq + alpha_delta * (rot_cmd - self._last_delta_eq)
        else:
            delta_cmd = rot_cmd
        d_delta_cmd = (delta_cmd - self._last_delta_eq) / dt if dt > 0 else 0.0
        self._last_delta_eq = delta_cmd

        # Convert turn-rate command to equivalent Nomoto rudder term.
        delta_equivalent = delta_cmd / K if K > 0 else delta_cmd
        delta_dot = d_delta_cmd / K if K > 0 else d_delta_cmd

        # State space update
        if T1 * T2 > 0:
            r_ddot = (1.0 / (T1 * T2)) * (
                K * (delta_equivalent + T3 * delta_dot) - r - (T1 + T2) * r_dot
            )
        else:
            # Fallback to first-order behavior
            r_ddot = 0.0
            r_dot = (rot_cmd - r) / max(T1, 0.1)

        # Euler integration
        new_r_dot = r_dot + r_ddot * dt
        new_rot = r + new_r_dot * dt

        # Update internal state
        self._r_dot = new_r_dot

        # Speed dynamics (first-order)
        if T_speed > 0:
            alpha_v = min(1.0, dt / T_speed)
            new_speed = state.speed + alpha_v * (speed_cmd - state.speed)
        else:
            new_speed = speed_cmd

        # Apply physical rate limits
        new_speed = self._apply_speed_rate_limits(state.speed, new_speed, dt)
        new_rot = self._apply_rot_rate_limits(state.rot, new_rot, dt)

        # Clamp to absolute limits
        new_speed = np.clip(new_speed, self.params.min_speed, self.params.max_speed)
        new_rot = np.clip(new_rot, -self.params.max_rot, self.params.max_rot)

        # Update heading
        new_heading = _wrap_angle_deg(state.heading + new_rot * dt)

        # Compute velocity
        vx, vy = _velocity_from_speed_heading(new_speed, new_heading)

        # Update position
        new_x = state.x + vx * dt
        new_y = state.y + vy * dt

        return ShipState(
            x=new_x,
            y=new_y,
            heading=new_heading,
            speed=new_speed,
            rot=new_rot,
            u=new_speed,
            v=0.0,
        )


# =============================================================================
# Factory Function
# =============================================================================

def create_dynamics_model(
    model_type: str,
    params: DynamicsParams | None = None,
    **kwargs: Any,
) -> ShipDynamicsModel:
    """Create a ship dynamics model by type name.

    Args:
        model_type: One of 'kinematic', 'lag', 'nomoto', 'nomoto2'
        params: Optional DynamicsParams. If None, uses defaults.
        **kwargs: Additional parameters to override in DynamicsParams

    Returns:
        ShipDynamicsModel instance

    Raises:
        ValueError: If model_type is unknown

    Example:
        >>> model = create_dynamics_model('nomoto', T=30.0, K=0.05)
        >>> new_state = model.step(state, speed_cmd=5.0, rot_cmd=2.0, dt=0.1)
    """
    # Create or copy params
    if params is None:
        params = DynamicsParams()
    else:
        # Create a copy to avoid modifying the original
        params = DynamicsParams(**{
            k: v for k, v in params.__dict__.items()
        })

    # Apply kwargs overrides
    for key, value in kwargs.items():
        if hasattr(params, key):
            setattr(params, key, value)

    # Model registry
    models = {
        "kinematic": KinematicModel,
        "lag": FirstOrderLagModel,
        "first_order_lag": FirstOrderLagModel,
        "nomoto": NomotoModel,
        "nomoto1": NomotoModel,
        "nomoto2": SecondOrderNomotoModel,
        "second_order_nomoto": SecondOrderNomotoModel,
    }

    model_class = models.get(model_type.lower())
    if model_class is None:
        available = ", ".join(sorted(models.keys()))
        raise ValueError(
            f"Unknown dynamics model: '{model_type}'. "
            f"Available models: {available}"
        )

    return model_class(params)


def get_available_models() -> list[str]:
    """Get list of available dynamics model names.

    Returns:
        List of model type names that can be passed to create_dynamics_model
    """
    return ["kinematic", "lag", "nomoto", "nomoto2"]


# =============================================================================
# Helper Functions
# =============================================================================

def _wrap_angle_deg(angle: float) -> float:
    """Wrap angle to [0, 360) range.

    Args:
        angle: Angle in degrees

    Returns:
        Wrapped angle in [0, 360)
    """
    return angle % 360.0


def _velocity_from_speed_heading(speed: float, heading_deg: float) -> tuple[float, float]:
    """Convert speed and heading to velocity components.

    Uses nautical convention:
    - heading_deg: 0=North, 90=East, 180=South, 270=West (clockwise)
    - x: East positive
    - y: North positive

    Args:
        speed: Speed in m/s
        heading_deg: Heading in degrees (nautical convention)

    Returns:
        (vx, vy) velocity components in m/s
    """
    heading_rad = np.radians(heading_deg)
    vx = speed * np.sin(heading_rad)  # East component
    vy = speed * np.cos(heading_rad)  # North component
    return float(vx), float(vy)


# =============================================================================
# Convenience Classes for Type Hints
# =============================================================================

# Type alias for dynamics model selection
DynamicsModelType = str  # One of: "kinematic", "lag", "nomoto", "nomoto2"
