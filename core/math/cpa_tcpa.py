"""CPA/TCPA (Closest Point of Approach) calculations.

Provides stable computation of CPA and TCPA for collision avoidance,
handling edge cases like parallel courses, low speeds, and already-passed situations.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class CPAResult:
    """Result of CPA/TCPA calculation."""

    cpa: float  # Closest Point of Approach distance (meters)
    tcpa: float  # Time to CPA (seconds), negative if passed
    own_position_at_cpa: tuple[float, float]  # (x, y) at CPA
    target_position_at_cpa: tuple[float, float]  # (x, y) at CPA
    is_converging: bool  # True if vessels are getting closer


# Constants
LOW_SPEED_THRESHOLD = 0.1  # m/s - below this, consider stationary
PARALLEL_THRESHOLD = 1e-6  # Threshold for detecting parallel courses


def compute_cpa_tcpa(
    own_x: float,
    own_y: float,
    own_vx: float,
    own_vy: float,
    target_x: float,
    target_y: float,
    target_vx: float,
    target_vy: float,
    max_tcpa: float = 1800.0,
) -> CPAResult:
    """Compute CPA and TCPA between two vessels.

    Uses linear projection assuming constant velocities.
    Handles edge cases:
    - Parallel/near-parallel courses
    - Low/zero relative velocity
    - Already passed CPA (negative TCPA)

    Args:
        own_x, own_y: Own vessel position (meters).
        own_vx, own_vy: Own vessel velocity (m/s).
        target_x, target_y: Target vessel position (meters).
        target_vx, target_vy: Target vessel velocity (m/s).
        max_tcpa: Maximum TCPA to return (seconds).

    Returns:
        CPAResult with CPA, TCPA, positions at CPA, and convergence status.
    """
    # Relative position (target from own)
    dx = target_x - own_x
    dy = target_y - own_y

    # Relative velocity (target relative to own)
    dvx = target_vx - own_vx
    dvy = target_vy - own_vy

    # Current distance
    current_distance = np.sqrt(dx * dx + dy * dy)

    # Relative speed squared
    dv_squared = dvx * dvx + dvy * dvy

    # Check for very low relative velocity (parallel or same speed)
    if dv_squared < PARALLEL_THRESHOLD:
        # No relative motion - CPA is current distance, TCPA undefined
        # Use max_tcpa to indicate "far in the future" or "never"
        return CPAResult(
            cpa=current_distance,
            tcpa=max_tcpa,
            own_position_at_cpa=(own_x, own_y),
            target_position_at_cpa=(target_x, target_y),
            is_converging=False,
        )

    # TCPA: time when distance is minimized
    # d(t) = sqrt((dx + dvx*t)^2 + (dy + dvy*t)^2)
    # Minimize d^2(t) = (dx + dvx*t)^2 + (dy + dvy*t)^2
    # d/dt [d^2] = 2*(dx + dvx*t)*dvx + 2*(dy + dvy*t)*dvy = 0
    # => dx*dvx + dy*dvy + (dvx^2 + dvy^2)*t = 0
    # => t = -(dx*dvx + dy*dvy) / (dvx^2 + dvy^2)
    tcpa = -(dx * dvx + dy * dvy) / dv_squared

    # Check if vessels are converging
    # Convergence occurs when range rate is negative (getting closer)
    range_rate = (dx * dvx + dy * dvy) / current_distance if current_distance > 0 else 0.0
    is_converging = range_rate < 0

    # Clamp TCPA to reasonable range
    tcpa_clamped = np.clip(tcpa, -max_tcpa, max_tcpa)

    # Compute positions at CPA
    own_cpa_x = own_x + own_vx * tcpa_clamped
    own_cpa_y = own_y + own_vy * tcpa_clamped
    target_cpa_x = target_x + target_vx * tcpa_clamped
    target_cpa_y = target_y + target_vy * tcpa_clamped

    # Compute CPA distance
    cpa_dx = target_cpa_x - own_cpa_x
    cpa_dy = target_cpa_y - own_cpa_y
    cpa = np.sqrt(cpa_dx * cpa_dx + cpa_dy * cpa_dy)

    return CPAResult(
        cpa=float(cpa),
        tcpa=float(tcpa),
        own_position_at_cpa=(float(own_cpa_x), float(own_cpa_y)),
        target_position_at_cpa=(float(target_cpa_x), float(target_cpa_y)),
        is_converging=is_converging,
    )


def compute_cpa_tcpa_batch(
    own_x: float,
    own_y: float,
    own_vx: float,
    own_vy: float,
    targets_x: np.ndarray,
    targets_y: np.ndarray,
    targets_vx: np.ndarray,
    targets_vy: np.ndarray,
    max_tcpa: float = 1800.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute CPA and TCPA for multiple targets at once.

    Args:
        own_x, own_y: Own vessel position (meters).
        own_vx, own_vy: Own vessel velocity (m/s).
        targets_*: Arrays of target positions and velocities.
        max_tcpa: Maximum TCPA to return (seconds).

    Returns:
        Tuple of (cpa_array, tcpa_array, is_converging_array).
    """
    n_targets = len(targets_x)
    cpa = np.zeros(n_targets)
    tcpa = np.zeros(n_targets)
    is_converging = np.zeros(n_targets, dtype=bool)

    # Relative positions and velocities
    dx = targets_x - own_x
    dy = targets_y - own_y
    dvx = targets_vx - own_vx
    dvy = targets_vy - own_vy

    # Current distances
    current_distances = np.sqrt(dx * dx + dy * dy)

    # Relative speed squared
    dv_squared = dvx * dvx + dvy * dvy

    # Find indices with significant relative velocity
    moving_mask = dv_squared >= PARALLEL_THRESHOLD

    # For stationary relative targets
    cpa[~moving_mask] = current_distances[~moving_mask]
    tcpa[~moving_mask] = max_tcpa
    is_converging[~moving_mask] = False

    # For moving targets
    if np.any(moving_mask):
        dx_m = dx[moving_mask]
        dy_m = dy[moving_mask]
        dvx_m = dvx[moving_mask]
        dvy_m = dvy[moving_mask]
        dv_sq_m = dv_squared[moving_mask]
        dist_m = current_distances[moving_mask]

        # Compute TCPA
        tcpa_m = -(dx_m * dvx_m + dy_m * dvy_m) / dv_sq_m

        # Range rate (for convergence check)
        range_rate = np.where(dist_m > 0, (dx_m * dvx_m + dy_m * dvy_m) / dist_m, 0.0)
        is_converging[moving_mask] = range_rate < 0

        # Clamp TCPA
        tcpa_clamped = np.clip(tcpa_m, -max_tcpa, max_tcpa)
        tcpa[moving_mask] = tcpa_m

        # Positions at CPA
        own_cpa_x = own_x + own_vx * tcpa_clamped
        own_cpa_y = own_y + own_vy * tcpa_clamped
        target_cpa_x = targets_x[moving_mask] + targets_vx[moving_mask] * tcpa_clamped
        target_cpa_y = targets_y[moving_mask] + targets_vy[moving_mask] * tcpa_clamped

        # CPA distance
        cpa_dx = target_cpa_x - own_cpa_x
        cpa_dy = target_cpa_y - own_cpa_y
        cpa[moving_mask] = np.sqrt(cpa_dx * cpa_dx + cpa_dy * cpa_dy)

    return cpa, tcpa, is_converging


def is_collision_course(
    cpa: float,
    tcpa: float,
    safe_distance: float = 200.0,
    tcpa_horizon: float = 900.0,
) -> bool:
    """Determine if vessels are on a collision course.

    Args:
        cpa: Closest point of approach distance (meters).
        tcpa: Time to CPA (seconds).
        safe_distance: Minimum safe distance (meters).
        tcpa_horizon: Maximum time horizon to consider (seconds).

    Returns:
        True if collision course (CPA < safe_distance and TCPA in future within horizon).
    """
    return cpa < safe_distance and 0.0 < tcpa < tcpa_horizon


def collision_risk_score(
    cpa: float,
    tcpa: float,
    safe_distance: float = 200.0,
    collision_distance: float = 50.0,
    tcpa_horizon: float = 900.0,
) -> float:
    """Compute a collision risk score in [0, 1].

    Score is 0 if safe, 1 if collision imminent.
    Uses a combined measure of CPA proximity and TCPA urgency.

    Args:
        cpa: Closest point of approach distance (meters).
        tcpa: Time to CPA (seconds).
        safe_distance: Distance below which risk starts (meters).
        collision_distance: Distance at which collision occurs (meters).
        tcpa_horizon: Time horizon for concern (seconds).

    Returns:
        Risk score in [0, 1].
    """
    # If already passed or TCPA is negative, no immediate risk
    if tcpa <= 0 or tcpa > tcpa_horizon:
        return 0.0

    # CPA risk: 0 at safe_distance, 1 at collision_distance
    cpa_risk = 1.0 - np.clip(
        (cpa - collision_distance) / (safe_distance - collision_distance), 0.0, 1.0
    )

    # TCPA urgency: higher as TCPA approaches 0
    tcpa_urgency = 1.0 - np.clip(tcpa / tcpa_horizon, 0.0, 1.0)

    # Combined risk (multiplicative - both CPA and TCPA must be concerning)
    return float(cpa_risk * tcpa_urgency)


def compute_dcpa_dtcpa(
    own_x: float,
    own_y: float,
    own_vx: float,
    own_vy: float,
    own_ax: float,
    own_ay: float,
    target_x: float,
    target_y: float,
    target_vx: float,
    target_vy: float,
) -> tuple[float, float]:
    """Compute rate of change of CPA and TCPA.

    Useful for reward shaping - reward actions that decrease CPA risk.

    Args:
        own_*: Own vessel state (position, velocity, acceleration).
        target_*: Target vessel state (position, velocity).

    Returns:
        Tuple of (dCPA/dt, dTCPA/dt) in (m/s, dimensionless).
    """
    # Current CPA/TCPA
    result = compute_cpa_tcpa(
        own_x, own_y, own_vx, own_vy, target_x, target_y, target_vx, target_vy
    )

    # Small time step for numerical differentiation
    dt = 0.1

    # Projected state after dt
    new_own_x = own_x + own_vx * dt + 0.5 * own_ax * dt * dt
    new_own_y = own_y + own_vy * dt + 0.5 * own_ay * dt * dt
    new_own_vx = own_vx + own_ax * dt
    new_own_vy = own_vy + own_ay * dt

    new_target_x = target_x + target_vx * dt
    new_target_y = target_y + target_vy * dt

    # New CPA/TCPA
    new_result = compute_cpa_tcpa(
        new_own_x,
        new_own_y,
        new_own_vx,
        new_own_vy,
        new_target_x,
        new_target_y,
        target_vx,
        target_vy,
    )

    dcpa_dt = (new_result.cpa - result.cpa) / dt
    dtcpa_dt = (new_result.tcpa - result.tcpa) / dt

    return float(dcpa_dt), float(dtcpa_dt)
