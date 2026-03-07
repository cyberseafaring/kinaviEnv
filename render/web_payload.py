"""
Web payload renderer for waterway environments.

Returns JSON-serializable dict for web visualization/API consumption.
This render mode is useful for:
- Web-based visualization frontends
- Real-time monitoring dashboards
- Integration with external tools
- Recording/replay systems
"""

import time
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np

from waterway_env.core.math.angles import (
    heading_to_math_angle,
    math_angle_to_heading,
    unit_vector_to_heading,
)
from waterway_env.core.math.kinematics import velocity_from_speed_heading

if TYPE_CHECKING:
    import gymnasium as gym

    from waterway_env.core.math.projection import Projector


class VesselShapePayload(TypedDict):
    """Vessel shape rendering parameters."""

    points: list[list[float]]  # SVG polygon points
    length_ratio: float
    fill_color: str
    stroke_color: str
    stroke_width: float


class EgoShipPayload(TypedDict):
    """Ego ship state payload."""

    position: list[float]  # [x, y] in meters (local plane)
    wgs84: list[float]  # [lon, lat] in degrees (WGS84)
    heading_deg_nautical: float  # degrees (0=North, clockwise) - PRIMARY
    heading_rad_math: float  # radians (0=East, CCW) - for math operations
    heading: float  # DEPRECATED: radians (math convention)
    heading_deg: float  # DEPRECATED: degrees (math convention)
    speed: float  # m/s
    velocity: list[float]  # [vx, vy] in m/s, derived from heading_deg_nautical
    vessel_type: str  # vessel type ID
    shape: VesselShapePayload  # rendering shape


class TargetShipPayload(TypedDict):
    """Target ship state payload."""

    id: int
    position: list[float]  # [x, y] in meters (local plane)
    wgs84: list[float]  # [lon, lat] in degrees (WGS84)
    velocity: list[float]
    relative_position: list[float]
    relative_velocity: list[float]
    distance: float
    bearing: float  # degrees relative to ego (0=ahead, positive=starboard)
    heading_deg_nautical: float  # degrees (0=North, clockwise) - PRIMARY
    heading_deg: float  # DEPRECATED: for backward compatibility
    vessel_type: str  # vessel type ID
    shape: VesselShapePayload  # rendering shape


class BoundaryPayload(TypedDict):
    """Boundary information payload."""

    type: str  # "channel", "polygon"
    width: float | None
    length: float | None
    vertices: list[list[float]] | None  # local coordinates
    wgs84_vertices: list[list[float]] | None  # [lon, lat] pairs in WGS84


class MetricsPayload(TypedDict):
    """Environment metrics payload."""

    step_count: int
    distance_to_goal: float
    min_boundary_distance: float
    min_target_distance: float | None
    reward: float | None


class ProjectionPayload(TypedDict):
    """Projection information for coordinate conversion."""

    origin_lon: float  # degrees
    origin_lat: float  # degrees
    epsg_code: int


class WebPayload(TypedDict):
    """Complete web payload structure."""

    timestamp: float
    step: int
    ego: EgoShipPayload
    goal: dict[str, Any]
    targets: list[TargetShipPayload]
    targets_diff: dict[str, Any] | None  # Incremental target updates
    boundary: BoundaryPayload
    trajectory: list[list[float]]
    metrics: MetricsPayload
    env_info: dict[str, str]
    vessel_types: dict[str, Any]  # Available vessel types for reference
    route: dict[str, Any]  # Optional route info with wgs84_waypoints
    projection: ProjectionPayload | None  # Projection info for WGS84 conversion


# Module-level state for incremental diff computation
_last_targets_state: dict[int, dict[str, Any]] = {}


def _compute_targets_diff(
    current_targets: list[TargetShipPayload],
    threshold_position: float = 0.5,  # meters
    threshold_heading: float = 1.0,  # degrees
) -> dict[str, Any]:
    """Compute incremental diff between current and previous targets.

    Returns:
        Dict with keys:
        - added: list of new target payloads
        - updated: list of targets with significant changes
        - removed: list of removed target IDs
        - unchanged_count: number of targets without significant changes
    """
    global _last_targets_state

    current_by_id = {t["id"]: t for t in current_targets}
    current_ids = set(current_by_id.keys())
    previous_ids = set(_last_targets_state.keys())

    added_ids = current_ids - previous_ids
    removed_ids = previous_ids - current_ids
    common_ids = current_ids & previous_ids

    added = [current_by_id[tid] for tid in added_ids]
    removed = list(removed_ids)
    updated = []
    unchanged_count = 0

    for tid in common_ids:
        current = current_by_id[tid]
        previous = _last_targets_state[tid]

        # Check if significant change
        pos_diff = (
            (current["position"][0] - previous["position"][0]) ** 2 +
            (current["position"][1] - previous["position"][1]) ** 2
        ) ** 0.5

        heading_diff = abs(current["heading_deg_nautical"] - previous["heading_deg_nautical"])
        if heading_diff > 180:
            heading_diff = 360 - heading_diff

        if pos_diff > threshold_position or heading_diff > threshold_heading:
            updated.append(current)
        else:
            unchanged_count += 1

    # Update state for next call
    _last_targets_state = {t["id"]: t.copy() for t in current_targets}

    return {
        "added": added,
        "updated": updated,
        "removed": removed,
        "unchanged_count": unchanged_count,
    }


def reset_targets_diff_state():
    """Reset the targets diff state (call on env reset)."""
    global _last_targets_state
    _last_targets_state = {}


def create_web_payload(
    env: "gym.Env",
    trajectory_history: list[np.ndarray] | None = None,
    include_metrics: bool = True,
    last_reward: float | None = None,
    projector: "Projector | None" = None,
) -> dict[str, Any]:
    """
    Create JSON-serializable payload from environment state.

    This function extracts the current state from a waterway environment
    and formats it as a JSON-serializable dictionary suitable for web
    visualization or API consumption.

    Args:
        env: Waterway environment instance
        trajectory_history: Optional list of past ego positions
        include_metrics: Whether to include computed metrics
        last_reward: Optional last reward value

    Returns:
        JSON-serializable dict with environment state

    Example:
        >>> import gymnasium as gym
        >>> env = gym.make("waterway-v0", render_mode="web_payload")
        >>> env.reset()
        >>> payload = create_web_payload(env)
        >>> import json
        >>> json.dumps(payload)  # Works without errors
    """
    # Get unwrapped environment
    unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env

    # Import vessel types
    from waterway_env.core.vessel_types import get_vessel_type

    # Get ego vessel type (from env or default to "ego")
    ego_vessel_type_id = getattr(unwrapped, "_ego_vessel_type", "ego")
    ego_vessel_type = get_vessel_type(ego_vessel_type_id)

    # Extract ego state - support both toy and full environments
    ego_pos = _get_ego_position(unwrapped)
    ego_heading_nautical = _get_ego_heading_nautical(unwrapped)  # degrees, 0=North, CW
    ego_speed = _get_ego_speed(unwrapped)

    # Compute velocity using correct nautical convention
    vx, vy = velocity_from_speed_heading(ego_speed, ego_heading_nautical)

    # Convert to math angle for backward compatibility
    ego_heading_math_deg = heading_to_math_angle(ego_heading_nautical)
    ego_heading_math_rad = float(np.radians(ego_heading_math_deg))

    # WGS84 coordinates for ego
    ego_wgs84: list[float] = [0.0, 0.0]
    if projector is not None:
        lon, lat = projector.to_wgs84(ego_pos[0], ego_pos[1])
        ego_wgs84 = [float(lon), float(lat)]

    ego_payload: EgoShipPayload = {
        "position": ego_pos,
        "wgs84": ego_wgs84,
        "heading_deg_nautical": float(ego_heading_nautical),  # PRIMARY
        "heading_rad_math": ego_heading_math_rad,
        "heading": ego_heading_math_rad,  # DEPRECATED
        "heading_deg": float(ego_heading_math_deg),  # DEPRECATED
        "speed": float(ego_speed),
        "velocity": [float(vx), float(vy)],
        "vessel_type": ego_vessel_type_id,
        "shape": ego_vessel_type.shape.to_dict(),
    }

    # Goal state
    goal_pos = _get_goal_position(unwrapped)
    goal_rel = [goal_pos[0] - ego_pos[0], goal_pos[1] - ego_pos[1]]
    goal_dist = float(np.linalg.norm(goal_rel))

    goal_payload = {
        "position": goal_pos,
        "relative_position": goal_rel,
        "distance": goal_dist,
        "radius": float(getattr(unwrapped, "goal_radius", 50.0)),
    }

    # Route waypoints (optional)
    route_payload: dict[str, Any] = {"waypoints": [], "wgs84_waypoints": []}
    if hasattr(unwrapped, "_route") and unwrapped._route is not None:
        try:
            local_waypoints = [
                [float(wp.position.x), float(wp.position.y)]
                for wp in unwrapped._route.waypoints
            ]
            route_payload["waypoints"] = local_waypoints

            # Convert to WGS84 if projector available
            if projector is not None:
                wgs84_waypoints = []
                for wp in unwrapped._route.waypoints:
                    lon, lat = projector.to_wgs84(wp.position.x, wp.position.y)
                    wgs84_waypoints.append([float(lon), float(lat)])
                route_payload["wgs84_waypoints"] = wgs84_waypoints
        except Exception:
            route_payload = {"waypoints": [], "wgs84_waypoints": []}

    # Target ships
    targets_payload: list[TargetShipPayload] = []
    min_target_dist: float | None = None

    targets = _get_targets(unwrapped)
    if targets:
        ego_vel = np.array([vx, vy])
        ego_np = np.array(ego_pos)

        for i, target in enumerate(targets):
            t_pos = np.array(target["pos"])
            t_vel = np.array(target["vel"])
            rel_pos = t_pos - ego_np
            rel_vel = t_vel - ego_vel
            distance = float(np.linalg.norm(rel_pos))

            # Absolute bearing to target (nautical: 0=North, CW)
            absolute_bearing = np.degrees(np.arctan2(rel_pos[0], rel_pos[1]))
            # Relative bearing from ego heading (0=ahead, positive=starboard)
            relative_bearing = float((absolute_bearing - ego_heading_nautical + 180) % 360 - 180)

            # Calculate target heading from velocity (nautical convention)
            t_speed = np.linalg.norm(t_vel)
            if t_speed > 0.1:
                t_heading_nautical = unit_vector_to_heading(t_vel[0], t_vel[1])
            else:
                t_heading_nautical = 0.0  # Stationary, default heading

            # WGS84 coordinates for target
            t_wgs84: list[float] = [0.0, 0.0]
            if projector is not None:
                t_lon, t_lat = projector.to_wgs84(t_pos[0], t_pos[1])
                t_wgs84 = [float(t_lon), float(t_lat)]

            # Get target vessel type
            target_type_id = target.get("vessel_type", "cargo")
            target_vessel_type = get_vessel_type(target_type_id)

            targets_payload.append(
                {
                    "id": i,
                    "position": [float(x) for x in t_pos.tolist()],
                    "wgs84": t_wgs84,
                    "velocity": [float(x) for x in t_vel.tolist()],
                    "relative_position": [float(x) for x in rel_pos.tolist()],
                    "relative_velocity": [float(x) for x in rel_vel.tolist()],
                    "distance": distance,
                    "bearing": relative_bearing,
                    "heading_deg_nautical": t_heading_nautical,  # PRIMARY
                    "heading_deg": t_heading_nautical,  # for backward compat
                    "vessel_type": target_type_id,
                    "shape": target_vessel_type.shape.to_dict(),
                }
            )

            if min_target_dist is None or distance < min_target_dist:
                min_target_dist = distance

    # Boundary
    boundary_payload = _get_boundary_payload(unwrapped, ego_pos, projector)

    # Trajectory
    trajectory: list[list[float]] = []
    if trajectory_history:
        # Limit to last 100 positions for performance
        for pos in trajectory_history[-100:]:
            if hasattr(pos, "tolist"):
                trajectory.append(pos.tolist())
            else:
                trajectory.append(list(pos))

    # Metrics
    min_boundary_dist = _compute_min_boundary_distance(unwrapped, ego_pos)

    # Get step count - toy uses _step_count, base uses _current_step
    step_count = int(
        getattr(unwrapped, "_step_count", 0)
        or getattr(unwrapped, "_current_step", 0)
    )

    metrics_payload: MetricsPayload = {
        "step_count": step_count,
        "distance_to_goal": goal_dist,
        "min_boundary_distance": float(min_boundary_dist),
        "min_target_distance": min_target_dist,
        "reward": float(last_reward) if last_reward is not None else None,
    }

    # Environment info
    try:
        from waterway_env.version import api_version, env_version
    except ImportError:
        env_version = "unknown"
        api_version = "unknown"

    env_id = "unknown"
    if hasattr(env, "spec") and env.spec is not None:
        env_id = getattr(env.spec, "id", "unknown")

    env_info = {
        "env_version": env_version,
        "api_version": api_version,
        "env_id": env_id,
        "area_id": str(getattr(unwrapped, "area_id", "")),
    }

    # Get all vessel types for reference
    from waterway_env.core.vessel_types import get_all_vessel_types

    vessel_types_dict = {
        vt_id: vt.to_dict() for vt_id, vt in get_all_vessel_types().items()
    }

    # Extract scenario info
    scenario_info = None
    if hasattr(unwrapped, "_scenario") and unwrapped._scenario is not None:
        scenario = unwrapped._scenario
        scenario_info = {
            "id": scenario.id,
            "name": scenario.name,
            "name_cn": scenario.name_cn,
            "encounter_type": scenario.encounter_type.value,
            "difficulty": scenario.difficulty,
        }
    else:
        scenario_info = {
            "id": None,
            "name": "Random",
            "name_cn": "随机",
            "encounter_type": None,
            "difficulty": "medium",
        }

    # Extract last action info
    action_info = None
    if hasattr(unwrapped, "_last_action") and unwrapped._last_action is not None:
        action = unwrapped._last_action
        action_info = {
            "heading_rate": float(action[0]),
            "acceleration": float(action[1]),
            "heading_rate_deg_s": float(np.degrees(action[0])),
            "rudder_command": _action_to_rudder_command(action[0]),
            "engine_command": _action_to_engine_command(action[1]),
        }
    else:
        action_info = {
            "heading_rate": 0.0,
            "acceleration": 0.0,
            "heading_rate_deg_s": 0.0,
            "rudder_command": "Midships",
            "engine_command": "Steady",
        }

    # Obstacles
    obstacles_payload = []
    if hasattr(unwrapped, "_obstacles") and unwrapped._obstacles:
        for i, obs in enumerate(unwrapped._obstacles):
            pos = obs["pos"]
            obstacles_payload.append({
                "id": i,
                "position": [float(x) for x in (pos.tolist() if hasattr(pos, "tolist") else pos)],
                "radius": float(obs.get("radius", 15)),
                "type": obs.get("type", "buoy"),
            })

    # Projection information
    projection_payload: ProjectionPayload | None = None
    if projector is not None:
        projection_payload = {
            "origin_lon": float(projector.origin_lon),
            "origin_lat": float(projector.origin_lat),
            "epsg_code": int(projector.epsg_code),
        }

    # Compute incremental targets diff
    targets_diff = _compute_targets_diff(targets_payload)

    payload: WebPayload = {
        "timestamp": time.time(),
        "step": step_count,
        "ego": ego_payload,
        "goal": goal_payload,
        "targets": targets_payload,
        "targets_diff": targets_diff,
        "obstacles": obstacles_payload,
        "boundary": boundary_payload,
        "trajectory": trajectory,
        "metrics": metrics_payload,
        "env_info": env_info,
        "vessel_types": vessel_types_dict,
        "route": route_payload,
        "scenario": scenario_info,
        "action": action_info,
        "projection": projection_payload,
    }

    return payload


def _action_to_rudder_command(heading_rate: float) -> str:
    """Convert heading rate to nautical rudder command."""
    deg_s = np.degrees(heading_rate)
    if abs(deg_s) < 0.5:
        return "Midships"
    elif deg_s > 4:
        return "Hard Port"
    elif deg_s > 2:
        return "Port 20"
    elif deg_s > 1:
        return "Port 10"
    elif deg_s > 0:
        return "Port 5"
    elif deg_s < -4:
        return "Hard Starboard"
    elif deg_s < -2:
        return "Starboard 20"
    elif deg_s < -1:
        return "Starboard 10"
    else:
        return "Starboard 5"


def _action_to_engine_command(acceleration: float) -> str:
    """Convert acceleration to engine command."""
    if acceleration > 0.7:
        return "Full Ahead"
    elif acceleration > 0.3:
        return "Half Ahead"
    elif acceleration > 0.1:
        return "Slow Ahead"
    elif acceleration > -0.1:
        return "Steady"
    elif acceleration > -0.3:
        return "Slow Astern"
    elif acceleration > -0.7:
        return "Half Astern"
    else:
        return "Full Astern"


def _get_ego_position(env: Any) -> list[float]:
    """Extract ego position from environment."""
    if hasattr(env, "_ego_pos"):
        # Legacy minimal env attribute (kept for compatibility)
        pos = env._ego_pos
        if hasattr(pos, "tolist"):
            return [float(x) for x in pos.tolist()]
        return [float(x) for x in pos]
    elif hasattr(env, "_ego_state") and env._ego_state is not None:
        # Full environment
        return [float(env._ego_state.position.x), float(env._ego_state.position.y)]
    return [0.0, 0.0]


def _get_ego_heading(env: Any) -> float:
    """Extract ego heading from environment (deprecated, use _get_ego_heading_nautical)."""
    if hasattr(env, "_ego_heading"):
        return float(env._ego_heading)
    elif hasattr(env, "_ego_state") and env._ego_state is not None:
        # Full environment stores heading in degrees, convert to radians
        return float(np.radians(env._ego_state.heading))
    return 0.0


def _get_ego_heading_nautical(env: Any) -> float:
    """Extract ego heading in nautical convention (0=North, clockwise, degrees).

    This is the primary heading extraction function that returns the heading
    in the correct nautical convention used throughout the project.

    Args:
        env: Unwrapped environment instance.

    Returns:
        Heading in degrees (0=North, clockwise positive).
    """
    if hasattr(env, "_ego_state") and env._ego_state is not None:
        # Full environment stores heading in nautical degrees directly
        return float(env._ego_state.heading)
    elif hasattr(env, "_ego_heading"):
        # Legacy env stores heading as math radians, convert to nautical degrees
        math_rad = env._ego_heading
        math_deg = np.degrees(math_rad)
        return float(math_angle_to_heading(math_deg))
    return 0.0


def _get_ego_speed(env: Any) -> float:
    """Extract ego speed from environment."""
    if hasattr(env, "_ego_speed"):
        return float(env._ego_speed)
    elif hasattr(env, "_ego_state") and env._ego_state is not None:
        return float(env._ego_state.speed)
    return 0.0


def _get_goal_position(env: Any) -> list[float]:
    """Extract goal position from environment."""
    if hasattr(env, "_goal_pos"):
        # Legacy minimal env attribute (kept for compatibility)
        pos = env._goal_pos
        if hasattr(pos, "tolist"):
            return [float(x) for x in pos.tolist()]
        return [float(x) for x in pos]
    elif hasattr(env, "_route") and env._route is not None:
        # Full environment - use last waypoint
        waypoints = env._route.waypoints
        if waypoints:
            last_wp = waypoints[-1]
            return [float(last_wp.position.x), float(last_wp.position.y)]
    return [0.0, 0.0]


def _get_targets(env: Any) -> list[dict[str, Any]]:
    """Extract target ships from environment.

    Uses _all_render_targets (no top-k limit) if available,
    otherwise falls back to _targets (top-k limited).
    """
    targets = []

    if hasattr(env, "_target_states"):
        # Legacy minimal env format (kept for compatibility)
        for t in env._target_states:
            pos = t["pos"]
            vel = t["vel"]
            # Convert to native Python floats
            pos_list = [float(x) for x in (pos.tolist() if hasattr(pos, "tolist") else pos)]
            vel_list = [float(x) for x in (vel.tolist() if hasattr(vel, "tolist") else vel)]
            targets.append({"pos": pos_list, "vel": vel_list})
    elif hasattr(env, "_all_render_targets") and env._all_render_targets:
        # Full environment: all visible targets (no limit) for rendering
        for target in env._all_render_targets:
            pos = [float(target.position.x), float(target.position.y)]
            vel = [float(target.velocity.vx), float(target.velocity.vy)]
            targets.append({"pos": pos, "vel": vel})
    elif hasattr(env, "_targets"):
        # Full environment format (fallback to top-k limited)
        for target in env._targets:
            pos = [float(target.position.x), float(target.position.y)]
            vel = [float(target.velocity.vx), float(target.velocity.vy)]
            targets.append({"pos": pos, "vel": vel})

    return targets


def _get_boundary_payload(
    env: Any,
    ego_pos: list[float],
    projector: "Projector | None" = None,
) -> BoundaryPayload:
    """Create boundary payload from environment.

    Args:
        env: Unwrapped environment instance.
        ego_pos: Ego position (unused, kept for compatibility).
        projector: Optional projector for WGS84 conversion.

    Returns:
        Boundary payload with local and WGS84 coordinates.
    """
    wgs84_vertices: list[list[float]] | None = None

    if hasattr(env, "channel_width") and hasattr(env, "channel_length"):
        # Legacy channel-style boundary (kept for compatibility)
        channel_width = float(env.channel_width)
        channel_length = float(env.channel_length)
        vertices = [
            [-50, -channel_width / 2],
            [channel_length + 50, -channel_width / 2],
            [channel_length + 50, channel_width / 2],
            [-50, channel_width / 2],
        ]
        # Convert to WGS84 if projector available
        if projector is not None:
            wgs84_vertices = []
            for v in vertices:
                lon, lat = projector.to_wgs84(v[0], v[1])
                wgs84_vertices.append([float(lon), float(lat)])
        return {
            "type": "channel",
            "width": channel_width,
            "length": channel_length,
            "vertices": vertices,
            "wgs84_vertices": wgs84_vertices,
        }
    elif hasattr(env, "_waterway_map") and env._waterway_map is not None:
        # Full environment
        boundary = env._waterway_map.get_boundary_points()
        vertices = boundary.tolist() if hasattr(boundary, "tolist") else list(boundary)
        # Convert to WGS84 if projector available
        if projector is not None:
            wgs84_vertices = []
            for v in vertices:
                lon, lat = projector.to_wgs84(v[0], v[1])
                wgs84_vertices.append([float(lon), float(lat)])
        return {
            "type": "polygon",
            "width": None,
            "length": None,
            "vertices": vertices,
            "wgs84_vertices": wgs84_vertices,
        }

    return {
        "type": "unknown",
        "width": None,
        "length": None,
        "vertices": None,
        "wgs84_vertices": None,
    }


def _compute_min_boundary_distance(env: Any, ego_pos: list[float]) -> float:
    """Compute minimum distance to boundary."""
    if hasattr(env, "channel_width"):
        # Legacy channel-style boundary (kept for compatibility)
        channel_width = float(env.channel_width)
        dist_left = channel_width / 2 + ego_pos[1]
        dist_right = channel_width / 2 - ego_pos[1]
        return min(dist_left, dist_right)
    elif hasattr(env, "_waterway_map") and env._waterway_map is not None:
        # Full environment
        from waterway_env.core import Position

        pos = Position(ego_pos[0], ego_pos[1])
        return float(env._waterway_map.distance_to_boundary(pos))

    return float("inf")
