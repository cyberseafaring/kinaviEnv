"""AIS data interpolation utilities.

Provides functions to interpolate AIS data to match environment timestep.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..backends.base import AISRecord
from ..core.math import interpolate_angle


@dataclass
class InterpolatedState:
    """Interpolated ship state at a specific time."""

    mmsi: int
    timestamp_ms: int
    x: float  # Local x coordinate (meters)
    y: float  # Local y coordinate (meters)
    vx: float  # Velocity x (m/s)
    vy: float  # Velocity y (m/s)
    sog: float  # Speed over ground (m/s)
    cog: float  # Course over ground (degrees)
    heading: float  # True heading (degrees)
    rot: float  # Rate of turn (deg/s)
    ship_length: float
    ship_width: float
    ship_type: int
    ship_name: str | None = None


def interpolate_ais_records(
    records: list[AISRecord],
    target_time_ms: int,
    projector: Optional["Projector"] = None,
    method: str = "linear",
    max_turn_rate_deg_s: float = 8.0,
    max_acceleration_mps2: float = 0.8,
) -> InterpolatedState | None:
    """Interpolate AIS records to a target time.

    Finds the two records bracketing the target time and performs
    interpolation (with special handling for angles).

    Args:
        records: List of AIS records sorted by timestamp
        target_time_ms: Target timestamp in milliseconds
        projector: Optional projector for coordinate conversion
        method: Interpolation method: "linear" or "constrained"
        max_turn_rate_deg_s: Max allowed turn rate for constrained interpolation
        max_acceleration_mps2: Max allowed acceleration for constrained interpolation

    Returns:
        Interpolated state or None if interpolation not possible
    """
    if len(records) < 2:
        if len(records) == 1:
            # Single record - use as-is
            return _record_to_state(records[0], projector)
        return None

    # Find bracketing records
    before = None
    after = None

    for i, rec in enumerate(records):
        if rec.timestamp_ms <= target_time_ms:
            before = rec
            before_idx = i
        elif rec.timestamp_ms > target_time_ms:
            after = rec
            break

    if before is None:
        # Target is before all records - use first record
        return _record_to_state(records[0], projector)

    if after is None:
        # Target is after all records - use last record
        return _record_to_state(records[-1], projector)

    # Compute interpolation parameter
    dt = after.timestamp_ms - before.timestamp_ms
    if dt <= 0:
        return _record_to_state(before, projector)

    t = (target_time_ms - before.timestamp_ms) / dt

    if method == "constrained":
        lon, lat, sog, cog, heading, rot = _interpolate_constrained(
            before=before,
            after=after,
            t=t,
            dt_ms=dt,
            projector=projector,
            max_turn_rate_deg_s=max_turn_rate_deg_s,
            max_acceleration_mps2=max_acceleration_mps2,
        )
    else:
        lon, lat, sog, cog, heading, rot = _interpolate_linear(before, after, t)

    # Convert to local coordinates if projector available
    if projector:
        x, y = projector.to_local(lon, lat)
    else:
        x, y = lon, lat

    # Compute velocity components from SOG and COG (0=North, clockwise)
    cog_rad = np.radians(cog)
    vx = sog * np.sin(cog_rad)
    vy = sog * np.cos(cog_rad)

    # Use dimensions from either record (usually constant)
    ship_length = before.ship_length or after.ship_length or 100.0
    ship_width = before.ship_width or after.ship_width or 20.0
    ship_type = before.ship_type or after.ship_type or 0
    ship_name = before.ship_name or after.ship_name

    return InterpolatedState(
        mmsi=before.mmsi,
        timestamp_ms=target_time_ms,
        x=float(x),
        y=float(y),
        vx=float(vx),
        vy=float(vy),
        sog=float(sog),
        cog=float(cog),
        heading=float(heading),
        rot=float(rot),
        ship_length=float(ship_length),
        ship_width=float(ship_width),
        ship_type=int(ship_type),
        ship_name=ship_name,
    )


def _interpolate_linear(
    before: AISRecord,
    after: AISRecord,
    t: float,
) -> tuple[float, float, float, float, float, float]:
    """Linear interpolation with angle wrapping."""
    # Position
    lon = before.longitude + t * (after.longitude - before.longitude)
    lat = before.latitude + t * (after.latitude - before.latitude)

    # Speed
    sog_before = before.sog if before.sog is not None else 0.0
    sog_after = after.sog if after.sog is not None else 0.0
    sog = sog_before + t * (sog_after - sog_before)

    # Course
    cog_before = before.cog if before.cog is not None else 0.0
    cog_after = after.cog if after.cog is not None else 0.0
    cog = interpolate_angle(cog_before, cog_after, t)

    # Heading
    heading_before = before.heading if before.heading is not None else cog_before
    heading_after = after.heading if after.heading is not None else cog_after
    if heading_before > 360:
        heading_before = cog_before
    if heading_after > 360:
        heading_after = cog_after
    heading = interpolate_angle(heading_before, heading_after, t)

    # ROT
    rot_before = before.rot if before.rot is not None else 0.0
    rot_after = after.rot if after.rot is not None else 0.0
    rot = rot_before + t * (rot_after - rot_before)

    return float(lon), float(lat), float(sog), float(cog), float(heading), float(rot)


def _shortest_angle_diff_deg(a_from: float, a_to: float) -> float:
    """Signed shortest angle difference a_to-a_from (degrees, -180..180]."""
    diff = (a_to - a_from + 180.0) % 360.0 - 180.0
    return float(diff)


def _clip_angle_transition(
    a_from: float,
    a_to: float,
    t: float,
    max_total_delta: float,
) -> float:
    """Interpolate angle with capped total delta over the full interval."""
    diff = _shortest_angle_diff_deg(a_from, a_to)
    capped = float(np.clip(diff, -max_total_delta, max_total_delta))
    return float((a_from + capped * t) % 360.0)


def _interpolate_constrained(
    before: AISRecord,
    after: AISRecord,
    t: float,
    dt_ms: int,
    projector: Optional["Projector"],
    max_turn_rate_deg_s: float,
    max_acceleration_mps2: float,
) -> tuple[float, float, float, float, float, float]:
    """Kinematic interpolation with turn-rate/acceleration constraints."""
    # Baseline linear interpolation first.
    lon_lin, lat_lin, sog_lin, cog_lin, heading_lin, rot_lin = _interpolate_linear(before, after, t)

    dt_s = max(1e-6, dt_ms / 1000.0)
    elapsed_s = float(np.clip(t, 0.0, 1.0) * dt_s)

    # Constrain speed transition.
    sog_before = before.sog if before.sog is not None else 0.0
    sog_after = after.sog if after.sog is not None else sog_before
    max_delta_sog = max_acceleration_mps2 * dt_s
    sog_delta = float(np.clip(sog_after - sog_before, -max_delta_sog, max_delta_sog))
    sog = float(max(0.0, sog_before + sog_delta * float(np.clip(t, 0.0, 1.0))))

    # Constrain COG/heading transitions.
    cog_before = before.cog if before.cog is not None else 0.0
    cog_after = after.cog if after.cog is not None else cog_before
    heading_before = before.heading if before.heading is not None else cog_before
    heading_after = after.heading if after.heading is not None else cog_after
    if heading_before > 360:
        heading_before = cog_before
    if heading_after > 360:
        heading_after = cog_after

    max_delta_heading = abs(max_turn_rate_deg_s) * dt_s
    cog = _clip_angle_transition(cog_before, cog_after, t, max_total_delta=max_delta_heading)
    heading = _clip_angle_transition(
        heading_before, heading_after, t, max_total_delta=max_delta_heading
    )

    # ROT: prefer reported values if present, but cap physically.
    rot = float(np.clip(rot_lin, -abs(max_turn_rate_deg_s), abs(max_turn_rate_deg_s)))
    if before.rot is None and after.rot is None:
        total_diff = _shortest_angle_diff_deg(cog_before, cog_after)
        capped_diff = float(np.clip(total_diff, -max_delta_heading, max_delta_heading))
        rot = float(capped_diff / dt_s)

    # Position gating: limit interpolation jump by dynamic envelope from "before".
    if projector is not None:
        x0, y0 = projector.to_local(before.longitude, before.latitude)
        x1, y1 = projector.to_local(lon_lin, lat_lin)
        dx = float(x1 - x0)
        dy = float(y1 - y0)
        dist = float(np.hypot(dx, dy))
        max_dist = float((sog_before + max_acceleration_mps2 * elapsed_s) * elapsed_s * 1.5 + 5.0)

        if dist > max_dist and dist > 1e-6:
            scale = max_dist / dist
            x1 = x0 + dx * scale
            y1 = y0 + dy * scale
            lon, lat = projector.to_wgs84(x1, y1)
        else:
            lon, lat = lon_lin, lat_lin
    else:
        lon, lat = lon_lin, lat_lin

    return float(lon), float(lat), float(sog), float(cog), float(heading), float(rot)


def _record_to_state(
    record: AISRecord,
    projector: Optional["Projector"] = None,
) -> InterpolatedState:
    """Convert a single AIS record to interpolated state."""
    if projector:
        x, y = projector.to_local(record.longitude, record.latitude)
    else:
        x, y = record.longitude, record.latitude

    sog = record.sog if record.sog is not None else 0.0
    cog = record.cog if record.cog is not None else 0.0
    heading = record.heading if record.heading is not None else cog
    if heading > 360:
        heading = cog

    cog_rad = np.radians(cog)
    vx = sog * np.sin(cog_rad)
    vy = sog * np.cos(cog_rad)

    return InterpolatedState(
        mmsi=record.mmsi,
        timestamp_ms=record.timestamp_ms,
        x=float(x),
        y=float(y),
        vx=float(vx),
        vy=float(vy),
        sog=float(sog),
        cog=float(cog),
        heading=float(heading),
        rot=float(record.rot) if record.rot else 0.0,
        ship_length=float(record.ship_length) if record.ship_length else 100.0,
        ship_width=float(record.ship_width) if record.ship_width else 20.0,
        ship_type=int(record.ship_type) if record.ship_type else 0,
        ship_name=record.ship_name,
    )


def interpolate_trajectory(
    records: list[AISRecord],
    start_time_ms: int,
    end_time_ms: int,
    dt_ms: int,
    projector: Optional["Projector"] = None,
    method: str = "linear",
    max_turn_rate_deg_s: float = 8.0,
    max_acceleration_mps2: float = 0.8,
) -> list[InterpolatedState]:
    """Interpolate a ship trajectory at regular intervals.

    Args:
        records: AIS records for one ship
        start_time_ms: Start timestamp
        end_time_ms: End timestamp
        dt_ms: Time step in milliseconds
        projector: Optional coordinate projector
        method: Interpolation method: "linear" or "constrained"
        max_turn_rate_deg_s: Max allowed turn rate for constrained interpolation
        max_acceleration_mps2: Max allowed acceleration for constrained interpolation

    Returns:
        List of interpolated states at each timestep
    """
    states = []
    t = start_time_ms

    while t <= end_time_ms:
        state = interpolate_ais_records(
            records=records,
            target_time_ms=t,
            projector=projector,
            method=method,
            max_turn_rate_deg_s=max_turn_rate_deg_s,
            max_acceleration_mps2=max_acceleration_mps2,
        )
        if state:
            states.append(state)
        t += dt_ms

    return states
