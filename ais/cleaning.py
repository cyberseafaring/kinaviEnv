"""AIS data cleaning and preprocessing utilities.

Provides functions to:
- Filter outliers and invalid data points
- Detect and handle position jumps
- Smooth trajectories using spline interpolation
- Validate AIS data quality
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..backends.base import AISRecord

logger = logging.getLogger(__name__)


@dataclass
class CleaningConfig:
    """Configuration for AIS data cleaning."""

    # Speed thresholds (m/s)
    max_sog: float = 30.0  # ~58 knots - max reasonable ship speed
    min_sog: float = 0.0

    # Position jump detection
    max_position_jump_m: float = 5000.0  # Max 5km jump between records
    max_speed_ratio: float = 3.0  # Max 3x reported SOG for position change

    # Time gap handling
    max_time_gap_ms: int = 600000  # 10 minutes - split trajectory if gap larger
    min_records: int = 3  # Minimum records for valid trajectory

    # Outlier detection
    sog_outlier_std: float = 3.0  # Remove if SOG > mean + 3*std
    cog_rate_max: float = 30.0  # Max 30 deg/s COG change rate


@dataclass
class CleaningStats:
    """Statistics from cleaning process."""

    total_records: int = 0
    records_removed: int = 0
    position_jumps_detected: int = 0
    speed_outliers_detected: int = 0
    invalid_coordinates: int = 0
    segments_created: int = 0


def clean_ais_records(
    records: list[AISRecord],
    config: CleaningConfig | None = None,
) -> tuple[list[AISRecord], CleaningStats]:
    """Clean AIS records by removing outliers and invalid data.

    Args:
        records: List of AIS records (should be from single ship, sorted by time)
        config: Cleaning configuration

    Returns:
        Tuple of (cleaned records, cleaning statistics)
    """
    if config is None:
        config = CleaningConfig()

    stats = CleaningStats(total_records=len(records))

    if len(records) < 2:
        return records, stats

    cleaned = []

    for i, rec in enumerate(records):
        # Check for invalid coordinates
        if not _is_valid_coordinate(rec.longitude, rec.latitude):
            stats.invalid_coordinates += 1
            stats.records_removed += 1
            continue

        # Check SOG bounds
        sog = rec.sog if rec.sog is not None else 0.0
        if sog < config.min_sog or sog > config.max_sog:
            stats.speed_outliers_detected += 1
            stats.records_removed += 1
            continue

        # Check for position jumps (compared to previous valid record)
        if cleaned:
            prev = cleaned[-1]
            dt_s = (rec.timestamp_ms - prev.timestamp_ms) / 1000.0

            if dt_s > 0:
                # Calculate distance
                dist = _haversine_distance(
                    prev.longitude, prev.latitude,
                    rec.longitude, rec.latitude
                )

                # Check if jump is too large
                expected_max_dist = max(
                    (prev.sog or 0.0) * dt_s * config.max_speed_ratio,
                    config.max_sog * dt_s,
                )

                if dist > min(config.max_position_jump_m, expected_max_dist * 2):
                    stats.position_jumps_detected += 1
                    stats.records_removed += 1
                    continue

        cleaned.append(rec)

    return cleaned, stats


def segment_trajectory(
    records: list[AISRecord],
    max_gap_ms: int = 600000,
) -> list[list[AISRecord]]:
    """Split trajectory into segments based on time gaps.

    Args:
        records: Cleaned AIS records (sorted by time)
        max_gap_ms: Maximum gap before splitting (default 10 min)

    Returns:
        List of trajectory segments
    """
    if len(records) < 2:
        return [records] if records else []

    segments = []
    current_segment = [records[0]]

    for i in range(1, len(records)):
        gap = records[i].timestamp_ms - records[i - 1].timestamp_ms

        if gap > max_gap_ms:
            # Start new segment
            if len(current_segment) >= 2:
                segments.append(current_segment)
            current_segment = [records[i]]
        else:
            current_segment.append(records[i])

    # Add final segment
    if len(current_segment) >= 2:
        segments.append(current_segment)

    return segments


def smooth_trajectory_spline(
    records: list[AISRecord],
    output_dt_ms: int = 1000,
    smoothing_factor: float = 0.0,
) -> list[dict]:
    """Smooth trajectory using cubic spline interpolation.

    Args:
        records: AIS records (cleaned, single segment)
        output_dt_ms: Output timestep in milliseconds
        smoothing_factor: Spline smoothing (0 = interpolation, >0 = smoothing)

    Returns:
        List of smoothed position dicts with keys:
        - timestamp_ms, longitude, latitude, sog, cog, heading
    """
    if len(records) < 4:
        # Not enough points for cubic spline, fallback to linear
        return _linear_interpolate_trajectory(records, output_dt_ms)

    try:
        from scipy.interpolate import UnivariateSpline
        HAS_SCIPY = True
    except ImportError:
        logger.warning("scipy not available, using linear interpolation")
        HAS_SCIPY = False

    if not HAS_SCIPY:
        return _linear_interpolate_trajectory(records, output_dt_ms)

    # Extract data
    times = np.array([r.timestamp_ms for r in records], dtype=float)
    lons = np.array([r.longitude for r in records])
    lats = np.array([r.latitude for r in records])
    sogs = np.array([r.sog if r.sog is not None else 0.0 for r in records])
    cogs = np.array([r.cog if r.cog is not None else 0.0 for r in records])

    # Normalize times for numerical stability
    t_min = times.min()
    times_norm = (times - t_min) / 1000.0  # seconds

    # Create splines
    try:
        # Use smoothing spline
        s = smoothing_factor if smoothing_factor > 0 else None
        lon_spline = UnivariateSpline(times_norm, lons, s=s, k=3)
        lat_spline = UnivariateSpline(times_norm, lats, s=s, k=3)
        sog_spline = UnivariateSpline(times_norm, sogs, s=s, k=min(3, len(records) - 1))

        # Handle COG angle wrapping
        cogs_unwrapped = np.unwrap(np.radians(cogs))
        cog_spline = UnivariateSpline(times_norm, cogs_unwrapped, s=s, k=3)

    except Exception as e:
        logger.warning(f"Spline fitting failed: {e}, using linear interpolation")
        return _linear_interpolate_trajectory(records, output_dt_ms)

    # Generate output points
    t_start = int(times[0])
    t_end = int(times[-1])

    output = []
    t = t_start

    while t <= t_end:
        t_norm = (t - t_min) / 1000.0

        lon = float(lon_spline(t_norm))
        lat = float(lat_spline(t_norm))
        sog = float(max(0, sog_spline(t_norm)))
        cog_rad = float(cog_spline(t_norm))
        cog = float(np.degrees(cog_rad) % 360)

        output.append({
            "timestamp_ms": t,
            "longitude": lon,
            "latitude": lat,
            "sog": sog,
            "cog": cog,
            "heading": cog,  # Approximate heading with COG
        })

        t += output_dt_ms

    logger.debug(f"Generated {len(output)} smoothed points from {len(records)} records")
    return output


def _linear_interpolate_trajectory(
    records: list[AISRecord],
    output_dt_ms: int,
) -> list[dict]:
    """Fallback linear interpolation for trajectory."""
    if len(records) < 2:
        return []

    t_start = records[0].timestamp_ms
    t_end = records[-1].timestamp_ms

    output = []
    t = t_start
    idx = 0

    while t <= t_end:
        # Find bracketing records
        while idx < len(records) - 1 and records[idx + 1].timestamp_ms < t:
            idx += 1

        if idx >= len(records) - 1:
            break

        r0 = records[idx]
        r1 = records[idx + 1]

        # Interpolation factor
        dt = r1.timestamp_ms - r0.timestamp_ms
        if dt <= 0:
            alpha = 0.0
        else:
            alpha = (t - r0.timestamp_ms) / dt

        # Linear interpolation
        lon = r0.longitude + alpha * (r1.longitude - r0.longitude)
        lat = r0.latitude + alpha * (r1.latitude - r0.latitude)

        sog0 = r0.sog if r0.sog is not None else 0.0
        sog1 = r1.sog if r1.sog is not None else 0.0
        sog = sog0 + alpha * (sog1 - sog0)

        # Angle interpolation for COG
        cog0 = r0.cog if r0.cog is not None else 0.0
        cog1 = r1.cog if r1.cog is not None else 0.0
        cog = _interpolate_angle(cog0, cog1, alpha)

        output.append({
            "timestamp_ms": t,
            "longitude": lon,
            "latitude": lat,
            "sog": sog,
            "cog": cog,
            "heading": cog,
        })

        t += output_dt_ms

    return output


def _is_valid_coordinate(lon: float, lat: float) -> bool:
    """Check if coordinates are valid."""
    return -180 <= lon <= 180 and -90 <= lat <= 90


def _haversine_distance(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Calculate haversine distance in meters."""
    R = 6371000  # Earth radius in meters

    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c


def _interpolate_angle(a1: float, a2: float, t: float) -> float:
    """Interpolate between two angles (degrees) handling wrap-around."""
    # Normalize to 0-360
    a1 = a1 % 360
    a2 = a2 % 360

    # Find shortest path
    diff = a2 - a1
    if diff > 180:
        diff -= 360
    elif diff < -180:
        diff += 360

    return (a1 + t * diff) % 360


def compute_trajectory_quality(records: list[AISRecord]) -> dict:
    """Compute quality metrics for a trajectory.

    Args:
        records: AIS records for one ship

    Returns:
        Dictionary with quality metrics:
        - total_records: Number of records
        - duration_s: Total duration in seconds
        - mean_interval_s: Mean time between records
        - max_gap_s: Maximum time gap
        - coverage_ratio: Ratio of expected to actual records
        - mean_sog: Average speed
    """
    if len(records) < 2:
        return {
            "total_records": len(records),
            "duration_s": 0,
            "mean_interval_s": 0,
            "max_gap_s": 0,
            "coverage_ratio": 0,
            "mean_sog": 0,
        }

    times = [r.timestamp_ms for r in records]
    sogs = [r.sog for r in records if r.sog is not None]

    duration_s = (times[-1] - times[0]) / 1000.0
    intervals = [(times[i + 1] - times[i]) / 1000.0 for i in range(len(times) - 1)]

    # Expected records at ~10s intervals (typical AIS rate)
    expected_records = duration_s / 10.0

    return {
        "total_records": len(records),
        "duration_s": duration_s,
        "mean_interval_s": np.mean(intervals) if intervals else 0,
        "max_gap_s": max(intervals) if intervals else 0,
        "coverage_ratio": len(records) / max(expected_records, 1),
        "mean_sog": np.mean(sogs) if sogs else 0,
    }
