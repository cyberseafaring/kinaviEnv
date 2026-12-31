"""Target ship manager for AIS-based traffic.

Manages the lifecycle of target ships during simulation:
- Loading AIS data for the scenario time range
- Interpolating positions at each timestep
- Handling ship appearance/disappearance
- Selecting top-K targets for observation
"""

import logging
from dataclasses import dataclass

import numpy as np

from ..backends.base import AISRecord, Backend
from ..core import Position, ShipDimensions, ShipState, TargetShip, Velocity
from ..core.math import Projector
from .interpolation import InterpolatedState, interpolate_ais_records

logger = logging.getLogger(__name__)


@dataclass
class ShipTrajectory:
    """Cached trajectory data for a single ship."""

    mmsi: int
    records: list[AISRecord]
    first_time_ms: int
    last_time_ms: int
    ship_type: int = 0
    ship_name: str | None = None
    last_access_time_ms: int = 0  # For TTL-based eviction


class TargetManager:
    """Manages target ships for AIS-based traffic simulation.

    Responsibilities:
    - Load and cache AIS data for ships in the scenario
    - Interpolate ship positions at each simulation timestep
    - Track ship lifecycle (appearance/disappearance)
    - Select top-K targets based on distance/risk
    """

    def __init__(
        self,
        backend: Backend,
        area_id: str,
        projector: Projector,
        t_start_ms: int,
        t_end_ms: int,
        max_targets: int = 10,
        max_range: float = 5000.0,
        preload_buffer_ms: int = 60000,
        sliding_window_ms: int = 300000,  # 5 minutes sliding window
        ttl_ms: int = 600000,  # 10 minutes TTL for cache eviction
        lazy_load: bool = False,  # If True, use sliding window instead of preload all
        allowed_mmsi: set[int] | None = None,
        interpolation_method: str = "constrained",
        interpolation_max_turn_rate_deg_s: float = 8.0,
        interpolation_max_acceleration_mps2: float = 0.8,
        keep_singletons: bool = False,
    ):
        """Initialize target manager.

        Args:
            backend: Data backend for AIS queries
            area_id: Training area ID
            projector: Coordinate projector
            t_start_ms: Scenario start time (Unix ms)
            t_end_ms: Scenario end time (Unix ms)
            max_targets: Maximum number of targets to track
            max_range: Maximum range for target detection (meters)
            preload_buffer_ms: Time buffer for preloading data
            sliding_window_ms: Time window for lazy loading (default 5 min)
            ttl_ms: Time-to-live for cached trajectories (default 10 min)
            lazy_load: If True, use sliding window loading instead of preload all
            allowed_mmsi: Optional whitelist of MMSIs for scenario-constrained traffic
            interpolation_method: Interpolation method ("linear" or "constrained")
            interpolation_max_turn_rate_deg_s: Turn-rate cap for constrained interpolation
            interpolation_max_acceleration_mps2: Acceleration cap for constrained interpolation
        """
        self.keep_singletons = keep_singletons
        self.backend = backend
        self.area_id = area_id
        self.projector = projector
        self.t_start_ms = t_start_ms
        self.t_end_ms = t_end_ms
        self.max_targets = max_targets
        self.max_range = max_range
        self.preload_buffer_ms = preload_buffer_ms
        self.sliding_window_ms = sliding_window_ms
        self.ttl_ms = ttl_ms
        self.lazy_load = lazy_load
        self.allowed_mmsi = set(allowed_mmsi) if allowed_mmsi else None
        self.interpolation_method = interpolation_method
        self.interpolation_max_turn_rate_deg_s = float(interpolation_max_turn_rate_deg_s)
        self.interpolation_max_acceleration_mps2 = float(interpolation_max_acceleration_mps2)

        # Cached trajectories
        self._trajectories: dict[int, ShipTrajectory] = {}

        # Current state
        self._current_time_ms: int = t_start_ms
        self._active_targets: list[TargetShip] = []
        self._excluded_mmsi: set[int] = set()  # Excluded ships (e.g., ego ship)

        # Sliding window state
        self._last_load_time_ms: int = 0
        self._loaded_window_start_ms: int = 0
        self._loaded_window_end_ms: int = 0

        # Statistics
        self._load_count: int = 0
        self._eviction_count: int = 0

        # Preload data based on mode
        if lazy_load:
            self._load_window(t_start_ms)
        else:
            self._preload_data()

    def _preload_data(self) -> None:
        """Preload AIS data for the scenario time range."""
        logger.info(f"Preloading AIS data for {self.area_id}")

        # Get all ships present in the time range
        ships = self.backend.get_ships_in_area(
            self.area_id,
            self.t_start_ms - self.preload_buffer_ms,
            self.t_end_ms + self.preload_buffer_ms,
        )
        if self.allowed_mmsi is not None:
            ships = [m for m in ships if m in self.allowed_mmsi]
        logger.info(f"Found {len(ships)} ships in time range")

        if not ships:
            return

        # Batch-load all ship trajectories once to avoid N per-MMSI queries.
        records = self.backend.get_ais_records(
            self.area_id,
            self.t_start_ms - self.preload_buffer_ms,
            self.t_end_ms + self.preload_buffer_ms,
            mmsi_list=[int(m) for m in ships],
        )
        grouped = self._group_records_by_mmsi(records)
        for mmsi, ship_records in grouped.items():
            if len(ship_records) < 2 and not self.keep_singletons:
                continue
            self._trajectories[mmsi] = ShipTrajectory(
                mmsi=mmsi,
                records=ship_records,
                first_time_ms=ship_records[0].timestamp_ms,
                last_time_ms=ship_records[-1].timestamp_ms,
                ship_type=ship_records[0].ship_type or 0,
                ship_name=ship_records[0].ship_name,
            )

        logger.info(f"Cached {len(self._trajectories)} ship trajectories")

    def _load_window(self, center_time_ms: int) -> None:
        """Load AIS data for a sliding time window.

        This method implements lazy loading for memory efficiency,
        loading only data within a time window around the current time.

        Args:
            center_time_ms: Center time for the loading window
        """
        window_start = center_time_ms - self.sliding_window_ms
        window_end = center_time_ms + self.sliding_window_ms

        # Skip if we already have this window loaded
        if (
            window_start >= self._loaded_window_start_ms
            and window_end <= self._loaded_window_end_ms
        ):
            return

        logger.debug(
            f"Loading AIS window: {window_start} - {window_end} "
            f"(center: {center_time_ms})"
        )

        # Get ships present in the time window
        ships = self.backend.get_ships_in_area(
            self.area_id,
            window_start,
            window_end,
        )
        if self.allowed_mmsi is not None:
            ships = [m for m in ships if m in self.allowed_mmsi]

        if not ships:
            self._loaded_window_start_ms = window_start
            self._loaded_window_end_ms = window_end
            self._last_load_time_ms = center_time_ms
            return

        # Batch-load window data once, then group by MMSI.
        records = self.backend.get_ais_records(
            self.area_id,
            window_start,
            window_end,
            mmsi_list=[int(m) for m in ships],
        )
        grouped = self._group_records_by_mmsi(records)

        # Upsert trajectories:
        # - New ship: create trajectory
        # - Existing ship: refresh records for current window
        new_count = 0
        for mmsi, ship_records in grouped.items():
            if len(ship_records) < 2 and not self.keep_singletons:
                continue
            existing = self._trajectories.get(mmsi)
            if existing is None:
                self._trajectories[mmsi] = ShipTrajectory(
                    mmsi=mmsi,
                    records=ship_records,
                    first_time_ms=ship_records[0].timestamp_ms,
                    last_time_ms=ship_records[-1].timestamp_ms,
                    ship_type=ship_records[0].ship_type or 0,
                    ship_name=ship_records[0].ship_name,
                    last_access_time_ms=center_time_ms,
                )
                new_count += 1
                continue

            existing.records = ship_records
            existing.first_time_ms = ship_records[0].timestamp_ms
            existing.last_time_ms = ship_records[-1].timestamp_ms
            if ship_records[0].ship_type is not None:
                existing.ship_type = ship_records[0].ship_type
            if ship_records[0].ship_name:
                existing.ship_name = ship_records[0].ship_name
            existing.last_access_time_ms = center_time_ms

        if new_count > 0:
            logger.debug(f"Loaded {new_count} new ship trajectories")
            self._load_count += new_count

        # Update window bounds
        self._loaded_window_start_ms = window_start
        self._loaded_window_end_ms = window_end
        self._last_load_time_ms = center_time_ms

    @staticmethod
    def _group_records_by_mmsi(records: list[AISRecord]) -> dict[int, list[AISRecord]]:
        """Group AIS records by MMSI and keep each track time-sorted."""
        grouped: dict[int, list[AISRecord]] = {}
        for rec in records:
            grouped.setdefault(int(rec.mmsi), []).append(rec)
        for ship_records in grouped.values():
            ship_records.sort(key=lambda r: int(r.timestamp_ms))
        return grouped

    def _evict_stale_trajectories(self, current_time_ms: int) -> None:
        """Evict trajectories that haven't been accessed within TTL.

        Args:
            current_time_ms: Current simulation time
        """
        if not self.lazy_load:
            return  # Don't evict in preload mode

        stale_mmsi = []
        for mmsi, traj in self._trajectories.items():
            # Don't evict if last access was recent
            if current_time_ms - traj.last_access_time_ms > self.ttl_ms:
                # Also check if ship is still relevant
                if traj.last_time_ms < current_time_ms - self.sliding_window_ms:
                    stale_mmsi.append(mmsi)

        for mmsi in stale_mmsi:
            del self._trajectories[mmsi]

        if stale_mmsi:
            logger.debug(f"Evicted {len(stale_mmsi)} stale trajectories")
            self._eviction_count += len(stale_mmsi)

    def _ensure_data_loaded(self, current_time_ms: int) -> None:
        """Ensure data is loaded for the current time.

        In lazy_load mode, this triggers sliding window loading
        and TTL-based eviction.

        Args:
            current_time_ms: Current simulation time
        """
        if not self.lazy_load:
            return

        # Check if we need to load more data
        window_margin = self.sliding_window_ms // 4
        if (
            current_time_ms < self._loaded_window_start_ms + window_margin
            or current_time_ms > self._loaded_window_end_ms - window_margin
        ):
            self._load_window(current_time_ms)

        # Periodic eviction (every 10 window loads)
        if self._load_count % 10 == 0 and self._load_count > 0:
            self._evict_stale_trajectories(current_time_ms)

    def get_lifecycle_stats(self) -> dict:
        """Get lifecycle management statistics.

        Returns:
            Dictionary with cache stats
        """
        return {
            "total_trajectories": len(self._trajectories),
            "load_count": self._load_count,
            "eviction_count": self._eviction_count,
            "lazy_load": self.lazy_load,
            "window_start_ms": self._loaded_window_start_ms,
            "window_end_ms": self._loaded_window_end_ms,
        }

    def exclude_ship(self, mmsi: int) -> None:
        """Exclude a ship from target list (e.g., ego ship)."""
        self._excluded_mmsi.add(mmsi)

    def update(
        self,
        current_time_ms: int,
        ego_position: Position,
    ) -> list[TargetShip]:
        """Update target states for current time.

        Args:
            current_time_ms: Current simulation time
            ego_position: Ego ship position for distance calculation

        Returns:
            List of active target ships
        """
        self._current_time_ms = current_time_ms

        # Ensure data is loaded for current time (lazy loading mode)
        self._ensure_data_loaded(current_time_ms)

        targets = []

        for mmsi, traj in self._trajectories.items():
            # Skip excluded ships
            if mmsi in self._excluded_mmsi:
                continue

            # Check if ship is active at this time
            if not (traj.first_time_ms <= current_time_ms <= traj.last_time_ms):
                continue

            # Update last access time for TTL tracking
            traj.last_access_time_ms = current_time_ms

            # Interpolate state
            state = interpolate_ais_records(
                traj.records,
                current_time_ms,
                self.projector,
                method=self.interpolation_method,
                max_turn_rate_deg_s=self.interpolation_max_turn_rate_deg_s,
                max_acceleration_mps2=self.interpolation_max_acceleration_mps2,
            )

            if state is None:
                continue

            # Check range
            dist = np.sqrt((state.x - ego_position.x) ** 2 + (state.y - ego_position.y) ** 2)
            if dist > self.max_range:
                continue

            # Create target ship
            target = TargetShip(
                mmsi=mmsi,
                state=ShipState(
                    position=Position(state.x, state.y),
                    velocity=Velocity(state.vx, state.vy),
                    heading=state.heading,
                    rot=state.rot,
                    dimensions=ShipDimensions(
                        length=state.ship_length,
                        width=state.ship_width,
                    ),
                ),
                ship_type=state.ship_type,
                ship_name=state.ship_name,
            )
            targets.append((target, dist))

        # Sort by distance and take top-K
        targets.sort(key=lambda x: x[1])
        self._active_targets = [t for t, _ in targets[: self.max_targets]]

        return self._active_targets

    def asof(self, now_ms: int) -> list[TargetShip]:
        """Use only reports at or before now, including isolated reports."""
        from .asof import asof_target

        self._ensure_data_loaded(now_ms)
        targets = []
        for mmsi, traj in self._trajectories.items():
            if mmsi in self._excluded_mmsi:
                continue
            target = asof_target(traj.records, now_ms, self.projector)
            if target is not None:
                traj.last_access_time_ms = now_ms
                targets.append(target)
        return targets

    def get_targets(self) -> list[TargetShip]:
        """Get current active targets."""
        return self._active_targets

    def get_all_ships_at_time(
        self,
        time_ms: int,
    ) -> list[InterpolatedState]:
        """Get all ship states at a specific time (for visualization)."""
        states = []

        for mmsi, traj in self._trajectories.items():
            if not (traj.first_time_ms <= time_ms <= traj.last_time_ms):
                continue

            state = interpolate_ais_records(
                traj.records,
                time_ms,
                self.projector,
                method=self.interpolation_method,
                max_turn_rate_deg_s=self.interpolation_max_turn_rate_deg_s,
                max_acceleration_mps2=self.interpolation_max_acceleration_mps2,
            )
            if state:
                states.append(state)

        return states

    def get_ship_count(self) -> int:
        """Get total number of ships in scenario."""
        return len(self._trajectories)

    def get_active_count(self) -> int:
        """Get number of currently active targets."""
        return len(self._active_targets)

    def get_all_trajectories(self) -> list[dict]:
        """Get all ship trajectories for viewport manager.

        Returns:
            List of trajectory dictionaries with mmsi, timestamps, and positions
        """
        trajectories = []

        for mmsi, traj in self._trajectories.items():
            # Skip excluded ships
            if mmsi in self._excluded_mmsi:
                continue

            # Convert AIS records to trajectory dict
            timestamps_ms = [rec.timestamp_ms for rec in traj.records]
            positions = []
            sogs = []
            cogs = []

            for rec in traj.records:
                # Use local coordinates
                x, y = self.projector.to_local(rec.longitude, rec.latitude)
                positions.append([x, y])
                sogs.append(rec.sog if rec.sog is not None else 0.0)
                cogs.append(rec.cog if rec.cog is not None else 0.0)

            trajectories.append({
                "mmsi": mmsi,
                "timestamps_ms": timestamps_ms,
                "positions": np.array(positions),
                "sog": np.array(sogs),
                "cog": np.array(cogs),
                "ship_length": traj.records[0].ship_length if traj.records[0].ship_length else 50.0,
                "ship_width": traj.records[0].ship_width if traj.records[0].ship_width else 10.0,
                "ship_type": traj.ship_type,
                "ship_name": traj.ship_name,
            })

        return trajectories


def select_top_k_targets(
    targets: list[TargetShip],
    ego_position: Position,
    ego_velocity: Velocity,
    k: int = 10,
    hysteresis_factor: float = 1.2,
    previous_selection: list[int] | None = None,
) -> list[TargetShip]:
    """Select top-K targets with hysteresis for stability.

    Selection is based on a risk score combining:
    - Distance (closer = higher priority)
    - CPA (smaller = higher priority)
    - TCPA (sooner = higher priority)

    Hysteresis prevents rapid switching between similar targets.

    Args:
        targets: All available targets
        ego_position: Ego ship position
        ego_velocity: Ego ship velocity
        k: Number of targets to select
        hysteresis_factor: Factor for keeping previous targets
        previous_selection: MMSIs of previously selected targets

    Returns:
        Selected top-K targets
    """
    from ..core.math import compute_cpa_tcpa

    if len(targets) <= k:
        return targets

    previous_mmsi = set(previous_selection or [])

    # Score each target
    scored = []
    for target in targets:
        dist = target.position.distance_to(ego_position)

        # Compute CPA
        result = compute_cpa_tcpa(
            ego_position.x,
            ego_position.y,
            ego_velocity.vx,
            ego_velocity.vy,
            target.position.x,
            target.position.y,
            target.velocity.vx,
            target.velocity.vy,
        )

        # Risk score: higher = more important to track
        # Lower distance, lower CPA, lower positive TCPA = higher risk
        cpa_score = max(0, 1.0 - result.cpa / 1000.0)  # 0-1
        tcpa_score = max(0, 1.0 - abs(result.tcpa) / 600.0) if result.tcpa > 0 else 0
        dist_score = max(0, 1.0 - dist / 3000.0)  # 0-1

        score = dist_score + cpa_score * 2 + tcpa_score

        # Hysteresis bonus for previously selected targets
        if target.mmsi in previous_mmsi:
            score *= hysteresis_factor

        scored.append((target, score))

    # Sort by score descending
    scored.sort(key=lambda x: -x[1])

    return [t for t, _ in scored[:k]]
