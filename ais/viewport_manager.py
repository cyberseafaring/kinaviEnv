"""Viewport manager for dynamic AIS target filtering.

Manages visible AIS targets within ego ship's viewport for real-time rendering.
Filters targets by distance and threat level (CPA/TCPA) for optimal performance.
"""

import logging
from typing import Any

import numpy as np

from ..core.math import compute_cpa_tcpa
from ..core.spatial_index import GridSpatialIndex

logger = logging.getLogger(__name__)


class ViewportManager:
    """Manages AIS targets visible within ego ship's viewport.

    Dynamically filters and updates targets based on:
    1. Distance from ego ship (viewport radius)
    2. Threat level (CPA/TCPA for collision avoidance)
    3. Top-K selection for rendering performance

    Optimized for real-time interaction with minimal latency.
    """

    def __init__(
        self,
        viewport_radius: float = 5000.0,
        max_targets: int = 20,
        threat_radius: float = 2000.0,
        bounds: tuple[float, float, float, float] | None = None,
    ):
        """Initialize viewport manager.

        Args:
            viewport_radius: Radius around ego ship to consider (meters)
            max_targets: Maximum number of targets to track
            threat_radius: Radius for threat assessment (CPA/TCPA)
            bounds: Optional spatial index bounds (min_x, min_y, max_x, max_y)
        """
        self.viewport_radius = viewport_radius
        self.max_targets = max_targets
        self.threat_radius = threat_radius

        # Spatial index for O(1) range queries
        if bounds is None:
            # Default large bounds
            bounds = (-50000, -50000, 50000, 50000)

        self.spatial_index = GridSpatialIndex(bounds=bounds, cell_size=500.0)

        # Active targets in viewport
        self.active_targets: dict[int, dict[str, Any]] = {}
        # All visible targets (before top-k truncation), for rendering
        self.all_visible_targets: dict[int, dict[str, Any]] = {}

        # Performance counters
        self.num_queries = 0
        self.total_query_time_ms = 0.0

        logger.info(
            f"ViewportManager initialized: "
            f"viewport_radius={viewport_radius}m, "
            f"max_targets={max_targets}"
        )

    def update_targets(
        self,
        all_trajectories: list[dict[str, Any]],
        current_time_ms: int,
    ) -> None:
        """Update all AIS targets in spatial index.

        Args:
            all_trajectories: List of trajectory dictionaries
            current_time_ms: Current simulation time
        """
        import time
        start_time = time.perf_counter()

        # Clear and rebuild index
        self.spatial_index.clear()

        for traj in all_trajectories:
            mmsi = traj["mmsi"]
            timestamps = traj["timestamps_ms"]
            positions = traj["positions"]  # (N, 2) in WGS84 or local

            if len(timestamps) == 0:
                continue

            # Skip targets whose trajectory doesn't cover the current time.
            # AIS is spatio-temporal: only show ships that exist at current_time_ms.
            if current_time_ms < timestamps[0] or current_time_ms > timestamps[-1]:
                continue

            # Find position at current time (simple interpolation)
            idx = np.searchsorted(timestamps, current_time_ms)

            if idx == 0:
                pos = positions[0]
                sog = traj["sog"][0]
                cog = traj["cog"][0]
            elif idx >= len(timestamps):
                pos = positions[-1]
                sog = traj["sog"][-1]
                cog = traj["cog"][-1]
            else:
                # Interpolate
                t0, t1 = timestamps[idx - 1], timestamps[idx]
                if t1 > t0:
                    alpha = (current_time_ms - t0) / (t1 - t0)
                else:
                    alpha = 0.0

                pos = (1 - alpha) * positions[idx - 1] + alpha * positions[idx]
                sog = (1 - alpha) * traj["sog"][idx - 1] + alpha * traj["sog"][idx]
                cog = (1 - alpha) * traj["cog"][idx - 1] + alpha * traj["cog"][idx]

            # Insert into spatial index
            target_data = {
                "mmsi": mmsi,
                "x": pos[0],
                "y": pos[1],
                "sog": sog,
                "cog": cog,
                "ship_length": traj.get("ship_length", 50.0),
                "ship_width": traj.get("ship_width", 10.0),
                "ship_type": traj.get("ship_type", 0),
            }

            self.spatial_index.insert(mmsi, pos[0], pos[1], target_data)

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.debug(f"Updated {len(all_trajectories)} targets in {elapsed_ms:.2f}ms")

    def query_viewport(
        self,
        ego_x: float,
        ego_y: float,
        ego_vx: float = 0.0,
        ego_vy: float = 0.0,
        prioritize_threats: bool = True,
    ) -> list[dict[str, Any]]:
        """Query targets within viewport around ego ship.

        Args:
            ego_x, ego_y: Ego ship position (meters)
            ego_vx, ego_vy: Ego ship velocity (m/s)
            prioritize_threats: If True, prioritize targets by threat level

        Returns:
            List of target dicts within viewport (max max_targets)
        """
        import time
        start_time = time.perf_counter()

        # Query spatial index for nearby targets
        candidates = self.spatial_index.query_range(
            ego_x, ego_y, self.viewport_radius
        )

        if not candidates:
            return []

        # Extract target data
        targets = []
        for mmsi, target_x, target_y, data in candidates:
            if data is None:
                continue

            # Compute relative position
            rel_x = target_x - ego_x
            rel_y = target_y - ego_y
            distance = np.sqrt(rel_x * rel_x + rel_y * rel_y)

            target_info = {
                "mmsi": mmsi,
                "x": target_x,
                "y": target_y,
                "rel_x": rel_x,
                "rel_y": rel_y,
                "distance": distance,
                "sog": data["sog"],
                "cog": data["cog"],
                "ship_length": data["ship_length"],
                "ship_width": data["ship_width"],
                "ship_type": data["ship_type"],
            }

            # Compute threat level if prioritizing
            if prioritize_threats and distance < self.threat_radius:
                # Compute velocity from COG and SOG
                cog_rad = np.deg2rad(data["cog"])
                target_vx = data["sog"] * np.sin(cog_rad)
                target_vy = data["sog"] * np.cos(cog_rad)

                # Compute CPA/TCPA
                cpa_result = compute_cpa_tcpa(
                    ego_x, ego_y, ego_vx, ego_vy,
                    target_x, target_y, target_vx, target_vy,
                )

                target_info["cpa"] = cpa_result.cpa
                target_info["tcpa"] = cpa_result.tcpa

                # Threat score (lower = higher threat)
                # Combine CPA and TCPA
                if cpa_result.tcpa > 0 and cpa_result.tcpa < 300:  # Within 5 minutes
                    threat_score = cpa_result.cpa / (1.0 + cpa_result.tcpa / 60.0)  # Normalize by time
                else:
                    threat_score = distance  # Use distance if no imminent threat

                target_info["threat_score"] = threat_score
            else:
                target_info["threat_score"] = distance

            targets.append(target_info)

        # Sort by threat score and select top-K
        if prioritize_threats:
            targets.sort(key=lambda t: t["threat_score"])

        # Store ALL visible targets for rendering (no limit)
        self.all_visible_targets = {t["mmsi"]: t for t in targets}

        selected_targets = targets[:self.max_targets]

        # Update active targets
        self.active_targets = {t["mmsi"]: t for t in selected_targets}

        # Performance tracking
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self.num_queries += 1
        self.total_query_time_ms += elapsed_ms

        logger.debug(
            f"Viewport query: {len(candidates)} candidates -> "
            f"{len(selected_targets)} selected in {elapsed_ms:.2f}ms"
        )

        return selected_targets

    def get_render_data(
        self,
        ego_x: float,
        ego_y: float,
        clip_to_viewport: bool = True,
    ) -> dict[str, Any]:
        """Get data for web rendering (minimized payload).

        Args:
            ego_x, ego_y: Ego ship position (meters)
            clip_to_viewport: Only include targets within viewport radius

        Returns:
            Render data dict with minimized fields
        """
        targets_data = []

        for mmsi, target in self.active_targets.items():
            # Skip if outside viewport and clipping enabled
            if clip_to_viewport and target["distance"] > self.viewport_radius:
                continue

            # Minimal data for rendering
            target_data = {
                "mmsi": mmsi,
                "x": round(target["x"], 1),
                "y": round(target["y"], 1),
                "cog": round(target["cog"], 1),
                "sog": round(target["sog"], 2),
                "len": round(target["ship_length"], 1),
                "width": round(target["ship_width"], 1),
            }

            # Include threat info if available
            if "cpa" in target:
                target_data["cpa"] = round(target["cpa"], 1)
                target_data["tcpa"] = round(target["tcpa"], 1)

            targets_data.append(target_data)

        return {
            "ego_x": round(ego_x, 1),
            "ego_y": round(ego_y, 1),
            "targets": targets_data,
            "viewport_radius": self.viewport_radius,
            "num_targets": len(targets_data),
        }

    def get_stats(self) -> dict[str, Any]:
        """Get viewport manager statistics.

        Returns:
            Statistics dictionary
        """
        avg_query_time_ms = (
            self.total_query_time_ms / self.num_queries
            if self.num_queries > 0
            else 0.0
        )

        spatial_stats = self.spatial_index.get_stats()

        return {
            "num_active_targets": len(self.active_targets),
            "num_queries": self.num_queries,
            "avg_query_time_ms": avg_query_time_ms,
            "viewport_radius": self.viewport_radius,
            "max_targets": self.max_targets,
            **spatial_stats,
        }

    def reset(self) -> None:
        """Reset viewport manager state."""
        self.spatial_index.clear()
        self.active_targets.clear()
        self.num_queries = 0
        self.total_query_time_ms = 0.0


class AdaptiveViewport:
    """Adaptive viewport that adjusts radius based on ship speed.

    Faster ships need larger viewports for anticipatory collision avoidance.
    """

    def __init__(
        self,
        base_radius: float = 3000.0,
        speed_factor: float = 60.0,  # 60 seconds lookahead
        min_radius: float = 1000.0,
        max_radius: float = 10000.0,
    ):
        """Initialize adaptive viewport.

        Args:
            base_radius: Base viewport radius (meters)
            speed_factor: Time factor for speed-based expansion (seconds)
            min_radius: Minimum viewport radius
            max_radius: Maximum viewport radius
        """
        self.base_radius = base_radius
        self.speed_factor = speed_factor
        self.min_radius = min_radius
        self.max_radius = max_radius

    def compute_radius(self, sog: float) -> float:
        """Compute adaptive viewport radius based on speed.

        Args:
            sog: Speed over ground in m/s

        Returns:
            Viewport radius in meters
        """
        # Expand viewport based on speed (lookahead distance)
        lookahead_dist = sog * self.speed_factor

        # Combine base radius with lookahead
        radius = self.base_radius + lookahead_dist

        # Clamp to bounds
        radius = max(self.min_radius, min(radius, self.max_radius))

        return radius
