"""Full waterway environment with ENC and AIS data.

This is the main benchmark environment that uses:
- Real ENC data for navigable area boundaries
- Historical AIS data for target ship traffic
- Route-following task with collision avoidance
"""

import logging
from typing import Any

import numpy as np

from ..ais import TargetManager, ViewportManager
from ..backends.base import AISRecord, Backend
from ..core import (
    EnvConfig,
    Position,
    ShipDimensions,
    ShipState,
    Velocity,
    get_default_config,
)
from ..core.math import (
    Projector,
    range_and_bearing,
    velocity_from_speed_heading,
)
from ..core.spatial_index import ViewportPredictor
from ..maps import DistanceField, RouteTracker, WaterwayMap, create_route_from_waypoints
from ..scenarios.loader import LoadedScenario, load_scenario
from .base import WaterwayEnvBase

logger = logging.getLogger(__name__)


class WaterwayEnvV0(WaterwayEnvBase):
    """Full waterway environment with ENC constraints and AIS traffic.

    Features:
    - Real navigable area boundaries from ENC data
    - Historical AIS traffic for target ships
    - Route-following task with collision avoidance
    - Configurable scenarios from training areas
    """

    def __init__(
        self,
        config: EnvConfig | None = None,
        render_mode: str | None = None,
        area_id: str | None = None,
        scenario_id: str | None = None,
        db_host: str = "localhost",
        db_port: int = 5432,
        db_name: str = "enc",
        db_user: str = "postgres",
        db_password: str | None = None,
        episode_duration_s: float = 1200.0,
        ais_interpolation_method: str = "constrained",
        ais_max_turn_rate_deg_s: float = 8.0,
        ais_max_acceleration_mps2: float = 0.8,
        benchmark_mode: str = "real_data_long_voyage",
        episode_candidate_windows: int = 64,
        episode_encounter_probe_top_k: int = 8,
        route_min_distance_m: float = 6000.0,
        route_waypoint_count: int = 7,
        route_candidate_goals: int = 96,
        curriculum_enabled: bool = False,
        curriculum_episodes_per_stage: int = 200,
        curriculum_max_stage: int = 3,
        curriculum_candidate_windows: int = 30,
        curriculum_probe_window_ms: int = 120000,
        replay_mode: str = "legacy",
        target_selection: str = "nearest",
        target_lazy_load: bool | None = None,
        target_sliding_window_ms: int = 300000,
        target_ttl_ms: int = 600000,
        **kwargs: Any,
    ):
        """Initialize waterway environment.

        Args:
            config: Environment configuration
            render_mode: Rendering mode
            area_id: Training area ID (e.g., "area_09")
            scenario_id: Specific scenario ID (alternative to area_id)
            db_*: Database connection parameters
            episode_duration_s: Episode duration in seconds
            ais_interpolation_method: "linear" or "constrained" AIS interpolation
            ais_max_turn_rate_deg_s: Turn-rate cap used by constrained interpolation
            ais_max_acceleration_mps2: Acceleration cap used by constrained interpolation
            benchmark_mode: Sampling preset label recorded in info for reproducibility.
            episode_candidate_windows: Candidate AIS windows scored per random reset.
            episode_encounter_probe_top_k: Densest windows probed for encounter geometry.
            route_min_distance_m: Preferred minimum A-to-B route length.
            route_waypoint_count: Number of route waypoints including start/end.
            route_candidate_goals: Candidate far-end goals sampled per route reset.
            curriculum_enabled: Enable staged curriculum sampling for reset windows
            curriculum_episodes_per_stage: Episodes per curriculum stage
            curriculum_max_stage: Number of curriculum stages
            curriculum_candidate_windows: Candidate windows sampled per reset
            curriculum_probe_window_ms: Probe window length for encounter analysis
            target_lazy_load: Whether to lazy-load AIS trajectories in TargetManager.
                If None, enabled automatically for LocalBackend.
            target_sliding_window_ms: AIS time window size for lazy loading.
            target_ttl_ms: Trajectory cache TTL used by lazy loading.
            **kwargs: Additional config overrides
        """
        if config is None:
            config = get_default_config()

        if replay_mode not in ("legacy", "asof"):
            raise ValueError("replay_mode must be legacy or asof")
        if target_selection not in ("nearest", "coverage", "closest"):
            raise ValueError("target_selection must be nearest, coverage or closest")
        if replay_mode == "legacy" and target_selection != "nearest":
            raise ValueError("maneuver selection requires replay_mode='asof'")
        self.replay_mode = replay_mode
        self.target_selection = target_selection
        self._chart = None
        self.area_id = area_id or "area_09"  # Default to area with most data
        self.scenario_id = scenario_id
        self.episode_duration_s = episode_duration_s
        self.episode_duration_ms = int(episode_duration_s * 1000)
        self.ais_interpolation_method = str(ais_interpolation_method)
        self.ais_max_turn_rate_deg_s = float(ais_max_turn_rate_deg_s)
        self.ais_max_acceleration_mps2 = float(ais_max_acceleration_mps2)
        self.benchmark_mode = str(benchmark_mode)
        self.episode_candidate_windows = max(24, int(episode_candidate_windows))
        self.episode_encounter_probe_top_k = max(0, int(episode_encounter_probe_top_k))
        self.route_min_distance_m = max(500.0, float(route_min_distance_m))
        self.route_waypoint_count = max(4, int(route_waypoint_count))
        self.route_candidate_goals = max(24, int(route_candidate_goals))
        self.curriculum_enabled = bool(curriculum_enabled)
        self.curriculum_episodes_per_stage = max(1, int(curriculum_episodes_per_stage))
        self.curriculum_max_stage = max(1, int(curriculum_max_stage))
        self.curriculum_candidate_windows = max(8, int(curriculum_candidate_windows))
        self.curriculum_probe_window_ms = max(10_000, int(curriculum_probe_window_ms))
        self.target_lazy_load = target_lazy_load
        self.target_sliding_window_ms = max(60_000, int(target_sliding_window_ms))
        self.target_ttl_ms = max(
            self.target_sliding_window_ms + 60_000,
            int(target_ttl_ms),
        )
        self._curriculum_last_selection: dict[str, Any] | None = None

        # Database connection parameters
        self.db_config = {
            "host": db_host,
            "port": db_port,
            "database": db_name,
            "user": db_user,
            "password": db_password,
        }

        # Will be initialized on first reset
        self._backend: Backend | None = None
        self._projector: Projector | None = None
        self._waterway_map: WaterwayMap | None = None
        self._target_manager: TargetManager | None = None
        self._route_tracker: RouteTracker | None = None

        # Performance optimization components
        self._distance_field: DistanceField | None = None
        self._viewport_manager: ViewportManager | None = None
        self._viewport_predictor: ViewportPredictor | None = None

        # Episode state
        self._episode_start_ms: int = 0
        self._episode_end_ms: int = 0
        self._current_episode_duration_ms: int = self.episode_duration_ms
        self._area_info = None
        self._loaded_scenario: LoadedScenario | None = None
        self._last_window_selection: dict[str, Any] | None = None
        self._last_route_metadata: dict[str, Any] | None = None
        self._prev_ego_speed: float | None = None
        self._prev_ego_rot: float | None = None
        self._prev_ego_accel: float = 0.0

        super().__init__(config=config, render_mode=render_mode, **kwargs)

    def _ensure_backend(self) -> None:
        """Ensure backend is connected (DB or local fallback)."""
        if self._backend is None:
            from ..backends.factory import backend_config_from_env, create_backend

            # Start from env vars (respects WATERWAY_BACKEND=local etc.)
            config = backend_config_from_env()

            # Override DB params from constructor if provided
            config.db_host = self.db_config["host"]
            config.db_port = self.db_config["port"]
            config.db_name = self.db_config["database"]
            config.db_user = self.db_config["user"]
            if self.db_config["password"] is not None:
                config.db_password = self.db_config["password"]

            self._backend = create_backend(config)

    def _initialize_scenario(self, options: dict[str, Any] | None) -> None:
        """Initialize scenario from backend and optional scenario JSON."""
        # Handle options
        if options:
            if "area_id" in options:
                self.area_id = options["area_id"]
            if "scenario_id" in options:
                self.scenario_id = options["scenario_id"]

        # Resolve scenario file (if provided), then override area by scenario.
        self._loaded_scenario = None
        if self.scenario_id:
            try:
                self._loaded_scenario = load_scenario(self.scenario_id)
            except Exception as e:
                raise ValueError(f"Failed to load scenario '{self.scenario_id}': {e}") from e
            self.area_id = self._loaded_scenario.area_id

        # Connect to database
        self._ensure_backend()

        # Get area info
        self._area_info = self._backend.get_training_area(self.area_id)
        if self._area_info is None:
            raise ValueError(f"Training area not found: {self.area_id}")

        logger.info(f"Initializing scenario in {self.area_id}: {self._area_info.name}")

        # Create projector centered on area
        self._projector = Projector(
            origin_lon=self._area_info.center_lon,
            origin_lat=self._area_info.center_lat,
        )

        # Load waterway boundary
        boundary_wgs84 = self._backend.get_enc_boundary(self.area_id)
        if boundary_wgs84 is not None:
            self._waterway_map = WaterwayMap.from_wgs84_polygon(
                boundary_wgs84,
                self._projector,
                name=self._area_info.name,
            )
            # Initialize distance field for fast boundary queries
            boundary_local = np.array([
                self._projector.to_local(lon, lat) for lon, lat in boundary_wgs84
            ])
            if self.replay_mode == "legacy":
                self._init_distance_field(boundary_local)
        else:
            # Create simple rectangular boundary from area bounds
            self._waterway_map = self._create_simple_boundary()
            # Initialize distance field with simple boundary
            if self.replay_mode == "legacy":
                self._init_distance_field(self._waterway_map.boundary)

        if self.replay_mode == "asof":
            from ..maps.chart_context import ChartContext

            self._chart = ChartContext(self.area_id, self._projector)
            self._waterway_map.chart = self._chart
            # A cached outer-boundary field cannot represent interior land.
            self._distance_field = None

        # Resolve episode time window.
        t_min, t_max = self._backend.get_time_range(self.area_id)
        self._episode_start_ms, self._episode_end_ms = self._resolve_episode_window(t_min, t_max)
        self._current_episode_duration_ms = max(1, self._episode_end_ms - self._episode_start_ms)

        logger.info(
            "Episode time range: %s - %s (duration_s=%.1f)",
            self._episode_start_ms,
            self._episode_end_ms,
            self._current_episode_duration_ms / 1000.0,
        )

        allowed_mmsi: set[int] | None = None
        if self._loaded_scenario and self._loaded_scenario.target_mmsis:
            allowed_mmsi = set(self._loaded_scenario.target_mmsis)

        # Initialize target manager
        backend_name = type(self._backend).__name__.lower()
        lazy_load_targets = (
            backend_name == "localbackend"
            if self.target_lazy_load is None
            else bool(self.target_lazy_load)
        )
        self._target_manager = TargetManager(
            backend=self._backend,
            area_id=self.area_id,
            projector=self._projector,
            t_start_ms=self._episode_start_ms,
            t_end_ms=self._episode_end_ms,
            max_targets=self.config.observation.top_k_targets,
            max_range=self.config.observation.max_distance,
            allowed_mmsi=allowed_mmsi,
            lazy_load=lazy_load_targets,
            keep_singletons=self.replay_mode == "asof",
            sliding_window_ms=self.target_sliding_window_ms,
            ttl_ms=self.target_ttl_ms,
            interpolation_method=self.ais_interpolation_method,
            interpolation_max_turn_rate_deg_s=self.ais_max_turn_rate_deg_s,
            interpolation_max_acceleration_mps2=self.ais_max_acceleration_mps2,
        )

        # Initialize viewport manager for performance
        # Get map bounds
        min_x, min_y = self._projector.to_local(self._area_info.min_lon, self._area_info.min_lat)
        max_x, max_y = self._projector.to_local(self._area_info.max_lon, self._area_info.max_lat)
        bounds = (min_x, min_y, max_x, max_y)

        self._viewport_manager = ViewportManager(
            viewport_radius=self.config.observation.max_distance,
            max_targets=self.config.observation.top_k_targets,
            threat_radius=2000.0,  # 2km for CPA/TCPA calculation
            bounds=bounds,
        )

        # Initialize viewport predictor for prefetching
        self._viewport_predictor = ViewportPredictor(lookahead_time=5.0)

        # Initialize ego ship
        self._init_ego_ship()
        if self._chart and not self._waterway_map.is_navigable(self._ego_state.position):
            if self._loaded_scenario is not None:
                raise ValueError("Scenario starts outside the chart water mask")
            x, y = self._sample_navigable_position(0., 1.)
            self._ego_state.position = Position(x, y)
            if not self._waterway_map.is_navigable(self._ego_state.position):
                raise ValueError("Cannot find a valid water start")

        # Create route
        self._create_route()

        # Initialize route tracker
        if self._route:
            self._route_tracker = RouteTracker(self._route)

        # Update targets for initial position
        self._update_targets()
        self._update_state_snapshot()

    def _resolve_episode_window(self, t_min: int, t_max: int) -> tuple[int, int]:
        """Resolve episode start/end timestamps from random sampling or scenario."""
        self._last_window_selection = None
        if self._loaded_scenario is None:
            start = self._select_episode_start_ms(t_min, t_max)
            end = min(int(t_max), start + self.episode_duration_ms)
            if end <= start:
                end = start + 1
            return int(start), int(end)

        raw_start = int(self._loaded_scenario.start_timestamp_ms)
        raw_end = int(self._loaded_scenario.end_timestamp_ms)
        if raw_end <= raw_start:
            raise ValueError(
                f"Invalid scenario window in {self._loaded_scenario.path}: "
                f"start={raw_start}, end={raw_end}"
            )

        start = max(int(t_min), raw_start)
        end = min(int(t_max), raw_end)
        if end <= start:
            raise ValueError(
                f"Scenario time window outside area data range for {self.area_id}. "
                f"scenario=[{raw_start}, {raw_end}], area=[{t_min}, {t_max}]"
            )
        return int(start), int(end)

    def _select_episode_start_ms(self, t_min: int, t_max: int) -> int:
        """Select episode start with traffic-aware or curriculum-aware sampling."""
        if t_max - t_min <= self.episode_duration_ms:
            self._last_window_selection = {
                "mode": "full_range",
                "candidate_windows": 1,
                "unique_ships": 0,
                "encounter_score": 0,
                "close_pairs": 0,
                "start_ms": int(t_min),
            }
            return int(t_min)

        rng = self._rng if self._rng else np.random.default_rng()
        latest_start = int(t_max - self.episode_duration_ms)
        self._curriculum_last_selection = None

        # Fast path: density- and encounter-aware sampling for real-data benchmark episodes.
        if not self.curriculum_enabled:
            n_candidates = self.episode_candidate_windows
            best_start = int(rng.integers(t_min, latest_start))
            density_candidates: list[dict[str, Any]] = []

            for _ in range(n_candidates):
                start = int(rng.integers(t_min, latest_start))
                end = start + self.episode_duration_ms
                try:
                    ships = self._backend.get_ships_in_area(self.area_id, start, end)
                except Exception:
                    ships = []
                density_candidates.append(
                    {
                        "start_ms": start,
                        "ship_count": len(ships),
                        "ships": ships,
                        "encounter_score": 0,
                        "dominant_encounter": "none",
                        "close_pairs": 0,
                    }
                )

            if not density_candidates:
                return int(rng.integers(t_min, latest_start))

            probe_count = min(
                self.episode_encounter_probe_top_k,
                len(density_candidates),
            )
            if probe_count > 0:
                densest = sorted(
                    density_candidates,
                    key=lambda c: c["ship_count"],
                    reverse=True,
                )[:probe_count]
                for candidate in densest:
                    start = int(candidate["start_ms"])
                    encounter = self._estimate_window_encounter(
                        start,
                        start + self.episode_duration_ms,
                        candidate["ships"],
                        rng,
                    )
                    candidate["encounter_score"] = int(encounter["score"])
                    candidate["dominant_encounter"] = encounter["dominant"]
                    candidate["close_pairs"] = int(encounter["close_pairs"])

            def score_window(candidate: dict[str, Any]) -> tuple[float, float, float]:
                return (
                    float(candidate["encounter_score"]) * 12.0
                    + float(candidate["close_pairs"]) * 1.5
                    + float(candidate["ship_count"]),
                    float(candidate["ship_count"]),
                    rng.random(),
                )

            best = max(density_candidates, key=score_window)
            best_start = int(best["start_ms"])
            self._last_window_selection = {
                "mode": "traffic_encounter",
                "candidate_windows": int(n_candidates),
                "probed_windows": int(probe_count),
                "unique_ships": int(best["ship_count"]),
                "encounter_score": int(best["encounter_score"]),
                "dominant_encounter": best["dominant_encounter"],
                "close_pairs": int(best["close_pairs"]),
                "start_ms": best_start,
            }

            logger.info(
                "Episode window selected with real-data benchmark sampling: "
                "unique_ships=%s, encounter_score=%s, close_pairs=%s, start_ms=%s",
                best["ship_count"],
                best["encounter_score"],
                best["close_pairs"],
                best_start,
            )
            return best_start

        # Curriculum path: stratify by density + encounter complexity and stage progression.
        candidates: list[dict[str, Any]] = []
        for _ in range(self.curriculum_candidate_windows):
            start = int(rng.integers(t_min, latest_start))
            end = start + self.episode_duration_ms
            try:
                ships = self._backend.get_ships_in_area(self.area_id, start, end)
            except Exception:
                ships = []
            encounter = self._estimate_window_encounter(start, end, ships, rng)
            candidates.append(
                {
                    "start_ms": start,
                    "ship_count": len(ships),
                    "encounter_score": int(encounter["score"]),
                    "dominant_encounter": encounter["dominant"],
                    "close_pairs": int(encounter["close_pairs"]),
                }
            )

        if not candidates:
            return int(rng.integers(t_min, latest_start))

        ship_counts = np.array([c["ship_count"] for c in candidates], dtype=float)
        if len(ship_counts) >= 3:
            q_low, q_high = np.percentile(ship_counts, [33, 66])
        else:
            q_low, q_high = float(np.min(ship_counts)), float(np.max(ship_counts))

        for c in candidates:
            if c["ship_count"] <= q_low:
                c["density_tier"] = 0
            elif c["ship_count"] <= q_high:
                c["density_tier"] = 1
            else:
                c["density_tier"] = 2

        stage = self._get_curriculum_stage()
        if stage == 0:
            pool = [
                c for c in candidates if c["density_tier"] <= 0 and c["encounter_score"] <= 2
            ]
            if not pool:
                pool = [c for c in candidates if c["density_tier"] <= 1]
            ranked = sorted(pool or candidates, key=lambda c: (c["encounter_score"], c["ship_count"]))
        elif stage == 1:
            pool = [
                c
                for c in candidates
                if c["density_tier"] <= 1 and c["encounter_score"] <= 6 and c["ship_count"] >= 2
            ]
            if not pool:
                pool = candidates
            ranked = sorted(
                pool,
                key=lambda c: (
                    abs(c["density_tier"] - 1),
                    abs(c["encounter_score"] - 4),
                    -c["ship_count"],
                ),
            )
        else:
            pool = [
                c
                for c in candidates
                if c["density_tier"] >= 1 and c["encounter_score"] >= 2 and c["ship_count"] >= 4
            ]
            if not pool:
                pool = candidates
            ranked = sorted(
                pool,
                key=lambda c: (-c["density_tier"], -c["encounter_score"], -c["ship_count"]),
            )

        top_k = min(5, len(ranked))
        selected = ranked[int(rng.integers(0, top_k))]
        self._curriculum_last_selection = {
            "enabled": True,
            "stage": int(stage + 1),
            "max_stage": int(self.curriculum_max_stage),
            "density_tier": int(selected["density_tier"]),
            "ship_count": int(selected["ship_count"]),
            "encounter_score": int(selected["encounter_score"]),
            "dominant_encounter": selected["dominant_encounter"],
            "start_ms": int(selected["start_ms"]),
        }
        self._last_window_selection = {
            "mode": "curriculum",
            "candidate_windows": int(self.curriculum_candidate_windows),
            "unique_ships": int(selected["ship_count"]),
            "encounter_score": int(selected["encounter_score"]),
            "dominant_encounter": selected["dominant_encounter"],
            "close_pairs": int(selected["close_pairs"]),
            "start_ms": int(selected["start_ms"]),
        }
        logger.info(
            "Curriculum episode window selected: stage=%s/%s, density_tier=%s, ships=%s, "
            "encounter=%s, start_ms=%s",
            stage + 1,
            self.curriculum_max_stage,
            selected["density_tier"],
            selected["ship_count"],
            selected["dominant_encounter"],
            selected["start_ms"],
        )
        return int(selected["start_ms"])

    def _get_curriculum_stage(self) -> int:
        """Get current curriculum stage index (0-based)."""
        if not self.curriculum_enabled:
            return 0
        episode_idx = max(0, int(self._episode_count) - 1)
        stage = episode_idx // self.curriculum_episodes_per_stage
        return int(min(stage, self.curriculum_max_stage - 1))

    def _estimate_window_encounter(
        self,
        start_ms: int,
        end_ms: int,
        ships: list[int],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Estimate encounter complexity in a window from AIS kinematics."""
        if self._projector is None or self._backend is None:
            return {"score": 0, "dominant": "none", "close_pairs": 0}

        if not ships:
            return {"score": 0, "dominant": "none", "close_pairs": 0}

        probe_time = int(start_ms + (end_ms - start_ms) * 0.5)
        half_window = max(10_000, self.curriculum_probe_window_ms // 2)

        ship_subset = list(ships)
        if len(ship_subset) > 28:
            sample_idx = rng.choice(len(ship_subset), size=28, replace=False)
            ship_subset = [ship_subset[int(i)] for i in sample_idx]

        try:
            records = self._backend.get_ais_records(
                self.area_id,
                probe_time - half_window,
                probe_time + half_window,
                mmsi_list=ship_subset,
            )
        except Exception:
            return {"score": 0, "dominant": "none", "close_pairs": 0}

        if not records:
            return {"score": 0, "dominant": "none", "close_pairs": 0}

        nearest_by_ship: dict[int, AISRecord] = {}
        nearest_dist: dict[int, int] = {}
        for rec in records:
            d = abs(int(rec.timestamp_ms) - probe_time)
            old = nearest_dist.get(int(rec.mmsi))
            if old is None or d < old:
                nearest_by_ship[int(rec.mmsi)] = rec
                nearest_dist[int(rec.mmsi)] = d

        states = []
        for rec in nearest_by_ship.values():
            x, y = self._projector.to_local(float(rec.longitude), float(rec.latitude))
            heading = rec.cog if rec.cog is not None else rec.heading
            if heading is None:
                heading = 0.0
            states.append((float(x), float(y), float(heading) % 360.0))

        n = len(states)
        if n < 2:
            return {"score": 0, "dominant": "none", "close_pairs": 0}

        head_on = 0
        crossing = 0
        overtaking = 0
        close_pairs = 0

        for i in range(n):
            x_i, y_i, h_i = states[i]
            for j in range(i + 1, n):
                x_j, y_j, h_j = states[j]
                dx = x_j - x_i
                dy = y_j - y_i
                dist = float(np.hypot(dx, dy))
                if dist > 2500.0:
                    continue

                close_pairs += 1
                bearing_ij = (float(np.degrees(np.arctan2(dx, dy))) + 360.0) % 360.0
                rel_bearing = (bearing_ij - h_i + 180.0) % 360.0 - 180.0
                rel_course = abs((h_j - h_i + 180.0) % 360.0 - 180.0)

                if rel_course >= 150.0 and abs(rel_bearing) <= 20.0:
                    head_on += 1
                elif rel_course <= 25.0 and abs(rel_bearing) >= 112.5:
                    overtaking += 1
                elif 15.0 < rel_course < 165.0:
                    crossing += 1

        score = int(head_on * 3 + crossing * 2 + overtaking)
        dominant = "none"
        if score > 0:
            dominant = max(
                {
                    "head_on": head_on,
                    "crossing": crossing,
                    "overtaking": overtaking,
                }.items(),
                key=lambda kv: kv[1],
            )[0]

        return {
            "score": score,
            "dominant": dominant,
            "close_pairs": close_pairs,
        }

    def _create_simple_boundary(self) -> WaterwayMap:
        """Create a simple rectangular boundary from area bounds."""
        min_x, min_y = self._projector.to_local(self._area_info.min_lon, self._area_info.min_lat)
        max_x, max_y = self._projector.to_local(self._area_info.max_lon, self._area_info.max_lat)

        boundary = np.array(
            [
                [min_x, min_y],
                [max_x, min_y],
                [max_x, max_y],
                [min_x, max_y],
                [min_x, min_y],
            ]
        )

        return WaterwayMap(
            boundary=boundary,
            projector=self._projector,
            name=self._area_info.name,
        )

    def _init_distance_field(self, boundary_local: np.ndarray) -> None:
        """Initialize distance field for fast boundary distance queries.

        Args:
            boundary_local: Boundary polygon in local coordinates (meters)
        """
        from pathlib import Path

        # Try to load cached distance field
        cache_dir = Path.home() / ".cache" / "waterway_env" / "distance_fields"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{self.area_id}_df.npz"

        # Get bounds from boundary
        min_x, min_y = boundary_local.min(axis=0)
        max_x, max_y = boundary_local.max(axis=0)
        # Add margin
        margin = 500.0
        bounds = (min_x - margin, min_y - margin, max_x + margin, max_y + margin)

        if cache_path.exists():
            try:
                self._distance_field = DistanceField.load(cache_path)
                logger.info(f"Loaded cached distance field from {cache_path}")
                return
            except Exception as e:
                logger.warning(f"Failed to load cached distance field: {e}")

        # Compute new distance field
        logger.info("Computing distance field (one-time cost)...")
        self._distance_field = DistanceField(bounds=bounds, resolution=10.0)
        self._distance_field.compute_from_polygon(boundary_local)

        # Save to cache
        try:
            self._distance_field.save(cache_path)
            logger.info(f"Saved distance field to cache: {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to save distance field to cache: {e}")

    def _init_ego_ship(self) -> None:
        """Initialize ego ship at a safe starting position."""
        rng = self._rng if self._rng else np.random.default_rng()

        scenario_spawn = self._spawn_from_scenario()
        if scenario_spawn is not None:
            start_x, start_y, ego_heading, ego_speed = scenario_spawn
        else:
            ego_speed = self.config.ego.init_speed

        # Prefer a traffic-aware spawn so the episode contains AIS encounters.
        # This improves both training signal quality and demo visibility.
        if scenario_spawn is None:
            traffic_spawn = self._sample_traffic_aware_spawn(rng)
            if traffic_spawn is not None:
                start_x, start_y, ego_heading = traffic_spawn
            else:
                channel = self._load_channel_geometry()

                if channel:
                    # Spawn within fairway bounds
                    # Y: lower 5-25% of fairway (southern end for upstream start)
                    y_range = channel["max_y"] - channel["min_y"]
                    y_low = channel["min_y"] + y_range * 0.05
                    y_high = channel["min_y"] + y_range * 0.25

                    # X: RIGHT side of channel when heading downstream (~173° = south)
                    # Facing south: right = west = lower X values
                    margin = channel["width"] * 0.15
                    x_low = channel["min_x"] + margin
                    x_high = channel["center_x"]

                    start_x = float(rng.uniform(x_low, x_high))
                    start_y = float(rng.uniform(y_low, y_high))

                    # Heading = downstream direction ± small jitter
                    ego_heading = (channel["downstream_bearing"] + rng.uniform(-5, 5)) % 360
                else:
                    # Fallback to existing behavior
                    start_x, start_y = self._sample_navigable_position(
                        y_fraction_low=0.05,
                        y_fraction_high=0.22,
                    )
                    ego_heading = rng.uniform(350, 370) % 360

        vx, vy = velocity_from_speed_heading(ego_speed, ego_heading)

        self._ego_state = ShipState(
            position=Position(start_x, start_y),
            velocity=Velocity(vx, vy),
            heading=ego_heading,
            rot=0.0,
            dimensions=ShipDimensions(
                length=self.config.ego.length,
                width=self.config.ego.width,
            ),
        )
        self._prev_ego_speed = float(self._ego_state.speed)
        self._prev_ego_rot = float(self._ego_state.rot)
        self._prev_ego_accel = 0.0

    def _spawn_from_scenario(self) -> tuple[float, float, float, float] | None:
        """Get deterministic ego spawn from scenario file if available."""
        scenario = self._loaded_scenario
        if scenario is None or scenario.ego_start_pos is None:
            return None
        if self._projector is None or self._waterway_map is None:
            return None

        lon_or_x, lat_or_y = scenario.ego_start_pos

        # Heuristic: if values look like lon/lat, project from WGS84 to local ENU.
        if -180.0 <= lon_or_x <= 180.0 and -90.0 <= lat_or_y <= 90.0:
            x, y = self._projector.to_local(float(lon_or_x), float(lat_or_y))
        else:
            x, y = float(lon_or_x), float(lat_or_y)

        x, y = self._snap_to_navigable(x, y)
        heading = (
            float(scenario.ego_start_heading)
            if scenario.ego_start_heading is not None
            else float(self.config.ego.init_heading)
        ) % 360.0
        speed = (
            float(scenario.ego_start_speed)
            if scenario.ego_start_speed is not None
            else float(self.config.ego.init_speed)
        )
        return float(x), float(y), float(heading), float(speed)

    def _sample_traffic_aware_spawn(self, rng: np.random.Generator) -> tuple[float, float, float] | None:
        """Sample ego spawn near active AIS traffic to increase encounter likelihood."""
        if self._target_manager is None or self._waterway_map is None:
            return None

        if self._chart:
            traffic_states = [t.state for t in self._target_manager.asof(self._episode_start_ms)]
        else:
            probe_time_ms = self._episode_start_ms + min(180_000, self._current_episode_duration_ms // 3)
            traffic_states = self._target_manager.get_all_ships_at_time(probe_time_ms)
        if not traffic_states:
            return None

        # Try multiple random candidate ships until we find a navigable spawn.
        indices = rng.permutation(len(traffic_states))
        for idx in indices[: min(40, len(indices))]:
            ship = traffic_states[int(idx)]
            ship_heading = float(getattr(ship, "heading", 0.0)) % 360.0
            h = np.radians(ship_heading)

            # Place ego a short distance behind and slightly offset from an AIS ship.
            follow_dist = float(rng.uniform(220.0, 420.0))
            lateral = float(rng.uniform(-70.0, 70.0))
            fx, fy = np.sin(h), np.cos(h)  # nautical forward vector
            rx, ry = np.cos(h), -np.sin(h)  # starboard unit vector

            pos = ship.position if self._chart else ship
            x = float(pos.x - follow_dist * fx + lateral * rx)
            y = float(pos.y - follow_dist * fy + lateral * ry)
            x, y = self._snap_to_navigable(x, y)

            p = Position(x, y)
            if not self._waterway_map.is_navigable(p):
                continue
            if self._waterway_map.distance_to_boundary(p) < max(40.0, self.config.ego.width * 1.4):
                continue

            ego_heading = (ship_heading + float(rng.uniform(-8.0, 8.0))) % 360.0
            return x, y, ego_heading

        return None


    def _sample_navigable_position(
        self,
        y_fraction_low: float,
        y_fraction_high: float,
        min_boundary_margin_m: float | None = None,
        max_trials: int = 400,
    ) -> tuple[float, float]:
        """Sample a navigable point inside boundary with margin to shore.

        Args:
            y_fraction_low: Lower fraction in bbox for Y sampling.
            y_fraction_high: Upper fraction in bbox for Y sampling.
            min_boundary_margin_m: Optional minimum inside-boundary margin.
            max_trials: Rejection sampling trials.
        """
        rng = self._rng if self._rng else np.random.default_rng()
        bbox = self._waterway_map.get_bounding_box()
        min_x, min_y, max_x, max_y = bbox
        y0 = min_y + (max_y - min_y) * y_fraction_low
        y1 = min_y + (max_y - min_y) * y_fraction_high

        if min_boundary_margin_m is None:
            min_boundary_margin_m = max(40.0, float(self.config.ego.width) * 1.5)

        best_point = None
        best_margin = float("-inf")
        for _ in range(max_trials):
            x = rng.uniform(min_x, max_x)
            y = rng.uniform(y0, y1)
            p = Position(float(x), float(y))
            if not self._waterway_map.is_navigable(p):
                continue

            margin = self._waterway_map.distance_to_boundary(p)
            if margin > best_margin:
                best_margin = margin
                best_point = (float(x), float(y))
            if margin >= min_boundary_margin_m:
                return float(x), float(y)

        # Fallback: choose the best inside point found, else center.
        if best_point is not None:
            return best_point

        cx = (min_x + max_x) * 0.5
        cy = (y0 + y1) * 0.5
        return float(cx), float(cy)

    def _load_channel_geometry(self) -> dict | None:
        """Load fairway polygon from ENC cache to constrain ego spawning."""
        from pathlib import Path

        cache_path = (
            Path(__file__).parent.parent / "data" / "enc_cache" / f"{self.area_id}.geojson"
        )
        if not cache_path.exists() or self._projector is None:
            return None

        import json
        with open(cache_path) as f:
            geojson = json.load(f)

        fairways = [
            f for f in geojson.get("features", [])
            if f.get("properties", {}).get("layer") == "fairwy"
            and f.get("geometry", {}).get("type") == "Polygon"
        ]
        if not fairways:
            return None

        # Find largest fairway by vertex count (proxy for area)
        largest = max(fairways, key=lambda f: len(f["geometry"]["coordinates"][0]))
        coords_wgs84 = largest["geometry"]["coordinates"][0]

        # Convert to local coordinates
        local_coords = [
            self._projector.to_local(lon, lat) for lon, lat in coords_wgs84
        ]

        xs = [c[0] for c in local_coords]
        ys = [c[1] for c in local_coords]

        # Downstream bearing: from northernmost to southernmost point
        north_idx = max(range(len(local_coords)), key=lambda i: local_coords[i][1])
        south_idx = min(range(len(local_coords)), key=lambda i: local_coords[i][1])
        dx = local_coords[south_idx][0] - local_coords[north_idx][0]
        dy = local_coords[south_idx][1] - local_coords[north_idx][1]
        downstream_bearing = (np.degrees(np.arctan2(dx, dy)) + 360) % 360

        return {
            "min_x": min(xs), "max_x": max(xs),
            "min_y": min(ys), "max_y": max(ys),
            "center_x": (min(xs) + max(xs)) / 2,
            "downstream_bearing": downstream_bearing,
            "width": max(xs) - min(xs),
        }

    def _snap_to_navigable(self, x: float, y: float, max_iter: int = 20) -> tuple[float, float]:
        """Move a point toward channel center until it is navigable."""
        p = Position(float(x), float(y))
        if self._waterway_map.is_navigable(p):
            return float(x), float(y)

        bbox = self._waterway_map.get_bounding_box()
        cx = (bbox[0] + bbox[2]) * 0.5
        cy = (bbox[1] + bbox[3]) * 0.5
        px, py = float(x), float(y)
        for _ in range(max_iter):
            px = 0.85 * px + 0.15 * cx
            py = 0.85 * py + 0.15 * cy
            p = Position(px, py)
            if self._waterway_map.is_navigable(p):
                return float(px), float(py)
        return float(cx), float(cy)

    def _sample_navigable_box(
        self,
        x_low: float,
        x_high: float,
        y_low: float,
        y_high: float,
        rng: np.random.Generator,
        min_boundary_margin_m: float | None = None,
        max_trials: int = 200,
    ) -> tuple[float, float] | None:
        """Sample a navigable point inside an arbitrary local-coordinate box."""
        if self._waterway_map is None:
            return None

        if min_boundary_margin_m is None:
            min_boundary_margin_m = max(40.0, float(self.config.ego.width) * 1.5)

        x0, x1 = sorted((float(x_low), float(x_high)))
        y0, y1 = sorted((float(y_low), float(y_high)))
        best_point = None
        best_margin = float("-inf")

        for _ in range(max_trials):
            x = float(rng.uniform(x0, x1))
            y = float(rng.uniform(y0, y1))
            x, y = self._snap_to_navigable(x, y)
            p = Position(x, y)
            if not self._waterway_map.is_navigable(p):
                continue
            margin = float(self._waterway_map.distance_to_boundary(p))
            if margin > best_margin:
                best_margin = margin
                best_point = (x, y)
            if margin >= min_boundary_margin_m:
                return x, y

        return best_point

    def _create_route(self) -> None:
        """Create a long A-to-B route through the real ENC waterway."""
        rng = self._rng if self._rng else np.random.default_rng()

        bbox = self._waterway_map.get_bounding_box()
        min_x, min_y, max_x, max_y = bbox
        width = max_x - min_x
        height = max_y - min_y

        self._last_route_metadata = None
        start = self._ego_state.position
        goal_x, goal_y = self._select_long_route_goal(start, rng)

        # Create intermediate waypoints with small lateral variation. The route
        # stays anchored to far endpoints so agents must learn across a meaningful
        # ENC/AIS slice instead of a short local maneuver.
        n_waypoints = self.route_waypoint_count
        waypoints: list[tuple[float, float]] = []
        dx = goal_x - start.x
        dy = goal_y - start.y
        direct_distance = float(np.hypot(dx, dy))
        lateral_x = -dy / direct_distance if direct_distance > 1e-6 else 0.0
        lateral_y = dx / direct_distance if direct_distance > 1e-6 else 0.0
        lateral_scale = min(0.08 * max(width, height), 350.0)
        for i in range(n_waypoints):
            t = i / (n_waypoints - 1)
            x = start.x + t * dx
            y = start.y + t * dy
            if 0 < i < n_waypoints - 1:
                taper = np.sin(np.pi * t)
                lateral = float(rng.uniform(-lateral_scale, lateral_scale)) * taper
                x += lateral * lateral_x
                y += lateral * lateral_y
            x, y = self._snap_to_navigable(x, y)
            waypoints.append((x, y))

        if self._chart and not self._chart.admissible(np.array([waypoints]))[0]:
            # Reject segments across islands, including crossings between waypoints.
            angles = np.deg2rad(np.arange(0, 360, 5))
            unit = np.stack([np.sin(angles), np.cos(angles)], axis=1)
            origin = np.array([start.x, start.y])
            for length in np.geomspace(direct_distance, 25., 24):
                ends = origin + length * unit
                rays = np.stack([np.broadcast_to(origin, ends.shape), ends], axis=1)
                clear = self._chart.admissible(rays)
                if clear.any():
                    end = ends[clear][np.argmax(unit[clear] @ np.array([dx, dy]))]
                    waypoints = [tuple(pt) for pt in np.linspace(origin, end, n_waypoints)]
                    direct_distance = float(length)
                    break
            else:
                raise ValueError("No land-clear local route at this start")
        self._route = create_route_from_waypoints(waypoints, name="episode_route")
        self._last_route_metadata = {
            "benchmark_mode": self.benchmark_mode,
            "route_length_m": float(self._route.total_length),
            "direct_distance_m": direct_distance,
            "min_requested_distance_m": float(self.route_min_distance_m),
            "waypoint_count": int(len(waypoints)),
            "bbox_width_m": float(width),
            "bbox_height_m": float(height),
        }

    def _select_long_route_goal(
        self,
        start: Position,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        """Select a far navigable goal so A-to-B distance spans the ENC area."""
        bbox = self._waterway_map.get_bounding_box()
        min_x, min_y, max_x, max_y = bbox
        width = max_x - min_x
        height = max_y - min_y
        x_mid = (min_x + max_x) * 0.5
        y_mid = (min_y + max_y) * 0.5
        band = 0.12

        candidates: list[tuple[float, float, float, float]] = []

        def add_candidate(point: tuple[float, float] | None) -> None:
            if point is None:
                return
            x, y = point
            distance = float(np.hypot(x - start.x, y - start.y))
            margin = float(self._waterway_map.distance_to_boundary(Position(x, y)))
            if distance <= 1.0:
                return
            candidates.append((distance + margin * 0.05, distance, x, y))

        # Prefer the opposite longitudinal end of the local ENC area.
        for _ in range(self.route_candidate_goals):
            if height >= width:
                if start.y <= y_mid:
                    y0, y1 = max_y - height * band, max_y
                else:
                    y0, y1 = min_y, min_y + height * band
                point = self._sample_navigable_box(min_x, max_x, y0, y1, rng, max_trials=24)
            else:
                if start.x <= x_mid:
                    x0, x1 = max_x - width * band, max_x
                else:
                    x0, x1 = min_x, min_x + width * band
                point = self._sample_navigable_box(x0, x1, min_y, max_y, rng, max_trials=24)
            add_candidate(point)

        if candidates:
            long_enough = [c for c in candidates if c[1] >= self.route_min_distance_m]
            selected = max(long_enough or candidates, key=lambda item: item[0])
            return float(selected[2]), float(selected[3])

        # Fallback to snapped far corners and side centers.
        fallback_points = [
            (min_x, min_y),
            (min_x, max_y),
            (max_x, min_y),
            (max_x, max_y),
            (x_mid, min_y),
            (x_mid, max_y),
            (min_x, y_mid),
            (max_x, y_mid),
        ]
        for x, y in fallback_points:
            sx, sy = self._snap_to_navigable(x, y)
            add_candidate((sx, sy))

        if candidates:
            selected = max(candidates, key=lambda item: item[0])
            return float(selected[2]), float(selected[3])

        return self._snap_to_navigable(x_mid, max_y if start.y <= y_mid else min_y)

    def _update_targets(self) -> None:
        """Update target ships from AIS data using optimized viewport."""
        if self._target_manager is None or self._ego_state is None:
            return

        current_time_ms = self._episode_start_ms + int(self._current_time * 1000)

        if self._chart:
            from ..ais.coverage import choose_targets

            ego = self._ego_state
            radius = self.config.observation.max_distance
            k = self.config.observation.top_k_targets
            visible = [t for t in self._target_manager.asof(current_time_ms)
                       if t.position.distance_to(ego.position) <= radius]
            visible.sort(key=lambda t: (t.position.distance_to(ego.position), t.mmsi))
            self._all_render_targets = visible
            self._targets = (visible[:k] if self.target_selection == "nearest" else
                             choose_targets(ego, visible, self._chart, k, self.target_selection))
            return

        # Get all trajectories from target manager
        all_trajectories = self._target_manager.get_all_trajectories()

        # Use viewport manager for efficient filtering
        if self._viewport_manager is not None and all_trajectories:
            # Update viewport with all trajectories
            self._viewport_manager.update_targets(all_trajectories, current_time_ms)

            # Update viewport predictor
            if self._viewport_predictor is not None:
                self._viewport_predictor.update(
                    self._ego_state.position.x,
                    self._ego_state.position.y,
                )

            # Query visible targets (prioritized by threat)
            visible_targets = self._viewport_manager.query_viewport(
                self._ego_state.position.x,
                self._ego_state.position.y,
                self._ego_state.velocity.vx,
                self._ego_state.velocity.vy,
                prioritize_threats=True,
            )

            # Convert viewport targets to standard target format
            self._targets = self._convert_viewport_targets(visible_targets)

            # Store ALL visible targets (no top-k limit) for rendering
            all_visible = list(self._viewport_manager.all_visible_targets.values())
            self._all_render_targets = self._convert_viewport_targets(all_visible)
        else:
            # Fallback to standard target manager update
            self._targets = self._target_manager.update(
                current_time_ms,
                self._ego_state.position,
            )

    def _convert_viewport_targets(self, viewport_targets: list[dict]) -> list:
        """Convert viewport manager targets to standard target format.

        Args:
            viewport_targets: List of viewport target dicts

        Returns:
            List of TargetShip objects
        """
        from ..core import Position, ShipDimensions, ShipState, TargetShip, Velocity

        converted = []
        for vp_target in viewport_targets:
            state = ShipState(
                position=Position(x=vp_target["x"], y=vp_target["y"]),
                velocity=Velocity(
                    vx=vp_target["sog"] * np.sin(np.deg2rad(vp_target["cog"])),
                    vy=vp_target["sog"] * np.cos(np.deg2rad(vp_target["cog"])),
                ),
                heading=vp_target["cog"],
                rot=0.0,
                dimensions=ShipDimensions(
                    length=vp_target["ship_length"],
                    width=vp_target["ship_width"],
                ),
            )
            target = TargetShip(
                mmsi=vp_target["mmsi"],
                state=state,
                ship_type=vp_target.get("ship_type", 0),
                ship_name=vp_target.get("ship_name"),
            )
            converted.append(target)

        return converted

    def _build_observation(self) -> np.ndarray:
        """Build observation vector."""
        obs_config = self.config.observation
        top_k = obs_config.top_k_targets

        # Ego features (6)
        ego_obs = np.zeros(6, dtype=np.float32)
        if self._ego_state:
            ego_obs[0] = self._ego_state.position.x / 1000.0
            ego_obs[1] = self._ego_state.position.y / 1000.0
            ego_obs[2] = self._ego_state.velocity.vx / 10.0
            ego_obs[3] = self._ego_state.velocity.vy / 10.0
            ego_obs[4] = self._ego_state.heading / 180.0 - 1.0
            ego_obs[5] = self._ego_state.speed / 15.0

        # Target features (8 per target)
        target_obs = np.zeros(8 * top_k, dtype=np.float32)

        if self._ego_state and self._state_snapshot:
            ego_pos = self._ego_state.position

            # Sort targets by distance
            sorted_pairs = sorted(
                zip(self._targets, self._state_snapshot.cpa_infos),
                key=lambda x: x[0].position.distance_to(ego_pos),
            )

            for i, (target, cpa_info) in enumerate(sorted_pairs[:top_k]):
                offset = i * 8
                rel_x = target.position.x - ego_pos.x
                rel_y = target.position.y - ego_pos.y
                target_obs[offset + 0] = rel_x / 1000.0
                target_obs[offset + 1] = rel_y / 1000.0

                rel_vx = target.velocity.vx - self._ego_state.velocity.vx
                rel_vy = target.velocity.vy - self._ego_state.velocity.vy
                target_obs[offset + 2] = rel_vx / 10.0
                target_obs[offset + 3] = rel_vy / 10.0

                target_obs[offset + 4] = cpa_info.cpa / 500.0
                target_obs[offset + 5] = np.clip(cpa_info.tcpa / 300.0, -3.0, 3.0)

                dist = target.position.distance_to(ego_pos)
                target_obs[offset + 6] = dist / 1000.0
                target_obs[offset + 7] = 1.0  # Valid flag

        # Route features (4)
        route_obs = np.zeros(4, dtype=np.float32)
        if self._ego_state and self._route_tracker:
            progress = self._route_tracker.compute_progress(self._ego_state.position)
            route_obs[0] = progress.progress_fraction
            route_obs[1] = progress.cross_track_error / 200.0

            # Heading to next waypoint
            if progress.current_waypoint_idx < len(self._route.waypoints):
                next_wp = self._route.waypoints[progress.current_waypoint_idx].position
                _, bearing = range_and_bearing(
                    self._ego_state.position.x, self._ego_state.position.y, next_wp.x, next_wp.y
                )
                heading_error = (bearing - self._ego_state.heading + 180) % 360 - 180
                route_obs[2] = heading_error / 180.0
                route_obs[3] = progress.distance_to_next / 500.0

        # Map features (1)
        map_obs = np.zeros(1, dtype=np.float32)
        if self._ego_state:
            # Use fast distance field if available, fallback to waterway_map
            if self._distance_field is not None:
                dist_to_boundary = self._distance_field.query_distance(
                    self._ego_state.position.x,
                    self._ego_state.position.y,
                )
            elif self._waterway_map:
                dist_to_boundary = self._waterway_map.distance_to_boundary(self._ego_state.position)
            else:
                dist_to_boundary = 0.0
            map_obs[0] = dist_to_boundary / 500.0

        obs = np.concatenate([ego_obs, target_obs, route_obs, map_obs])
        return obs.astype(np.float32)

    def _compute_reward(self) -> tuple[float, dict[str, float]]:
        """Compute reward."""
        reward_config = self.config.reward
        terms = {}
        total_reward = 0.0

        if not self._ego_state:
            return 0.0, terms

        # Step penalty
        terms["step"] = reward_config.step_penalty
        total_reward += terms["step"]

        # Progress reward
        if self._route_tracker:
            progress = self._route_tracker.compute_progress(self._ego_state.position)

            # Reward for moving along route
            progress_reward = progress.progress_fraction * reward_config.progress_scale
            terms["progress"] = progress_reward * 0.5
            total_reward += terms["progress"]

            # Penalty for cross-track error
            cte_penalty = abs(progress.cross_track_error) / 200.0 * 0.1
            terms["cross_track"] = -cte_penalty
            total_reward += terms["cross_track"]

        # CPA penalty
        if self._state_snapshot and self._state_snapshot.cpa_infos:
            min_cpa = min(info.cpa for info in self._state_snapshot.cpa_infos)
            if min_cpa < reward_config.safe_cpa_threshold:
                cpa_penalty = (
                    (reward_config.safe_cpa_threshold - min_cpa)
                    / reward_config.safe_cpa_threshold
                    * reward_config.cpa_penalty_scale
                )
                terms["cpa_penalty"] = -cpa_penalty
                total_reward += terms["cpa_penalty"]

        # Boundary penalty
        if self._ego_state:
            # Use fast distance field if available
            if self._distance_field is not None:
                dist_to_boundary = self._distance_field.query_distance(
                    self._ego_state.position.x,
                    self._ego_state.position.y,
                )
            elif self._waterway_map:
                dist_to_boundary = self._waterway_map.distance_to_boundary(self._ego_state.position)
            else:
                dist_to_boundary = 100.0

            if dist_to_boundary < 100:
                boundary_penalty = (100 - dist_to_boundary) / 100.0 * 0.5
                terms["boundary"] = -boundary_penalty
                total_reward += terms["boundary"]

        # Smoothness penalty
        if abs(self._ego_state.rot) > 0:
            smoothness = abs(self._ego_state.rot) / 10.0 * reward_config.heading_smooth_scale
            terms["smoothness"] = -smoothness
            total_reward += terms["smoothness"]

        return total_reward, terms

    def _check_termination(self) -> tuple[bool, bool, str | None]:
        """Check for episode termination."""
        term_config = self.config.termination

        if self._chart and self._ego_state:
            pos = self._ego_state.position
            if any(pos.distance_to(t.position) < term_config.collision_distance
                   for t in self._all_render_targets):
                return True, False, "collision"
            if not self._waterway_map.is_navigable(pos):
                return True, False, "boundary_violation"

        # Time window bound (applies to both random and scenario episodes).
        current_time_ms = self._episode_start_ms + int(self._current_time * 1000)
        if self._episode_end_ms > self._episode_start_ms and current_time_ms >= self._episode_end_ms:
            return False, True, "scenario_time_exhausted"

        # Timeout
        if self._current_step >= self.max_episode_steps:
            return False, True, "timeout"

        if not self._ego_state:
            return True, False, "no_ego_state"

        # Collision with target
        for target in self._targets:
            dist = self._ego_state.position.distance_to(target.position)
            if dist < term_config.collision_distance:
                return True, False, "collision"

        # Boundary violation
        if self._waterway_map:
            if not self._waterway_map.is_navigable(self._ego_state.position):
                return True, False, "boundary_violation"

        # Goal reached
        if self._route_tracker and self._route:
            remaining = self._route_tracker.get_remaining_distance(self._ego_state.position)
            if remaining < term_config.goal_distance_threshold:
                return True, False, "goal_reached"

        return False, False, None

    def _build_info(
        self,
        reward_terms: dict[str, float] | None = None,
        termination_reason: str | None = None,
    ) -> dict[str, Any]:
        """Build info dictionary with area/scenario context."""
        info = super()._build_info(
            reward_terms=reward_terms,
            termination_reason=termination_reason,
        )
        info["replay_mode"] = self.replay_mode
        if self._chart and self._ego_state:
            pos = self._ego_state.position
            info["chart"] = self._chart.describe((pos.x, pos.y))
            info["ais_time_ms"] = self._episode_start_ms + int(self._current_time * 1000)
            info["target_selection"] = self.target_selection
            info["observed_targets"] = len(self._targets)
        info["area_id"] = self.area_id
        info["scenario_id"] = (
            self._loaded_scenario.scenario_id if self._loaded_scenario is not None else self.scenario_id
        )
        info["episode_start_ms"] = int(self._episode_start_ms)
        info["episode_end_ms"] = int(self._episode_end_ms)
        info["episode_duration_s"] = float(self._current_episode_duration_ms / 1000.0)
        info["benchmark_mode"] = self.benchmark_mode
        if self._ego_state is not None:
            info["ego_pos"] = (float(self._ego_state.position.x), float(self._ego_state.position.y))

            if self._distance_field is not None:
                dist_to_boundary = float(
                    self._distance_field.query_distance(
                        self._ego_state.position.x,
                        self._ego_state.position.y,
                    )
                )
            elif self._waterway_map is not None:
                dist_to_boundary = float(self._waterway_map.distance_to_boundary(self._ego_state.position))
            else:
                dist_to_boundary = None

            info["min_boundary_distance"] = dist_to_boundary

            pool = self._all_render_targets if self._chart else self._targets
            if pool:
                min_target_distance = min(
                    self._ego_state.position.distance_to(t.position)
                    for t in pool
                )
                info["min_target_distance"] = float(min_target_distance)
            else:
                info["min_target_distance"] = None

            if self._route_tracker is not None and self._route is not None:
                remaining = self._route_tracker.get_remaining_distance(self._ego_state.position)
                info["distance_to_goal"] = float(remaining)
                info["route_length_m"] = float(self._route.total_length)
                if self._last_route_metadata is not None:
                    info["route"] = dict(self._last_route_metadata)

        nearest_cpa = None
        nearest_tcpa = None
        if self._state_snapshot and self._state_snapshot.cpa_infos:
            nearest = min(self._state_snapshot.cpa_infos, key=lambda c: c.cpa)
            nearest_cpa = float(nearest.cpa)
            nearest_tcpa = float(nearest.tcpa)
        info["nearest_cpa"] = nearest_cpa
        info["nearest_tcpa"] = nearest_tcpa

        colreg_violation, encounter_type = self._estimate_colreg_violation()
        info["colreg_violation"] = bool(colreg_violation)
        if encounter_type is not None:
            info["encounter_type"] = encounter_type

        info.update(self._compute_comfort_metrics())

        if termination_reason is not None:
            from ..termination import get_termination_flags

            reason = termination_reason
            if reason == "scenario_time_exhausted":
                reason = "timeout"
            flags = get_termination_flags(reason)
            flags["collision"] = bool(
                flags.get("target_collision")
                or flags.get("obstacle_collision")
                or flags.get("boundary_collision")
            )
            info["termination_flags"] = flags
            info["terminated"] = not flags.get("timeout", False)
            info["truncated"] = bool(flags.get("timeout", False))

        if self._curriculum_last_selection is not None:
            info["curriculum"] = dict(self._curriculum_last_selection)

        if self._last_window_selection is not None:
            info["episode_window"] = dict(self._last_window_selection)

        return info

    def _compute_comfort_metrics(self) -> dict[str, float | bool]:
        """Compute per-step comfort metrics from ego kinematics."""
        if self._ego_state is None:
            return {
                "ego_accel": 0.0,
                "ego_jerk": 0.0,
                "ego_yaw_rate": 0.0,
                "ego_yaw_accel": 0.0,
                "comfort_cost": 0.0,
                "comfort_violation": False,
            }

        dt = max(1e-6, float(self.dt))
        speed_now = float(self._ego_state.speed)
        rot_now = float(self._ego_state.rot)
        prev_speed = speed_now if self._prev_ego_speed is None else float(self._prev_ego_speed)
        prev_rot = rot_now if self._prev_ego_rot is None else float(self._prev_ego_rot)

        accel = float((speed_now - prev_speed) / dt)
        yaw_accel = float((rot_now - prev_rot) / dt)
        jerk = float((accel - float(self._prev_ego_accel)) / dt)

        comfort_cost = float(
            abs(accel) * 0.40
            + abs(rot_now) * 0.20
            + abs(yaw_accel) * 0.25
            + abs(jerk) * 0.15
        )
        comfort_violation = bool(abs(accel) > 1.8 or abs(yaw_accel) > 3.5 or abs(jerk) > 2.5)

        self._prev_ego_speed = speed_now
        self._prev_ego_rot = rot_now
        self._prev_ego_accel = accel

        return {
            "ego_accel": accel,
            "ego_jerk": jerk,
            "ego_yaw_rate": rot_now,
            "ego_yaw_accel": yaw_accel,
            "comfort_cost": comfort_cost,
            "comfort_violation": comfort_violation,
        }

    @staticmethod
    def _classify_colreg_encounter(
        rel_bearing_deg: float,
        rel_course_deg: float,
    ) -> str:
        """Classify ego-target encounter type for coarse COLREG checks."""
        abs_rb = abs(float(rel_bearing_deg))
        rel_course = abs(float(rel_course_deg))

        if rel_course >= 150.0 and abs_rb <= 20.0:
            return "head_on"
        if rel_course <= 25.0 and abs_rb >= 112.5:
            return "overtaking"
        if 15.0 < rel_course < 165.0:
            return "crossing_starboard" if rel_bearing_deg > 0 else "crossing_port"
        return "none"

    def _estimate_colreg_violation(self) -> tuple[bool, str | None]:
        """Estimate whether current ego action violates a simple COLREG expectation."""
        if self._ego_state is None or self._state_snapshot is None or not self._state_snapshot.cpa_infos:
            return False, None

        target_by_mmsi = {t.mmsi: t for t in self._targets}
        safe_cpa = float(self.config.reward.safe_cpa_threshold)
        candidates = sorted(self._state_snapshot.cpa_infos, key=lambda c: (c.tcpa, c.cpa))

        for cpa_info in candidates:
            if cpa_info.tcpa <= 0 or cpa_info.cpa > safe_cpa * 1.2:
                continue

            target = target_by_mmsi.get(cpa_info.target_mmsi)
            if target is None:
                continue

            _, bearing = range_and_bearing(
                self._ego_state.position.x,
                self._ego_state.position.y,
                target.position.x,
                target.position.y,
            )
            rel_bearing = (bearing - self._ego_state.heading + 180.0) % 360.0 - 180.0
            target_heading = float(target.state.heading)
            rel_course = abs((target_heading - self._ego_state.heading + 180.0) % 360.0 - 180.0)
            encounter_type = self._classify_colreg_encounter(rel_bearing, rel_course)

            if encounter_type in ("head_on", "crossing_starboard"):
                # Give-way in these cases should generally favor starboard maneuver (rot > 0).
                violation = bool(self._ego_state.rot <= 0.0)
            else:
                violation = False

            return violation, encounter_type

        return False, "none"

    def close(self) -> None:
        """Clean up resources."""
        if self._backend:
            self._backend.close()
            self._backend = None
        super().close()

    def _render_rgb_array(self) -> np.ndarray:
        """Render environment to RGB array."""
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.patches import Circle, Polygon
        except ImportError:
            return super()._render_rgb_array()

        width = self.config.render.width
        height = self.config.render.height
        dpi = 100

        fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)

        # Draw boundary
        if self._waterway_map:
            boundary = self._waterway_map.get_boundary_points()
            boundary_patch = Polygon(
                boundary,
                closed=True,
                fill=True,
                facecolor="lightblue",
                edgecolor="blue",
                linewidth=2,
                alpha=0.3,
            )
            ax.add_patch(boundary_patch)

        # Draw route
        if self._route:
            route_x = [wp.position.x for wp in self._route.waypoints]
            route_y = [wp.position.y for wp in self._route.waypoints]
            ax.plot(route_x, route_y, "g--", linewidth=2, alpha=0.7, label="Route")
            ax.scatter(route_x[-1], route_y[-1], s=200, c="green", marker="*", zorder=5)

        # Draw targets
        for target in self._targets:
            circle = Circle(
                (target.position.x, target.position.y),
                radius=target.state.dimensions.length / 2 if target.state.dimensions else 50,
                color="red",
                alpha=0.5,
            )
            ax.add_patch(circle)
            # Velocity arrow
            ax.arrow(
                target.position.x,
                target.position.y,
                target.velocity.vx * 10,
                target.velocity.vy * 10,
                head_width=20,
                head_length=10,
                fc="red",
                ec="red",
                alpha=0.7,
            )

        # Draw ego
        if self._ego_state:
            ego_circle = Circle(
                (self._ego_state.position.x, self._ego_state.position.y),
                radius=self._ego_state.dimensions.length / 2 if self._ego_state.dimensions else 50,
                color="blue",
                alpha=0.7,
            )
            ax.add_patch(ego_circle)
            ax.arrow(
                self._ego_state.position.x,
                self._ego_state.position.y,
                self._ego_state.velocity.vx * 10,
                self._ego_state.velocity.vy * 10,
                head_width=20,
                head_length=10,
                fc="blue",
                ec="blue",
            )

            # Trajectory
            if len(self._trajectory) > 1:
                traj = np.array(self._trajectory[-100:])
                ax.plot(traj[:, 0], traj[:, 1], "b-", alpha=0.5, linewidth=1)

        # Set limits
        if self._waterway_map:
            bbox = self._waterway_map.get_bounding_box()
            margin = 200
            ax.set_xlim(bbox[0] - margin, bbox[2] + margin)
            ax.set_ylim(bbox[1] - margin, bbox[3] + margin)

        ax.set_aspect("equal")
        ax.set_xlabel("X (m) - East")
        ax.set_ylabel("Y (m) - North")
        ax.set_title(f"{self.area_id} | Step: {self._current_step} | Targets: {len(self._targets)}")
        ax.grid(True, alpha=0.3)

        fig.canvas.draw()

        # Use buffer_rgba for newer matplotlib versions
        buf = fig.canvas.buffer_rgba()
        img = np.asarray(buf)
        # Convert RGBA to RGB
        img = img[:, :, :3]

        plt.close(fig)
        return img

    def get_viewport_render_data(self) -> dict[str, Any] | None:
        """Get optimized render data for web visualization.

        Uses viewport manager to provide minimized payload for web rendering.
        Only includes targets within viewport and relevant data.

        Returns:
            Minimized render data dict, or None if viewport manager unavailable
        """
        if self._viewport_manager is None or self._ego_state is None:
            return None

        return self._viewport_manager.get_render_data(
            ego_x=self._ego_state.position.x,
            ego_y=self._ego_state.position.y,
            clip_to_viewport=True,
        )

    def get_performance_stats(self) -> dict[str, Any]:
        """Get performance statistics from optimization components.

        Returns:
            Statistics dictionary with viewport and spatial index metrics
        """
        stats = {}

        if self._viewport_manager is not None:
            stats["viewport"] = self._viewport_manager.get_stats()

        if self._distance_field is not None:
            stats["distance_field"] = {
                "resolution": self._distance_field.resolution,
                "grid_size": (self._distance_field.rows, self._distance_field.cols),
            }

        return stats
