"""Small public checks. Run from the parent of the waterway_env package."""
import json

import gymnasium as gym
import numpy as np
import pytest
import shapely as sh

from waterway_env.ais.asof import asof_target
from waterway_env.ais.coverage import KNOT, closest_indices, select_indices
from waterway_env.backends.base import AISRecord
from waterway_env.core import get_default_config
from waterway_env.core.math import Projector
from waterway_env.maps.chart_context import ChartContext
from waterway_env.tools.chart_action import capture_step
from waterway_env.tools.world_model_export import export_world_model_dataset


def test_report_clock_units_and_expiry():
    p = Projector(121, 31)
    track = [AISRecord(1, 121, 31, 1000, 10, 90), AISRecord(1, 121, 31, 50000, 20, 0)]
    assert asof_target(track, 999, p) is None
    t = asof_target(track, 11000, p)
    assert t.position.x == pytest.approx(100*KNOT)
    assert t.velocity.vx == pytest.approx(10*KNOT)
    assert asof_target(track, 31001, p) is None


def test_marginal_and_empty_masks():
    d = np.array([100, 110, 200])
    gaps = np.array([[1, 400], [2, 400], [400, 3]])
    assert closest_indices(d, gaps, np.array([True, True]), 2).tolist() == [0, 1]
    assert closest_indices(d, gaps, np.array([False, True]), 2).tolist() == [2, 0]
    assert select_indices(d, gaps, np.array([True, True]), 2) == [0, 2]
    assert select_indices(d, gaps, np.array([False, False]), 2) == [0, 1]


def test_land_crossing_between_vertices():
    chart = ChartContext.__new__(ChartContext)
    chart.extent = sh.box(-5, -5, 5, 5)
    chart.lndare = sh.box(-1, -1, 1, 1)
    assert chart.admissible(np.array([[[-2,0],[2,0]], [[-2,2],[2,2]]])).tolist() == [False,True]


def test_chart_ais_and_unobserved_collision(monkeypatch):
    monkeypatch.setenv("WATERWAY_BACKEND", "local")
    cfg = get_default_config()
    cfg.observation.top_k_targets = 2
    env = gym.make("waterway-v0", area_id="area_16", replay_mode="asof",
                   target_selection="closest", config=cfg, episode_encounter_probe_top_k=0,
                   episode_candidate_windows=24, route_candidate_goals=12)
    try:
        obs, info = env.reset(seed=2026)
        base = env.unwrapped
        assert not info["chart"]["on_land"]
        assert obs.shape == (27,)
        points = [[w.position.x, w.position.y] for w in base._route.waypoints]
        assert base._chart.admissible(np.array([points]))[0]
        sample = capture_step(env, "Maintain 5 m/s", np.array([5., 0.], dtype=np.float32))
        assert sample["image"].shape == (384, 384, 3)
        assert sample["next_time_ms"] - sample["time_ms"] == 1000
        assert len(base._targets) <= 2
        from waterway_env.core import TargetShip
        base._targets = []
        base._all_render_targets = [TargetShip(1, base._ego_state)]
        assert base._check_termination() == (True, False, "collision")
    finally:
        env.close()


def test_episode_boundaries(tmp_path):
    path = export_world_model_dataset(output_root=tmp_path, dataset_name="research",
        version="smoke", areas=["area_15"], episodes_per_area=2, max_steps=1,
        seed_base=16, env_kwargs={"replay_mode":"asof","episode_encounter_probe_top_k":0})
    meta = json.loads((path / "manifest.json").read_text())
    assert [(e["start_row"], e["stop_row"]) for e in meta["episodes"]] == [(0, 1), (1, 2)]
    assert all(sum([e["terminated"], e["truncated"], e["collector_cut"]]) >= 1
               for e in meta["episodes"])


def test_split_discrepancies_in_bundled_packs():
    from waterway_env.tools.benchmark_catalog import build_catalog

    catalog = build_catalog()
    for pack in catalog["packs"].values():
        assert pack["split_differences_v1"] == ["area_12", "area_15"]
    assert catalog["protocols"]["real-benchmark-v1"]["area_split"]["test"] == ["area_15", "area_16"]
