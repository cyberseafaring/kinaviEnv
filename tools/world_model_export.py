"""Export world-model training transitions from waterway-v0 rollouts.

Output schema:
    obs, action, reward, next_obs, done, area_id, encounter_tag

The exporter writes a versioned dataset directory:
    <output_root>/<dataset_name>_<version>/
        - transitions.parquet
        - manifest.json

And updates:
    <output_root>/index.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import waterway_env  # noqa: F401
from waterway_env.datasets.packs import get_training_pack_areas
from waterway_env.eval.protocol import EvalConfig, get_protocol

DEFAULT_OUTPUT_ROOT = Path("waterway_env/data/world_model")
SCHEMA_VERSION = "1.1.0"


@contextmanager
def _temporary_env_var(name: str, value: str) -> Iterator[None]:
    old_value = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if old_value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old_value


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _iso_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _default_version() -> str:
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S")


def _normalize_action(action: np.ndarray | int | float) -> list[float]:
    if isinstance(action, np.ndarray):
        return [float(x) for x in action.reshape(-1).tolist()]
    if isinstance(action, (int, np.integer)):
        return [float(int(action))]
    if isinstance(action, (float, np.floating)):
        return [float(action)]
    return [float(x) for x in np.asarray(action, dtype=np.float32).reshape(-1).tolist()]


def _select_encounter_tag(info: dict[str, Any]) -> str:
    tag = info.get("encounter_type")
    if isinstance(tag, str) and tag:
        return tag
    curriculum = info.get("curriculum")
    if isinstance(curriculum, dict):
        ctag = curriculum.get("dominant_encounter")
        if isinstance(ctag, str) and ctag:
            return ctag
    return "none"


def _make_env_kwargs(area_id: str, env_kwargs: dict[str, Any]) -> dict[str, Any]:
    kwargs = dict(env_kwargs)
    kwargs.pop("area_id", None)
    kwargs.pop("render_mode", None)
    kwargs["area_id"] = area_id
    kwargs["render_mode"] = None
    return kwargs


def _build_legacy_episode_plan(
    areas: list[str],
    episodes_per_area: int,
    seed_base: int,
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for area_idx, area_id in enumerate(areas):
        for episode_idx in range(episodes_per_area):
            plan.append(
                {
                    "episode_idx": len(plan),
                    "seed": int(seed_base + area_idx * 10_000 + episode_idx),
                    "area_id": area_id,
                    "scenario_id": None,
                }
            )
    return plan


def _resolve_protocol_plan(
    protocol: EvalConfig,
    areas: list[str] | None,
    max_episodes: int | None,
) -> list[dict[str, Any]]:
    plan = protocol.get_episode_plan()
    if areas:
        allowed = set(areas)
        plan = [row for row in plan if row.get("area_id") in allowed]
    if max_episodes is not None:
        plan = plan[: max(1, int(max_episodes))]
    return plan


def _build_table(
    obs_rows: list[list[float]],
    action_rows: list[list[float]],
    reward_rows: list[float],
    next_obs_rows: list[list[float]],
    done_rows: list[bool],
    area_rows: list[str],
    encounter_rows: list[str],
) -> pa.Table:
    return pa.Table.from_arrays(
        [
            pa.array(obs_rows, type=pa.list_(pa.float32())),
            pa.array(action_rows, type=pa.list_(pa.float32())),
            pa.array(reward_rows, type=pa.float32()),
            pa.array(next_obs_rows, type=pa.list_(pa.float32())),
            pa.array(done_rows, type=pa.bool_()),
            pa.array(area_rows, type=pa.string()),
            pa.array(encounter_rows, type=pa.string()),
        ],
        names=[
            "obs",
            "action",
            "reward",
            "next_obs",
            "done",
            "area_id",
            "encounter_tag",
        ],
    )


def _load_index(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": "1.0.0", "datasets": []}
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return {"schema_version": "1.0.0", "datasets": []}
    if "datasets" not in data or not isinstance(data["datasets"], list):
        data["datasets"] = []
    if "schema_version" not in data:
        data["schema_version"] = "1.0.0"
    return data


def _save_index(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def export_world_model_dataset(
    *,
    output_root: Path,
    dataset_name: str,
    version: str,
    areas: list[str],
    episodes_per_area: int,
    max_steps: int,
    seed_base: int,
    backend: str = "local",
    overwrite: bool = False,
    env_kwargs: dict[str, Any] | None = None,
    episode_plan: list[dict[str, Any]] | None = None,
    protocol_name: str | None = None,
    protocol_hash: str | None = None,
) -> Path:
    """Export a versioned world-model transition dataset."""
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if not areas and not episode_plan:
        raise ValueError("No areas selected for world-model export.")

    output_root.mkdir(parents=True, exist_ok=True)
    dataset_dir = output_root / f"{dataset_name}_{version}"
    if dataset_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output exists: {dataset_dir}. Use --overwrite or choose another --version."
            )
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    obs_rows: list[list[float]] = []
    action_rows: list[list[float]] = []
    reward_rows: list[float] = []
    next_obs_rows: list[list[float]] = []
    done_rows: list[bool] = []
    area_rows: list[str] = []
    encounter_rows: list[str] = []

    episodes = []
    episodes_generated = 0
    max_observation_dim = 0
    max_action_dim = 0
    env_kwargs = dict(env_kwargs or {})
    plan = episode_plan or _build_legacy_episode_plan(
        areas=areas,
        episodes_per_area=episodes_per_area,
        seed_base=seed_base,
    )
    if not plan:
        raise ValueError("World-model export episode plan is empty.")

    with _temporary_env_var("WATERWAY_BACKEND", backend):
        env_cache: dict[str, gym.Env] = {}
        try:
            for row in plan:
                area_id = str(row.get("area_id") or areas[0])
                if area_id not in env_cache:
                    env_cache[area_id] = gym.make(
                        "waterway-v0",
                        **_make_env_kwargs(area_id, env_kwargs),
                    )
                env = env_cache[area_id]
                seed = int(row.get("seed", seed_base + episodes_generated))
                scenario_id = row.get("scenario_id")
                reset_options: dict[str, Any] = {"area_id": area_id}
                if scenario_id is not None:
                    reset_options["scenario_id"] = scenario_id

                obs, initial = env.reset(seed=seed, options=reset_options)
                env.action_space.seed(seed)
                start_row = len(reward_rows)
                obs_vec = np.asarray(obs, dtype=np.float32).reshape(-1)
                max_observation_dim = max(max_observation_dim, int(obs_vec.shape[0]))

                for _ in range(max_steps):
                    action = env.action_space.sample()
                    action_vec = _normalize_action(action)
                    max_action_dim = max(max_action_dim, len(action_vec))

                    next_obs, reward, terminated, truncated, info = env.step(action)
                    next_vec = np.asarray(next_obs, dtype=np.float32).reshape(-1)
                    done = bool(terminated or truncated)

                    obs_rows.append(obs_vec.tolist())
                    action_rows.append(action_vec)
                    reward_rows.append(float(reward))
                    next_obs_rows.append(next_vec.tolist())
                    done_rows.append(done)
                    area_rows.append(str(area_id))
                    encounter_rows.append(_select_encounter_tag(info))

                    obs_vec = next_vec
                    if done:
                        break

                episodes.append(dict(
                    episode_id=episodes_generated, area_id=area_id, seed=seed,
                    scenario_id=scenario_id, start_row=start_row, stop_row=len(reward_rows),
                    start_ms=initial["episode_start_ms"], dt_s=env.unwrapped.dt,
                    terminated=bool(terminated), truncated=bool(truncated),
                    collector_cut=not done, reason=info.get("termination_reason"),
                ))
                episodes_generated += 1
        finally:
            for env in env_cache.values():
                env.close()

    if not reward_rows:
        raise RuntimeError("World-model export produced zero transitions.")

    transitions_path = dataset_dir / "transitions.parquet"
    table = _build_table(
        obs_rows=obs_rows,
        action_rows=action_rows,
        reward_rows=reward_rows,
        next_obs_rows=next_obs_rows,
        done_rows=done_rows,
        area_rows=area_rows,
        encounter_rows=encounter_rows,
    )
    pq.write_table(table, transitions_path, compression="zstd")

    transitions_hash = _sha256(transitions_path)
    transitions_size = transitions_path.stat().st_size
    created_at = _iso_now()

    manifest = {
        "type": "world_model_dataset",
        "schema_version": SCHEMA_VERSION,
        "dataset_name": dataset_name,
        "dataset_version": version,
        "created_at": created_at,
        "backend": backend,
        "areas": [str(a) for a in areas],
        "protocol_name": protocol_name,
        "protocol_hash": protocol_hash,
        "env_kwargs": env_kwargs,
        "episode_plan_len": int(len(plan)),
        "episodes": episodes,
        "behavior": "uniform_action_space_seeded_per_episode",
        "episode_plan_preview": plan[: min(10, len(plan))],
        "episodes_per_area": int(episodes_per_area),
        "max_steps_per_episode": int(max_steps),
        "seed_base": int(seed_base),
        "episodes_generated": int(episodes_generated),
        "transitions": int(len(reward_rows)),
        "observation_dim": int(max_observation_dim),
        "action_dim_max": int(max_action_dim),
        "fields": [
            "obs",
            "action",
            "reward",
            "next_obs",
            "done",
            "area_id",
            "encounter_tag",
        ],
        "files": {
            "transitions.parquet": {
                "sha256": transitions_hash,
                "size_bytes": transitions_size,
            }
        },
    }
    manifest_path = dataset_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    index_path = output_root / "index.json"
    index_payload = _load_index(index_path)
    entry = {
        "dataset_name": dataset_name,
        "dataset_version": version,
        "path": str(dataset_dir.relative_to(output_root)),
        "created_at": created_at,
        "transitions": int(len(reward_rows)),
        "areas": [str(a) for a in areas],
        "protocol_name": protocol_name,
        "protocol_hash": protocol_hash,
        "sha256": transitions_hash,
    }
    index_payload["datasets"] = [
        e
        for e in index_payload["datasets"]
        if not (
            e.get("dataset_name") == dataset_name
            and e.get("dataset_version") == version
        )
    ]
    index_payload["datasets"].append(entry)
    index_payload["datasets"].sort(
        key=lambda e: (str(e.get("dataset_name", "")), str(e.get("dataset_version", "")))
    )
    _save_index(index_path, index_payload)

    return dataset_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export versioned world-model transitions from waterway-v0."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root directory to place versioned world-model datasets.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="realenc_realais_wm",
        help="Logical dataset name.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Dataset version label (default: UTC timestamp).",
    )
    parser.add_argument(
        "--areas",
        nargs="+",
        default=None,
        help="Area IDs. Default: all areas in training_pack, or protocol plan areas with --protocol.",
    )
    parser.add_argument(
        "--protocol",
        type=str,
        default=None,
        help="Optional EvalConfig protocol name, e.g. real-world-model-v1.",
    )
    parser.add_argument(
        "--protocol-episodes",
        type=int,
        default=None,
        help="Optional cap on protocol episodes for smoke exports.",
    )
    parser.add_argument(
        "--episodes-per-area",
        type=int,
        default=8,
        help="Episodes generated per area when --protocol is not used.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Max transitions per episode. Default: protocol max_episode_steps, else 400.",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=20260305,
        help="Base random seed used for deterministic generation.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="local",
        choices=["local", "auto", "db"],
        help="Backend used during rollout generation.",
    )
    parser.add_argument("--asof", action="store_true",
                        help="Use aligned past-only AIS with ENC land checks outside locked v1.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output directory if dataset_name+version already exists.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    protocol_config: EvalConfig | None = None
    protocol_name: str | None = None
    protocol_hash: str | None = None
    env_kwargs: dict[str, Any] = {}
    episode_plan: list[dict[str, Any]] | None = None

    areas = list(args.areas) if args.areas else None
    if args.protocol:
        protocol_name = str(args.protocol)
        protocol_config = get_protocol(protocol_name)
        protocol_hash = protocol_config.get_hash()
        env_kwargs = dict(protocol_config.env_kwargs)
        episode_plan = _resolve_protocol_plan(
            protocol=protocol_config,
            areas=areas,
            max_episodes=args.protocol_episodes,
        )
        areas = sorted({str(row["area_id"]) for row in episode_plan if row.get("area_id")})
    else:
        areas = areas or get_training_pack_areas()
    if args.asof:
        if args.protocol:
            raise SystemExit("Do not change replay semantics under a locked protocol.")
        env_kwargs["replay_mode"] = "asof"

    if not areas:
        raise SystemExit("No areas available. Ensure training_pack is present.")

    if args.max_steps is not None:
        max_steps = max(1, int(args.max_steps))
    elif protocol_config is not None and protocol_config.max_episode_steps is not None:
        max_steps = max(1, int(protocol_config.max_episode_steps))
    else:
        max_steps = 400

    dataset_dir = export_world_model_dataset(
        output_root=args.output_root,
        dataset_name=str(args.dataset_name),
        version=str(args.version or _default_version()),
        areas=areas,
        episodes_per_area=max(1, int(args.episodes_per_area)),
        max_steps=max_steps,
        seed_base=int(args.seed_base),
        backend=str(args.backend),
        overwrite=bool(args.overwrite),
        env_kwargs=env_kwargs,
        episode_plan=episode_plan,
        protocol_name=protocol_name,
        protocol_hash=protocol_hash,
    )

    print(f"World-model dataset exported: {dataset_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
