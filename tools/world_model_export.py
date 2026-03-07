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

DEFAULT_OUTPUT_ROOT = Path("waterway_env/data/world_model")
SCHEMA_VERSION = "1.0.0"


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
) -> Path:
    """Export a versioned world-model transition dataset."""
    if not areas:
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

    episodes_generated = 0
    max_observation_dim = 0
    max_action_dim = 0

    with _temporary_env_var("WATERWAY_BACKEND", backend):
        for area_idx, area_id in enumerate(areas):
            env = gym.make("waterway-v0", area_id=area_id, render_mode=None)
            try:
                for episode_idx in range(episodes_per_area):
                    seed = int(seed_base + area_idx * 10_000 + episode_idx)
                    obs, _ = env.reset(seed=seed)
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

                    episodes_generated += 1
            finally:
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
        help="Area IDs. Default: all areas in training_pack.",
    )
    parser.add_argument(
        "--episodes-per-area",
        type=int,
        default=8,
        help="Episodes generated per area.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=400,
        help="Max transitions per episode.",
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
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output directory if dataset_name+version already exists.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    areas = list(args.areas) if args.areas else get_training_pack_areas()
    if not areas:
        raise SystemExit("No areas available. Ensure training_pack is present.")

    dataset_dir = export_world_model_dataset(
        output_root=args.output_root,
        dataset_name=str(args.dataset_name),
        version=str(args.version or _default_version()),
        areas=areas,
        episodes_per_area=max(1, int(args.episodes_per_area)),
        max_steps=max(1, int(args.max_steps)),
        seed_base=int(args.seed_base),
        backend=str(args.backend),
        overwrite=bool(args.overwrite),
    )

    print(f"World-model dataset exported: {dataset_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
