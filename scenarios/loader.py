"""Scenario loader for JSON-based real encounter scenarios."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LoadedScenario:
    """Normalized scenario config loaded from JSON."""

    scenario_id: str
    area_id: str
    start_timestamp_ms: int
    end_timestamp_ms: int
    ego_start_pos: tuple[float, float] | None
    ego_start_heading: float | None
    ego_start_speed: float | None
    target_mmsis: list[int]
    path: Path
    raw: dict


def _default_search_dirs() -> list[Path]:
    this_file = Path(__file__).resolve()
    repo_root = this_file.parents[2]
    dirs = [
        repo_root / "scenarios" / "real",
        repo_root / "scenarios",
        this_file.parent / "real",
        this_file.parent,
    ]

    env_dir = os.getenv("WATERWAY_SCENARIO_DIR")
    if env_dir:
        for p in env_dir.split(os.pathsep):
            p = p.strip()
            if p:
                dirs.insert(0, Path(p))

    # Keep order and de-duplicate
    unique: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        key = str(d)
        if key not in seen:
            unique.append(d)
            seen.add(key)
    return unique


def resolve_scenario_path(scenario_id: str, search_dirs: list[Path] | None = None) -> Path:
    """Resolve a scenario id/path to a JSON file."""
    candidate = Path(scenario_id)
    if candidate.is_file():
        return candidate

    base = scenario_id.strip()
    names = [base]
    if not base.endswith(".json"):
        names.append(f"{base}.json")
    replaced = base.replace("/", "_")
    names.append(replaced)
    if not replaced.endswith(".json"):
        names.append(f"{replaced}.json")

    dirs = search_dirs or _default_search_dirs()
    for d in dirs:
        for n in names:
            p = d / n
            if p.is_file():
                return p

    dirs_text = ", ".join(str(d) for d in dirs)
    raise FileNotFoundError(
        f"Scenario not found: {scenario_id}. Searched dirs: {dirs_text}"
    )


def load_scenario(
    scenario_id: str,
    search_dirs: list[Path] | None = None,
) -> LoadedScenario:
    """Load scenario JSON and normalize required fields."""
    path = resolve_scenario_path(scenario_id, search_dirs=search_dirs)
    with open(path) as f:
        raw = json.load(f)

    area_id = raw.get("area_id")
    start_ms = raw.get("start_timestamp_ms")
    end_ms = raw.get("end_timestamp_ms")
    if area_id is None or start_ms is None or end_ms is None:
        raise ValueError(
            f"Invalid scenario file {path}: missing area_id/start_timestamp_ms/end_timestamp_ms"
        )

    ego_pos = raw.get("ego_start_pos")
    if isinstance(ego_pos, list) and len(ego_pos) >= 2:
        ego_pos_tuple: tuple[float, float] | None = (float(ego_pos[0]), float(ego_pos[1]))
    else:
        ego_pos_tuple = None

    targets_raw = raw.get("target_mmsis") or []
    target_mmsis = [int(m) for m in targets_raw]

    return LoadedScenario(
        scenario_id=str(raw.get("scenario_id", scenario_id)),
        area_id=str(area_id),
        start_timestamp_ms=int(start_ms),
        end_timestamp_ms=int(end_ms),
        ego_start_pos=ego_pos_tuple,
        ego_start_heading=float(raw["ego_start_heading"]) if raw.get("ego_start_heading") is not None else None,
        ego_start_speed=float(raw["ego_start_speed"]) if raw.get("ego_start_speed") is not None else None,
        target_mmsis=target_mmsis,
        path=path,
        raw=raw,
    )

