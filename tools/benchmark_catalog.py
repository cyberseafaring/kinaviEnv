"""Build a reproducible catalog for the real ENC/AIS benchmark assets."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from waterway_env.datasets.packs import (
    get_sample_pack_dir,
    get_sample_pack_manifest,
    get_training_pack_dir,
    get_training_pack_manifest,
)
from waterway_env.eval.protocol import PROTOCOLS, REAL_AREA_SPLIT_V1


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _safe_read_manifest(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _summarize_pack(pack_dir: Path, manifest: dict[str, Any] | None) -> dict[str, Any]:
    if not manifest:
        return {
            "exists": bool(pack_dir.exists()),
            "path": str(pack_dir),
            "areas": [],
            "area_count": 0,
            "total_ais_records": 0,
            "total_unique_ships": 0,
            "total_time_buckets": 0,
            "split_counts": {},
            "area_summaries": [],
        }

    areas = manifest.get("areas", {})
    split_counts = Counter(str(meta.get("split", "unknown")) for meta in areas.values())
    assignments = {area: split for split, ids in REAL_AREA_SPLIT_V1.items() for area in ids}
    area_summaries = []
    total_records = 0
    total_ships = 0
    total_buckets = 0
    min_time: int | None = None
    max_time: int | None = None

    for area_id, meta in sorted(areas.items()):
        records = int(meta.get("ais_records", 0) or 0)
        ships = int(meta.get("unique_ships", 0) or 0)
        buckets = int(meta.get("time_buckets", 0) or 0)
        total_records += records
        total_ships += ships
        total_buckets += buckets

        time_range = meta.get("time_range_ms") or []
        if len(time_range) == 2:
            t0 = int(time_range[0])
            t1 = int(time_range[1])
            min_time = t0 if min_time is None else min(min_time, t0)
            max_time = t1 if max_time is None else max(max_time, t1)
            span_days = max(0.0, (t1 - t0) / 86_400_000.0)
        else:
            span_days = 0.0

        area_summaries.append(
            {
                "area_id": area_id,
                "split": meta.get("split", "unknown"),
                "protocol_split_v1": assignments.get(area_id),
                "ais_records": records,
                "unique_ships": ships,
                "time_buckets": buckets,
                "time_span_days": round(span_days, 3),
                "enc_cache_features": int(meta.get("enc_cache_features", 0) or 0),
                "bbox_wgs84": meta.get("bbox_wgs84"),
            }
        )

    total_span_days = (
        round(max(0.0, (max_time - min_time) / 86_400_000.0), 3)
        if min_time is not None and max_time is not None
        else 0.0
    )

    return {
        "exists": True,
        "path": str(pack_dir),
        "pack_name": manifest.get("pack_name"),
        "pack_version": manifest.get("pack_version"),
        "schema_version": manifest.get("schema_version"),
        "pack_type": manifest.get("pack_type"),
        "areas": sorted(areas.keys()),
        "area_count": len(areas),
        "total_ais_records": total_records,
        "total_unique_ships": total_ships,
        "total_time_buckets": total_buckets,
        "total_time_span_days": total_span_days,
        "split_counts": dict(sorted(split_counts.items())),
        "split_differences_v1": [r["area_id"] for r in area_summaries
                                 if r["split"] != r["protocol_split_v1"]],
        "area_summaries": area_summaries,
    }


def _summarize_raw_files(path: Path, pattern: str) -> dict[str, Any]:
    files = sorted(path.rglob(pattern)) if path.exists() else []
    total_bytes = sum(p.stat().st_size for p in files if p.is_file())
    return {
        "exists": path.exists(),
        "path": str(path),
        "file_count": len(files),
        "total_size_mb": round(total_bytes / 1024 / 1024, 2),
        "sample_files": [str(p.relative_to(path)) for p in files[:10]],
    }


def _summarize_protocols() -> dict[str, Any]:
    protocols: dict[str, Any] = {}
    for name, config in sorted(PROTOCOLS.items()):
        env_kwargs = dict(config.env_kwargs)
        protocols[name] = {
            "num_episodes": config.num_episodes,
            "base_seed": config.base_seed,
            "max_episode_steps": config.max_episode_steps,
            "area_ids": config.area_ids,
            "area_rotation": config.area_rotation,
            "area_split": config.area_split,
            "seed_matrix_len": len(config.seed_matrix or []),
            "benchmark_mode": env_kwargs.get("benchmark_mode"),
            "episode_duration_s": env_kwargs.get("episode_duration_s"),
            "route_min_distance_m": env_kwargs.get("route_min_distance_m"),
            "route_waypoint_count": env_kwargs.get("route_waypoint_count"),
        }
    return protocols


def _smoke_routes(area_ids: list[str], seed: int, max_areas: int) -> list[dict[str, Any]]:
    import gymnasium as gym

    import waterway_env  # noqa: F401

    old_backend = os.environ.get("WATERWAY_BACKEND")
    os.environ["WATERWAY_BACKEND"] = "local"
    results: list[dict[str, Any]] = []
    try:
        for idx, area_id in enumerate(area_ids[: max(1, max_areas)]):
            env = gym.make(
                "waterway-v0",
                area_id=area_id,
                episode_candidate_windows=24,
                episode_encounter_probe_top_k=0,
                route_candidate_goals=24,
                render_mode=None,
            )
            try:
                _obs, info = env.reset(seed=seed + idx)
                window = info.get("episode_window", {})
                route = info.get("route", {})
                results.append(
                    {
                        "area_id": area_id,
                        "seed": seed + idx,
                        "route_length_m": round(float(info.get("route_length_m", 0.0)), 3),
                        "episode_duration_s": float(info.get("episode_duration_s", 0.0)),
                        "n_targets": int(info.get("n_targets", 0)),
                        "window_unique_ships": int(window.get("unique_ships", 0) or 0),
                        "route_waypoint_count": int(route.get("waypoint_count", 0) or 0),
                    }
                )
            finally:
                env.close()
    finally:
        if old_backend is None:
            os.environ.pop("WATERWAY_BACKEND", None)
        else:
            os.environ["WATERWAY_BACKEND"] = old_backend

    return results


def build_catalog(
    include_route_smoke: bool = False,
    smoke_max_areas: int = 3,
    smoke_seed: int = 2026,
) -> dict[str, Any]:
    """Build a JSON-serializable benchmark catalog."""
    repo = _repo_root()
    sample_pack = _summarize_pack(get_sample_pack_dir(), get_sample_pack_manifest())
    training_pack = _summarize_pack(get_training_pack_dir(), get_training_pack_manifest())
    raw_ais = _summarize_raw_files(repo / "env_local" / "ENC" / "data" / "ais_rawData", "*.tar.gz")
    raw_enc = _summarize_raw_files(repo / "env_local" / "ENC" / "data" / "enc_rawData", "*.000")

    catalog: dict[str, Any] = {
        "schema_version": "1.0.0",
        "repository_root": str(repo),
        "packs": {
            "sample_pack": sample_pack,
            "training_pack": training_pack,
        },
        "raw_sources": {
            "ais": raw_ais,
            "enc": raw_enc,
        },
        "protocols": _summarize_protocols(),
        "recommended_protocols": {
            "drl_evaluation": "real-benchmark-v1",
            "world_model": "real-world-model-v1",
        },
    }

    if include_route_smoke:
        area_ids = training_pack.get("areas") or sample_pack.get("areas") or []
        catalog["route_smoke"] = _smoke_routes(
            list(area_ids),
            seed=int(smoke_seed),
            max_areas=int(smoke_max_areas),
        )

    return catalog


def _print_text(catalog: dict[str, Any]) -> None:
    training = catalog["packs"]["training_pack"]
    sample = catalog["packs"]["sample_pack"]
    raw = catalog["raw_sources"]
    print("WaterwayEnv real-data benchmark catalog")
    print(f"- training_pack: {training['area_count']} areas, {training['total_ais_records']} AIS records, {training['total_unique_ships']} summed area-level ship counts")
    print(f"- sample_pack: {sample['area_count']} areas, {sample['total_ais_records']} AIS records, {sample['total_unique_ships']} summed area-level ship counts")
    for name, pack in catalog["packs"].items():
        if pack.get("split_differences_v1"):
            print(f"- {name}: pack vs REAL_AREA_SPLIT_V1 differs for {pack['split_differences_v1']}")
    print(f"- raw AIS: {raw['ais']['file_count']} files, {raw['ais']['total_size_mb']} MB")
    print(f"- raw ENC: {raw['enc']['file_count']} cells, {raw['enc']['total_size_mb']} MB")
    print("- recommended DRL protocol: real-benchmark-v1")
    print("- recommended world-model protocol: real-world-model-v1")
    if catalog.get("route_smoke"):
        print("- route smoke:")
        for row in catalog["route_smoke"]:
            print(
                f"  {row['area_id']}: route={row['route_length_m']}m, "
                f"targets={row['n_targets']}, window_ships={row['window_unique_ships']}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize real ENC/AIS assets and benchmark protocol coverage."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument(
        "--route-smoke",
        action="store_true",
        help="Reset a few local-backend areas and include route/window evidence.",
    )
    parser.add_argument("--smoke-max-areas", type=int, default=3)
    parser.add_argument("--smoke-seed", type=int, default=2026)
    args = parser.parse_args()

    catalog = build_catalog(
        include_route_smoke=args.route_smoke,
        smoke_max_areas=args.smoke_max_areas,
        smoke_seed=args.smoke_seed,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(catalog, f, indent=2, ensure_ascii=False)

    if args.json:
        print(json.dumps(catalog, indent=2, ensure_ascii=False))
    else:
        _print_text(catalog)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
