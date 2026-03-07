"""Trainability and reusability preflight checks for `waterway_env`."""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

import waterway_env  # noqa: F401
from waterway_env.datasets.packs import (
    TrainingDataLoader,
    get_training_pack_areas,
    validate_sample_pack,
    validate_training_pack,
)
from waterway_env.training.trainer import DRLTrainer, TrainingMode


@dataclass
class TrainabilityReport:
    """Result of trainability checks."""

    checks: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    sb3_checked: bool = False
    sb3_passed: bool = False

    def is_ok(self, strict: bool = False, require_sb3: bool = False) -> bool:
        if self.errors:
            return False
        if strict and self.warnings:
            return False
        if require_sb3 and not self.sb3_passed:
            return False
        return True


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


def _assert_all_finite(array: np.ndarray, name: str) -> None:
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")


def _run_env_rollout(area_id: str, steps: int) -> dict:
    with _temporary_env_var("WATERWAY_BACKEND", "local"):
        env = gym.make("waterway-v0", area_id=area_id, render_mode=None)
        try:
            obs, info = env.reset(seed=42)
            _assert_all_finite(obs, "initial observation")
            transitions = 0
            resets = 0
            for _ in range(steps):
                action = env.action_space.sample()
                obs, _, terminated, truncated, _ = env.step(action)
                _assert_all_finite(obs, "rollout observation")
                transitions += 1
                if terminated or truncated:
                    obs, _ = env.reset()
                    _assert_all_finite(obs, "reset observation")
                    resets += 1
            return {
                "initial_targets": int(info.get("n_targets", 0)),
                "transitions": transitions,
                "resets": resets,
            }
        finally:
            env.close()


def _check_reproducible_reset(area_id: str) -> None:
    with _temporary_env_var("WATERWAY_BACKEND", "local"):
        env1 = gym.make("waterway-v0", area_id=area_id, render_mode=None)
        env2 = gym.make("waterway-v0", area_id=area_id, render_mode=None)
        try:
            obs1, _ = env1.reset(seed=2026)
            obs2, _ = env2.reset(seed=2026)
            _assert_all_finite(obs1, "obs1")
            _assert_all_finite(obs2, "obs2")
            if not np.allclose(obs1, obs2):
                raise ValueError("same seed produced different initial observations")
        finally:
            env1.close()
            env2.close()


def _check_web_payload_runtime(area_id: str) -> None:
    with _temporary_env_var("WATERWAY_BACKEND", "local"):
        env = gym.make("waterway-v0", area_id=area_id, render_mode="web_payload")
        try:
            env.reset(seed=7)
            payload0 = env.render()
            if not isinstance(payload0, dict):
                raise ValueError("render(web_payload) did not return dict")
            if "ego" not in payload0 or "action" not in payload0 or "projection" not in payload0:
                raise ValueError("web payload missing required keys")
            action0 = payload0["action"]
            if not isinstance(action0, dict):
                raise ValueError("web payload action is invalid")

            env.step(env.action_space.sample())
            payload1 = env.render()
            if payload1.get("step", -1) < payload0.get("step", -1):
                raise ValueError("web payload step regressed")
        finally:
            env.close()


def _check_training_data_loader(area_id: str) -> dict:
    loader = TrainingDataLoader(area_id)
    t_min, t_max = loader.get_time_range()
    ship_count = loader.get_ship_count()
    if t_max < t_min:
        raise ValueError(f"{area_id} time_range_ms invalid: {t_min}>{t_max}")
    if ship_count <= 0:
        raise ValueError(f"{area_id} has zero ships")
    mid = int((t_min + t_max) // 2)
    ships = loader.get_ships_at_time(mid)
    return {
        "ship_count": ship_count,
        "time_range_ms": (t_min, t_max),
        "ships_mid": len(ships),
    }


def _check_random_trainer(area_id: str, timesteps: int) -> dict:
    with _temporary_env_var("WATERWAY_BACKEND", "local"):
        env = gym.make("waterway-v0", area_id=area_id, render_mode=None)
        try:
            trainer = DRLTrainer(
                env=env,
                algorithm="Random",
                total_timesteps=timesteps,
                mode=TrainingMode.RANDOM,
            )
            result = trainer.train()
            if result.get("status") != "completed":
                raise ValueError(f"random trainer status={result.get('status')}")
            return result
        finally:
            env.close()


def _check_sb3_ppo(area_id: str, timesteps: int) -> None:
    from stable_baselines3 import PPO

    with _temporary_env_var("WATERWAY_BACKEND", "local"):
        env = gym.make("waterway-v0", area_id=area_id, render_mode=None)
        try:
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=3e-4,
                n_steps=32,
                batch_size=32,
                n_epochs=1,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.0,
                vf_coef=0.5,
                max_grad_norm=0.5,
                verbose=0,
            )
            model.learn(total_timesteps=timesteps, progress_bar=False)
            obs, _ = env.reset(seed=1)
            action, _ = model.predict(obs, deterministic=True)
            _, _, _, _, _ = env.step(action)
        finally:
            env.close()


def check_trainability(
    area_id: str | None = None,
    rollout_steps: int = 64,
    trainer_steps: int = 64,
    loader_areas: int = 2,
    sb3_timesteps: int = 64,
    run_sb3_check: bool = True,
) -> TrainabilityReport:
    """Run DRL environment preflight checks."""
    report = TrainabilityReport()

    sample_ok, sample_errors = validate_sample_pack()
    if not sample_ok:
        report.errors.extend([f"sample_pack: {err}" for err in sample_errors])
    else:
        report.checks.append("sample_pack manifest/hash verified")

    training_ok, training_errors = validate_training_pack()
    if not training_ok:
        report.errors.extend([f"training_pack: {err}" for err in training_errors])
    else:
        report.checks.append("training_pack manifest/hash verified")

    available_areas = get_training_pack_areas()
    if not available_areas:
        report.errors.append("no areas available in training_pack")
        return report

    selected_area = area_id or available_areas[0]
    if selected_area not in available_areas:
        report.errors.append(
            f"requested area_id '{selected_area}' not in training_pack: {available_areas}"
        )
        return report

    for aid in available_areas[: max(1, loader_areas)]:
        try:
            info = _check_training_data_loader(aid)
            report.checks.append(
                f"loader {aid}: ships={info['ship_count']}, mid_active={info['ships_mid']}"
            )
        except Exception as exc:
            report.errors.append(f"loader {aid}: {exc}")

    try:
        rollout = _run_env_rollout(selected_area, rollout_steps)
        report.checks.append(
            f"env rollout {selected_area}: transitions={rollout['transitions']}, resets={rollout['resets']}"
        )
        if rollout["initial_targets"] <= 0:
            report.warnings.append(f"env rollout {selected_area}: initial target count is 0")
    except Exception as exc:
        report.errors.append(f"env rollout {selected_area}: {exc}")

    try:
        _check_reproducible_reset(selected_area)
        report.checks.append(f"reproducible reset {selected_area} with fixed seed")
    except Exception as exc:
        report.errors.append(f"reproducible reset {selected_area}: {exc}")

    try:
        _check_web_payload_runtime(selected_area)
        report.checks.append(f"web_payload render {selected_area} before/after step")
    except Exception as exc:
        report.errors.append(f"web_payload render {selected_area}: {exc}")

    try:
        random_result = _check_random_trainer(selected_area, trainer_steps)
        report.checks.append(
            f"random trainer {selected_area}: timesteps={random_result.get('total_timesteps', trainer_steps)}"
        )
    except Exception as exc:
        report.errors.append(f"random trainer {selected_area}: {exc}")

    if run_sb3_check:
        report.sb3_checked = True
        try:
            _check_sb3_ppo(selected_area, sb3_timesteps)
            report.sb3_passed = True
            report.checks.append(f"sb3 ppo tiny-train {selected_area}: {sb3_timesteps} timesteps")
        except ImportError:
            report.warnings.append("stable-baselines3 not installed; SB3 trainability check skipped")
        except Exception as exc:
            report.errors.append(f"sb3 ppo tiny-train {selected_area}: {exc}")

    return report


def _print_report(report: TrainabilityReport) -> None:
    if report.checks:
        print("✅ Checks:")
        for item in report.checks:
            print(f"  - {item}")
    if report.warnings:
        print("⚠️  Warnings:")
        for item in report.warnings:
            print(f"  - {item}")
    if report.errors:
        print("❌ Errors:")
        for item in report.errors:
            print(f"  - {item}")


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Preflight check for trainable and reusable DRL interaction environment."
    )
    parser.add_argument("--area-id", type=str, default=None, help="Target area ID.")
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=64,
        help="Random rollout steps for env smoke test.",
    )
    parser.add_argument(
        "--trainer-steps",
        type=int,
        default=64,
        help="Random trainer timesteps.",
    )
    parser.add_argument(
        "--loader-areas",
        type=int,
        default=2,
        help="Number of training_pack areas to validate via loader.",
    )
    parser.add_argument(
        "--sb3-timesteps",
        type=int,
        default=64,
        help="Tiny SB3 PPO train timesteps.",
    )
    parser.add_argument(
        "--skip-sb3",
        action="store_true",
        help="Skip SB3 tiny-train check.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures.",
    )
    parser.add_argument(
        "--require-sb3",
        action="store_true",
        help="Require SB3 tiny-train check to pass.",
    )
    args = parser.parse_args()

    report = check_trainability(
        area_id=args.area_id,
        rollout_steps=args.rollout_steps,
        trainer_steps=args.trainer_steps,
        loader_areas=args.loader_areas,
        sb3_timesteps=args.sb3_timesteps,
        run_sb3_check=not args.skip_sb3,
    )
    _print_report(report)

    if report.is_ok(strict=args.strict, require_sb3=args.require_sb3):
        print("✅ Trainability preflight passed.")
        return 0

    print("❌ Trainability preflight failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

