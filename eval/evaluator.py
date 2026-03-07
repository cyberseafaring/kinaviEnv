"""
Standard evaluator for waterway navigation policies.

This module provides the main evaluation workflow that:
- Runs policies through a fixed set of episodes
- Collects comprehensive metrics
- Generates results in a standard format with integrity signatures

Usage:
    from waterway_env.eval import Evaluator, get_protocol

    # Create evaluator with a protocol
    evaluator = Evaluator(get_protocol("toy-standard"))

    # Evaluate a policy
    result = evaluator.evaluate(my_policy)

    # Save results
    evaluator.save_results(result, "results.json")
"""

import json
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import gymnasium as gym
import numpy as np

import waterway_env  # noqa: F401 - registers environments

from .metrics import AggregateMetrics, EpisodeMetrics, MetricsCollector
from .protocol import EvalConfig, EvalResult, create_eval_result, finalize_eval_result


@runtime_checkable
class PolicyProtocol(Protocol):
    """Protocol for policies that can be evaluated."""

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, Any]:
        """Predict action from observation.

        Args:
            observation: Current observation
            deterministic: Whether to use deterministic actions

        Returns:
            Tuple of (action, state) where state is optional policy state
        """
        ...


# Type alias for simple callable policies
PolicyCallable = Callable[[np.ndarray], np.ndarray]


class Evaluator:
    """Standard evaluator for waterway navigation policies.

    This class implements the official evaluation protocol for comparing
    policies on the waterway navigation benchmark.
    """

    def __init__(
        self,
        config: EvalConfig | None = None,
        verbose: bool = True,
        collect_trajectories: bool = False,
    ):
        """Initialize evaluator.

        Args:
            config: Evaluation configuration (default: toy-standard)
            verbose: Whether to print progress
            collect_trajectories: Whether to collect full trajectories (for visualization)
        """
        if config is None:
            config = EvalConfig()
        self.config = config
        self.verbose = verbose
        self.collect_trajectories = collect_trajectories
        self.metrics_collector = MetricsCollector()

    def log(self, message: str) -> None:
        """Print message if verbose mode is enabled."""
        if self.verbose:
            print(message)

    def evaluate(
        self,
        policy: PolicyProtocol | PolicyCallable,
        policy_name: str = "unknown",
        policy_config: dict[str, Any] | None = None,
    ) -> EvalResult:
        """Evaluate a policy using the configured protocol.

        Args:
            policy: Policy to evaluate (SB3 model or callable)
            policy_name: Name for identification
            policy_config: Optional policy configuration for logging

        Returns:
            EvalResult with comprehensive metrics
        """
        # Create result container
        result = create_eval_result(self.config, policy_name, policy_config)

        # Create environment
        env_kwargs = self.config.env_kwargs.copy()
        env = gym.make(self.config.env_id, **env_kwargs)

        # Build deterministic episode plan (seed/area/scenario matrix)
        episode_plan = self.config.get_episode_plan()

        # Reset metrics collector
        self.metrics_collector.reset()

        self.log(f"Evaluating {policy_name} on {self.config.env_id}")
        self.log(f"Episodes: {self.config.num_episodes}, Base seed: {self.config.base_seed}")
        if self.config.area_ids:
            self.log(f"Areas: {self.config.area_ids} ({self.config.area_rotation} rotation)")
        if self.config.seed_matrix:
            self.log(f"Seed matrix locked: {len(self.config.seed_matrix)} entries")
        self.log("-" * 50)

        # Run evaluation episodes
        for episode in episode_plan:
            ep_idx = int(episode["episode_idx"])
            seed = int(episode["seed"])
            scenario_id = episode.get("scenario_id")
            area_id = episode.get("area_id")

            # Start episode metrics
            self.metrics_collector.start_episode(
                episode_id=ep_idx,
                seed=seed,
                scenario_id=scenario_id,
            )

            # Reset environment
            reset_options = {}
            if scenario_id is not None:
                reset_options["scenario_id"] = scenario_id
            if area_id is not None:
                reset_options["area_id"] = area_id

            obs, info = env.reset(seed=seed, options=reset_options if reset_options else None)

            episode_reward = 0.0
            steps = 0
            terminated = truncated = False

            while not (terminated or truncated):
                # Get action from policy
                action = self._get_action(policy, obs)

                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)

                # Update metrics
                self.metrics_collector.update(info, reward, obs)

                episode_reward += reward
                steps += 1

                # Check max steps
                if (
                    self.config.max_episode_steps is not None
                    and steps >= self.config.max_episode_steps
                ):
                    truncated = True

            # End episode and record metrics
            ep_metrics = self.metrics_collector.end_episode(info)

            # Convert to dict for result
            ep_dict = ep_metrics.to_dict()
            if self.collect_trajectories:
                ep_dict["trajectory"] = ep_metrics.trajectory
            if area_id is not None:
                ep_dict["area_id"] = area_id

            result.episodes.append(ep_dict)

            # Progress logging
            if self.verbose and (ep_idx + 1) % 10 == 0:
                self.log(
                    f"  Episode {ep_idx + 1}/{self.config.num_episodes}: "
                    f"reward={episode_reward:.1f}, steps={steps}, "
                    f"goal={'✓' if ep_metrics.goal_reached else '✗'}"
                )

        env.close()

        # Compute aggregate metrics
        aggregate = self.metrics_collector.compute_aggregate()
        result.summary = aggregate.to_dict()

        # Finalize result
        result = finalize_eval_result(result)

        self.log("-" * 50)
        self.log("Evaluation complete!")
        self._log_summary(aggregate)

        return result

    def _get_action(
        self, policy: PolicyProtocol | PolicyCallable, obs: np.ndarray
    ) -> np.ndarray:
        """Get action from policy.

        Args:
            policy: Policy (SB3 model or callable)
            obs: Current observation

        Returns:
            Action array
        """
        if isinstance(policy, PolicyProtocol):
            # SB3-style policy
            action, _ = policy.predict(obs, deterministic=self.config.deterministic_actions)
            return action
        else:
            # Simple callable
            return policy(obs)

    def _log_summary(self, agg: AggregateMetrics) -> None:
        """Log summary metrics."""
        self.log(f"Success rate: {agg.success_rate:.1%}")
        self.log(f"Collision rate: {agg.collision_rate:.1%}")
        self.log(f"  - Target: {agg.collision_target_rate:.1%}")
        self.log(f"  - Obstacle: {agg.collision_obstacle_rate:.1%}")
        self.log(f"  - Boundary: {agg.collision_boundary_rate:.1%}")
        self.log(f"Mean reward: {agg.reward_mean:.2f} ± {agg.reward_std:.2f}")
        self.log(f"Mean episode length: {agg.length_mean:.1f}")
        if agg.cpa_mean > 0:
            self.log(f"Mean CPA: {agg.cpa_mean:.1f}m (5th percentile: {agg.cpa_5th_percentile:.1f}m)")
        if agg.tcpa_mean_positive > 0:
            self.log(f"Mean positive TCPA: {agg.tcpa_mean_positive:.1f}s")
        self.log(f"COLREG violation rate: {agg.colreg_violation_rate:.2%}")
        self.log(f"Comfort mean: {agg.comfort_mean:.3f} (violation rate: {agg.comfort_violation_rate:.2%})")

    def save_results(self, result: EvalResult, filepath: str | Path) -> None:
        """Save evaluation results to JSON file.

        Args:
            result: Evaluation result to save
            filepath: Output file path
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

        self.log(f"Results saved to: {filepath}")

    @staticmethod
    def load_results(filepath: str | Path) -> EvalResult:
        """Load evaluation results from JSON file.

        Args:
            filepath: Input file path

        Returns:
            EvalResult loaded from file
        """
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        return EvalResult.from_dict(data)


def evaluate_policy(
    policy: PolicyProtocol | PolicyCallable,
    env_id: str = "waterway-v0",
    num_episodes: int = 100,
    seed: int = 42,
    policy_name: str = "unknown",
    verbose: bool = True,
    output_path: str | Path | None = None,
) -> EvalResult:
    """Convenience function to evaluate a policy.

    Args:
        policy: Policy to evaluate
        env_id: Environment ID
        num_episodes: Number of evaluation episodes
        seed: Base random seed
        policy_name: Name for identification
        verbose: Whether to print progress
        output_path: Optional path to save results

    Returns:
        EvalResult with comprehensive metrics
    """
    config = EvalConfig(
        env_id=env_id,
        num_episodes=num_episodes,
        base_seed=seed,
    )

    evaluator = Evaluator(config, verbose=verbose)
    result = evaluator.evaluate(policy, policy_name=policy_name)

    if output_path is not None:
        evaluator.save_results(result, output_path)

    return result


def compare_policies(
    policies: dict[str, PolicyProtocol | PolicyCallable],
    config: EvalConfig | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, EvalResult]:
    """Compare multiple policies using the same evaluation protocol.

    Args:
        policies: Dict mapping policy names to policy objects
        config: Evaluation configuration (default: toy-standard)
        output_dir: Optional directory to save results

    Returns:
        Dict mapping policy names to their evaluation results
    """
    if config is None:
        config = EvalConfig()

    evaluator = Evaluator(config, verbose=True)
    results = {}

    for name, policy in policies.items():
        print(f"\n{'='*60}")
        print(f"Evaluating: {name}")
        print("=" * 60)

        result = evaluator.evaluate(policy, policy_name=name)
        results[name] = result

        if output_dir is not None:
            output_path = Path(output_dir) / f"{name}_results.json"
            evaluator.save_results(result, output_path)

    # Print comparison summary
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Policy':<20} {'Success':>10} {'Collision':>10} {'Reward':>12}")
    print("-" * 60)
    for name, result in results.items():
        s = result.summary
        print(
            f"{name:<20} {s['success_rate']:>9.1%} {s['collision_rate']:>10.1%} "
            f"{s['reward_mean']:>8.1f}±{s['reward_std']:<4.1f}"
        )

    return results
