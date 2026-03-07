"""
Baseline policies for waterway navigation.

This module provides:
- Policy adapters for unified interface
- Rule-based COLREG policy
- Random and constant policies
- SB3 model loading utilities
- Pre-tuned hyperparameters for PPO and SAC

Usage:
    from waterway_env.baselines import COLREGPolicy, RandomPolicy

    # Create rule-based policy
    policy = COLREGPolicy()

    # Evaluate with evaluator
    from waterway_env.eval import evaluate_policy
    result = evaluate_policy(policy, policy_name="colreg")

    # Get SB3 hyperparameters
    from waterway_env.baselines import sb3_ppo, sb3_sac
    ppo_hp = sb3_ppo.get_hyperparams("tuned")
    sac_hp = sb3_sac.get_hyperparams("default")
"""

from .adapters import (
    BasePolicy,
    CallablePolicy,
    ConstantPolicy,
    RandomPolicy,
    SB3PolicyAdapter,
    StraightPolicy,
    create_policy_adapter,
    load_sb3_policy,
)
from .rule_based import COLREGPolicy, EncounterInfo, EncounterType, SimpleAvoidancePolicy
from . import sb3_ppo, sb3_sac

__all__ = [
    # Base classes
    "BasePolicy",
    # Simple policies
    "RandomPolicy",
    "ConstantPolicy",
    "StraightPolicy",
    "CallablePolicy",
    # Rule-based
    "COLREGPolicy",
    "SimpleAvoidancePolicy",
    "EncounterType",
    "EncounterInfo",
    # Adapters
    "SB3PolicyAdapter",
    "create_policy_adapter",
    "load_sb3_policy",
    # SB3 hyperparameter modules
    "sb3_ppo",
    "sb3_sac",
]
