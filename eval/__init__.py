"""
Evaluation module for waterway navigation environments.

This module provides:
- MetricsCollector: Collects episode and aggregate metrics
- EvalConfig: Evaluation configuration with locked parameters
- Evaluator: Standard evaluation workflow
- Protocols: Predefined evaluation protocols

Usage:
    from waterway_env.eval import Evaluator, get_protocol

    # Quick evaluation
    evaluator = Evaluator(get_protocol("toy-quick"))
    result = evaluator.evaluate(my_policy)

    # Or use convenience function
    from waterway_env.eval import evaluate_policy
    result = evaluate_policy(my_policy, num_episodes=100)
"""

from .evaluator import Evaluator, compare_policies, evaluate_policy
from .metrics import AggregateMetrics, EpisodeMetrics, MetricsCollector
from .protocol import (
    EvalConfig,
    EvalResult,
    PROTOCOLS,
    REAL_AREA_SPLIT_V1,
    create_area_protocol,
    create_eval_result,
    create_seed_matrix,
    finalize_eval_result,
    get_protocol,
    list_protocols,
)
from .submission import (
    OPTIONAL_PROTOCOLS,
    PolicyMetadata,
    REQUIRED_PROTOCOLS,
    Submission,
    compare_submissions,
    create_submission,
    validate_submission,
)

__all__ = [
    # Metrics
    "EpisodeMetrics",
    "AggregateMetrics",
    "MetricsCollector",
    # Protocol
    "EvalConfig",
    "EvalResult",
    "PROTOCOLS",
    "REAL_AREA_SPLIT_V1",
    "get_protocol",
    "list_protocols",
    "create_eval_result",
    "finalize_eval_result",
    "create_area_protocol",
    "create_seed_matrix",
    # Evaluator
    "Evaluator",
    "evaluate_policy",
    "compare_policies",
    # Submission
    "Submission",
    "PolicyMetadata",
    "create_submission",
    "validate_submission",
    "compare_submissions",
    "REQUIRED_PROTOCOLS",
    "OPTIONAL_PROTOCOLS",
]
