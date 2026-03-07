"""
Benchmark submission format for waterway navigation.

This module provides tools for creating and validating benchmark submissions,
ensuring reproducibility and fair comparison between different policies.

Submission Format:
    A submission is a JSON file containing:
    - Policy metadata (name, description, training details)
    - Evaluation results from all required protocols
    - Integrity signatures for verification

Usage:
    from waterway_env.eval import Submission, create_submission

    # Create a submission
    submission = create_submission(
        policy_name="my_policy",
        policy_path="models/my_policy.zip",
        author="Researcher Name",
    )

    # Run required evaluations
    submission.run_evaluations(policy)

    # Save submission
    submission.save("my_submission.json")
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable

from waterway_env.version import api_version, env_version, protocol_version

from .evaluator import Evaluator, PolicyCallable, PolicyProtocol
from .protocol import EvalConfig, EvalResult, PROTOCOLS, create_eval_result, finalize_eval_result


# Required protocols for official benchmark submission
REQUIRED_PROTOCOLS = ["toy-standard", "real-standard"]

# Optional protocols that can be included
OPTIONAL_PROTOCOLS = ["toy-quick", "toy-full"]


@dataclass
class PolicyMetadata:
    """Metadata about the submitted policy."""

    name: str
    description: str = ""
    author: str = ""
    affiliation: str = ""
    email: str = ""

    # Training information
    algorithm: str = ""  # e.g., "PPO", "SAC", "Custom"
    framework: str = ""  # e.g., "stable-baselines3", "cleanrl", "custom"
    training_timesteps: int = 0
    training_seed: int = 0
    training_area_ids: list[str] = field(default_factory=list)

    # Model information
    model_path: str | None = None
    model_hash: str = ""  # SHA256 hash of model file
    model_size_bytes: int = 0

    # Additional information
    notes: str = ""
    paper_url: str = ""
    code_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "description": self.description,
            "author": self.author,
            "affiliation": self.affiliation,
            "email": self.email,
            "algorithm": self.algorithm,
            "framework": self.framework,
            "training_timesteps": self.training_timesteps,
            "training_seed": self.training_seed,
            "training_area_ids": self.training_area_ids,
            "model_path": self.model_path,
            "model_hash": self.model_hash,
            "model_size_bytes": self.model_size_bytes,
            "notes": self.notes,
            "paper_url": self.paper_url,
            "code_url": self.code_url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolicyMetadata":
        """Create from dictionary."""
        return cls(
            name=data.get("name", "unknown"),
            description=data.get("description", ""),
            author=data.get("author", ""),
            affiliation=data.get("affiliation", ""),
            email=data.get("email", ""),
            algorithm=data.get("algorithm", ""),
            framework=data.get("framework", ""),
            training_timesteps=data.get("training_timesteps", 0),
            training_seed=data.get("training_seed", 0),
            training_area_ids=data.get("training_area_ids", []),
            model_path=data.get("model_path"),
            model_hash=data.get("model_hash", ""),
            model_size_bytes=data.get("model_size_bytes", 0),
            notes=data.get("notes", ""),
            paper_url=data.get("paper_url", ""),
            code_url=data.get("code_url", ""),
        )


@dataclass
class Submission:
    """A benchmark submission containing policy metadata and evaluation results."""

    # Metadata
    metadata: PolicyMetadata
    submission_id: str = ""
    created_at: str = ""

    # Version information
    env_version: str = ""
    api_version: str = ""
    protocol_version: str = ""

    # Evaluation results
    results: dict[str, EvalResult] = field(default_factory=dict)

    # Submission integrity
    submission_hash: str = ""

    def __post_init__(self):
        """Initialize submission with default values."""
        if not self.submission_id:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.submission_id = f"{self.metadata.name}_{timestamp}"
        if not self.created_at:
            self.created_at = datetime.now().isoformat()
        if not self.env_version:
            self.env_version = env_version
        if not self.api_version:
            self.api_version = api_version
        if not self.protocol_version:
            self.protocol_version = protocol_version

    def add_result(self, protocol_name: str, result: EvalResult) -> None:
        """Add evaluation result for a protocol.

        Args:
            protocol_name: Name of the evaluation protocol
            result: Evaluation result
        """
        self.results[protocol_name] = result

    def run_evaluations(
        self,
        policy: PolicyProtocol | PolicyCallable,
        protocols: list[str] | None = None,
        verbose: bool = True,
    ) -> None:
        """Run evaluations for specified protocols.

        Args:
            policy: Policy to evaluate
            protocols: List of protocol names (default: REQUIRED_PROTOCOLS)
            verbose: Whether to print progress
        """
        if protocols is None:
            protocols = REQUIRED_PROTOCOLS.copy()

        for protocol_name in protocols:
            if protocol_name not in PROTOCOLS:
                raise ValueError(f"Unknown protocol: {protocol_name}")

            if verbose:
                print(f"\n{'='*60}")
                print(f"Running evaluation: {protocol_name}")
                print("=" * 60)

            config = PROTOCOLS[protocol_name]
            evaluator = Evaluator(config, verbose=verbose)
            result = evaluator.evaluate(
                policy,
                policy_name=self.metadata.name,
                policy_config={"algorithm": self.metadata.algorithm},
            )
            self.results[protocol_name] = result

    def is_complete(self) -> bool:
        """Check if all required protocols have been evaluated."""
        return all(p in self.results for p in REQUIRED_PROTOCOLS)

    def get_missing_protocols(self) -> list[str]:
        """Get list of required protocols that haven't been evaluated."""
        return [p for p in REQUIRED_PROTOCOLS if p not in self.results]

    def compute_hash(self) -> str:
        """Compute submission hash for integrity verification."""
        # Include metadata and all result hashes
        result_hashes = {name: result.result_hash for name, result in self.results.items()}
        hash_data = f"{self.metadata.name}|{self.metadata.model_hash}|{sorted(result_hashes.items())}"
        return sha256(hash_data.encode()).hexdigest()[:16]

    def verify_integrity(self) -> bool:
        """Verify submission integrity."""
        expected_hash = self.compute_hash()
        return self.submission_hash == expected_hash

    def finalize(self) -> "Submission":
        """Finalize submission with computed hash."""
        self.submission_hash = self.compute_hash()
        return self

    def get_summary(self) -> dict[str, Any]:
        """Get summary of evaluation results."""
        summary = {
            "policy": self.metadata.name,
            "is_complete": self.is_complete(),
            "protocols_evaluated": list(self.results.keys()),
        }

        for protocol_name, result in self.results.items():
            summary[protocol_name] = {
                "success_rate": result.summary.get("success_rate", 0.0),
                "collision_rate": result.summary.get("collision_rate", 0.0),
                "reward_mean": result.summary.get("reward_mean", 0.0),
                "num_episodes": len(result.episodes),
            }

        return summary

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "submission_id": self.submission_id,
            "created_at": self.created_at,
            "version": {
                "env_version": self.env_version,
                "api_version": self.api_version,
                "protocol_version": self.protocol_version,
            },
            "metadata": self.metadata.to_dict(),
            "results": {name: result.to_dict() for name, result in self.results.items()},
            "summary": self.get_summary(),
            "submission_hash": self.submission_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Submission":
        """Create from dictionary."""
        metadata = PolicyMetadata.from_dict(data.get("metadata", {}))
        version_data = data.get("version", {})

        submission = cls(
            metadata=metadata,
            submission_id=data.get("submission_id", ""),
            created_at=data.get("created_at", ""),
            env_version=version_data.get("env_version", ""),
            api_version=version_data.get("api_version", ""),
            protocol_version=version_data.get("protocol_version", ""),
            submission_hash=data.get("submission_hash", ""),
        )

        # Load results
        for name, result_data in data.get("results", {}).items():
            submission.results[name] = EvalResult.from_dict(result_data)

        return submission

    def save(self, filepath: str | Path) -> None:
        """Save submission to JSON file.

        Args:
            filepath: Output file path
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str | Path) -> "Submission":
        """Load submission from JSON file.

        Args:
            filepath: Input file path

        Returns:
            Loaded submission
        """
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


def create_submission(
    policy_name: str,
    policy_path: str | Path | None = None,
    author: str = "",
    description: str = "",
    algorithm: str = "",
    framework: str = "",
    **kwargs: Any,
) -> Submission:
    """Create a new benchmark submission.

    Args:
        policy_name: Name of the policy
        policy_path: Path to model file (optional)
        author: Author name
        description: Policy description
        algorithm: Training algorithm used
        framework: ML framework used
        **kwargs: Additional metadata fields

    Returns:
        New Submission instance
    """
    # Compute model hash if path provided
    model_hash = ""
    model_size = 0
    if policy_path is not None:
        policy_path = Path(policy_path)
        if policy_path.exists():
            with open(policy_path, "rb") as f:
                model_hash = sha256(f.read()).hexdigest()[:16]
            model_size = policy_path.stat().st_size

    metadata = PolicyMetadata(
        name=policy_name,
        description=description,
        author=author,
        algorithm=algorithm,
        framework=framework,
        model_path=str(policy_path) if policy_path else None,
        model_hash=model_hash,
        model_size_bytes=model_size,
        **{k: v for k, v in kwargs.items() if hasattr(PolicyMetadata, k)},
    )

    return Submission(metadata=metadata)


def validate_submission(submission: Submission) -> tuple[bool, list[str]]:
    """Validate a benchmark submission.

    Args:
        submission: Submission to validate

    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors = []

    # Check completeness
    missing = submission.get_missing_protocols()
    if missing:
        errors.append(f"Missing required protocols: {missing}")

    # Check integrity
    if not submission.verify_integrity():
        errors.append("Submission integrity check failed")

    # Check metadata
    if not submission.metadata.name:
        errors.append("Policy name is required")

    # Check result integrity
    for protocol_name, result in submission.results.items():
        if not result.verify_integrity():
            errors.append(f"Result integrity check failed for protocol: {protocol_name}")

    # Check version compatibility
    if submission.protocol_version != protocol_version:
        errors.append(
            f"Protocol version mismatch: submission uses {submission.protocol_version}, "
            f"current is {protocol_version}"
        )

    return len(errors) == 0, errors


def compare_submissions(
    submissions: list[Submission],
    protocol: str = "toy-standard",
) -> dict[str, Any]:
    """Compare multiple submissions on a specific protocol.

    Args:
        submissions: List of submissions to compare
        protocol: Protocol to compare on

    Returns:
        Comparison results with rankings
    """
    comparison = {
        "protocol": protocol,
        "entries": [],
    }

    for sub in submissions:
        if protocol not in sub.results:
            continue

        result = sub.results[protocol]
        entry = {
            "policy_name": sub.metadata.name,
            "author": sub.metadata.author,
            "algorithm": sub.metadata.algorithm,
            "success_rate": result.summary.get("success_rate", 0.0),
            "collision_rate": result.summary.get("collision_rate", 0.0),
            "reward_mean": result.summary.get("reward_mean", 0.0),
            "reward_std": result.summary.get("reward_std", 0.0),
        }
        comparison["entries"].append(entry)

    # Sort by success rate (primary) and reward mean (secondary)
    comparison["entries"].sort(
        key=lambda x: (-x["success_rate"], -x["reward_mean"])
    )

    # Add rankings
    for i, entry in enumerate(comparison["entries"]):
        entry["rank"] = i + 1

    return comparison
