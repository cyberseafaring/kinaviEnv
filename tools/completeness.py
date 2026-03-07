"""Completeness checks for the `waterway_env` package directory.

Run this module before pushing to GitHub to verify that the DRL interactive
environment remains structurally complete and data packs are internally valid.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

from waterway_env.datasets.packs import validate_sample_pack, validate_training_pack

REQUIRED_FILES = [
    "__init__.py",
    "version.py",
    "envs/waterway_v0.py",
    "backends/local_backend.py",
    "datasets/packs.py",
    "web/server.py",
    "web/static/index.html",
]

REQUIRED_DIRS = [
    "core",
    "envs",
    "maps",
    "obs",
    "vessels",
    "rewards",
    "termination",
    "datasets",
    "data/sample_pack",
    "data/training_pack",
]

LOCAL_ONLY_DIRS = [
    "data/enc-postgis",
    "data/training_pack_area04",
]

TRANSIENT_PATTERNS = [
    "**/__pycache__",
    ".ruff_cache",
    "**/.DS_Store",
]


@dataclass
class CheckResult:
    """Result of completeness checks."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def is_ok(self, strict: bool = False) -> bool:
        """Return True when checks pass."""
        if self.errors:
            return False
        if strict and self.warnings:
            return False
        return True


def _package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _collect_transient_items(root: Path) -> list[Path]:
    found: set[Path] = set()
    for pattern in TRANSIENT_PATTERNS:
        for item in root.glob(pattern):
            found.add(item)
    return sorted(found)


def _collect_large_files(root: Path, size_limit_bytes: int) -> list[Path]:
    local_only_roots = [(root / rel).resolve() for rel in LOCAL_ONLY_DIRS]
    large_files: list[Path] = []

    for file_path in root.rglob("*"):
        if not file_path.is_file():
            continue

        resolved = file_path.resolve()
        if any(local_root in resolved.parents for local_root in local_only_roots):
            continue

        if file_path.stat().st_size >= size_limit_bytes:
            large_files.append(file_path)

    return sorted(large_files)


def check_completeness(max_file_size_mb: int = 95) -> CheckResult:
    """Run package completeness checks.

    Args:
        max_file_size_mb: Warn threshold for files likely to exceed GitHub limits.
    """
    result = CheckResult()
    root = _package_root()

    # Required files/directories
    for rel in REQUIRED_FILES:
        if not (root / rel).is_file():
            result.errors.append(f"Missing required file: {rel}")

    for rel in REQUIRED_DIRS:
        if not (root / rel).is_dir():
            result.errors.append(f"Missing required directory: {rel}")

    # Pack integrity checks
    sample_ok, sample_errors = validate_sample_pack()
    if not sample_ok:
        result.errors.extend([f"Sample pack: {err}" for err in sample_errors])

    training_ok, training_errors = validate_training_pack()
    if not training_ok:
        result.errors.extend([f"Training pack: {err}" for err in training_errors])

    # Local-only runtime data
    for rel in LOCAL_ONLY_DIRS:
        if (root / rel).exists():
            result.warnings.append(f"Local runtime directory exists (do not upload): {rel}")

    # Transient generated artifacts
    transient_items = _collect_transient_items(root)
    if transient_items:
        preview = ", ".join(str(p.relative_to(root)) for p in transient_items[:5])
        suffix = "" if len(transient_items) <= 5 else f", ... (+{len(transient_items) - 5} more)"
        result.warnings.append(f"Generated artifacts found: {preview}{suffix}")

    # Large file warning (outside local-only directories)
    large_files = _collect_large_files(root, max_file_size_mb * 1024 * 1024)
    if large_files:
        preview = ", ".join(str(p.relative_to(root)) for p in large_files[:5])
        suffix = "" if len(large_files) <= 5 else f", ... (+{len(large_files) - 5} more)"
        result.warnings.append(
            f"Large files (>= {max_file_size_mb}MB) may block GitHub upload: {preview}{suffix}"
        )

    return result


def _print_result(result: CheckResult) -> None:
    if result.errors:
        print("❌ Errors:")
        for err in result.errors:
            print(f"  - {err}")
    else:
        print("✅ No structural errors detected.")

    if result.warnings:
        print("⚠️  Warnings:")
        for warning in result.warnings:
            print(f"  - {warning}")


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Check whether waterway_env folder is complete and GitHub-ready."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures.",
    )
    parser.add_argument(
        "--max-file-size-mb",
        type=int,
        default=95,
        help="Warn when non-local files are larger than this threshold (default: 95MB).",
    )
    args = parser.parse_args()

    result = check_completeness(max_file_size_mb=args.max_file_size_mb)
    _print_result(result)

    if result.is_ok(strict=args.strict):
        print("✅ Completeness check passed.")
        return 0

    print("❌ Completeness check failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

