"""
Tools for waterway environment development and analysis.

This module provides:
- Recording and replay functionality
- Profiling tools
- Data export utilities
- Completeness checks before GitHub upload
- Trainability preflight checks
"""

from .replay import (
    DEFAULT_RECORDINGS_DIR,
    EpisodeRecorder,
    FrameData,
    Recording,
    RecordingMetadata,
    RecordingStats,
    RecordingWrapper,
    ReplayIterator,
    list_recordings,
    load_recording,
)


def check_completeness(*args, **kwargs):
    """Proxy to `waterway_env.tools.completeness.check_completeness`."""
    from .completeness import check_completeness as _check_completeness

    return _check_completeness(*args, **kwargs)


def check_trainability(*args, **kwargs):
    """Proxy to `waterway_env.tools.trainability.check_trainability`."""
    from .trainability import check_trainability as _check_trainability

    return _check_trainability(*args, **kwargs)


def export_world_model_dataset(*args, **kwargs):
    """Proxy to `waterway_env.tools.world_model_export.export_world_model_dataset`."""
    from .world_model_export import (
        export_world_model_dataset as _export_world_model_dataset,
    )

    return _export_world_model_dataset(*args, **kwargs)


__all__ = [
    # Recording/Replay
    "Recording",
    "RecordingMetadata",
    "RecordingStats",
    "FrameData",
    "EpisodeRecorder",
    "RecordingWrapper",
    "ReplayIterator",
    "list_recordings",
    "load_recording",
    "DEFAULT_RECORDINGS_DIR",
    "check_completeness",
    "check_trainability",
    "export_world_model_dataset",
]
