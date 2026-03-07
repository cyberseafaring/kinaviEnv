"""
Recording and replay functionality for waterway navigation environments.

This module provides tools for:
- Recording episodes to NDJSON files for later analysis
- Replaying recorded episodes for visualization
- Episode trajectory storage and retrieval

Recording Format (NDJSON):
    Line 1: Header with metadata (type, version, env_id, area_id, etc.)
    Lines 2-N: Frame data (timestamp, state, action, reward, info)
    Last Line: Footer with statistics (frame_count, duration, outcomes)

Usage:
    # Recording during training
    from waterway_env.tools.replay import RecordingWrapper

    env = gym.make("waterway-v0")
    env = RecordingWrapper(env, recordings_dir="./recordings")
    # ... run episodes, recordings saved automatically

    # Load and analyze recording
    from waterway_env.tools.replay import Recording

    recording = Recording.load("recording_20240101_120000.ndjson")
    print(f"Frames: {recording.frame_count}, Duration: {recording.duration}s")

    # Replay for visualization
    for frame in recording.iter_frames():
        print(frame.timestamp, frame.ego_state)
"""

import gzip
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import gymnasium as gym
import numpy as np

from waterway_env.version import env_version


# Default recordings directory
DEFAULT_RECORDINGS_DIR = Path.home() / ".cache" / "waterway_env" / "recordings"

# Recording file format version
RECORDING_FORMAT_VERSION = "1.0"


@dataclass
class FrameData:
    """Single frame of recorded data."""

    timestamp: float  # Time since recording start (seconds)
    step: int  # Environment step number

    # Ego state
    ego_x: float
    ego_y: float
    ego_speed: float
    ego_heading: float
    ego_rot: float = 0.0

    # Action taken
    action: list[float] = field(default_factory=list)

    # Step results
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False

    # Additional info
    distance_to_goal: float | None = None
    min_cpa: float | None = None
    target_count: int = 0

    # Full state snapshot (optional, for replay)
    full_state: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        data = {
            "type": "frame",
            "timestamp": self.timestamp,
            "step": self.step,
            "ego": {
                "x": self.ego_x,
                "y": self.ego_y,
                "speed": self.ego_speed,
                "heading": self.ego_heading,
                "rot": self.ego_rot,
            },
            "action": self.action,
            "reward": self.reward,
            "terminated": self.terminated,
            "truncated": self.truncated,
        }

        if self.distance_to_goal is not None:
            data["distance_to_goal"] = self.distance_to_goal
        if self.min_cpa is not None:
            data["min_cpa"] = self.min_cpa
        if self.target_count > 0:
            data["target_count"] = self.target_count
        if self.full_state is not None:
            data["full_state"] = self.full_state

        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FrameData":
        """Create from dictionary."""
        ego = data.get("ego", {})
        return cls(
            timestamp=data.get("timestamp", 0.0),
            step=data.get("step", 0),
            ego_x=ego.get("x", 0.0),
            ego_y=ego.get("y", 0.0),
            ego_speed=ego.get("speed", 0.0),
            ego_heading=ego.get("heading", 0.0),
            ego_rot=ego.get("rot", 0.0),
            action=data.get("action", []),
            reward=data.get("reward", 0.0),
            terminated=data.get("terminated", False),
            truncated=data.get("truncated", False),
            distance_to_goal=data.get("distance_to_goal"),
            min_cpa=data.get("min_cpa"),
            target_count=data.get("target_count", 0),
            full_state=data.get("full_state"),
        )


@dataclass
class RecordingMetadata:
    """Recording metadata from header."""

    version: str = RECORDING_FORMAT_VERSION
    created_at: str = ""
    env_id: str = ""
    env_version: str = ""
    area_id: str | None = None
    seed: int | None = None
    algorithm: str | None = None
    policy_name: str | None = None

    # Episode info
    episode_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "type": "header",
            "version": self.version,
            "created_at": self.created_at,
            "env_id": self.env_id,
            "env_version": self.env_version,
            "area_id": self.area_id,
            "seed": self.seed,
            "algorithm": self.algorithm,
            "policy_name": self.policy_name,
            "episode_id": self.episode_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecordingMetadata":
        """Create from dictionary."""
        return cls(
            version=data.get("version", RECORDING_FORMAT_VERSION),
            created_at=data.get("created_at", ""),
            env_id=data.get("env_id", ""),
            env_version=data.get("env_version", ""),
            area_id=data.get("area_id"),
            seed=data.get("seed"),
            algorithm=data.get("algorithm"),
            policy_name=data.get("policy_name"),
            episode_id=data.get("episode_id", 0),
        )


@dataclass
class RecordingStats:
    """Recording statistics from footer."""

    frame_count: int = 0
    duration: float = 0.0
    total_reward: float = 0.0
    goal_reached: bool = False
    collision: bool = False
    timeout: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "type": "footer",
            "frame_count": self.frame_count,
            "duration": self.duration,
            "duration_seconds": self.duration,  # Compatibility with web server
            "total_reward": self.total_reward,
            "goal_reached": self.goal_reached,
            "collision": self.collision,
            "timeout": self.timeout,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecordingStats":
        """Create from dictionary."""
        # Accept both "duration" and "duration_seconds" for compatibility
        duration = data.get("duration", data.get("duration_seconds", 0.0))
        return cls(
            frame_count=data.get("frame_count", 0),
            duration=duration,
            total_reward=data.get("total_reward", 0.0),
            goal_reached=data.get("goal_reached", False),
            collision=data.get("collision", False),
            timeout=data.get("timeout", False),
        )


class Recording:
    """A recorded episode that can be loaded and replayed.

    Supports both regular NDJSON and gzip-compressed files.
    """

    def __init__(
        self,
        metadata: RecordingMetadata | None = None,
        frames: list[FrameData] | None = None,
        stats: RecordingStats | None = None,
    ):
        """Initialize recording.

        Args:
            metadata: Recording metadata
            frames: List of frame data
            stats: Recording statistics
        """
        self.metadata = metadata or RecordingMetadata()
        self.frames = frames or []
        self.stats = stats or RecordingStats()
        self._filepath: Path | None = None

    @property
    def frame_count(self) -> int:
        """Get number of frames."""
        return len(self.frames)

    @property
    def duration(self) -> float:
        """Get recording duration in seconds."""
        if not self.frames:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp

    @property
    def total_reward(self) -> float:
        """Get total reward."""
        return sum(f.reward for f in self.frames)

    def iter_frames(self) -> Iterator[FrameData]:
        """Iterate over frames."""
        yield from self.frames

    def get_trajectory(self) -> list[tuple[float, float]]:
        """Get ego trajectory as list of (x, y) positions."""
        return [(f.ego_x, f.ego_y) for f in self.frames]

    def get_frame_at_time(self, time_offset: float) -> FrameData | None:
        """Get frame closest to specified time offset.

        Args:
            time_offset: Time offset from start in seconds

        Returns:
            Closest frame or None if no frames
        """
        if not self.frames:
            return None

        # Binary search for closest frame
        start_time = self.frames[0].timestamp
        target_time = start_time + time_offset

        closest_frame = self.frames[0]
        min_diff = abs(self.frames[0].timestamp - target_time)

        for frame in self.frames:
            diff = abs(frame.timestamp - target_time)
            if diff < min_diff:
                min_diff = diff
                closest_frame = frame

        return closest_frame

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "metadata": self.metadata.to_dict(),
            "frames": [f.to_dict() for f in self.frames],
            "stats": self.stats.to_dict(),
        }

    @classmethod
    def load(cls, filepath: str | Path) -> "Recording":
        """Load recording from NDJSON file.

        Args:
            filepath: Path to recording file (.ndjson or .ndjson.gz)

        Returns:
            Loaded Recording
        """
        filepath = Path(filepath)

        # Determine if gzipped
        if filepath.suffix == ".gz" or str(filepath).endswith(".ndjson.gz"):
            opener = gzip.open
        else:
            opener = open

        metadata = None
        frames = []
        stats = None

        with opener(filepath, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                record_type = record.get("type")

                if record_type == "header":
                    metadata = RecordingMetadata.from_dict(record)
                elif record_type == "footer":
                    stats = RecordingStats.from_dict(record)
                elif record_type == "frame" or "ego" in record:
                    frames.append(FrameData.from_dict(record))

        recording = cls(metadata=metadata, frames=frames, stats=stats)
        recording._filepath = filepath
        return recording

    def save(self, filepath: str | Path, compress: bool = False) -> None:
        """Save recording to NDJSON file.

        Args:
            filepath: Output file path
            compress: Whether to gzip compress the output
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        if compress and not str(filepath).endswith(".gz"):
            filepath = Path(str(filepath) + ".gz")

        if compress or str(filepath).endswith(".gz"):
            opener = lambda p: gzip.open(p, "wt", encoding="utf-8")
        else:
            opener = lambda p: open(p, "w", encoding="utf-8")

        with opener(filepath) as f:
            # Write header
            f.write(json.dumps(self.metadata.to_dict()) + "\n")

            # Write frames
            for frame in self.frames:
                f.write(json.dumps(frame.to_dict()) + "\n")

            # Write footer
            self.stats.frame_count = len(self.frames)
            self.stats.duration = self.duration
            self.stats.total_reward = self.total_reward
            f.write(json.dumps(self.stats.to_dict()) + "\n")

        self._filepath = filepath


class EpisodeRecorder:
    """Records a single episode to memory or file.

    Used by RecordingWrapper to record episodes during training.
    """

    def __init__(
        self,
        env_id: str = "",
        area_id: str | None = None,
        seed: int | None = None,
        algorithm: str | None = None,
        policy_name: str | None = None,
        episode_id: int = 0,
        record_full_state: bool = False,
    ):
        """Initialize episode recorder.

        Args:
            env_id: Environment ID
            area_id: Training area ID
            seed: Random seed used
            algorithm: Training algorithm name
            policy_name: Policy name
            episode_id: Episode number
            record_full_state: Whether to record full state snapshots
        """
        self.metadata = RecordingMetadata(
            version=RECORDING_FORMAT_VERSION,
            created_at=datetime.now().isoformat(),
            env_id=env_id,
            env_version=env_version,
            area_id=area_id,
            seed=seed,
            algorithm=algorithm,
            policy_name=policy_name,
            episode_id=episode_id,
        )

        self.record_full_state = record_full_state
        self.frames: list[FrameData] = []
        self.stats = RecordingStats()

        self._start_time: float | None = None
        self._step_count = 0
        self._total_reward = 0.0

    def start(self) -> None:
        """Start recording a new episode."""
        self.frames = []
        self._start_time = time.time()
        self._step_count = 0
        self._total_reward = 0.0

    def record_step(
        self,
        action: np.ndarray | list,
        obs: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any],
    ) -> None:
        """Record a single step.

        Args:
            action: Action taken
            obs: Observation received
            reward: Reward received
            terminated: Whether episode terminated
            truncated: Whether episode was truncated
            info: Additional info from environment
        """
        if self._start_time is None:
            self.start()

        timestamp = time.time() - self._start_time
        self._step_count += 1
        self._total_reward += reward

        # Extract ego state from info if available
        ego_x = info.get("ego_pos", (0, 0))[0] if "ego_pos" in info else 0.0
        ego_y = info.get("ego_pos", (0, 0))[1] if "ego_pos" in info else 0.0
        ego_speed = info.get("ego_speed", 0.0)
        ego_heading = info.get("ego_heading", 0.0)
        ego_rot = info.get("ego_rot", 0.0)

        # Convert action to list
        if isinstance(action, np.ndarray):
            action_list = action.tolist()
        else:
            action_list = list(action)

        frame = FrameData(
            timestamp=timestamp,
            step=self._step_count,
            ego_x=ego_x,
            ego_y=ego_y,
            ego_speed=ego_speed,
            ego_heading=ego_heading,
            ego_rot=ego_rot,
            action=action_list,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            distance_to_goal=info.get("distance_to_goal"),
            min_cpa=info.get("nearest_cpa"),
            target_count=info.get("target_count", 0),
        )

        # Optionally record full state snapshot
        if self.record_full_state and "state" in info:
            frame.full_state = info["state"]

        self.frames.append(frame)

    def finish(self, info: dict[str, Any]) -> Recording:
        """Finish recording and return Recording object.

        Args:
            info: Final info dict from environment

        Returns:
            Completed Recording
        """
        # Extract termination flags
        termination_flags = info.get("termination_flags", {})

        self.stats = RecordingStats(
            frame_count=len(self.frames),
            duration=self.frames[-1].timestamp if self.frames else 0.0,
            total_reward=self._total_reward,
            goal_reached=termination_flags.get("goal_reached", False),
            collision=termination_flags.get("target_collision", False)
            or termination_flags.get("collision", False),
            timeout=termination_flags.get("timeout", False),
        )

        return Recording(
            metadata=self.metadata,
            frames=self.frames.copy(),
            stats=self.stats,
        )


class RecordingWrapper(gym.Wrapper):
    """Wrapper that records episodes to NDJSON files.

    Automatically saves recordings after each episode completes.

    Usage:
        env = gym.make("waterway-v0")
        env = RecordingWrapper(
            env,
            recordings_dir="./recordings",
            record_every=1,  # Record every episode
        )

        for episode in range(10):
            obs, info = env.reset()
            done = False
            while not done:
                action = policy(obs)
                obs, reward, term, trunc, info = env.step(action)
                done = term or trunc

        env.close()
        # Recordings saved in ./recordings/
    """

    def __init__(
        self,
        env: gym.Env,
        recordings_dir: str | Path | None = None,
        record_every: int = 1,
        max_recordings: int | None = None,
        compress: bool = True,
        algorithm: str | None = None,
        policy_name: str | None = None,
        record_full_state: bool = False,
    ):
        """Initialize recording wrapper.

        Args:
            env: Environment to wrap
            recordings_dir: Directory to save recordings
            record_every: Record every N episodes (1 = every episode)
            max_recordings: Maximum recordings to keep (None = unlimited)
            compress: Whether to gzip compress recordings
            algorithm: Training algorithm name (for metadata)
            policy_name: Policy name (for metadata)
            record_full_state: Whether to record full state snapshots
        """
        super().__init__(env)

        self.recordings_dir = Path(recordings_dir or DEFAULT_RECORDINGS_DIR)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)

        self.record_every = record_every
        self.max_recordings = max_recordings
        self.compress = compress
        self.algorithm = algorithm
        self.policy_name = policy_name
        self.record_full_state = record_full_state

        self._episode_count = 0
        self._recorder: EpisodeRecorder | None = None
        self._current_seed: int | None = None
        self._recording_files: list[Path] = []

        # Get env info
        self._env_id = getattr(env, "spec", None)
        if self._env_id is not None:
            self._env_id = self._env_id.id
        else:
            self._env_id = "unknown"

    def reset(self, **kwargs) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environment and start new recording if needed."""
        obs, info = self.env.reset(**kwargs)

        self._episode_count += 1
        self._current_seed = kwargs.get("seed")

        # Start recording if this episode should be recorded
        if self._episode_count % self.record_every == 0:
            area_id = getattr(self.env.unwrapped, "area_id", None)

            self._recorder = EpisodeRecorder(
                env_id=self._env_id,
                area_id=area_id,
                seed=self._current_seed,
                algorithm=self.algorithm,
                policy_name=self.policy_name,
                episode_id=self._episode_count,
                record_full_state=self.record_full_state,
            )
            self._recorder.start()
        else:
            self._recorder = None

        return obs, info

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Step environment and record if active."""
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Record step if recording is active
        if self._recorder is not None:
            self._recorder.record_step(action, obs, reward, terminated, truncated, info)

            # Save recording when episode ends
            if terminated or truncated:
                self._save_recording(info)

        return obs, reward, terminated, truncated, info

    def _save_recording(self, info: dict[str, Any]) -> None:
        """Save the current recording to file."""
        if self._recorder is None:
            return

        recording = self._recorder.finish(info)

        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        area_suffix = f"_{recording.metadata.area_id}" if recording.metadata.area_id else ""
        ep_suffix = f"_ep{self._episode_count}"
        ext = ".ndjson.gz" if self.compress else ".ndjson"
        filename = f"recording_{timestamp}{area_suffix}{ep_suffix}{ext}"

        filepath = self.recordings_dir / filename
        recording.save(filepath, compress=self.compress)

        self._recording_files.append(filepath)

        # Cleanup old recordings if max_recordings set
        if self.max_recordings is not None:
            while len(self._recording_files) > self.max_recordings:
                old_file = self._recording_files.pop(0)
                if old_file.exists():
                    old_file.unlink()

        self._recorder = None

    def get_recordings(self) -> list[Path]:
        """Get list of recording files created by this wrapper."""
        return self._recording_files.copy()


class ReplayIterator:
    """Iterator for replaying recordings at specified speed.

    Provides time-based playback with configurable speed.
    """

    def __init__(self, recording: Recording, speed: float = 1.0):
        """Initialize replay iterator.

        Args:
            recording: Recording to replay
            speed: Playback speed multiplier (1.0 = real-time)
        """
        self.recording = recording
        self.speed = speed
        self._frame_index = 0
        self._start_time: float | None = None
        self._paused = False
        self._pause_time: float | None = None

    def start(self) -> None:
        """Start playback."""
        self._frame_index = 0
        self._start_time = time.time()
        self._paused = False

    def pause(self) -> None:
        """Pause playback."""
        if not self._paused:
            self._paused = True
            self._pause_time = time.time()

    def resume(self) -> None:
        """Resume playback."""
        if self._paused and self._pause_time is not None and self._start_time is not None:
            pause_duration = time.time() - self._pause_time
            self._start_time += pause_duration
            self._paused = False

    def seek(self, time_offset: float) -> None:
        """Seek to specified time offset.

        Args:
            time_offset: Time offset from start in seconds
        """
        if not self.recording.frames:
            return

        start_time = self.recording.frames[0].timestamp

        for i, frame in enumerate(self.recording.frames):
            if frame.timestamp - start_time >= time_offset:
                self._frame_index = i
                if self._start_time is not None:
                    self._start_time = time.time() - (time_offset / self.speed)
                return

        # Seek past end
        self._frame_index = len(self.recording.frames)

    def get_current_frame(self) -> FrameData | None:
        """Get current frame based on playback time.

        Returns:
            Current frame or None if playback complete
        """
        if self._paused:
            if 0 <= self._frame_index < len(self.recording.frames):
                return self.recording.frames[self._frame_index]
            return None

        if self._start_time is None:
            self.start()

        if not self.recording.frames:
            return None

        # Calculate elapsed playback time
        elapsed = (time.time() - self._start_time) * self.speed
        start_time = self.recording.frames[0].timestamp

        # Find frame at current time
        while self._frame_index < len(self.recording.frames):
            frame = self.recording.frames[self._frame_index]
            frame_time = frame.timestamp - start_time

            if frame_time <= elapsed:
                self._frame_index += 1
            else:
                break

        if self._frame_index > 0:
            return self.recording.frames[self._frame_index - 1]
        return self.recording.frames[0] if self.recording.frames else None

    def is_finished(self) -> bool:
        """Check if playback is complete."""
        return self._frame_index >= len(self.recording.frames)

    @property
    def progress(self) -> float:
        """Get playback progress (0.0 to 1.0)."""
        if not self.recording.frames:
            return 1.0
        return self._frame_index / len(self.recording.frames)


def list_recordings(
    recordings_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List available recordings in directory.

    Args:
        recordings_dir: Directory to search (default: ~/.cache/waterway_env/recordings)

    Returns:
        List of recording info dicts
    """
    recordings_dir = Path(recordings_dir or DEFAULT_RECORDINGS_DIR)

    if not recordings_dir.exists():
        return []

    recordings = []

    for filepath in sorted(recordings_dir.glob("*.ndjson*")):
        try:
            recording = Recording.load(filepath)
            info = {
                "filename": filepath.name,
                "filepath": str(filepath),
                "env_id": recording.metadata.env_id,
                "area_id": recording.metadata.area_id,
                "created_at": recording.metadata.created_at,
                "frame_count": recording.frame_count,
                "duration": recording.duration,
                "total_reward": recording.total_reward,
                "goal_reached": recording.stats.goal_reached,
                "collision": recording.stats.collision,
            }
            recordings.append(info)
        except Exception:
            continue

    return recordings


def load_recording(filepath: str | Path) -> Recording:
    """Load a recording from file.

    Args:
        filepath: Path to recording file

    Returns:
        Loaded Recording
    """
    return Recording.load(filepath)
