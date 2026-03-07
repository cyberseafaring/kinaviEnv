"""
FastAPI server for waterway-env visualization and training control.

Provides:
- REST API for training control (start/stop/status)
- WebSocket endpoint for real-time environment state push
- Recording and replay functionality for session verification
- Static file serving for web frontend
"""

import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class TrainingStatus(str, Enum):
    """Training session status."""

    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ERROR = "error"


class TrainingConfig(BaseModel):
    """Training configuration."""

    env_id: str = "waterway-v0"
    area_id: str | None = None  # Training area ID (e.g., "area_09")
    algorithm: str = "Random"  # DRL algorithm: Random, PPO, A2C, SAC, TD3, DQN
    mode: str = "random"  # Training mode: train, eval, random
    seed: int | None = None
    max_steps: int = 1000
    total_timesteps: int = 10000  # Total timesteps for training (if mode=train)
    learning_rate: float = 3e-4  # Learning rate for DRL algorithms
    render_interval: int = 1  # Send state every N steps
    step_delay: float = 0.05  # Delay between steps (seconds)
    model_path: str | None = None  # Path to load/save model


class TrainingStatusResponse(BaseModel):
    """Training status response."""

    status: TrainingStatus
    episode: int
    step: int
    total_reward: float
    message: str | None = None


class EpisodeResult(BaseModel):
    """Episode result."""

    episode: int
    total_reward: float
    steps: int
    terminated: bool
    truncated: bool
    success: bool


class RecordingConfig(BaseModel):
    """Recording configuration."""

    filename: str | None = None  # Auto-generated if not provided
    include_obs: bool = False  # Whether to include raw observations (large)


class RecordingInfo(BaseModel):
    """Recording file information."""

    filename: str
    created_at: str
    size_bytes: int
    frame_count: int
    duration_seconds: float
    env_id: str | None = None
    area_id: str | None = None


@dataclass
class RecordingState:
    """Active recording state."""

    is_recording: bool = False
    filename: str | None = None
    file_handle: Any = None
    frame_count: int = 0
    start_time: float = 0.0
    env_id: str | None = None
    area_id: str | None = None


# Recording directory
RECORDINGS_DIR = Path.home() / ".cache" / "waterway_env" / "recordings"
ENC_CACHE_DIR = Path(__file__).parent.parent / "data" / "enc_cache"


@dataclass
class TrainingSession:
    """Active training session state."""

    config: TrainingConfig
    status: TrainingStatus = TrainingStatus.IDLE
    episode: int = 0
    step: int = 0
    total_reward: float = 0.0
    env: gym.Env | None = None
    trainer: Any | None = None  # DRLTrainer instance
    thread: threading.Thread | None = None
    stop_requested: bool = False
    pause_requested: bool = False
    last_payload: dict | None = None
    episode_results: list[EpisodeResult] = field(default_factory=list)
    # Policy state
    current_policy_type: str = "random"  # "random" or "trained"
    current_model_path: str | None = None
    error_message: str | None = None


class ConnectionManager:
    """WebSocket connection manager."""

    def __init__(self):
        self.active_connections: list[WebSocket] = []
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        async with self._lock:
            self.active_connections.append(websocket)
        logger.info(f"WebSocket connected. Total: {len(self.active_connections)}")

    async def disconnect(self, websocket: WebSocket):
        async with self._lock:
            if websocket in self.active_connections:
                self.active_connections.remove(websocket)
        logger.info(f"WebSocket disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        """Broadcast message to all connected clients."""
        if not self.active_connections:
            return

        data = json.dumps(message)
        async with self._lock:
            disconnected = []
            for connection in self.active_connections:
                try:
                    await connection.send_text(data)
                except Exception:
                    disconnected.append(connection)

            for conn in disconnected:
                if conn in self.active_connections:
                    self.active_connections.remove(conn)


# Global state
manager = ConnectionManager()
session: TrainingSession | None = None
broadcast_queue: asyncio.Queue | None = None
recording_state = RecordingState()


async def broadcast_worker():
    """Background worker to broadcast messages from queue."""
    global broadcast_queue, recording_state
    while True:
        try:
            message = await broadcast_queue.get()
            if message is None:
                break
            await manager.broadcast(message)

            # Record to file if recording is active
            if recording_state.is_recording and recording_state.file_handle:
                try:
                    # Only record state messages (not pings, etc.)
                    if message.get("type") == "state":
                        record = {
                            "timestamp": time.time(),
                            "payload": message.get("payload", {})
                        }
                        recording_state.file_handle.write(json.dumps(record) + "\n")
                        recording_state.file_handle.flush()
                        recording_state.frame_count += 1
                except Exception as e:
                    logger.warning(f"Recording write error: {e}")
        except Exception as e:
            logger.error(f"Broadcast error: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global broadcast_queue

    # Startup
    broadcast_queue = asyncio.Queue()
    asyncio.create_task(broadcast_worker())
    logger.info("Waterway-env web server started")

    yield

    # Shutdown
    global session
    if session and session.thread and session.thread.is_alive():
        session.stop_requested = True
        session.thread.join(timeout=5.0)
    await broadcast_queue.put(None)
    logger.info("Waterway-env web server stopped")


def create_app() -> FastAPI:
    """Create FastAPI application."""
    app = FastAPI(
        title="Waterway-Env Training Server",
        description="Real-time DRL training visualization and control",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Static files
    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Register routes
    register_routes(app)

    return app


def register_routes(app: FastAPI):
    """Register API routes."""

    @app.get("/", response_class=HTMLResponse)
    async def root():
        """Serve main visualization page."""
        static_dir = Path(__file__).parent / "static"
        index_path = static_dir / "index.html"
        if index_path.exists():
            return index_path.read_text()
        return """
        <!DOCTYPE html>
        <html>
        <head><title>Waterway-Env</title></head>
        <body>
            <h1>Waterway-Env Training Server</h1>
            <p>Static files not found. Please check installation.</p>
            <p>API docs: <a href="/docs">/docs</a></p>
        </body>
        </html>
        """

    @app.get("/api/status", response_model=TrainingStatusResponse)
    async def get_status():
        """Get current training status."""
        global session
        if session is None:
            return TrainingStatusResponse(
                status=TrainingStatus.IDLE,
                episode=0,
                step=0,
                total_reward=0.0,
                message="No active session",
            )
        return TrainingStatusResponse(
            status=session.status,
            episode=session.episode,
            step=session.step,
            total_reward=session.total_reward,
            message=session.error_message,
        )

    @app.post("/api/start", response_model=TrainingStatusResponse)
    async def start_training(config: TrainingConfig):
        """Start a new training session."""
        global session

        if session and session.status == TrainingStatus.RUNNING:
            raise HTTPException(status_code=400, detail="Training already running")

        # Create new session
        session = TrainingSession(config=config)

        # Start training in background thread
        def training_loop():
            _run_training_loop(session)

        session.thread = threading.Thread(target=training_loop, daemon=True)
        session.status = TrainingStatus.RUNNING
        session.thread.start()

        return TrainingStatusResponse(
            status=session.status,
            episode=session.episode,
            step=session.step,
            total_reward=session.total_reward,
            message="Training started",
        )

    @app.post("/api/stop", response_model=TrainingStatusResponse)
    async def stop_training():
        """Stop current training session."""
        global session

        if session is None or session.status == TrainingStatus.IDLE:
            raise HTTPException(status_code=400, detail="No active training session")

        session.stop_requested = True

        # Wait for thread to stop
        if session.thread and session.thread.is_alive():
            session.thread.join(timeout=2.0)

        session.status = TrainingStatus.IDLE

        return TrainingStatusResponse(
            status=session.status,
            episode=session.episode,
            step=session.step,
            total_reward=session.total_reward,
            message="Training stopped",
        )

    @app.post("/api/pause", response_model=TrainingStatusResponse)
    async def pause_training():
        """Pause current training session."""
        global session

        if session is None or session.status != TrainingStatus.RUNNING:
            raise HTTPException(status_code=400, detail="No running training session")

        session.pause_requested = True
        session.status = TrainingStatus.PAUSED

        return TrainingStatusResponse(
            status=session.status,
            episode=session.episode,
            step=session.step,
            total_reward=session.total_reward,
            message="Training paused",
        )

    @app.post("/api/resume", response_model=TrainingStatusResponse)
    async def resume_training():
        """Resume paused training session."""
        global session

        if session is None or session.status != TrainingStatus.PAUSED:
            raise HTTPException(status_code=400, detail="No paused training session")

        session.pause_requested = False
        session.status = TrainingStatus.RUNNING

        return TrainingStatusResponse(
            status=session.status,
            episode=session.episode,
            step=session.step,
            total_reward=session.total_reward,
            message="Training resumed",
        )

    @app.get("/api/episodes")
    async def get_episodes():
        """Get episode results."""
        global session
        if session is None:
            return {"episodes": []}
        return {"episodes": [r.model_dump() for r in session.episode_results]}

    @app.get("/api/scenarios")
    async def get_scenarios():
        """Get available training areas."""
        from waterway_env.backends.factory import create_backend

        try:
            backend = create_backend()
        except Exception as e:
            logger.warning(f"Backend creation failed for /api/scenarios: {e}")
            return {"areas": [], "error": str(e)}

        try:
            areas = backend.get_training_areas()
            return {
                "areas": [
                    {
                        "area_id": a.area_id,
                        "name": a.name,
                        "split": a.split,
                        "total_ais_records": a.total_ais_records,
                        "total_ships": a.total_ships,
                    }
                    for a in areas
                ]
            }
        except Exception as e:
            logger.warning(f"Failed to query training areas: {e}")
            return {"areas": [], "error": str(e)}
        finally:
            backend.close()

    @app.get("/api/enc-cache")
    async def list_enc_cache():
        """List locally cached ENC area files for offline visualization."""
        if not ENC_CACHE_DIR.exists():
            return {"areas": []}
        areas = sorted([p.stem for p in ENC_CACHE_DIR.glob("*.geojson")])
        return {"areas": areas}

    @app.get("/api/enc-cache/{area_id}")
    async def get_enc_cache(area_id: str):
        """Return offline ENC cache GeoJSON for a training area."""
        path = ENC_CACHE_DIR / f"{area_id}.geojson"
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"ENC cache not found: {area_id}")
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return JSONResponse(content=data)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read ENC cache: {e}") from e

    @app.get("/api/algorithms")
    async def get_algorithms():
        """Get available DRL algorithms."""
        from waterway_env.training import DRLTrainer
        return {
            "algorithms": DRLTrainer.SUPPORTED_ALGORITHMS,
            "default": "Random",
            "modes": ["random", "train", "eval"],
        }

    @app.get("/api/payload")
    async def get_payload():
        """Get latest environment state payload."""
        global session
        if session is None or session.last_payload is None:
            raise HTTPException(status_code=404, detail="No payload available")
        return session.last_payload

    # =========================================================================
    # Recording API Endpoints
    # =========================================================================

    @app.post("/api/recording/start")
    async def start_recording(config: RecordingConfig = RecordingConfig()):
        """Start recording WebSocket payloads to NDJSON file."""
        global recording_state, session

        if recording_state.is_recording:
            raise HTTPException(status_code=400, detail="Recording already in progress")

        # Ensure recordings directory exists
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

        # Generate filename if not provided
        if config.filename:
            filename = config.filename
            if not filename.endswith(".ndjson"):
                filename += ".ndjson"
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            area_suffix = f"_{session.config.area_id}" if session and session.config.area_id else ""
            filename = f"recording_{timestamp}{area_suffix}.ndjson"

        filepath = RECORDINGS_DIR / filename

        try:
            # Open file for writing
            recording_state.file_handle = open(filepath, "w", encoding="utf-8")

            # Write header with metadata
            header = {
                "type": "header",
                "version": "1.0",
                "created_at": datetime.now().isoformat(),
                "env_id": session.config.env_id if session else None,
                "area_id": session.config.area_id if session else None,
                "algorithm": session.config.algorithm if session else None,
            }
            recording_state.file_handle.write(json.dumps(header) + "\n")

            recording_state.is_recording = True
            recording_state.filename = filename
            recording_state.frame_count = 0
            recording_state.start_time = time.time()
            recording_state.env_id = session.config.env_id if session else None
            recording_state.area_id = session.config.area_id if session else None

            logger.info(f"Recording started: {filename}")

            return {
                "status": "recording",
                "filename": filename,
                "message": "Recording started"
            }

        except Exception as e:
            logger.error(f"Failed to start recording: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to start recording: {e}")

    @app.post("/api/recording/stop")
    async def stop_recording():
        """Stop current recording."""
        global recording_state

        if not recording_state.is_recording:
            raise HTTPException(status_code=400, detail="No recording in progress")

        try:
            # Write footer with summary
            duration = time.time() - recording_state.start_time
            footer = {
                "type": "footer",
                "frame_count": recording_state.frame_count,
                "duration_seconds": duration,
                "ended_at": datetime.now().isoformat(),
            }
            recording_state.file_handle.write(json.dumps(footer) + "\n")

            # Close file
            recording_state.file_handle.close()

            filename = recording_state.filename
            frame_count = recording_state.frame_count

            # Reset state
            recording_state.is_recording = False
            recording_state.file_handle = None

            logger.info(f"Recording stopped: {filename} ({frame_count} frames, {duration:.1f}s)")

            return {
                "status": "stopped",
                "filename": filename,
                "frame_count": frame_count,
                "duration_seconds": duration,
                "message": "Recording stopped"
            }

        except Exception as e:
            logger.error(f"Failed to stop recording: {e}")
            recording_state.is_recording = False
            recording_state.file_handle = None
            raise HTTPException(status_code=500, detail=f"Failed to stop recording: {e}")

    @app.get("/api/recording/status")
    async def get_recording_status():
        """Get current recording status."""
        global recording_state

        if recording_state.is_recording:
            duration = time.time() - recording_state.start_time
            return {
                "is_recording": True,
                "filename": recording_state.filename,
                "frame_count": recording_state.frame_count,
                "duration_seconds": duration,
            }
        else:
            return {
                "is_recording": False,
                "filename": None,
                "frame_count": 0,
                "duration_seconds": 0,
            }

    @app.get("/api/recordings")
    async def list_recordings():
        """List available recording files."""
        recordings = []

        if not RECORDINGS_DIR.exists():
            return {"recordings": []}

        for filepath in sorted(RECORDINGS_DIR.glob("*.ndjson"), reverse=True):
            try:
                # Read header and footer to get metadata
                info = _parse_recording_info(filepath)
                if info:
                    recordings.append(info)
            except Exception as e:
                logger.warning(f"Failed to parse recording {filepath}: {e}")

        return {"recordings": recordings}

    @app.get("/api/recordings/{filename}")
    async def get_recording(filename: str):
        """Download a recording file."""
        filepath = RECORDINGS_DIR / filename

        if not filepath.exists():
            raise HTTPException(status_code=404, detail="Recording not found")

        # Validate it's within the recordings directory (prevent path traversal)
        try:
            filepath.resolve().relative_to(RECORDINGS_DIR.resolve())
        except ValueError:
            raise HTTPException(status_code=403, detail="Access denied")

        return FileResponse(
            filepath,
            media_type="application/x-ndjson",
            filename=filename
        )

    @app.get("/api/recordings/{filename}/stream")
    async def stream_recording(filename: str):
        """Stream a recording file for replay."""
        filepath = RECORDINGS_DIR / filename

        if not filepath.exists():
            raise HTTPException(status_code=404, detail="Recording not found")

        # Validate path
        try:
            filepath.resolve().relative_to(RECORDINGS_DIR.resolve())
        except ValueError:
            raise HTTPException(status_code=403, detail="Access denied")

        def generate():
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    yield line

        return StreamingResponse(
            generate(),
            media_type="application/x-ndjson"
        )

    @app.delete("/api/recordings/{filename}")
    async def delete_recording(filename: str):
        """Delete a recording file."""
        filepath = RECORDINGS_DIR / filename

        if not filepath.exists():
            raise HTTPException(status_code=404, detail="Recording not found")

        # Validate path
        try:
            filepath.resolve().relative_to(RECORDINGS_DIR.resolve())
        except ValueError:
            raise HTTPException(status_code=403, detail="Access denied")

        filepath.unlink()
        logger.info(f"Deleted recording: {filename}")

        return {"status": "deleted", "filename": filename}

    # =========================================================================
    # Models API - Policy management
    # =========================================================================

    MODELS_DIR = Path(os.getenv("WATERWAY_MODELS_DIR", "~/.cache/waterway_env/models")).expanduser()

    @app.get("/api/models")
    async def list_models():
        """List available trained models."""
        models = []

        if not MODELS_DIR.exists():
            MODELS_DIR.mkdir(parents=True, exist_ok=True)

        for file in MODELS_DIR.glob("*.zip"):
            stat = file.stat()
            # Parse model info from filename: algorithm_env_timestamp.zip
            parts = file.stem.split("_")
            algorithm = parts[0] if parts else "unknown"

            models.append({
                "filename": file.name,
                "algorithm": algorithm,
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            })

        # Sort by modification time (newest first)
        models.sort(key=lambda x: x["modified_at"], reverse=True)

        return {"models": models, "models_dir": str(MODELS_DIR)}

    @app.post("/api/models/upload")
    async def upload_model(file: Any):
        """Upload a trained model file."""
        from fastapi import UploadFile, File

        if not MODELS_DIR.exists():
            MODELS_DIR.mkdir(parents=True, exist_ok=True)

        # This is a placeholder - actual implementation would use proper file upload
        return {"status": "not_implemented", "message": "Use model_path in training config instead"}

    @app.get("/api/models/{filename}")
    async def get_model_info(filename: str):
        """Get detailed info about a model."""
        filepath = MODELS_DIR / filename

        if not filepath.exists():
            raise HTTPException(status_code=404, detail="Model not found")

        stat = filepath.stat()
        parts = filepath.stem.split("_")

        return {
            "filename": filename,
            "algorithm": parts[0] if parts else "unknown",
            "size_bytes": stat.st_size,
            "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "path": str(filepath),
        }

    @app.delete("/api/models/{filename}")
    async def delete_model(filename: str):
        """Delete a model file."""
        filepath = MODELS_DIR / filename

        if not filepath.exists():
            raise HTTPException(status_code=404, detail="Model not found")

        if ".." in filename or filename.startswith("/"):
            raise HTTPException(status_code=403, detail="Access denied")

        filepath.unlink()
        logger.info(f"Deleted model: {filename}")

        return {"status": "deleted", "filename": filename}

    @app.post("/api/policy/switch")
    async def switch_policy(policy_type: str = "random", model_path: str | None = None):
        """Switch the current policy type.

        Args:
            policy_type: "random" or "trained"
            model_path: Path to model file (required if policy_type is "trained")
        """
        if policy_type == "trained" and not model_path:
            raise HTTPException(status_code=400, detail="model_path required for trained policy")

        if policy_type == "trained":
            # Verify model exists
            path = Path(model_path)
            if not path.exists():
                # Check in models dir
                path = MODELS_DIR / model_path
                if not path.exists():
                    raise HTTPException(status_code=404, detail="Model not found")

        # Store policy preference (will be used on next training start)
        state.current_policy_type = policy_type
        state.current_model_path = model_path if policy_type == "trained" else None

        logger.info(f"Policy switched to: {policy_type} (model: {model_path})")

        return {
            "status": "ok",
            "policy_type": policy_type,
            "model_path": model_path,
        }

    @app.get("/api/policy")
    async def get_current_policy():
        """Get current policy configuration."""
        return {
            "policy_type": getattr(state, "current_policy_type", "random"),
            "model_path": getattr(state, "current_model_path", None),
            "available_types": ["random", "trained"],
        }

    # =========================================================================
    # Reports API - Automated report generation
    # =========================================================================

    REPORTS_DIR = Path(os.getenv("WATERWAY_REPORTS_DIR", "~/.cache/waterway_env/reports")).expanduser()

    @app.get("/api/reports")
    async def list_reports():
        """List available training reports."""
        reports = []

        if not REPORTS_DIR.exists():
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        for file in REPORTS_DIR.glob("*.json"):
            try:
                with open(file, 'r') as f:
                    report_data = json.load(f)
                reports.append({
                    "filename": file.name,
                    "created_at": report_data.get("created_at", ""),
                    "algorithm": report_data.get("algorithm", "unknown"),
                    "total_episodes": report_data.get("total_episodes", 0),
                    "success_rate": report_data.get("success_rate", 0),
                })
            except Exception:
                pass

        reports.sort(key=lambda x: x["created_at"], reverse=True)
        return {"reports": reports, "reports_dir": str(REPORTS_DIR)}

    @app.post("/api/reports/generate")
    async def generate_report():
        """Generate a training report from current session data."""
        if not state.episode_results:
            raise HTTPException(status_code=400, detail="No episode data available")

        # Compute statistics
        total_episodes = len(state.episode_results)
        successful_episodes = sum(1 for ep in state.episode_results if ep.success)
        success_rate = successful_episodes / total_episodes if total_episodes > 0 else 0

        rewards = [ep.total_reward for ep in state.episode_results]
        steps_list = [ep.steps for ep in state.episode_results]

        report = {
            "created_at": datetime.now().isoformat(),
            "algorithm": state.config.algorithm if state.config else "unknown",
            "env_id": state.config.env_id if state.config else "unknown",
            "area_id": state.config.area_id if state.config else None,
            "total_episodes": total_episodes,
            "success_rate": success_rate,
            "statistics": {
                "reward": {
                    "mean": float(np.mean(rewards)) if rewards else 0,
                    "std": float(np.std(rewards)) if rewards else 0,
                    "min": float(np.min(rewards)) if rewards else 0,
                    "max": float(np.max(rewards)) if rewards else 0,
                },
                "steps": {
                    "mean": float(np.mean(steps_list)) if steps_list else 0,
                    "std": float(np.std(steps_list)) if steps_list else 0,
                    "min": int(np.min(steps_list)) if steps_list else 0,
                    "max": int(np.max(steps_list)) if steps_list else 0,
                },
            },
            "episodes": [
                {
                    "episode": ep.episode,
                    "reward": ep.total_reward,
                    "steps": ep.steps,
                    "success": ep.success,
                    "terminated": ep.terminated,
                    "truncated": ep.truncated,
                }
                for ep in state.episode_results
            ],
            "config": {
                "seed": state.config.seed if state.config else None,
                "max_steps": state.config.max_steps if state.config else None,
                "learning_rate": state.config.learning_rate if state.config else None,
            },
        }

        # Save report
        if not REPORTS_DIR.exists():
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        algo = state.config.algorithm if state.config else "unknown"
        filename = f"report_{algo}_{timestamp}.json"
        filepath = REPORTS_DIR / filename

        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)

        logger.info(f"Generated report: {filename}")

        return {
            "status": "ok",
            "filename": filename,
            "report": report,
        }

    @app.get("/api/reports/{filename}")
    async def get_report(filename: str):
        """Get a specific training report."""
        filepath = REPORTS_DIR / filename

        if not filepath.exists():
            raise HTTPException(status_code=404, detail="Report not found")

        with open(filepath, 'r') as f:
            report = json.load(f)

        return report

    @app.delete("/api/reports/{filename}")
    async def delete_report(filename: str):
        """Delete a training report."""
        filepath = REPORTS_DIR / filename

        if not filepath.exists():
            raise HTTPException(status_code=404, detail="Report not found")

        if ".." in filename or filename.startswith("/"):
            raise HTTPException(status_code=403, detail="Access denied")

        filepath.unlink()
        logger.info(f"Deleted report: {filename}")

        return {"status": "deleted", "filename": filename}

    @app.get("/api/reports/{filename}/export")
    async def export_reproducibility_package(filename: str):
        """Export a reproducibility package for a report.

        Returns a JSON containing:
        - Report data
        - Environment config
        - Episode seeds
        - Git hash (if available)
        """
        filepath = REPORTS_DIR / filename

        if not filepath.exists():
            raise HTTPException(status_code=404, detail="Report not found")

        with open(filepath, 'r') as f:
            report = json.load(f)

        # Try to get git hash
        git_hash = None
        try:
            import subprocess
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                git_hash = result.stdout.strip()
        except Exception:
            pass

        # Try to get env version
        try:
            from waterway_env.version import env_version, api_version
        except ImportError:
            env_version = "unknown"
            api_version = "unknown"

        package = {
            "package_version": "1.0",
            "created_at": datetime.now().isoformat(),
            "git_hash": git_hash,
            "env_version": env_version,
            "api_version": api_version,
            "report": report,
            "reproducibility_info": {
                "seed": report.get("config", {}).get("seed"),
                "env_id": report.get("env_id"),
                "area_id": report.get("area_id"),
                "algorithm": report.get("algorithm"),
            },
        }

        return package

    @app.get("/api/verify")
    async def verify_features():
        """Verify environment features including dynamic target management.

        This API performs integration tests and returns detailed results.
        """
        results = {
            "basic_env": {"passed": False, "message": ""},
            "heading_velocity_semantics": {"passed": False, "message": ""},
            "projection_wgs84": {"passed": False, "message": ""},
            "vessel_types": {"passed": False, "message": ""},
            "db_schemas": {"passed": False, "message": ""},
            "web_server": {"passed": True, "message": "Web server is running"},
        }

        try:
            # Test 0: DB schema readiness (ENC + AIS)
            # This catches the most common "blank map / no targets" failures:
            # - Tegola reachable but ENC tables not imported (e.g., depare missing)
            # - waterway-v0 cannot start because training_areas / ais_records missing
            try:
                import psycopg2

                conn = psycopg2.connect(
                    host=os.getenv("WATERWAY_DB_HOST", "localhost"),
                    port=int(os.getenv("WATERWAY_DB_PORT", "5432")),
                    dbname=os.getenv("WATERWAY_DB_NAME", "enc"),
                    user=os.getenv("WATERWAY_DB_USER", "postgres"),
                    password=os.getenv("WATERWAY_DB_PASSWORD", ""),
                )
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT table_name
                        FROM information_schema.tables
                        WHERE table_schema = 'public'
                        """
                    )
                    tables = {r[0] for r in cur.fetchall()}

                # Minimal expectations
                required_for_tiles = {"depare", "lndare", "coalne", "depcnt"}
                required_for_env = {"training_areas", "ais_records"}
                missing_tiles = sorted(required_for_tiles - tables)
                missing_env = sorted(required_for_env - tables)

                if missing_tiles or missing_env:
                    msg_parts = []
                    if missing_tiles:
                        msg_parts.append(f"Missing ENC tables for tiles: {', '.join(missing_tiles)}")
                    if missing_env:
                        msg_parts.append(f"Missing training tables: {', '.join(missing_env)}")
                    msg_parts.append(
                        "Fix: import S-57 ENC (creates depare/...) then init training_areas and import AIS."
                    )
                    results["db_schemas"]["passed"] = False
                    results["db_schemas"]["message"] = " | ".join(msg_parts)
                else:
                    results["db_schemas"]["passed"] = True
                    results["db_schemas"]["message"] = (
                        "DB schemas look ready (ENC layers + training tables present)"
                    )
                conn.close()
            except Exception as e:
                results["db_schemas"]["passed"] = False
                results["db_schemas"]["message"] = f"DB check failed: {str(e)}"

            # Test 1: Basic environment
            import gymnasium as gym
            import waterway_env  # noqa: F401

            env_kwargs = {"area_id": "area_09"}
            env = gym.make("waterway-v0", render_mode="web_payload", **env_kwargs)
            obs, info = env.reset(seed=42, options=env_kwargs)
            results["basic_env"]["passed"] = True
            results["basic_env"]["message"] = (
                f"Environment created. obs_shape={env.observation_space.shape}, "
                f"n_targets={info.get('n_targets', 0)}"
            )

            # Run a few steps
            for _ in range(10):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break

            # Test 2: Heading/Velocity Semantics
            try:
                from waterway_env.core.math.kinematics import velocity_from_speed_heading
                from waterway_env.core.math.angles import unit_vector_to_heading

                semantic_errors = []
                speed = 10.0

                # Test cardinal headings
                cardinal_tests = [
                    (0, "North", lambda vx, vy: abs(vx) < 0.1 and vy > 0),
                    (90, "East", lambda vx, vy: vx > 0 and abs(vy) < 0.1),
                    (180, "South", lambda vx, vy: abs(vx) < 0.1 and vy < 0),
                    (270, "West", lambda vx, vy: vx < 0 and abs(vy) < 0.1),
                ]

                for heading, direction, check_fn in cardinal_tests:
                    vx, vy = velocity_from_speed_heading(speed, heading)
                    if not check_fn(vx, vy):
                        semantic_errors.append(
                            f"{direction}({heading}°): vx={vx:.2f}, vy={vy:.2f}"
                        )

                # Test roundtrip: heading -> velocity -> heading
                for heading in [0, 45, 90, 135, 180, 225, 270, 315]:
                    vx, vy = velocity_from_speed_heading(speed, heading)
                    recovered = unit_vector_to_heading(vx, vy)
                    diff = abs(recovered - heading)
                    if diff > 0.1 and abs(diff - 360) > 0.1:
                        semantic_errors.append(
                            f"Roundtrip {heading}° -> ({vx:.2f},{vy:.2f}) -> {recovered:.1f}°"
                        )

                if semantic_errors:
                    results["heading_velocity_semantics"]["message"] = (
                        f"Errors: {'; '.join(semantic_errors[:3])}"
                    )
                else:
                    results["heading_velocity_semantics"]["passed"] = True
                    results["heading_velocity_semantics"]["message"] = (
                        "All cardinal headings and roundtrips correct"
                    )

            except Exception as e:
                results["heading_velocity_semantics"]["message"] = f"Error: {str(e)}"

            # Test 3: Projection and WGS84
            try:
                # Get payload to check WGS84 and projection
                payload = env.render()
                projection_errors = []

                if payload:
                    # Check ego.wgs84
                    ego_wgs84 = payload.get("ego", {}).get("wgs84", [0, 0])
                    if ego_wgs84[0] == 0 and ego_wgs84[1] == 0:
                        projection_errors.append("ego.wgs84 is [0,0] (no projection)")
                    else:
                        lon, lat = ego_wgs84
                        if not (-180 <= lon <= 180):
                            projection_errors.append(f"Invalid longitude: {lon}")
                        if not (-90 <= lat <= 90):
                            projection_errors.append(f"Invalid latitude: {lat}")

                    # Check projection info
                    proj = payload.get("projection")
                    if proj:
                        origin_lon = proj.get("origin_lon", 0)
                        origin_lat = proj.get("origin_lat", 0)
                        epsg = proj.get("epsg_code", 0)

                        if not (-180 <= origin_lon <= 180):
                            projection_errors.append(f"Invalid origin_lon: {origin_lon}")
                        if not (-90 <= origin_lat <= 90):
                            projection_errors.append(f"Invalid origin_lat: {origin_lat}")
                        if not (32600 <= epsg <= 32760 or epsg == 0):
                            projection_errors.append(f"Unusual EPSG: {epsg}")

                        # Verify consistency: ego.wgs84 should be near origin
                        if ego_wgs84[0] != 0 and ego_wgs84[1] != 0:
                            dist_lon = abs(ego_wgs84[0] - origin_lon)
                            dist_lat = abs(ego_wgs84[1] - origin_lat)
                            if dist_lon > 1 or dist_lat > 1:
                                projection_errors.append(
                                    f"ego.wgs84 far from origin: Δlon={dist_lon:.3f}°, Δlat={dist_lat:.3f}°"
                                )
                    else:
                        projection_errors.append("No projection info in payload")

                    # Check heading consistency in payload
                    ego = payload.get("ego", {})
                    heading_nautical = ego.get("heading_deg_nautical", 0)
                    velocity = ego.get("velocity", [0, 0])
                    speed = ego.get("speed", 0)

                    if speed > 0.1 and velocity[0] != 0 and velocity[1] != 0:
                        recovered_heading = unit_vector_to_heading(velocity[0], velocity[1])
                        diff = abs(recovered_heading - heading_nautical)
                        if diff > 1 and abs(diff - 360) > 1:
                            projection_errors.append(
                                f"Heading/velocity mismatch: h={heading_nautical:.1f}°, "
                                f"v→{recovered_heading:.1f}°"
                            )

                if projection_errors:
                    results["projection_wgs84"]["message"] = (
                        f"Issues: {'; '.join(projection_errors[:3])}"
                    )
                else:
                    results["projection_wgs84"]["passed"] = True
                    if payload and payload.get("projection"):
                        proj = payload["projection"]
                        ego_wgs84 = payload.get("ego", {}).get("wgs84", [0, 0])
                        results["projection_wgs84"]["message"] = (
                            f"OK: origin=({proj['origin_lon']:.4f}, {proj['origin_lat']:.4f}), "
                            f"ego=({ego_wgs84[0]:.4f}, {ego_wgs84[1]:.4f}), EPSG={proj['epsg_code']}"
                        )
                    else:
                        results["projection_wgs84"]["message"] = "No projection available"

            except Exception as e:
                results["projection_wgs84"]["message"] = f"Error: {str(e)}"

            # Test 4: Vessel types diversity
            from waterway_env.core.vessel_types import get_all_vessel_types
            vessel_types = get_all_vessel_types()
            expected_types = {"cargo", "barge", "tug", "tanker", "passenger", "fishing", "container"}
            available = set(vessel_types.keys()) & expected_types
            if len(available) >= 7:
                results["vessel_types"]["passed"] = True
                results["vessel_types"]["message"] = (
                    f"All vessel types available: {', '.join(sorted(available))}"
                )
            else:
                results["vessel_types"]["message"] = (
                    f"Missing vessel types. Available: {', '.join(sorted(available))}"
                )

            env.close()

        except Exception as e:
            logger.exception("Verification error")
            results["basic_env"]["message"] = f"Error: {str(e)}"

        # Calculate overall pass status
        all_passed = all(r["passed"] for r in results.values())

        return {
            "success": all_passed,
            "results": results,
            "message": "All tests passed" if all_passed else "Some tests failed",
        }

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        """WebSocket endpoint for real-time state updates."""
        await manager.connect(websocket)
        try:
            while True:
                # Keep connection alive, receive any client messages
                data = await websocket.receive_text()
                # Handle client commands if needed
                try:
                    cmd = json.loads(data)
                    if cmd.get("type") == "ping":
                        await websocket.send_text(json.dumps({"type": "pong"}))
                except json.JSONDecodeError:
                    pass
        except WebSocketDisconnect:
            await manager.disconnect(websocket)


def _run_training_loop(sess: TrainingSession):
    """Run training loop in background thread."""
    global broadcast_queue

    try:
        import waterway_env  # noqa: F401
        from waterway_env.training import DRLTrainer, TrainingMode

        # Create environment
        if sess.config.env_id != "waterway-v0":
            raise ValueError("Only 'waterway-v0' is supported in this repository configuration")

        env_kwargs: dict[str, Any] = {}
        if sess.config.area_id:
            env_kwargs["area_id"] = sess.config.area_id
        # Extend episode time window so sparse AIS data yields more targets
        env_kwargs["episode_duration_s"] = 7200.0

        sess.env = gym.make(sess.config.env_id, render_mode="web_payload", **env_kwargs)

        # Map mode string to TrainingMode enum
        mode_map = {
            "train": TrainingMode.TRAIN,
            "eval": TrainingMode.EVAL,
            "random": TrainingMode.RANDOM,
        }
        training_mode = mode_map.get(sess.config.mode.lower(), TrainingMode.RANDOM)

        # Create trainer
        logger.info(
            f"Creating trainer: algorithm={sess.config.algorithm}, mode={training_mode}"
        )
        sess.trainer = DRLTrainer(
            env=sess.env,
            algorithm=sess.config.algorithm,
            total_timesteps=sess.config.total_timesteps,
            mode=training_mode,
            model_path=sess.config.model_path,
            learning_rate=sess.config.learning_rate,
        )

        # Define step callback for real-time updates
        def step_callback(step_info: dict):
            """Callback for each training step."""
            if sess.stop_requested or sess.pause_requested:
                return

            action = step_info.get("action")
            reward = step_info.get("reward", 0.0)
            done = step_info.get("done", False)

            # Update session state
            sess.step += 1
            if isinstance(reward, (list, np.ndarray)):
                reward = float(reward[0]) if len(reward) > 0 else 0.0
            sess.total_reward += float(reward)

            # Get render payload
            if sess.step % sess.config.render_interval == 0:
                payload = sess.env.render()
                if payload:
                    sess.last_payload = payload
                    # Add training metadata
                    payload["training"] = {
                        "episode": sess.episode,
                        "step": sess.step,
                        "total_reward": float(sess.total_reward),
                        "action": action.tolist() if hasattr(action, "tolist") else list(action) if action is not None else [0, 0],
                        "reward": float(reward),
                        "algorithm": sess.config.algorithm,
                        "mode": sess.config.mode,
                    }
                    _queue_broadcast({"type": "state", "payload": payload})

            # Step delay
            if sess.config.step_delay > 0:
                time.sleep(sess.config.step_delay)

        # For SB3 training mode, we use the built-in learning loop
        if training_mode == TrainingMode.TRAIN:
            logger.info(f"Starting DRL training with {sess.config.algorithm}")
            sess.episode = 1

            _queue_broadcast({
                "type": "episode_start",
                "episode": sess.episode,
                "env_id": sess.config.env_id,
                "algorithm": sess.config.algorithm,
            })

            # Train (this will handle multiple episodes internally)
            result = sess.trainer.train(step_callback=step_callback)

            sess.status = TrainingStatus.COMPLETED
            _queue_broadcast({
                "type": "training_complete",
                "result": result,
            })

        else:
            # For eval/random mode, run episode-based loop
            while not sess.stop_requested:
                # Reset for new episode
                sess.episode += 1
                sess.step = 0
                sess.total_reward = 0.0

                options = {}
                if sess.config.area_id:
                    options["area_id"] = sess.config.area_id

                obs, info = sess.env.reset(
                    seed=sess.config.seed,
                    options=options or None,
                )

                # Broadcast episode start
                _queue_broadcast({
                    "type": "episode_start",
                    "episode": sess.episode,
                    "env_id": sess.config.env_id,
                    "algorithm": sess.config.algorithm,
                })

                terminated = False
                truncated = False

                while not (terminated or truncated) and not sess.stop_requested:
                    # Handle pause
                    while sess.pause_requested and not sess.stop_requested:
                        time.sleep(0.1)

                    if sess.stop_requested:
                        break

                    # Get action from trainer
                    action = sess.trainer.predict(obs, deterministic=(training_mode == TrainingMode.EVAL))

                    obs, reward, terminated, truncated, info = sess.env.step(action)

                    # Call step callback
                    step_callback({
                        "action": action,
                        "reward": reward,
                        "done": terminated or truncated,
                        "obs": obs,
                        "info": info,
                    })

                    # Check max steps
                    if sess.step >= sess.config.max_steps:
                        truncated = True

                # Episode complete
                result = EpisodeResult(
                    episode=sess.episode,
                    total_reward=sess.total_reward,
                    steps=sess.step,
                    terminated=terminated,
                    truncated=truncated,
                    success=terminated and sess.total_reward > 0,
                )
                sess.episode_results.append(result)

                _queue_broadcast({
                    "type": "episode_end",
                    "result": result.model_dump(),
                })

        sess.status = TrainingStatus.COMPLETED

    except Exception as e:
        logger.exception("Training error")
        sess.status = TrainingStatus.ERROR
        sess.error_message = str(e)
        _queue_broadcast({"type": "error", "message": str(e)})

    finally:
        if sess.env:
            sess.env.close()


def _queue_broadcast(message: dict):
    """Queue message for broadcast (thread-safe)."""
    global broadcast_queue
    if broadcast_queue:
        try:
            # Use asyncio to put in queue from sync context
            loop = asyncio.new_event_loop()
            loop.run_until_complete(broadcast_queue.put(message))
            loop.close()
        except Exception:
            pass


def _parse_recording_info(filepath: Path) -> dict | None:
    """Parse recording file to extract metadata."""
    header = None
    footer = None
    frame_count = 0

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line.strip())
                    if record.get("type") == "header":
                        header = record
                    elif record.get("type") == "footer":
                        footer = record
                    elif "timestamp" in record:
                        frame_count += 1
                except json.JSONDecodeError:
                    continue

        # Use footer frame_count if available, otherwise use counted
        if footer:
            frame_count = footer.get("frame_count", frame_count)

        return {
            "filename": filepath.name,
            "created_at": header.get("created_at", "") if header else "",
            "size_bytes": filepath.stat().st_size,
            "frame_count": frame_count,
            "duration_seconds": footer.get("duration_seconds", 0) if footer else 0,
            "env_id": header.get("env_id") if header else None,
            "area_id": header.get("area_id") if header else None,
            "algorithm": header.get("algorithm") if header else None,
        }
    except Exception as e:
        logger.warning(f"Failed to parse recording {filepath}: {e}")
        return None


def run_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """Run the web server."""
    import uvicorn

    uvicorn.run(
        "waterway_env.web.server:create_app",
        host=host,
        port=port,
        reload=reload,
        factory=True,
    )


# Create default app instance
app = create_app()

if __name__ == "__main__":
    run_server()
