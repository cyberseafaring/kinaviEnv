"""
Web visualization and API server for waterway-env.

This module provides:
- FastAPI server for training control
- WebSocket real-time state push
- Static file serving for visualization frontend
"""

from waterway_env.web.server import create_app, run_server

__all__ = ["create_app", "run_server"]
