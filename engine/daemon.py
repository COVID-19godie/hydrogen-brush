"""Thin FastAPI entrypoint for Brush MyPaint Daemon."""
from __future__ import annotations

import os
from fastapi import FastAPI

from engine.daemon_analysis import router as analysis_router
from engine.daemon_paint import router as paint_router
from engine.daemon_schemas import FinishReq, InitReq, PlanStrokesReq, RegionReq, TrialRegionReq
from engine.daemon_session import finish_painting, init_session, router as session_router
import engine.daemon_state as _state
from engine.daemon_state import (
    DEFAULT_SESSIONS_ROOT,
    MEMORY_ONLY_INTERMEDIATES,
    ROOT_DIR,
    SessionState,
    _SESSIONS,
    _cancel_daemon_shutdown,
    _get_session,
    _schedule_daemon_shutdown,
)
from engine.daemon_trials import router as trials_router
from engine.timelapse import export_timelapse_mp4  # noqa: F401

app = FastAPI(title="Brush MyPaint Daemon", version="2.0.0")
app.include_router(session_router)
app.include_router(paint_router)
app.include_router(analysis_router)
app.include_router(trials_router)


def main() -> None:
    import uvicorn

    host = os.environ.get("BRUSH_DAEMON_HOST", "127.0.0.1")
    port = int(os.environ.get("BRUSH_DAEMON_PORT", "18923"))
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    _state._UVICORN_SERVER = server
    try:
        server.run()
    finally:
        _cancel_daemon_shutdown()
        _state._UVICORN_SERVER = None


if __name__ == "__main__":
    main()
