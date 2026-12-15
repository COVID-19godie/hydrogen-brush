"""Shared session state, preview buffer, and lifecycle helpers for Brush MyPaint Daemon."""
from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import HTTPException
import numpy as np

from engine.mypaint_canvas import MyPaintCanvas
from engine.qa_delta import ReviewState
from engine.qa_metrics import compute_canvas_qa

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SESSIONS_ROOT = Path(os.environ.get("BRUSH_SESSIONS_DIR", str(ROOT_DIR / "sessions"))).resolve()
MEMORY_ONLY_INTERMEDIATES = os.getenv("BRUSH_MEMORY_ONLY", "1") != "0"
IDLE_RELEASE_SECONDS = 3 * 3600


@dataclass
class SessionState:
    session_id: str
    out_dir: Path
    canvas: MyPaintCanvas
    ai_name: str = "chatgpt"
    created_at: float = field(default_factory=time.time)
    last_active_at: float = field(default_factory=time.time)
    trace: list[dict[str, Any]] = field(default_factory=list)
    review_state: ReviewState = field(default_factory=ReviewState)
    inspect_seq: int = 0
    qa_log_count: int = 0
    work_meta: dict[str, Any] = field(default_factory=dict)
    preview_watchers: int = 0
    preview_pushes: int = 0
    preview_skipped: int = 0
    preview_last_bytes: int = 0
    preview_last_ms: float = 0.0
    preview_total_ms: float = 0.0
    preview_seq: int = 0
    preview_latest_jpeg: bytes | None = None
    memory_snapshots: dict[str, bytes] = field(default_factory=dict)
    progress_notes: list[str] = field(default_factory=list)
    trial_seq: int = 0
    pending_trial: dict[str, Any] | None = None

    @property
    def intermediate_dir(self) -> Path:
        path = self.out_dir / "intermediate"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def final_dir(self) -> Path:
        path = self.out_dir / "final"
        path.mkdir(parents=True, exist_ok=True)
        return path


_SESSIONS: dict[str, SessionState] = {}
_UVICORN_SERVER: Any = None
_SHUTDOWN_LOCK = threading.Lock()
_SHUTDOWN_TIMER: threading.Timer | None = None


def sessions_map() -> dict[str, SessionState]:
    mod = sys.modules.get("engine.daemon")
    if mod is not None and hasattr(mod, "_SESSIONS"):
        return mod._SESSIONS
    return _SESSIONS


def _cancel_daemon_shutdown() -> None:
    global _SHUTDOWN_TIMER
    with _SHUTDOWN_LOCK:
        if _SHUTDOWN_TIMER is not None:
            _SHUTDOWN_TIMER.cancel()
            _SHUTDOWN_TIMER = None


def _request_daemon_shutdown() -> None:
    server = _UVICORN_SERVER
    if server is not None:
        server.should_exit = True


def _schedule_daemon_shutdown(delay_sec: float = 0.5) -> None:
    global _SHUTDOWN_TIMER
    if _UVICORN_SERVER is None or os.environ.get("BRUSH_DAEMON_KEEP_ALIVE", "0") == "1":
        return
    with _SHUTDOWN_LOCK:
        if _SHUTDOWN_TIMER is not None:
            _SHUTDOWN_TIMER.cancel()
        timer = threading.Timer(delay_sec, _request_daemon_shutdown)
        timer.daemon = True
        timer.start()
        _SHUTDOWN_TIMER = timer


def _prune_idle_sessions(max_idle_sec: float = IDLE_RELEASE_SECONDS) -> None:
    now = time.time()
    smap = sessions_map()
    stale = [sid for sid, st in smap.items() if now - st.last_active_at >= max_idle_sec]
    for sid in stale:
        st = smap.pop(sid, None)
        if st is not None:
            try:
                st.canvas.close()
            except Exception:
                pass


def _get_session(sid: str) -> SessionState:
    st = sessions_map().get(sid)
    if st is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {sid}. Call 'init' first.")
    st.last_active_at = time.time()
    return st


_PREVIEW_ACTIONS = {
    "stroke", "hatch", "dabs", "wash", "strands", "smudge", "technique",
    "impasto", "watercolor_bleed", "ink_wash", "fill_shape", "shade_region",
    "shade_regions", "glow", "paint_underlay", "pt_paint", "sketch_underdrawing",
    "paint_watercolor_wash", "batch_script", "undo", "layer_create",
    "layer_props", "layer_clear",
}


def _maybe_push_preview(st: SessionState) -> None:
    """Render and cache a preview frame ONLY when at least one watcher is attached."""
    if st.preview_watchers <= 0:
        st.preview_skipped += 1
        return
    import io
    t0 = time.perf_counter()
    img = st.canvas.render(include_guides=False, grayscale=False, grid=False)
    if max(img.size) > 512:
        img = img.copy()
        img.thumbnail((512, 512))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=75)
    data = buf.getvalue()
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    st.preview_latest_jpeg = data
    st.preview_pushes += 1
    st.preview_seq += 1
    st.preview_last_bytes = len(data)
    st.preview_last_ms = dt_ms
    st.preview_total_ms = round(st.preview_total_ms + dt_ms, 3)


def _preview_load_dict(st: SessionState) -> dict[str, Any]:
    return {
        "watchers": st.preview_watchers, "pushes": st.preview_pushes,
        "skipped": st.preview_skipped, "seq": st.preview_seq,
        "last_bytes": st.preview_last_bytes, "last_ms": st.preview_last_ms,
        "total_ms": st.preview_total_ms,
    }


def _record(st: SessionState, action: str, payload: dict[str, Any]) -> None:
    st.last_active_at = time.time()
    st.trace.append({"ts": round(time.time() - st.created_at, 3), "action": action, "args": payload})
    if action in _PREVIEW_ACTIONS:
        _maybe_push_preview(st)


def _selection_snapshot(canvas: MyPaintCanvas) -> dict[str, Any]:
    if canvas.selection_mask is None:
        return {"selection_active": False, "selection_coverage": 0.0}
    return {"selection_active": True, "selection_coverage": round(float(np.mean(canvas.selection_mask > 0.05)), 4)}


_CRITIQUE_CHECKLIST = [
    "1. 形准与破几何：比例、透视、重心是否自然？是否还残留未用 eraser/stroke 打破的死板几何体？",
    "2. 黑白明度：主体与背景、受光面与背光面拉开层次了吗？（不确定请跑 inspect --grayscale）",
    "3. 虚实边缘：是否全是硬边？哪些交界该用 smudge 揉虚，哪些轮廓该留实边？",
    "4. 纠偏优先：先修正画面中最明显的一处缺陷（对照 --grid 坐标刻度），再进入下一阶段。",
]


def _compute_session_qa(st: SessionState, clean_rgb: np.ndarray) -> dict[str, Any]:
    paint_alpha = None
    if st.canvas.selection_mask is not None and st.canvas.layers:
        layer = st.canvas.layers[st.canvas.active_layer_idx]
        paint_alpha = st.canvas._get_layer_rgba(layer)[:, :, 3:4]
    return compute_canvas_qa(
        canvas_rgb=clean_rgb, ref_rgb=st.canvas._ref_rgb,
        selection_mask=st.canvas.selection_mask, paint_alpha=paint_alpha, style=st.canvas.style,
    )
