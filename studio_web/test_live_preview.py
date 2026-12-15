"""WEB-001: Verify live canvas preview pushes only when watched, without affecting canvas or trace."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from engine import daemon


def test_preview_only_pushes_when_watched_and_records_load(tmp_path) -> None:
    client = TestClient(daemon.app)
    sid = "web001_preview_test"
    r = client.post(
        "/sessions/init",
        json={"session_id": sid, "out_dir": str(tmp_path / "s"), "width": 128, "height": 128},
    )
    assert r.status_code == 200
    try:
        st = daemon._get_session(sid)
        assert client.post(f"/sessions/{sid}/layers", json={"name": "paint"}).status_code == 200

        # 1. No watchers attached -> stroke must NOT trigger preview render/push.
        r_stroke1 = client.post(
            f"/sessions/{sid}/stroke",
            json={
                "layer": "paint",
                "brush_type": "oil_flat",
                "strokes": [{"points": [[0.1, 0.5, 0.9], [0.9, 0.5, 0.9]], "size_px": 16, "color": [200, 80, 40]}],
            },
        )
        assert r_stroke1.status_code == 200
        st_unwatched = client.get(f"/sessions/{sid}/preview/status").json()
        assert st_unwatched["watchers"] == 0
        assert st_unwatched["pushes"] == 0
        assert st_unwatched["skipped"] >= 1  # stroke skipped while unwatched
        assert st_unwatched["total_ms"] == 0.0
        assert client.get(f"/sessions/{sid}/preview/frame").status_code == 204

        trace_before_attach = list(st.trace)
        undo_before_attach = len(st.canvas._undo_stack)
        pixels_before_attach = np.asarray(st.canvas.render()).copy()

        # 2. Attach watcher -> canvas, undo stack, and trace remain untouched.
        att = client.post(f"/sessions/{sid}/preview/attach").json()
        assert att["watchers"] == 1
        assert st.trace == trace_before_attach
        assert len(st.canvas._undo_stack) == undo_before_attach
        np.testing.assert_array_equal(np.asarray(st.canvas.render()), pixels_before_attach)

        # Drawing while watched pushes preview & records load metrics.
        r_stroke2 = client.post(
            f"/sessions/{sid}/stroke",
            json={
                "layer": "paint",
                "brush_type": "oil_flat",
                "strokes": [{"points": [[0.2, 0.2, 0.9], [0.8, 0.8, 0.9]], "size_px": 14, "color": [30, 100, 200]}],
            },
        )
        assert r_stroke2.status_code == 200
        st_watched = client.get(f"/sessions/{sid}/preview/status").json()
        assert st_watched["watchers"] == 1
        assert st_watched["pushes"] == 1
        assert st_watched["last_bytes"] > 0
        assert st_watched["last_ms"] > 0.0
        assert st_watched["total_ms"] >= st_watched["last_ms"]

        frame_resp = client.get(f"/sessions/{sid}/preview/frame")
        assert frame_resp.status_code == 200
        assert frame_resp.headers["content-type"] == "image/jpeg"
        assert len(frame_resp.content) == st_watched["last_bytes"]

        # 3. Detach watcher -> stops pushing and leaves canvas/trace untouched.
        trace_before_detach = list(st.trace)
        pixels_before_detach = np.asarray(st.canvas.render()).copy()
        det = client.post(f"/sessions/{sid}/preview/detach").json()
        assert det["watchers"] == 0
        assert st.trace == trace_before_detach
        np.testing.assert_array_equal(np.asarray(st.canvas.render()), pixels_before_detach)

        r_stroke3 = client.post(
            f"/sessions/{sid}/stroke",
            json={
                "layer": "paint",
                "brush_type": "oil_flat",
                "strokes": [{"points": [[0.1, 0.8, 0.9], [0.9, 0.2, 0.9]], "size_px": 14, "color": [40, 180, 90]}],
            },
        )
        assert r_stroke3.status_code == 200
        st_after_detach = client.get(f"/sessions/{sid}/preview/status").json()
        assert st_after_detach["pushes"] == 1
        assert st_after_detach["skipped"] > st_watched["skipped"]
    finally:
        if sid in daemon._SESSIONS:
            daemon._SESSIONS[sid].canvas.close()
            del daemon._SESSIONS[sid]
