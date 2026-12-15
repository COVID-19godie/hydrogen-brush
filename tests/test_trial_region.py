import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from engine.daemon import _SESSIONS, app
from engine.mypaint_canvas import MyPaintCanvas
from engine.techniques.replay import state
from engine.techniques.sequences import draw
from engine.techniques.trial import fingerprint

WIDTH, HEIGHT = 96, 64
STROKE = dict(points=[[0.2, 0.5, 0.9], [0.8, 0.5, 0.9]], color=[40, 90, 150], size_px=12, seed=7)
BBOX = dict(x0=0.05, y0=0.2, x1=0.95, y1=0.8)
PREVIEW = dict(action="preview", layer="paint", paths=[STROKE], techniques=["flat"], **BBOX)


def _init(client, sid, out_dir):
    res = client.post(
        "/sessions/init",
        json={"session_id": sid, "out_dir": str(out_dir), "width": WIDTH, "height": HEIGHT, "grain": 0.0},
    )
    assert res.status_code == 200, res.text
    return res.json()["session_id"]


@pytest.fixture
def session(tmp_path):
    """A session whose reference is exactly what the candidate stroke paints, so the trial wins."""
    with closing(MyPaintCanvas(width=WIDTH, height=HEIGHT, grain=0)) as target:
        draw(target, "paint", "oil_flat", [dict(STROKE, thickness=0.13)])
        ref_path = tmp_path / "ref.png"
        target.render(include_guides=False).save(ref_path)
    client = TestClient(app)
    sid = _init(client, "trial_test", tmp_path / "work")
    ref = client.post(f"/sessions/{sid}/reference", json={"image_path": str(ref_path), "mode": "sketch"})
    assert ref.status_code == 200, ref.text
    yield client, sid
    _SESSIONS.pop(sid).canvas.close()


def test_preview_then_rollback_leaves_no_trace(session):
    client, sid = session
    st = _SESSIONS[sid]
    before_state, before_print = state(st.canvas), fingerprint(st.canvas)
    trace_len = len(st.trace)

    res = client.post(f"/sessions/{sid}/trial_region", json=PREVIEW)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["keep"] is True and body["pending"] is True
    assert body["drawn"] == 1 and body["technique"] == "flat"
    assert body["region"] == "bbox" and Path(body["preview_path"]).exists()
    assert set(body["metrics"]) == {"before", "after", "delta"}
    assert body["metrics"]["delta"]["texture_mae"] < 0
    assert len(body["trials"]) == 1 and body["trials"][0]["eligible"] is True

    # The trial ran on a mirrored canvas: pixels, layers, oil film and counters are untouched.
    assert state(st.canvas) == before_state
    assert fingerprint(st.canvas) == before_print
    assert len(st.trace) == trace_len + 1

    back = client.post(f"/sessions/{sid}/trial_region", json={"action": "rollback"})
    assert back.status_code == 200, back.text
    assert back.json()["rolled_back"] is True and back.json()["unchanged"] is True
    assert state(st.canvas) == before_state and fingerprint(st.canvas) == before_print
    assert st.pending_trial is None
    assert client.post(f"/sessions/{sid}/trial_region", json={"action": "rollback"}).status_code == 400


def test_accept_commits_only_inside_the_region(session):
    client, sid = session
    st = _SESSIONS[sid]
    preview = client.post(f"/sessions/{sid}/trial_region", json=PREVIEW).json()
    assert preview["pending"] is True

    accepted = client.post(f"/sessions/{sid}/trial_region", json={"action": "accept"})
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["committed"] is True and accepted.json()["drawn"] == 1
    assert st.pending_trial is None

    idx = st.canvas._find_idx("paint")
    assert idx >= 0
    alpha = st.canvas._get_layer_rgba(st.canvas.layers[idx])[:, :, 3].copy()
    y0, y1 = int(round(BBOX["y0"] * HEIGHT)), int(round(BBOX["y1"] * HEIGHT))
    x0, x1 = int(round(BBOX["x0"] * WIDTH)), int(round(BBOX["x1"] * WIDTH))
    assert alpha[y0:y1, x0:x1].max() > 0, "accepted trial painted nothing inside the region"
    alpha[y0:y1, x0:x1] = 0
    assert alpha.max() == 0, "accepted trial leaked outside the region"
    assert len(st.canvas._undo_stack) == 1, "accept must be a single undoable step"

    # The committed canvas renders exactly like the preview the painter approved.
    np.testing.assert_array_equal(
        np.asarray(Image.open(preview["preview_path"])),
        np.asarray(st.canvas.render(include_guides=False)),
    )
    assert client.post(f"/sessions/{sid}/trial_region", json={"action": "accept"}).status_code == 400


def test_trial_region_rejects_bad_requests(session):
    client, sid = session
    assert client.post(f"/sessions/{sid}/trial_region", json=dict(PREVIEW, techniques=["nope"])).status_code == 400
    assert client.post(f"/sessions/{sid}/trial_region", json=dict(PREVIEW, paths=[])).status_code == 400
    assert client.post(f"/sessions/{sid}/trial_region", json=dict(PREVIEW, goal="fastest")).status_code == 400
    assert client.post(f"/sessions/{sid}/trial_region", json=dict(PREVIEW, action="commit")).status_code == 400
    assert client.post(f"/sessions/{sid}/trial_region", json=dict(PREVIEW, x1=0.01)).status_code == 400
    no_region = {k: v for k, v in PREVIEW.items() if k not in BBOX}
    assert client.post(f"/sessions/{sid}/trial_region", json=no_region).status_code == 400

    assert client.post(f"/sessions/{sid}/trial_region", json=PREVIEW).status_code == 200
    assert client.post(f"/sessions/{sid}/trial_region", json=PREVIEW).status_code == 409


def test_preview_requires_reference(tmp_path):
    client = TestClient(app)
    sid = _init(client, "trial_noref", tmp_path / "work")
    try:
        res = client.post(f"/sessions/{sid}/trial_region", json=PREVIEW)
        assert res.status_code == 400 and "reference" in res.json()["detail"]
    finally:
        _SESSIONS.pop(sid).canvas.close()


def test_cli_exposes_trial_region():
    root = Path(__file__).resolve().parent.parent
    out = subprocess.run(
        [sys.executable, str(root / "brush_cli.py"), "trial-region", "--help"],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert "rollback" in out.stdout and "--region-id" in out.stdout


def test_changed_canvas_invalidates_preview(session):
    client, sid = session
    st = _SESSIONS[sid]
    url = f"/sessions/{sid}/trial_region"
    assert client.post(url, json=PREVIEW).json()["pending"]
    st.canvas.create_layer("newer work")
    changed = fingerprint(st.canvas)
    assert client.post(url, json={"action": "accept"}).status_code == 409
    assert fingerprint(st.canvas) == changed
    assert st.pending_trial is None


@pytest.mark.parametrize("depth", [0, 20])
def test_failed_replay_preserves_canvas_and_undo_history(session, monkeypatch, depth):
    from engine.techniques import sequences
    client, sid = session
    st = _SESSIONS[sid]
    canvas = st.canvas
    canvas.selection_mask = np.ones((HEIGHT, WIDTH, 1), np.float32)
    for _ in range(depth):
        canvas._push_undo()
    url = f"/sessions/{sid}/trial_region"
    assert client.post(url, json=PREVIEW).json()["pending"]
    before = fingerprint(canvas)
    history = list(canvas._undo_stack)
    original = sequences.draw
    counts = []

    def fail_after_drawing(*args, **kwargs):
        counts.append(original(*args, **kwargs))
        return 0

    monkeypatch.setattr(sequences, "draw", fail_after_drawing)
    assert client.post(url, json={"action": "accept"}).status_code == 500
    assert counts == [1]
    assert fingerprint(canvas) == before
    assert all(a is b for a, b in zip(history, canvas._undo_stack, strict=True))
    assert st.pending_trial is None


def test_accept_existing_layer_with_full_history_is_one_undo(session):
    client, sid = session
    canvas = _SESSIONS[sid].canvas
    canvas.create_layer("paint")
    for _ in range(20):
        canvas._push_undo()
    history = list(canvas._undo_stack)
    original = fingerprint(canvas)["layers"]
    url = f"/sessions/{sid}/trial_region"
    preview = client.post(url, json=PREVIEW).json()
    assert preview["pending"]
    assert client.post(url, json={"action": "accept"}).status_code == 200
    assert len(canvas._undo_stack) == 20
    assert all(a is b for a, b in zip(history[1:], canvas._undo_stack[:-1], strict=True))
    np.testing.assert_array_equal(np.asarray(Image.open(preview["preview_path"])),
                                  np.asarray(canvas.render(include_guides=False)))
    assert canvas.undo() == 1
    assert fingerprint(canvas)["layers"] == original


@pytest.mark.parametrize("decision", ["accept", "rollback"])
def test_painter_can_review_a_negative_recommendation(session, decision):
    client, sid = session
    canvas = _SESSIONS[sid].canvas
    url = f"/sessions/{sid}/trial_region"
    # Even a perfectly matching reference can be deliberately reinterpreted.
    canvas._ref_rgb = np.asarray(canvas.render(include_guides=False)).copy()
    before = fingerprint(canvas)
    response = client.post(url, json=PREVIEW)
    assert response.status_code == 200
    body = response.json()
    assert body["recommendation"] == "review" and body["review_reason"]
    assert not body["keep"] and body["pending"] and body["drawn"] == 1
    assert fingerprint(canvas) == before
    assert client.post(url, json=PREVIEW).status_code == 409
    assert client.post(url, json={"action": decision}).status_code == 200
    if decision == "accept":
        assert fingerprint(canvas) != before
        np.testing.assert_array_equal(np.asarray(Image.open(body["preview_path"])),
                                      np.asarray(canvas.render(include_guides=False)))
    else:
        assert fingerprint(canvas) == before
    assert client.post(url, json={"action": "accept"}).status_code == 400


def test_empty_trial_is_not_committable(session):
    client, sid = session
    url = f"/sessions/{sid}/trial_region"
    body = client.post(url, json=dict(PREVIEW, paths=[dict(STROKE, opacity=0)])).json()
    assert not body["pending"] and body["recommendation"] == "no_candidate"
    assert client.post(url, json={"action": "accept"}).status_code == 400
