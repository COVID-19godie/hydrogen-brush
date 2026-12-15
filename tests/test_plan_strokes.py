import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import engine.daemon as daemon
from engine.techniques import INDEX
from engine.techniques.trial import fingerprint


@pytest.fixture
def session_with_ref(tmp_path: Path):
    ref_path = tmp_path / "ref.png"
    arr = np.zeros((64, 96, 3), dtype=np.uint8)
    arr[:, :] = (120, 140, 170)
    arr[16:48, 20:76] = (225, 190, 110)
    arr[30:34, 24:72] = (245, 230, 175)
    Image.fromarray(arr).save(ref_path)

    client = TestClient(daemon.app)
    res = client.post(
        "/sessions/init",
        json={"session_id": "plan_strokes_test", "out_dir": str(tmp_path / "work"), "width": 96, "height": 64, "bg_color": [50, 60, 80]},
    )
    assert res.status_code == 200, res.text
    sid = res.json()["session_id"]
    client.post(f"/sessions/{sid}/reference", json={"image_path": str(ref_path), "mode": "sketch"})
    st = daemon._get_session(sid)
    st.canvas.create_layer("paint")
    rmask = np.zeros((64, 96), dtype=np.float32)
    rmask[14:50, 18:78] = 1.0
    st.canvas._region_masks[5] = rmask
    yield client, sid, st
    daemon._SESSIONS.pop(sid).canvas.close()


def test_plan_strokes_bbox_dry_run_and_apply(session_with_ref):
    client, sid, st = session_with_ref
    before_fp = fingerprint(st.canvas)

    res = client.post(
        f"/sessions/{sid}/plan_strokes",
        json={"layer": "paint", "technique": "impasto", "goal": "contours", "x0": 0.2, "y0": 0.2, "x1": 0.8, "y1": 0.8, "budget": 10, "size_px": 4.0},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["technique"] == "impasto"
    assert body["applied"] is False and body["drawn"] == 0
    assert body["count"] > 0 and len(body["strokes"]) == body["count"]
    for stroke in body["strokes"]:
        pts = stroke["points"]
        assert len(pts) >= 3
        assert pts[0][:2] != pts[-1][:2]
    assert fingerprint(st.canvas) == before_fp

    applied = client.post(
        f"/sessions/{sid}/plan_strokes",
        json={"layer": "paint", "technique": "impasto", "x0": 0.2, "y0": 0.2, "x1": 0.8, "y1": 0.8, "budget": 10, "size_px": 4.0, "apply": True},
    )
    assert applied.status_code == 200
    abody = applied.json()
    assert abody["applied"] is True and abody["drawn"] == abody["count"] > 0
    assert fingerprint(st.canvas) != before_fp


def test_plan_strokes_supports_region_id_and_all_7_techniques(session_with_ref):
    client, sid, st = session_with_ref
    idx = st.canvas._find_idx("paint")
    st.canvas.layers[idx].oil = np.ones((64, 96, 2), dtype=np.float32)

    for tech in (*INDEX, "auto"):
        if tech == "sgraffito":
            # Sgraffito carves darker under-color out of a bright wet layer.
            st.canvas.draw_brush_strokes("paint", "ground", "oil_flat", [{"points": [[0.1, 0.5, 1.0], [0.9, 0.5, 1.0]]}], color=[250, 250, 250], size_px=80.0, capture_every=0)
            st.canvas.layers[idx].oil = np.ones((64, 96, 2), dtype=np.float32)
        res = client.post(
            f"/sessions/{sid}/plan_strokes",
            json={"layer": "paint", "technique": tech, "region_id": 5, "budget": 16, "size_px": 4.0},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["region"] == "region_id"
        assert body["technique"] in INDEX
        assert body["count"] >= 1, f"{tech}: {body}"


def test_plan_strokes_rejects_invalid_requests(session_with_ref):
    client, sid, _ = session_with_ref
    bad_tech = client.post(f"/sessions/{sid}/plan_strokes", json={"technique": "unknown_tech", "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.5})
    assert bad_tech.status_code == 400
    no_region = client.post(f"/sessions/{sid}/plan_strokes", json={"technique": "glazing"})
    assert no_region.status_code == 400


def test_cli_exposes_plan_strokes():
    proc = subprocess.run([sys.executable, "brush_cli.py", "plan-strokes", "--help"], capture_output=True, text=True, check=True)
    assert "--technique" in proc.stdout
    assert "--region-id" in proc.stdout
    assert "--apply" in proc.stdout
