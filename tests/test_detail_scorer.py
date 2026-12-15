import json

import cv2
import numpy as np
from fastapi.testclient import TestClient

from engine.daemon import app
from engine.detail_scorer import compute_detail_score
from engine.qa_metrics import QA_GROUPS, compute_canvas_qa


def _textured_scene(seed: int = 42, size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 210, dtype=np.uint8)
    for _ in range(180):
        x0, y0 = int(rng.integers(0, size)), int(rng.integers(0, size))
        x1, y1 = int(rng.integers(0, size)), int(rng.integers(0, size))
        color = tuple(int(c) for c in rng.integers(20, 220, size=3))
        cv2.line(img, (x0, y0), (x1, y1), color, int(rng.integers(1, 5)))
    return img


def test_detail_scorer_copy_mode_discriminates_blurry_blockin():
    ref = _textured_scene(seed=7, size=256)
    coarse = cv2.GaussianBlur(ref, (31, 31), 9.0)

    res_good = compute_detail_score(ref, ref_rgb=ref)
    res_coarse = compute_detail_score(coarse, ref_rgb=ref)

    assert res_good["detail_score"] >= 95.0
    assert res_coarse["detail_score"] < 55.0
    assert len(res_coarse["under_detailed_regions"]) > 0
    r0 = res_coarse["under_detailed_regions"][0]
    assert 0.0 <= r0["x0"] < r0["x1"] <= 1.0
    assert 0.0 <= r0["y0"] < r0["y1"] <= 1.0


def test_detail_scorer_original_mode_discriminates_sparse_canvas():
    sparse = np.full((256, 256, 3), 240, dtype=np.uint8)
    cv2.line(sparse, (30, 30), (220, 220), (80, 60, 50), 10)
    rich = _textured_scene(seed=11, size=256)

    res_sparse = compute_detail_score(sparse)
    res_rich = compute_detail_score(rich)

    assert res_sparse["detail_score"] < 50.0
    assert res_rich["detail_score"] >= 70.0


def test_compute_canvas_qa_includes_detail_group_and_warning():
    ref = _textured_scene(seed=3, size=192)
    coarse = cv2.GaussianBlur(ref, (31, 31), 9.0)
    qa = compute_canvas_qa(coarse, ref_rgb=ref)

    assert set(qa["qa_groups"].keys()) == set(QA_GROUPS)
    assert qa["qa_groups"]["detail"]["status"] == "warn"
    assert any(w.startswith("low_detail_density:") for w in qa["warnings"])
    assert qa["detail_score"] < qa["min_detail_score"]


def test_finish_blocks_premature_exit_on_low_detail_and_allows_force(tmp_path):
    client = TestClient(app)
    sid = "detail_gate_test"
    out_dir = tmp_path / "gate_s1"

    assert client.post(
        "/sessions/init",
        json={"session_id": sid, "out_dir": str(out_dir), "width": 256, "height": 256},
    ).status_code == 200

    # Paint a single coarse stroke -> drawing_events > 0 but detail is very low
    assert client.post(
        f"/sessions/{sid}/stroke",
        json={
            "strokes": [{"points": [[0.2, 0.2], [0.8, 0.8]]}],
            "color": [70, 50, 40],
            "size_px": 18.0,
        },
    ).status_code == 200

    # Checkpoint exposes detail_score early
    ckpt = client.post(f"/sessions/{sid}/checkpoint", json={"stage": "blockin", "note": "test"})
    assert ckpt.status_code == 200
    assert ckpt.json()["detail_score"] < ckpt.json()["min_detail_score"]

    # Finish without force should be blocked (422)
    r_block = client.post(f"/sessions/{sid}/finish", json={"title": "early", "close_session": True})
    assert r_block.status_code == 422
    detail = r_block.json()["detail"]
    assert detail["error"] == "detail_insufficient"
    assert detail["detail_score"] < detail["min_detail_score"]
    assert len(detail["under_detailed_regions"]) > 0

    qa_log = out_dir / "intermediate" / "qa_history.jsonl"
    assert qa_log.is_file()
    events = [json.loads(line) for line in qa_log.read_text(encoding="utf-8").splitlines()]
    assert any(ev["event"] == "finish_blocked" for ev in events)

    # Finish with force=True should succeed with forced_finish_low_detail warning
    r_force = client.post(
        f"/sessions/{sid}/finish",
        json={"title": "early_forced", "close_session": True, "force": True},
    )
    assert r_force.status_code == 200
    assert any(w.startswith("forced_finish_low_detail:") for w in r_force.json()["qa_warnings"])
