import json

import numpy as np
from fastapi.testclient import TestClient

from engine.daemon import app
from engine.qa_metrics import QA_GROUPS, compute_canvas_qa, hue_similarity, palette_hue_adherence


def _gradient_rgb(hue_rgb: tuple[int, int, int], size: int = 64) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        scale = 0.25 + 0.75 * (y / max(1, size - 1))
        img[y, :, :] = np.clip(np.array(hue_rgb) * scale, 0, 255).astype(np.uint8)
    return img


def test_qa_groups_structure_and_routing():
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    qa = compute_canvas_qa(flat)
    assert set(qa["qa_groups"].keys()) == set(QA_GROUPS)
    assert qa["qa_groups"]["tone"]["status"] == "warn"
    assert any("low_contrast_flat" in w for w in qa["qa_groups"]["tone"]["warnings"])
    assert qa["qa_groups"]["containment"]["status"] == "ok"


def test_hue_similarity_and_drift_warning():
    red_img = _gradient_rgb((220, 40, 40))
    blue_img = _gradient_rgb((40, 60, 220))
    assert hue_similarity(red_img, red_img) > 0.95
    assert hue_similarity(red_img, blue_img) < 0.20

    qa = compute_canvas_qa(red_img, ref_rgb=blue_img)
    assert qa["ref_hue_similarity"] < 0.30
    assert qa["qa_groups"]["color"]["status"] == "warn"
    assert any("hue_drift_from_ref" in w for w in qa["qa_groups"]["color"]["warnings"])


def test_palette_hue_adherence():
    red_img = _gradient_rgb((220, 40, 40))
    adherence = palette_hue_adherence(red_img, {"crimson": [215, 38, 42]})
    assert adherence is not None and adherence > 0.9


def test_selection_bleed_routed_to_containment():
    img = _gradient_rgb((180, 140, 120))
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[:32, :] = 1.0
    alpha = np.ones((64, 64), dtype=np.float32)
    qa = compute_canvas_qa(img, selection_mask=mask, paint_alpha=alpha)
    assert qa["outside_selection_ratio"] > 0.4
    assert qa["qa_groups"]["containment"]["status"] == "warn"
    assert any("selection_bleed" in w for w in qa["qa_groups"]["containment"]["warnings"])


def test_finish_warns_when_qa_skipped_and_clears_when_completed(tmp_path):
    client = TestClient(app)

    # 1. Finish without inspect / qa-log -> triggers warnings & still records baseline finish QA
    sid1 = "qa_skip_test"
    out1 = tmp_path / "s1"
    r_init = client.post("/sessions/init", json={"session_id": sid1, "out_dir": str(out1), "width": 128, "height": 128})
    assert r_init.status_code == 200
    r_fin1 = client.post(f"/sessions/{sid1}/finish", json={"title": "skip", "close_session": True})
    assert r_fin1.status_code == 200
    d1 = r_fin1.json()
    assert any(w.startswith("skipped_inspect:") for w in d1["qa_warnings"])
    assert any(w.startswith("skipped_qa_log:") for w in d1["qa_warnings"])
    assert "qa_groups" in d1["qa_metrics"]
    lines1 = [json.loads(line) for line in (out1 / "qa_history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(ev["event"] == "finish" for ev in lines1)

    # 2. Run inspect + qa-log before finish -> no qa_warnings
    sid2 = "qa_pass_test"
    out2 = tmp_path / "s2"
    assert client.post("/sessions/init", json={"session_id": sid2, "out_dir": str(out2), "width": 128, "height": 128}).status_code == 200
    assert client.post(f"/sessions/{sid2}/inspect", json={"include_guides": False}).status_code == 200
    assert client.post(f"/sessions/{sid2}/qa-log", json={"verdict": "pass", "score": 90}).status_code == 200
    r_fin2 = client.post(f"/sessions/{sid2}/finish", json={"title": "ok", "close_session": True})
    assert r_fin2.status_code == 200
    assert r_fin2.json()["qa_warnings"] == []
