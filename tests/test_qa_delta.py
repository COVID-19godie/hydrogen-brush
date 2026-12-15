import json

from PIL import Image

from engine import daemon as d
from engine.qa_delta import ReviewState


def test_changed_pixels_and_alert_lifecycle():
    state = ReviewState()
    image = Image.new("RGB", (32, 32))
    metrics = {"score": 80, "masks": [[0] * 1000]}
    assert state.compare("r", image, metrics, "a")["metrics"] == {"score": 80}
    assert state.compare("r", image, metrics, "a") == {"state": "unchanged"}
    image.putpixel((0, 0), (1, 2, 3))
    assert state.compare("r", image, metrics, "b")["image_path"] == "b"
    warning = {"score": 60, "qa_groups": {"tone": {"warnings": ["flat"]}}}
    out = state.compare("r", image, warning, "b")
    assert out["added"] == ["flat"] and out["delta"]["score"] == -20
    assert state.compare("r", image, metrics, "c")["cleared"] == ["flat"]
    assert state.compare("another", image, metrics, "c")["state"] == "baseline"


def test_session_baselines(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "_SESSIONS", {})
    monkeypatch.setattr(d, "MEMORY_ONLY_INTERMEDIATES", False)
    sid = "qa_delta"
    d.init_session(d.InitReq(session_id=sid, ai_name="codex", out_dir=str(tmp_path),
                             width=128, height=128))
    def inspect():
        return d.inspect_canvas(sid, d.InspectReq(delta=True))
    try:
        full = d.inspect_canvas(sid, d.InspectReq())
        assert inspect()["state"] == "baseline"
        same = inspect()
        assert same["state"] == "unchanged" and "image_path" not in same
        assert len(json.dumps(same).encode()) < len(json.dumps(full).encode()) / 3
        req = d.RegionReq(x0=0, y0=0, x1=.5, y1=.5, out_dim=64, delta=True)
        assert d.inspect_region(sid, req)["state"] == "baseline"
        assert d.inspect_region(sid, req)["state"] == "unchanged"
        req.x0 = .1
        assert d.inspect_region(sid, req)["state"] == "baseline"
        assert inspect()["state"] == "baseline"
        d.undo(sid, d.UndoReq())
        assert inspect()["state"] == "baseline"
        source = tmp_path / "ref.png"
        Image.new("RGB", (128, 128)).save(source)
        d.load_reference(sid, d.ReferenceReq(image_path=str(source), auto_preprocess=False))
        assert inspect()["state"] == "baseline"
        history = (tmp_path / "intermediate/qa_history.jsonl").read_text().splitlines()
        assert len(history) == 9 and all("qa_metrics" in json.loads(line) for line in history)
    finally:
        d._SESSIONS[sid].canvas.close()
