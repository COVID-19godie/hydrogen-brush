import numpy as np
import pytest

from engine import daemon as d
from examples.batched_strokes import run


def test_grouped_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "_SESSIONS", {})
    def render(size):
        sid = f"batch{size}"
        d.init_session(d.InitReq(session_id=sid, ai_name="codex", width=192, height=160,
                                 grain=0, out_dir=str(tmp_path / sid)))
        st = d._SESSIONS[sid]
        actual = []
        draw = st.canvas.draw_brush_strokes
        def count(**kw):
            actual.append(draw(**kw))
            return actual[-1]
        monkeypatch.setattr(st.canvas, "draw_brush_strokes", count)
        try:
            summary = run(lambda body: d.batch_script(sid, d.BatchScriptReq(**body)), batch_size=size)
            assert sum(actual) == summary["planned_strokes"] == 120
            assert summary["requests"] == sum(t["action"] == "batch_script" for t in st.trace)
            assert summary["requests"] == 120 // size
            return np.array(st.canvas.render()), [layer.name for layer in st.canvas.layers]
        finally:
            st.canvas.close()
    single, names = render(1)
    batch, layers = render(40)
    assert layers == names and "study" in names
    np.testing.assert_array_equal(single, batch)


def test_stop_on_interruption():
    attempts = []
    with pytest.raises(RuntimeError, match="stage 2"):
        run(lambda body: attempts.append(body) or {"ok": len(attempts) < 2})
    assert len(attempts) == 2
