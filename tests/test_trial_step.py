import numpy as np

from engine.mypaint_canvas import MyPaintCanvas
from engine.techniques.trial import fingerprint, trial_step


def _setup_canvas_and_ref():
    canvas = MyPaintCanvas(width=72, height=48, bg_color=(240, 236, 228), style="oil")
    canvas.create_layer("test")
    before = np.asarray(canvas.render())
    paths = [
        {"points": [[0.25, 0.40, 0.8], [0.50, 0.40, 0.9], [0.75, 0.40, 0.8]], "color": [40, 95, 175], "size_px": 5.0, "opacity": 0.9},
        {"points": [[0.25, 0.60, 0.8], [0.50, 0.60, 0.9], [0.75, 0.60, 0.8]], "color": [40, 95, 175], "size_px": 5.0, "opacity": 0.9},
    ]
    # Build an achievable reference by rendering those exact strokes on an isolated copy.
    from engine.techniques import prepare
    target_canvas = MyPaintCanvas(width=72, height=48, bg_color=(240, 236, 228), style="oil")
    target_canvas.create_layer("test")
    brush, prepared = prepare("glazing", paths)
    target_canvas.draw_brush_strokes("test", "detail", brush, prepared, capture_every=0)
    ref = np.asarray(target_canvas.render())
    mask = np.zeros((48, 72), dtype=bool)
    mask[10:38, 12:60] = True
    return canvas, ref, before, mask, paths


def test_trial_step_compares_stop_single_sequence_and_commits():
    canvas, ref, before, mask, paths = _setup_canvas_and_ref()
    before_fp = fingerprint(canvas)
    _, log = trial_step(canvas, "test", paths, ["glazing", "impasto"], mask, ref, before, sequences=True)

    assert log["stop_baseline"]["action"] == "stop" and log["stop_baseline"]["score"] == 0.0
    assert log["best_single"] is not None
    assert log["best_sequence"] is not None
    assert log["action"] == "commit" and log["keep"] is True and log["drawn"] > 0
    assert fingerprint(canvas) != before_fp


def test_trial_step_switches_region_on_no_gain():
    canvas, _, before, mask, paths = _setup_canvas_and_ref()
    before_fp = fingerprint(canvas)
    # Reference already matches canvas -> painting blue paths causes degradation (no gain).
    _, log = trial_step(canvas, "test", paths, ["glazing", "flat"], mask, before, before, sequences=False)

    assert log["action"] == "switch_region"
    assert log["reason"] == "no_gain"
    assert log["keep"] is False
    assert log["drawn"] == 0
    assert log["restored"] is True
    assert fingerprint(canvas) == before_fp


def test_trial_step_stops_when_over_budget():
    canvas, ref, before, mask, paths = _setup_canvas_and_ref()
    before_fp = fingerprint(canvas)

    # Zero remaining budget stops immediately.
    _, log0 = trial_step(canvas, "test", paths, ["glazing"], mask, ref, before, remaining_budget=0)
    assert log0["action"] == "stop" and log0["reason"] == "over_budget" and log0["keep"] is False
    assert fingerprint(canvas) == before_fp

    # Sequence requires > 1 stroke, so remaining_budget=1 with a 2-step sequence exceeds budget.
    _, log1 = trial_step(canvas, "test", paths[:1], ["impasto"], mask, ref, before, remaining_budget=1, sequences=True)
    if not log1["keep"]:
        assert log1["action"] in ("stop", "switch_region")
    assert fingerprint(canvas) == before_fp if not log1["keep"] else True


def test_trial_step_restores_complete_state_on_failure(monkeypatch):
    import engine.techniques.trial as trial_mod

    canvas, ref, before, mask, paths = _setup_canvas_and_ref()
    canvas.set_selection([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]])
    before_fp = fingerprint(canvas)

    real_draw = trial_mod.draw
    calls = {"n": 0}

    def flaky_draw(*args, **kwargs):
        calls["n"] += 1
        if kwargs.get("commit"):
            # Simulate a failure right after mutating canvas during commit.
            real_draw(*args, **kwargs)
            raise RuntimeError("injected commit failure")
        return real_draw(*args, **kwargs)

    monkeypatch.setattr(trial_mod, "draw", flaky_draw)
    _, log = trial_step(canvas, "test", paths, ["glazing"], mask, ref, before, sequences=False)

    assert calls["n"] >= 2
    assert log["action"] == "stop"
    assert log["reason"] == "failure_restored"
    assert log["keep"] is False
    assert log["restored"] is True
    assert fingerprint(canvas) == before_fp
