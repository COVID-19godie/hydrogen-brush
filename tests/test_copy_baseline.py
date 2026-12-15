"""COPY-001: Tests for frozen zero-LLM baseline (single, sequence, stop control, timings)."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from engine.mypaint_canvas import MyPaintCanvas
from examples.copy_baseline import run_baseline


def test_copy_baseline_parasol_skirt_meadow_modes_and_timings(tmp_path: Path) -> None:
    w, h = 96, 72
    ref = np.full((h, w, 3), 220, dtype=np.uint8)
    ref[:24, :] = [40, 140, 90]     # parasol region
    ref[24:48, :] = [210, 210, 230] # skirt region
    ref[48:, :] = [70, 150, 50]     # meadow region
    ref_path = tmp_path / "reference.png"
    Image.fromarray(ref).save(ref_path)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    labels = np.zeros((h, w), dtype=np.uint8)
    labels[:24, :] = 1
    labels[24:48, :] = 2
    labels[48:, :] = 3
    Image.fromarray(labels).save(run_dir / "labels.png")

    regions = [
        {"name": "sky", "kind": "sky"},
        {"name": "parasol", "kind": "radial"},
        {"name": "skirt", "kind": "cloth"},
        {"name": "meadow", "kind": "grass"},
    ]
    (run_dir / "regions.json").write_text(json.dumps(regions), encoding="utf-8")

    with closing(MyPaintCanvas(w, h, grain=0)) as c:
        c.create_layer("04 accents")
        c.draw_brush_strokes(
            "04 accents",
            "detail",
            "oil_flat",
            [dict(points=[[0.1, 0.15, 0.9], [0.9, 0.15, 0.9]], size_px=18, color=[200, 60, 40], wetness=1.0)],
            capture_every=0,
        )
        c.draw_brush_strokes(
            "04 accents",
            "detail",
            "oil_flat",
            [dict(points=[[0.1, 0.5, 0.9], [0.9, 0.5, 0.9]], size_px=18, color=[20, 40, 180], wetness=0.8)],
            capture_every=0,
        )
        c.export_ora(run_dir / "review.ora")

    out_dir = tmp_path / "baseline_out"
    res = run_baseline(ref_path, run_dir, out_dir, budget=24, seed=0)

    assert len(res["records"]) == 9  # 3 regions x 3 modes (single, sequence, stop_control)
    by_key = {(r["region"], r["mode"]): r for r in res["records"]}
    for region in ("parasol", "skirt", "meadow"):
        for mode in ("single", "sequence", "stop_control"):
            rec = by_key[(region, mode)]
            assert rec["action"] in ("keep", "stop")
            assert set(rec["timings"]) == {"load_s", "proposals_s", "trial_s", "export_s", "total_s"}
            assert rec["timings"]["total_s"] >= 0.0
            assert "reference" in rec["inputs_sha256"]

    assert (out_dir / "baseline_summary.json").exists()


def test_no_candidates_returns_review_not_completion(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from examples import oil_techniques as program

    monkeypatch.setattr(program, "groups", lambda *args: iter(()))
    args = SimpleNamespace(budget=20, goal="balanced", region=None)
    with closing(MyPaintCanvas(96, 64, grain=0)) as canvas:
        canvas.draw_brush_strokes("04 accents", "detail", "oil_flat", [
            dict(points=[[.1,.5,.9],[.9,.5,.9]], color=[20,40,180], size_px=12)
        ], capture_every=0)
        before = np.asarray(canvas.render())
        program.run(args, canvas, None, [], before, before, tmp_path,
                    SimpleNamespace(finish=lambda c: None))
        np.testing.assert_array_equal(before, np.asarray(canvas.render()))
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["action"] == "review" and result["review_required"]
    assert result["strokes"] == 0
    assert json.loads((tmp_path / "report.json").read_text())["action"] == "review"
