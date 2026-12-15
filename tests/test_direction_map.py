import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from engine.techniques.direction import direction_report, flow_field_rgb

ROOT = Path(__file__).resolve().parent.parent


def _stripes(size=128, period=8.0):
    x = np.arange(size)
    stripes = (128 + 60 * np.sin(2 * np.pi * x / period)).clip(0, 255).astype(np.uint8)
    return np.repeat(np.repeat(stripes[None, :, None], size, axis=0), 3, axis=2)


def _step_edge(size=128):
    edge = np.full((size, size, 3), 40, np.uint8)
    edge[:, size // 2:] = 220
    return edge


def test_structural_edge_reports_vertical_strokes_along_the_contour():
    report = direction_report(_step_edge(), cells=16)
    middle = [r for r in report["regions"] if r["bbox"][0] <= 0.5 <= r["bbox"][2]]
    assert middle, "the grid must have cells covering the step edge"
    contour = [r for r in middle if r["kind"] == "contour"]
    assert contour, "cells on a strong step edge must be classified as contour"
    assert all(r["reliable"] for r in contour)
    for r in contour:
        assert abs(r["angle_deg"] - 90.0) <= 5.0, "strokes must run along the vertical edge"


def test_low_texture_region_is_unreliable_and_does_not_claim_a_direction():
    flat = np.full((96, 96, 3), 128, np.uint8)
    report = direction_report(flat)
    assert all(r["kind"] == "low_texture" and not r["reliable"] for r in report["regions"])
    assert report["summary"]["reliable_ratio"] == 0.0
    assert report["summary"]["coherence"] < 0.05


def test_parallel_texture_reports_strokes_following_the_stripes():
    report = direction_report(_stripes(), cells=16)
    interior = [r for r in report["regions"] if 0.2 <= r["bbox"][0] and r["bbox"][2] <= 0.8]
    assert interior and all(r["kind"] == "texture" and r["reliable"] for r in interior)
    assert all(abs(r["angle_deg"] - 90.0) <= 5.0 for r in interior), "vertical stripes need vertical strokes"


def test_mixed_image_separates_reliable_and_flat_cells():
    image = _stripes()
    image[:64] = 128
    report = direction_report(image, cells=16)
    kinds = {(r["bbox"][1] < 0.5, r["kind"]) for r in report["regions"]}
    assert (True, "low_texture") in kinds and (False, "texture") in kinds
    assert 0.0 < report["summary"]["reliable_ratio"] < 1.0


def test_flow_field_draws_segments_on_reliable_cells_only():
    stripes = _stripes()
    grid = direction_report(stripes, cells=16)["grid"]
    view = flow_field_rgb(stripes, grid)
    assert view.shape == stripes.shape and view.dtype == np.uint8
    assert np.count_nonzero(view) > 0

    flat = np.full((96, 96, 3), 128, np.uint8)
    flat_view = flow_field_rgb(flat, direction_report(flat)["grid"]).astype(int)
    red, blue = flat_view[..., 0] - flat_view[..., 2], flat_view[..., 2] - flat_view[..., 0]
    assert not np.any(red > 60) and not np.any(blue > 60), "flat cells must not get contour/texture segments"


def test_daemon_endpoint_writes_flow_image_and_region_json(tmp_path):
    from engine.daemon import DirectionMapReq, SessionState, _SESSIONS, direction_map
    from engine.mypaint_canvas import MyPaintCanvas

    canvas = MyPaintCanvas(width=128, height=128)
    canvas._ref_rgb = _stripes()
    st = SessionState(session_id="t-direction", out_dir=tmp_path, canvas=canvas)
    _SESSIONS["t-direction"] = st
    try:
        res = direction_map("t-direction", DirectionMapReq(cells=8))
    finally:
        _SESSIONS.pop("t-direction", None)
        canvas.close()
    assert Path(res["flow_path"]).exists()
    saved = json.loads(Path(res["regions_path"]).read_text(encoding="utf-8"))
    assert len(saved["regions"]) == 64 and res["cells"] == 8
    assert res["summary"]["reliable_ratio"] > 0.5
    assert all(0.0 <= r["angle_deg"] < 180.0 for r in saved["regions"])


def test_cli_exposes_direction_map():
    out = subprocess.run(
        [sys.executable, str(ROOT / "brush_cli.py"), "direction-map", "--help"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert out.returncode == 0 and "--source" in out.stdout and "--cells" in out.stdout
