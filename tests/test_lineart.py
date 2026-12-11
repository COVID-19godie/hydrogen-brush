import cv2
import numpy as np
from PIL import Image

from engine.lineart_diagnostics import (
    close_gaps, diagnose, find_gaps, normalize_lineart, region_quality, closure_score,
)
from engine.lineart_source import from_agent_vector, from_external
from engine.mypaint_canvas import MyPaintCanvas


def square(gap=0, size=256, side=(60, 196), thick=3):
    g = np.full((size, size), 255, np.uint8)
    a, b = side
    cv2.rectangle(g, (a, a), (b, b), 0, thick)
    if gap:
        mid = (a + b) // 2
        g[a - thick:a + thick + 1, mid - gap // 2: mid + gap - gap // 2] = 255  # cut top edge
    return g


def test_closed_square_has_no_gaps():
    r = diagnose(square())
    assert r["gap_count"] == 0 and r["closure_score"] == 100 and r["verdict"] == "ok"
    assert r["regions"]["region_count"] == 1


def test_gap_detected_and_critical(tmp_path):
    r = diagnose(square(gap=8), overlay_path=tmp_path / "o.png", closed_path=tmp_path / "c.png")
    assert r["gap_count"] == 1
    g = r["gaps"][0]
    assert g["critical"] and 8 <= g["distance_px"] <= 16
    assert r["closure_score"] < 100 and r["verdict"] != "ok"
    assert (tmp_path / "o.png").exists() and (tmp_path / "c.png").exists()


def test_closing_fixes_leak_and_keeps_input():
    src = square(gap=8)
    before = src.copy()
    gaps = find_gaps(src)["gaps"]
    fixed = close_gaps(src, gaps)
    assert np.array_equal(src, before), "input must not be modified"
    assert region_quality(fixed)["region_count"] == 1
    assert find_gaps(fixed)["critical_gap_count"] == 0


def test_far_gap_not_reported():
    r = find_gaps(square(gap=40), max_gap_px=12)
    assert r["gap_count"] == 0


def test_normalize_inverted():
    g, rep = normalize_lineart(255 - square())
    assert rep["inverted"] and g[0, 0] == 255 and g[60, 100] < 100


def test_normalize_gray_paper():
    gray = (square().astype(np.float32) * 0.6 + 100).astype(np.uint8)  # paper ~ 253? force darker paper
    gray = np.clip(gray.astype(int) - 40, 0, 255).astype(np.uint8)
    g, rep = normalize_lineart(gray)
    assert rep["paper_stretched"] and int(np.median(g)) >= 250


def test_normalize_transparent_png():
    rgba = np.zeros((64, 64, 4), np.uint8)
    rgba[30:34, 10:50] = [0, 0, 0, 255]  # black ink, everything else fully transparent (RGB=0)
    g, rep = normalize_lineart(rgba)
    assert "alpha_flattened_on_white" in rep["notes"]
    assert g[0, 0] == 255 and g[31, 30] == 0


def test_external_source_fits_canvas(tmp_path):
    Image.fromarray(square(size=200)).save(tmp_path / "l.png")
    res = from_external(tmp_path / "l.png", 128, 96)
    assert res.gray.shape == (96, 128) and not res.trusted_closed and res.origin == "external"


def test_agent_vector_source_trusted_when_closed():
    pts = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    res = from_agent_vector([{"points": pts, "closed": True}], 200, 200)
    assert res.trusted_closed and res.origin == "agent_vector"
    assert region_quality(res.gray)["region_count"] == 1
    open_res = from_agent_vector([{"points": pts, "closed": False}], 200, 200)
    assert not open_res.trusted_closed
    assert diagnose(res.gray, trusted_closed=res.trusted_closed)["verdict"] == "trusted_source_skipped"


def test_canvas_load_reference_normalizes_and_diagnoses(tmp_path):
    Image.fromarray(255 - square(gap=8)).save(tmp_path / "inv.png")  # inverted diffusion-style output
    c = MyPaintCanvas(width=256, height=256)
    out = c.load_reference(str(tmp_path / "inv.png"), mode="lineart")
    assert out["lineart_normalize"]["inverted"]
    rep = c.diagnose_lineart(out_dir=tmp_path)
    assert rep["critical_gap_count"] == 1
    assert (tmp_path / "lineart_gaps.png").exists()


def test_score_monotonic():
    ok = {"gap_count": 0, "critical_gap_count": 0}
    bad = {"gap_count": 3, "critical_gap_count": 2}
    assert closure_score(ok) == 100 > closure_score(bad)
