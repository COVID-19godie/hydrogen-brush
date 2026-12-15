from pathlib import Path

import numpy as np

from engine.mypaint_canvas import MyPaintCanvas
from engine.qa_metrics import mask_to_norm_bbox


def _load_keyframe_helpers():
    doc = Path("docs/KEYFRAME_REVIEW.md").read_text(encoding="utf-8")
    ns = {}
    blocks = doc.split("```python\n")[1:]
    for block in blocks:
        code = block.split("\n```", 1)[0]
        exec(code, ns)
    return ns["review_frame"], ns["select_repair_view"]


def test_region_id_renders_512_crop_and_saves_pixels():
    _, select_repair_view = _load_keyframe_helpers()
    canvas = MyPaintCanvas(width=1024, height=768, bg_color=(240, 235, 225), style="oil")
    canvas.create_layer("paint")
    # Paint a distinct mark inside region 3.
    canvas.draw_brush_strokes(
        "paint",
        "repair",
        "oil_round",
        [{"points": [[0.25, 0.25, 0.8], [0.40, 0.35, 0.9], [0.45, 0.45, 0.8]]}],
        color=[180, 40, 40],
        size_px=12,
    )
    mask = np.zeros((768, 1024), dtype=bool)
    mask[180:380, 240:500] = True

    plan = select_repair_view(region_id=3)
    assert plan["mode"] == "region" and plan["region_id"] == 3 and plan["out_dim"] == 0

    bbox = mask_to_norm_bbox(mask)
    assert bbox is not None
    x0, y0, x1, y1 = bbox
    crop = canvas.render_region(x0, y0, x1, y1, include_guides=False, out_dim=plan["out_dim"])
    assert 0 < crop.width < canvas.width and 0 < crop.height < canvas.height

    full = canvas.render(include_guides=False)
    crop_pixels = crop.width * crop.height
    full_pixels = full.width * full.height
    assert crop_pixels < full_pixels
    assert 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0


def test_edge_clipping_clamps_out_of_bounds_bbox():
    _, select_repair_view = _load_keyframe_helpers()
    canvas = MyPaintCanvas(width=800, height=600, bg_color=(220, 220, 220), style="oil")

    plan = select_repair_view(bbox=(-0.2, 0.7, 1.3, 1.25))
    assert plan["mode"] == "region"
    x0, y0, x1, y1 = plan["bbox"]
    assert (x0, y0, x1, y1) == (0.0, 0.7, 1.0, 1.0)

    crop = canvas.render_region(x0, y0, x1, y1, include_guides=False, out_dim=plan["out_dim"])
    assert crop.width == 800 and crop.height == 180


def test_invalid_selection_and_global_change_fallback_to_full():
    review_frame, select_repair_view = _load_keyframe_helpers()

    empty_mask = np.zeros((128, 128), dtype=bool)
    assert mask_to_norm_bbox(empty_mask) is None

    no_sel = select_repair_view(region_id=None, bbox=None)
    assert no_sel["mode"] == "full" and "无有效选区" in no_sel["reason"]

    zero_area = select_repair_view(bbox=(0.5, 0.5, 0.5, 0.8))
    assert zero_area["mode"] == "full" and "无有效选区" in zero_area["reason"]

    global_chg = select_repair_view(region_id=2, global_change=True)
    assert global_chg["mode"] == "full" and "全局构图变化" in global_chg["reason"]

    # Final stage still requires full frame review in review_frame.
    seen = set()
    final = review_frame("final", "checkpoint_final.png", {"qa_groups": {}, "warnings": []}, seen)
    assert final["stage"] == "final" and final["preview"] == "checkpoint_final.png"


def test_repair_before_after_pixel_diff_and_localization():
    canvas = MyPaintCanvas(width=800, height=800, bg_color=(245, 245, 240), style="oil")
    canvas.create_layer("paint")
    bbox = (0.25, 0.25, 0.5, 0.5)
    before = np.array(canvas.render_region(*bbox, include_guides=False, out_dim=512))
    outside_before = np.array(canvas.render_region(0.6, 0.6, 0.9, 0.9, include_guides=False, out_dim=512))

    # Paint inside the selected bbox; outside remains untouched.
    canvas.draw_brush_strokes(
        "paint",
        "repair",
        "oil_round",
        [{"points": [[0.30, 0.35, 0.9], [0.38, 0.38, 0.9], [0.45, 0.42, 0.9]]}],
        color=[20, 60, 160],
        size_px=10,
    )
    after = np.array(canvas.render_region(*bbox, include_guides=False, out_dim=512))
    outside_after = np.array(canvas.render_region(0.6, 0.6, 0.9, 0.9, include_guides=False, out_dim=512))

    assert np.abs(after.astype(np.int16) - before.astype(np.int16)).mean() > 0.5
    assert np.array_equal(outside_before, outside_after)
