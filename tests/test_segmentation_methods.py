import cv2
import numpy as np
import pytest
from PIL import Image

from engine.mypaint_canvas import MyPaintCanvas
from engine.region_segmenter import color_regions, predict_fg_matte, predict_roi_sam_mask, trapped_ball_regions


def _hair_and_folds_lineart(size: int = 256) -> np.ndarray:
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    # Main head box with a small 4px gap on the right (tests trapped-ball leak resistance)
    cv2.rectangle(img, (40, 40), (140, 140), (0, 0, 0), 2)
    img[88:92, 138:143] = 255
    # Narrow 3px-wide hair strand next to it (3x3 close in legacy_cv would crush <=2px, trapped_ball keeps it)
    cv2.rectangle(img, (165, 40), (171, 160), (0, 0, 0), 2)
    return img


def _colored_illustration(size: int = 128) -> np.ndarray:
    h = size // 2
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:h, :h] = (230, 60, 60)
    img[:h, h:] = (60, 180, 75)
    img[h:, :h] = (60, 90, 220)
    img[h:, h:] = (235, 200, 50)
    return img


def test_trapped_ball_resists_gap_and_keeps_narrow_strand():
    img = _hair_and_folds_lineart()
    sealed, regs = trapped_ball_regions(img, min_area=16)
    assert sealed.shape == (256, 256)
    # Should have at least 2 regions: the main box (not leaked!) and the narrow hair strand
    assert len(regs) >= 2
    assert any(r[90, 90] for r in regs), "main box should be captured"
    assert any(r[100, 168] for r in regs), "narrow hair strand should be captured"


def test_color_regions_splits_colored_blocks():
    img = _colored_illustration()
    regs = color_regions(img, n_segments=32, merge_delta_e=12.0, min_area=100)
    assert len(regs) == 4


def test_analyze_reference_methods(tmp_path):
    line_p = tmp_path / "line.png"
    Image.fromarray(_hair_and_folds_lineart()).save(line_p)
    c = MyPaintCanvas(width=256, height=256)
    c.load_reference(str(line_p), mode="lineart")

    res_auto = c.analyze_reference(method="auto")
    assert res_auto["method_used"] == "trapped_ball"
    assert len(res_auto["regions"]) >= 2

    res_legacy = c.analyze_reference(method="legacy_cv")
    assert res_legacy["method_used"] == "legacy_cv"

    with pytest.raises(ValueError):
        c.analyze_reference(method="nonexistent_method")

    col_p = tmp_path / "col.png"
    Image.fromarray(_colored_illustration(256)).save(col_p)
    c.load_reference(str(col_p), mode="base_image")
    res_col = c.analyze_reference(method="auto")
    assert res_col["method_used"] == "color_regions"
    assert len(res_col["regions"]) >= 4


def test_color_seed_selection(tmp_path):
    col_p = tmp_path / "col.png"
    Image.fromarray(_colored_illustration(128)).save(col_p)
    c = MyPaintCanvas(width=128, height=128)
    c.load_reference(str(col_p), mode="base_image")
    r = c.set_selection_color_seed(x=0.25, y=0.25, tol=15.0, feather_px=0.0)
    assert r["selection_active"] and r["mode"] == "color_seed"
    assert 0.20 < r["coverage"] < 0.30


def test_roi_sam_and_fg_matte_shapes(tmp_path):
    img = _colored_illustration(128)
    p = tmp_path / "col.png"
    Image.fromarray(img).save(p)
    c = MyPaintCanvas(width=128, height=128)
    c.load_reference(str(p), mode="base_image")

    mask_b, _ = predict_roi_sam_mask(img, (0.0, 0.0, 0.5, 0.5), [(0.25, 0.25)], min_roi_dim=128)
    assert mask_b.shape == (128, 128) and mask_b.dtype == bool
    # Mask must be strictly confined to the ROI bbox
    assert not np.any(mask_b[70:, :])
    assert not np.any(mask_b[:, 70:])

    r_roi = c.set_selection_roi_sam(bbox=[0.0, 0.0, 0.5, 0.5], x=0.25, y=0.25, min_roi_dim=128)
    assert r_roi["selection_active"] and r_roi["mode"] == "roi_sam"

    alpha, backend = predict_fg_matte(img, refine_hair=True)
    assert alpha.shape == (128, 128) and alpha.dtype == np.float32
    assert 0.0 <= float(alpha.min()) <= float(alpha.max()) <= 1.0
    assert backend in ("birefnet_lite", "sam2_guided")

    r_fg = c.set_selection_fg_matte(refine_hair=True)
    assert r_fg["selection_active"] and r_fg["mode"] == "fg_matte"
    r_bg = c.set_selection_fg_matte(refine_hair=True, invert=True)
    assert r_bg["invert"] is True
