"""Unit, schema, determinism, replay consistency, and regression tests for v2 JSON style transfer."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from engine.style_semantic import SemanticGuidance
from engine.style_spec import extract_style_ref_stats, load_style_spec, validate_style_spec
from engine.style_transfer import (
    _masked_gaussian_rgb,
    _semantic_sort_strokes,
    replay_strokes_json,
    stylize_image_to_strokes,
)


def _make_synthetic_image(w: int = 128, h: int = 96) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (45, 85, 145)
    img[18:78, 24:102] = (210, 150, 90)
    img[32:62, 46:82] = (242, 222, 185)
    return img


def test_schema_validation_rejects_unknown_and_out_of_range() -> None:
    with pytest.raises(ValueError, match="Unknown top-level"):
        validate_style_spec({"version": "2.0", "bogus": 1})
    with pytest.raises(ValueError, match="Unknown keys in style.painting"):
        validate_style_spec({"version": "2.0", "painting": {"bad_field": 2.0}})
    with pytest.raises(ValueError, match="out of range"):
        validate_style_spec({"version": "2.0", "painting": {"coarse_size_px": 999.0}})
    with pytest.raises(ValueError, match="Unsupported style spec version"):
        validate_style_spec({"version": "9.9"})


def test_presets_load_and_validate() -> None:
    for name in (
        "impressionist_oil",
        "cel_anime",
        "monet_impressionist",
        "vangogh_expressive",
        "sargent_alla_prima",
        "cezanne_constructive",
        "classical_glazing",
    ):
        spec = load_style_spec(name)
        assert spec["version"] == "2.0"
        assert spec["name"] == name


def test_determinism_and_strokes_json_replay_consistency() -> None:
    content = _make_synthetic_image()
    spec = load_style_spec("impressionist_oil")
    spec["painting"]["coarse_budget"] = 30
    spec["painting"]["mid_budget"] = 40
    spec["painting"]["fine_budget"] = 40

    doc1, img1, rep1 = stylize_image_to_strokes(content, spec)
    doc2, img2, _ = stylize_image_to_strokes(content, spec)

    assert np.array_equal(img1, img2)
    assert json.dumps(doc1, sort_keys=True) == json.dumps(doc2, sort_keys=True)
    assert rep1["engineering"]["total_ops"] == len(doc1["ops"])
    assert "self_correction" in rep1["engineering"]
    assert "live_replay_mae" in rep1["engineering"]
    assert rep1["engineering"]["live_replay_mae"] <= 0.5
    assert "underpaint_gapfill_pct_after" in rep1["engineering"]["stage_counts"]
    assert rep1["engineering"]["stage_counts"].get("mid", 0) > 0
    assert (
        rep1["engineering"]["stage_counts"]["underpaint_gapfill_pct_after"]
        <= rep1["engineering"]["stage_counts"]["underpaint_gapfill_pct_before"]
    )

    # Independent JSON roundtrip + replay on fresh MyPaintCanvas
    tmp_path = Path("/tmp/test_v2_roundtrip.strokes.json")
    tmp_path.write_text(json.dumps(doc1), encoding="utf-8")
    reloaded_doc = json.loads(tmp_path.read_text(encoding="utf-8"))
    replayed_rgb = replay_strokes_json(reloaded_doc)
    tmp_path.unlink(missing_ok=True)

    assert replayed_rgb.shape == img1.shape
    assert np.array_equal(replayed_rgb, img1)


def test_stage_order_mid_before_transition_and_zero_budget() -> None:
    content = _make_synthetic_image()
    spec = load_style_spec("monet_impressionist")
    spec["painting"]["coarse_budget"] = 20
    spec["painting"]["mid_budget"] = 25
    spec["painting"]["fine_budget"] = 20
    spec["transition"]["budget"] = 15

    doc, _, rep = stylize_image_to_strokes(content, spec)
    sc = rep["engineering"]["stage_counts"]
    assert sc["underpaint"] > 0
    assert sc["mid"] > 0
    assert sc["detail"] > 0

    stages_seen = [op["stage"] for op in doc["ops"]]
    if "transition" in stages_seen:
        last_mid = max(i for i, s in enumerate(stages_seen) if s == "mid")
        first_tr = min(i for i, s in enumerate(stages_seen) if s == "transition")
        assert last_mid < first_tr

    # Zero-budget mid should be skipped cleanly
    spec["painting"]["mid_budget"] = 0
    _, _, rep0 = stylize_image_to_strokes(content, spec)
    assert rep0["engineering"]["stage_counts"]["mid"] == 0


def test_cel_anime_contours_and_style_ref() -> None:
    content = _make_synthetic_image()
    style_ref = np.full((64, 64, 3), (225, 130, 50), dtype=np.uint8)
    stats = extract_style_ref_stats(style_ref)
    assert len(stats["lab_target"]["mean"]) == 3

    spec = load_style_spec("cel_anime")
    spec["painting"]["coarse_budget"] = 25
    spec["painting"]["mid_budget"] = 35
    spec["painting"]["fine_budget"] = 35
    spec["contour"]["max_curves"] = 8

    doc, out_rgb, rep = stylize_image_to_strokes(content, spec, style_ref_rgb=style_ref)
    assert out_rgb.shape == content.shape
    assert rep["style"]["lab_dist_to_target"] is not None
    assert rep["engineering"]["stage_counts"]["contour"] <= 8
    assert all(op["layer"] in doc["layers"] for op in doc["ops"])
    assert "semantic_backend" in rep["engineering"]


def test_masked_gaussian_preserves_boundary_and_semantic_sort() -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :32] = (20, 20, 20)
    img[:, 32:] = (230, 230, 230)
    fg = np.zeros((64, 64), dtype=bool)
    fg[:, 32:] = True
    guidance = SemanticGuidance(
        priority_map=np.ones((64, 64), dtype=np.float32),
        fg_mask=fg,
        face_mask=np.zeros((64, 64), dtype=bool),
        protected_face_mask=np.zeros((64, 64), dtype=bool),
        backend="test",
    )
    blurred = _masked_gaussian_rgb(img, sigma=6.0, guidance=guidance)
    # Left bg must not bleed white from right fg, and vice versa
    assert int(blurred[:, :32].max()) <= 25
    assert int(blurred[:, 32:].min()) >= 225

    strokes = [
        {"points": [[0.75, 0.5, 0.8]]},  # fg
        {"points": [[0.25, 0.5, 0.8]]},  # bg
        {"points": [[0.80, 0.5, 0.8]]},  # fg
    ]
    sorted_st = _semantic_sort_strokes(strokes, guidance)
    assert [s["points"][0][0] for s in sorted_st] == [0.25, 0.75, 0.80]


def test_classical_glazing_stages_and_replay() -> None:
    content = _make_synthetic_image()
    spec = load_style_spec("classical_glazing")
    spec["glazing"]["grisaille_coarse_budget"] = 18
    spec["glazing"]["grisaille_mid_budget"] = 20
    spec["glazing"]["grisaille_detail_budget"] = 12
    spec["glazing"]["local_budget"] = 18
    spec["glazing"]["glaze_budget_per_pass"] = 15
    spec["glazing"]["accents_budget"] = 12

    doc, out_rgb, rep = stylize_image_to_strokes(content, spec)
    previews = rep["_stage_previews"]
    for key in ("01_imprimatura", "02_grisaille", "03_local_color", "04_glaze_1", "05_glaze_2", "06_accents", "07_final"):
        assert key in previews
    assert rep["engineering"]["stage_counts"].get("imprimatura_uncov_pct", 100.0) <= 2.0
    assert "effective_beta_chroma" in rep["engineering"]["glazing_stats"]
    assert "glazing_diagnostics" in rep["engineering"]
    assert "glazing_stats" in rep["engineering"]
    assert rep["engineering"]["live_replay_mae"] <= 0.5
    assert np.array_equal(replay_strokes_json(doc), out_rgb)
