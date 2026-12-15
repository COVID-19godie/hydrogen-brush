"""Integration & smoke tests for Pose Library and Blender 5.3.0 headless studio renderer."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from anatomy.adapters.makehuman_mpfb import character_to_proportions
from anatomy.pose_library import adjust_pose, pose_spec_from_preset, search_poses
from anatomy.schemas import CameraSpec, CharacterSpec
from anatomy.studio_renderer import render_studio_passes


def test_pose_library_search_and_adjust() -> None:
    zh_hits = search_poses("持书")
    assert any(p["pose_id"] == "gentleman_seated_book" for p in zh_hits)

    en_hits = search_poses("three_quarter")
    assert any(p["pose_id"] == "portrait_three_quarter" for p in en_hits)

    for cat in ("portrait", "seated", "standing", "gesture", "action"):
        assert len(search_poses("", category=cat)) >= 3

    spec, cam_hint = pose_spec_from_preset("gentleman_seated_book")
    assert spec.pose_id == "gentleman_seated_book"
    assert "focal_mm" in cam_hint

    adjust_pose(spec, head_yaw=-15.0, head_pitch=5.0)
    assert spec.head_yaw == -15.0
    assert spec.head_pitch == 5.0


def test_character_proportions_mapping() -> None:
    male = character_to_proportions(CharacterSpec(sex="male", height_cm=185.0, shoulders="broad"))
    female = character_to_proportions(CharacterSpec(sex="female", height_cm=165.0, shoulders="narrow"))
    assert male["shoulder_scale"] > female["shoulder_scale"]
    assert male["height_scale"] > female["height_scale"]


def test_blender_studio_multipass_smoke(tmp_path: Path) -> None:
    char = CharacterSpec(sex="male", age=30, height_cm=178.0, build="medium")
    pose, _ = pose_spec_from_preset("portrait_three_quarter")
    cam = CameraSpec(focal_mm=65.0, distance_m=1.6, target_z_m=1.45, width=256, height=256)

    manifest = render_studio_passes(tmp_path, char, pose, cam)
    assert manifest["ok"] is True

    expected = [
        "clay.png",
        "skeleton.png",
        "construction.png",
        "silhouette.png",
        "depth_16bit.png",
        "normal_16bit.png",
        "object_id.png",
        "landmarks.json",
    ]
    for fname in expected:
        fpath = tmp_path / fname
        assert fpath.exists(), f"Missing pass output: {fname}"
        assert fpath.stat().st_size > 100

    with Image.open(tmp_path / "clay.png") as im:
        assert im.size == (256, 256)

    lm = json.loads((tmp_path / "landmarks.json").read_text(encoding="utf-8"))
    assert lm["source"] == "blender_projection"
    assert len(lm["faces"]) == 1
    assert "nose_tip" in lm["faces"][0]["anchors"]
    assert len(lm["poses"]) == 1
    assert "head" in lm["poses"][0]["bones"]
