"""Unit tests for Anatomy Studio schemas and session storage."""
from __future__ import annotations

from pathlib import Path

from anatomy.schemas import CameraSpec, CharacterSpec, FaceSpec, LandmarkReport, PoseSpec
from anatomy.session_store import (
    anatomy_dir,
    load_camera,
    load_character,
    load_pose,
    passes_dir,
    save_camera,
    save_character,
    save_pose,
)


def test_character_spec_roundtrip() -> None:
    spec = CharacterSpec(
        sex="male",
        age=28,
        height_cm=182.0,
        build="athletic",
        shoulders="broad",
        head_scale=1.02,
        face=FaceSpec(jaw="square", nose="aquiline", brow_ridge="prominent", cheekbones="high"),
    )
    rebuilt = CharacterSpec.from_dict(spec.to_dict())
    assert rebuilt.sex == "male"
    assert rebuilt.age == 28
    assert rebuilt.height_cm == 182.0
    assert rebuilt.face.jaw == "square"
    assert rebuilt.face.nose == "aquiline"


def test_pose_and_camera_defaults() -> None:
    pose = PoseSpec.from_dict(None)
    cam = CameraSpec.from_dict(None)
    assert pose.pose_id == "neutral_standing"
    assert cam.focal_mm == 50.0
    assert cam.width == 1024


def test_session_store_roundtrip(tmp_path: Path) -> None:
    adir = anatomy_dir(tmp_path, "gemini", "test_portrait")
    pdir = passes_dir(tmp_path, "gemini", "test_portrait")
    assert adir.exists()
    assert pdir.exists()

    c = CharacterSpec(sex="female", age=24, height_cm=168.0)
    p = PoseSpec(pose_id="seated_three_quarter", head_yaw=-18.0, head_pitch=3.0)
    cam = CameraSpec(focal_mm=85.0, light_preset="upper_left")

    save_character(adir, c)
    save_pose(adir, p)
    save_camera(adir, cam)

    assert load_character(adir).sex == "female"
    assert load_pose(adir).head_yaw == -18.0
    assert load_camera(adir).focal_mm == 85.0


def test_landmark_report_dict() -> None:
    rep = LandmarkReport(source="mediapipe", image_width=800, image_height=1000, warnings=["low conf"])
    d = rep.to_dict()
    assert d["source"] == "mediapipe"
    assert d["image_width"] == 800
    assert d["warnings"] == ["low conf"]
