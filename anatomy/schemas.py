"""Data schemas for Anatomy Studio (character, pose, camera, and landmark reports)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class FaceSpec:
    """Optional facial feature hints for parametric character generation."""

    jaw: str = "medium"  # square | oval | tapered | medium
    nose: str = "straight"  # straight | aquiline | button | broad
    brow_ridge: str = "medium"  # subtle | medium | prominent
    cheekbones: str = "medium"  # soft | medium | high

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "FaceSpec":
        if not data:
            return cls()
        return cls(
            jaw=str(data.get("jaw", "medium")),
            nose=str(data.get("nose", "straight")),
            brow_ridge=str(data.get("brow_ridge", "medium")),
            cheekbones=str(data.get("cheekbones", "medium")),
        )


@dataclass
class CharacterSpec:
    """Parametric character description submitted by the AI painter."""

    sex: str = "neutral"  # male | female | neutral
    age: int = 30
    height_cm: float = 175.0
    build: str = "medium"  # slim | medium | athletic | heavy
    shoulders: str = "medium"  # narrow | medium | broad
    head_scale: float = 1.0
    face: FaceSpec = field(default_factory=FaceSpec)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["face"] = self.face.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "CharacterSpec":
        if not data:
            return cls()
        payload = data.get("character", data) if isinstance(data, dict) else {}
        return cls(
            sex=str(payload.get("sex", "neutral")),
            age=int(payload.get("age", 30)),
            height_cm=float(payload.get("height_cm", 175.0)),
            build=str(payload.get("build", "medium")),
            shoulders=str(payload.get("shoulders", "medium")),
            head_scale=float(payload.get("head_scale", 1.0)),
            face=FaceSpec.from_dict(payload.get("face")),
        )


@dataclass
class PoseSpec:
    """Pose preset and incremental joint angle adjustments (degrees)."""

    pose_id: str = "neutral_standing"
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    head_roll: float = 0.0
    torso_yaw: float = 0.0
    torso_pitch: float = 0.0
    torso_roll: float = 0.0
    left_shoulder_pitch: float = 0.0
    right_shoulder_pitch: float = 0.0
    joints: dict[str, list[float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PoseSpec":
        if not data:
            return cls()
        return cls(
            pose_id=str(data.get("pose_id", "neutral_standing")),
            head_yaw=float(data.get("head_yaw", 0.0)),
            head_pitch=float(data.get("head_pitch", 0.0)),
            head_roll=float(data.get("head_roll", 0.0)),
            torso_yaw=float(data.get("torso_yaw", 0.0)),
            torso_pitch=float(data.get("torso_pitch", 0.0)),
            torso_roll=float(data.get("torso_roll", 0.0)),
            left_shoulder_pitch=float(data.get("left_shoulder_pitch", 0.0)),
            right_shoulder_pitch=float(data.get("right_shoulder_pitch", 0.0)),
            joints=dict(data.get("joints") or {}),
        )


@dataclass
class CameraSpec:
    """Virtual studio camera & key light settings."""

    focal_mm: float = 50.0
    distance_m: float = 1.8
    target_z_m: float = 1.45
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0
    light_preset: str = "upper_left"  # upper_left | upper_right | front | rim | dramatic
    width: int = 1024
    height: int = 1024

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "CameraSpec":
        if not data:
            return cls()
        return cls(
            focal_mm=float(data.get("focal_mm", 50.0)),
            distance_m=float(data.get("distance_m", 1.8)),
            target_z_m=float(data.get("target_z_m", 1.45)),
            azimuth_deg=float(data.get("azimuth_deg", 0.0)),
            elevation_deg=float(data.get("elevation_deg", 0.0)),
            light_preset=str(data.get("light_preset", "upper_left")),
            width=int(data.get("width", 1024)),
            height=int(data.get("height", 1024)),
        )


@dataclass
class LandmarkReport:
    """Unified landmark report returned by MediaPipe detection or 3D projection."""

    source: str  # mediapipe | blender_projection
    image_width: int
    image_height: int
    faces: list[dict[str, Any]] = field(default_factory=list)
    poses: list[dict[str, Any]] = field(default_factory=list)
    hands: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
