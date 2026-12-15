"""Pose preset library lookup, loading, and incremental joint adjustments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from anatomy.schemas import PoseSpec

DEFAULT_LIBRARY_PATH = Path(__file__).resolve().parent.parent / "assets" / "anatomy" / "poses" / "library.json"


def load_library(library_path: Path | None = None) -> list[dict[str, Any]]:
    path = (library_path or DEFAULT_LIBRARY_PATH).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Pose library not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("poses") or [])


def search_poses(query: str = "", category: str | None = None, library_path: Path | None = None) -> list[dict[str, Any]]:
    poses = load_library(library_path)
    q = query.strip().lower()
    cat = category.strip().lower() if category else None
    results: list[dict[str, Any]] = []
    for item in poses:
        if cat and str(item.get("category", "")).lower() != cat:
            continue
        if q:
            haystack = " ".join(
                [
                    str(item.get("pose_id", "")),
                    str(item.get("title", "")),
                    str(item.get("description", "")),
                    " ".join(str(t) for t in item.get("tags", [])),
                ]
            ).lower()
            if q not in haystack:
                continue
        results.append(item)
    return results


def get_pose_entry(pose_id: str, library_path: Path | None = None) -> dict[str, Any]:
    for item in load_library(library_path):
        if item.get("pose_id") == pose_id:
            return item
    raise KeyError(f"Pose preset '{pose_id}' not found in library")


def pose_spec_from_preset(pose_id: str, library_path: Path | None = None) -> tuple[PoseSpec, dict[str, Any]]:
    entry = get_pose_entry(pose_id, library_path)
    spec = PoseSpec.from_dict(entry.get("pose"))
    spec.pose_id = pose_id
    return spec, dict(entry.get("camera_hint") or {})


def adjust_pose(spec: PoseSpec, **deltas: float | None) -> PoseSpec:
    """Apply explicit angle overrides or relative adjustments to a PoseSpec."""
    for field_name in (
        "head_yaw",
        "head_pitch",
        "head_roll",
        "torso_yaw",
        "torso_pitch",
        "torso_roll",
        "left_shoulder_pitch",
        "right_shoulder_pitch",
    ):
        val = deltas.get(field_name)
        if val is not None:
            setattr(spec, field_name, float(val))
    return spec
