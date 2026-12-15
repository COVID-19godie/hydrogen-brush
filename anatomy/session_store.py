"""Session-scoped storage for Anatomy Studio artifacts under sessions/<ai>/<session>/anatomy/."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from anatomy.schemas import CameraSpec, CharacterSpec, PoseSpec


def safe_name(value: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in str(value).strip()).strip("._")
    if not cleaned:
        raise ValueError("Invalid identifier")
    return cleaned


def resolve_sessions_root(root_dir: Path | None = None) -> Path:
    base = root_dir or Path(__file__).resolve().parent.parent
    return Path(os.environ.get("BRUSH_SESSIONS_DIR", str(base / "sessions"))).resolve()


def resolve_session_name(sessions_root: Path, ai: str, session: str | None) -> str:
    if session:
        return safe_name(session)
    marker = sessions_root / safe_name(ai) / ".current_session"
    if marker.exists():
        name = marker.read_text(encoding="utf-8").strip()
        if name:
            return safe_name(name)
    raise ValueError("No active session specified; pass --session <name> or run brush_cli.py init first")


def anatomy_dir(sessions_root: Path, ai: str, session: str) -> Path:
    path = sessions_root / safe_name(ai) / safe_name(session) / "anatomy"
    path.mkdir(parents=True, exist_ok=True)
    return path


def passes_dir(sessions_root: Path, ai: str, session: str) -> Path:
    path = anatomy_dir(sessions_root, ai, session) / "passes"
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_character(anat_dir: Path) -> CharacterSpec:
    return CharacterSpec.from_dict(read_json(anat_dir / "character.json"))


def save_character(anat_dir: Path, spec: CharacterSpec) -> Path:
    return write_json(anat_dir / "character.json", spec.to_dict())


def load_pose(anat_dir: Path) -> PoseSpec:
    return PoseSpec.from_dict(read_json(anat_dir / "pose.json"))


def save_pose(anat_dir: Path, spec: PoseSpec) -> Path:
    return write_json(anat_dir / "pose.json", spec.to_dict())


def load_camera(anat_dir: Path) -> CameraSpec:
    return CameraSpec.from_dict(read_json(anat_dir / "camera.json"))


def save_camera(anat_dir: Path, spec: CameraSpec) -> Path:
    return write_json(anat_dir / "camera.json", spec.to_dict())
