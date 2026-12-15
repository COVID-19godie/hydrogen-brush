"""REL-001: Audit read-only release build and studio output root isolation."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from engine import daemon
from tools.build_release import _chmod_writable_tree, build_readonly_release


def test_readonly_release_build_is_non_writable(tmp_path: Path) -> None:
    rel_dir = tmp_path / "release_channel"
    build_readonly_release(rel_dir)
    try:
        cli_copy = rel_dir / "brush_cli.py"
        engine_dir = rel_dir / "engine"
        assert cli_copy.exists()
        assert (engine_dir / "daemon.py").exists()

        # Verify no write bits exist on files or directories.
        assert (cli_copy.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)) == 0
        assert (engine_dir.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)) == 0

        # Writing into the release copy must fail with PermissionError.
        with pytest.raises(PermissionError):
            cli_copy.write_text("# tampered", encoding="utf-8")
        with pytest.raises(PermissionError):
            (engine_dir / "evil.py").write_text("# tampered", encoding="utf-8")
    finally:
        _chmod_writable_tree(rel_dir)


def test_default_sessions_dir_routes_to_ai_and_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(daemon, "DEFAULT_SESSIONS_ROOT", tmp_path)
    sid = "rel001_smoke"
    res = daemon.init_session(
        daemon.InitReq(session_id=sid, ai_name="Gemini", width=64, height=64)
    )
    try:
        out_dir = Path(res["out_dir"]).resolve()
        assert out_dir == (tmp_path / "Gemini" / sid).resolve()
        assert out_dir.is_relative_to(tmp_path.resolve())
    finally:
        if sid in daemon._SESSIONS:
            daemon._SESSIONS[sid].canvas.close()
            del daemon._SESSIONS[sid]


@pytest.mark.xfail(
    reason="Audit finding (REL-001): engine/daemon.py does not yet reject out-of-bounds out_dir / out_path",
    strict=True,
)
def test_audit_daemon_rejects_out_of_bounds_out_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sessions_root = tmp_path / "sessions"
    sessions_root.mkdir()
    outside_dir = tmp_path / "outside_escape"
    monkeypatch.setattr(daemon, "DEFAULT_SESSIONS_ROOT", sessions_root)

    sid = "rel001_escape"
    try:
        with pytest.raises(Exception):
            daemon.init_session(
                daemon.InitReq(session_id=sid, out_dir=str(outside_dir), width=64, height=64)
            )
    finally:
        if sid in daemon._SESSIONS:
            daemon._SESSIONS[sid].canvas.close()
            del daemon._SESSIONS[sid]
