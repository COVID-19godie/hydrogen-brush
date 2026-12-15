import socket
import subprocess
import sys
import time
import urllib.request

import pytest

import brush_cli
from engine import daemon


@pytest.mark.parametrize(("flags", "close"), [([], True), (["--close"], True), (["--keep-open"], False)])
@pytest.mark.parametrize("current", ["target", "other"])
def test_finish_cli(tmp_path, monkeypatch, flags, close, current):
    pointer = tmp_path / "artist" / ".current_session"
    pointer.parent.mkdir()
    pointer.write_text(current)
    monkeypatch.setattr(brush_cli, "SESSIONS_ROOT", tmp_path)
    monkeypatch.setattr(brush_cli, "_ensure_daemon", lambda: None)
    monkeypatch.setattr(sys, "argv", ["brush_cli", "--ai", "artist", "-s", "target", "finish", *flags])

    def request(method, path, body, timeout):
        assert path == "/sessions/target/finish"
        assert body["close_session"] is close
        return {"frames": "closed" if close else 1}

    monkeypatch.setattr(brush_cli, "_http_json", request)
    brush_cli.main()
    assert pointer.exists() == (not close or current != "target")


def test_finish_releases_only_after_success(tmp_path, monkeypatch):
    monkeypatch.setattr(daemon, "_SESSIONS", {})
    sid = "lifetime"
    daemon.init_session(daemon.InitReq(session_id=sid, out_dir=str(tmp_path), width=128, height=128))
    state = daemon._SESSIONS[sid]

    def fail(*args, **kwargs):
        raise OSError("export failed")

    with monkeypatch.context() as patch:
        patch.setattr(daemon, "export_timelapse_mp4", fail)
        with pytest.raises(OSError):
            daemon.finish_painting(sid, daemon.FinishReq())
    assert daemon._SESSIONS[sid] is state
    daemon.finish_painting(sid, daemon.FinishReq(close_session=False))
    assert daemon._SESSIONS[sid] is state
    result = daemon.finish_painting(sid, daemon.FinishReq())
    assert result["frames"] == "closed"
    assert sid not in daemon._SESSIONS
    assert not state.canvas.layers
    assert (tmp_path / "final" / "project.ora").is_file()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_daemon_auto_stops_after_finish(tmp_path):
    port = _free_port()
    env = {
        "PATH": "/usr/bin:/bin",
        "BRUSH_DAEMON_HOST": "127.0.0.1",
        "BRUSH_DAEMON_PORT": str(port),
        "BRUSH_SESSIONS_DIR": str(tmp_path / "sessions"),
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "engine.daemon"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=0.5) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        else:
            pytest.fail("daemon did not become healthy in time")

        req_init = urllib.request.Request(
            f"{base}/sessions/init",
            data=b'{"session_id":"autostop","width":128,"height":128}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_init, timeout=5.0) as resp:
            assert resp.status == 200

        req_fin = urllib.request.Request(
            f"{base}/sessions/autostop/finish",
            data=b'{"title":"autostop","close_session":true}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_fin, timeout=15.0) as resp:
            assert resp.status == 200

        rc = proc.wait(timeout=5.0)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
