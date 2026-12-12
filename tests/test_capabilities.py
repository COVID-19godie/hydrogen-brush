import subprocess
import sys

from engine.capabilities import probe


def test_probe_shape():
    p = probe()
    assert set(p) == {"core", "optional", "features", "core_missing"}
    assert p["features"]["paint_and_ora"] is True
    assert p["core_missing"] == []


def test_core_import_does_not_pull_optional_deps():
    code = (
        "import sys, engine, engine.mypaint_canvas, engine.capabilities;"
        "bad=[m for m in ('google','playwright','torch','sam2','onnxruntime') if m in sys.modules];"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_daemon_health_reports_capabilities():
    from fastapi.testclient import TestClient
    from engine.daemon import app

    r = TestClient(app).get("/health").json()
    assert r["ok"] is True and "capabilities" in r
