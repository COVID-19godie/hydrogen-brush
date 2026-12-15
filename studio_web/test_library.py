import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from library import Library, Model, Operation, tree

ROOT = Path(__file__).resolve().parents[1] / "sessions"


def hashes(p):
    return {
        k: hashlib.sha256((p / k).read_bytes()).hexdigest()
        for k, v in tree(p).items()
        if v[0] >= 0
    }


class LibraryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.lib = Library(self.root)
        health = patch("library.active_paths", return_value=set())
        self.active = health.start()
        self.addCleanup(health.stop)
        clock = patch("library.time.time", return_value=3000000000)
        clock.start()
        self.addCleanup(clock.stop)
        timer = patch("library.threading.Timer")
        timer.start()
        self.addCleanup(timer.stop)

    def op(self, action, **kw):
        job = {}
        self.lib.run(Operation(action=action, ids=[self.key], **kw), True, job)
        return job

    def seed(self, name):
        self.p = self.root / name
        shutil.copytree(ROOT / name, self.p)
        self.key = self.lib.catalog()["works"][0]["id"]

    def test_workflows(self):
        for name in [
            "minimax/yellow_house",
            "minimax/starry_night_studio",
            "chatgpt/monet_native",
        ]:
            with self.subTest(name=name):
                self.seed(name)
                orig = hashes(self.p)
                preview = self.op("preview")
                self.assertFalse(preview["errors"], preview)
                self.assertFalse(self.op("commit", ticket=preview["ticket"])["errors"])
                self.assertTrue(self.op("preview")["errors"])
                self.p.mkdir()
                self.assertTrue(self.op("restore")["errors"])
                self.p.rmdir()
                self.assertFalse(self.op("restore")["errors"])
                self.assertEqual(hashes(self.p), orig)
                preview = self.op("preview", mode="lean")
                self.assertFalse(preview["errors"], preview)
                info = preview["results"][0]["info"]
                print(name, info["original"], info["size"], flush=True)
                self.assertFalse(self.op("commit", ticket=preview["ticket"])["errors"])
                self.assertFalse(self.op("restore")["errors"])
                for k, h in orig.items():
                    if k.endswith(".json") and (self.p / k).exists():
                        self.assertEqual(
                            json.loads((ROOT / name / k).read_bytes()),
                            json.loads((self.p / k).read_bytes()),
                        )
                    if k.endswith(".ora") or Path(k).name == "final.png":
                        self.assertEqual(
                            hashlib.sha256((self.p / k).read_bytes()).hexdigest(), h
                        )
                self.assertFalse(self.op("trash")["errors"])
                self.assertFalse(self.op("restore")["errors"])
                self.assertFalse(self.op("trash")["errors"])
                self.assertFalse(self.op("purge")["errors"])

    def test_protections(self):
        self.seed("minimax/gtest")
        self.active.return_value = {self.p}
        self.assertTrue(self.op("trash")["errors"])
        self.active.side_effect = OSError()
        self.assertTrue(self.op("preview")["errors"])
        self.active.side_effect = None
        self.active.return_value = set()
        for opts in [
            Operation(action="preview", mode="lean"),
            Operation(action="purge", confirm=True),
        ]:
            with self.assertRaises(HTTPException):
                self.lib.submit(opts, False)
        with patch("library.build", side_effect=RuntimeError("failed")):
            self.assertTrue(self.op("preview")["errors"])
        preview = self.op("preview")
        (self.p / "changed").touch()
        self.assertTrue(self.op("commit", ticket=preview["ticket"])["errors"])
        self.assertTrue(self.p.exists())
        self.p.rename(self.lib.store / (self.key + ".original"))
        Library(self.root)
        self.assertTrue(self.p.exists())
        m = Model(name="local", position=1, color="#aabbcc")
        m.id = self.lib.model(m)
        self.op("assign", model=m.id)
        self.assertEqual(self.lib.catalog()["works"][0]["model"], m.id)
        m.remove = True
        self.lib.model(m)
        self.assertFalse(self.lib.catalog()["works"][0]["model"])

    def test_archive_corruption_and_modes(self):
        from PIL import Image

        self.p = self.root / "test" / "piece"
        self.p.mkdir(parents=True)
        (self.p / "final").mkdir()
        Image.new("RGB", (80, 80), "red").save(self.p / "final/final.png")
        (self.p / "trace.json").write_text('{"strokes":[]}')
        (self.p / "unknown.bin").write_bytes(b"unique")
        self.key = self.lib.catalog()["works"][0]["id"]
        preview = self.op("preview", mode="final")
        self.assertEqual(preview["results"][0]["removed"], ["trace.json"])
        ticket = preview["ticket"]
        with self.assertRaises(ValueError):
            self.lib.run(
                Operation(action="commit", ticket=ticket, confirm=True), False, {}
            )
        self.assertFalse(self.op("commit", ticket=ticket)["errors"])
        path = self.lib.store / (self.key + ".pack") / "data.zip"
        old = path.read_bytes()
        path.write_bytes(b"broken")
        self.assertTrue(self.op("restore")["errors"])
        path.write_bytes(old)
        self.assertFalse(self.op("restore")["errors"])
        self.assertFalse((self.p / "trace.json").exists())
        self.assertEqual((self.p / "unknown.bin").read_bytes(), b"unique")
        with patch("library.time.time", return_value=self.p.stat().st_mtime):
            self.assertTrue(self.op("trash")["errors"])

    def test_symlink_and_reused_path(self):
        self.seed("minimax/gtest")
        link = self.p / "link"
        link.symlink_to(self.root)
        self.assertTrue(self.op("trash")["errors"])
        link.unlink()
        self.assertFalse(self.op("trash")["errors"])
        self.p.mkdir()
        (self.p / "new").write_text("new")
        self.assertTrue(self.op("restore")["errors"])
        self.assertEqual((self.p / "new").read_text(), "new")
