"""Gallery projections must not depend on Finder order or the newest auxiliary file."""

import json
import tempfile
import unittest
from pathlib import Path

from artwork import describe, index_work, role
from fastapi import HTTPException
from gallery_api import Player
from library import tree
from PIL import Image


class GalleryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.work = self.root / "demo" / "art"
        (self.work / "final").mkdir(parents=True)
        (self.work / "intermediate").mkdir()

    def img(self, path):
        Image.new("RGB", (5, 8)).save(self.work / path)

    def test_cover(self):
        for name in (
            "final/oil.png",
            "final/finish.png",
            "final/painting.png",
            "final/final.png",
            "final/comparison_copy_vs_original.png",
            "final/with_guides.png",
            "final/review.png",
            "reference.png",
        ):
            self.img(name)
        for name in (
            "final/final.png",
            "final/painting.png",
            "final/finish.png",
            "final/oil.png",
        ):
            self.assertEqual(
                index_work(self.work, tree(self.work), "final/with_guides.png")[
                    "cover"
                ],
                name,
            )
            (self.work / name).unlink()
        self.assertFalse(index_work(self.work, tree(self.work))["cover"])
        self.img("intermediate/inspect_p10.png")
        self.img("intermediate/inspect_p1.png")
        self.assertEqual(
            index_work(self.work, tree(self.work))["cover"],
            "intermediate/inspect_p10.png",
        )

    def test_metadata_and_manual(self):
        self.img("painting.png")
        self.img("final/finish.png")
        self.img("final/final.png")
        (self.work / "manifest.json").write_text(
            json.dumps({"final_png": "painting.png"})
        )
        self.assertEqual(
            index_work(self.work, tree(self.work))["cover"], "painting.png"
        )
        self.assertEqual(
            index_work(self.work, tree(self.work), "final/finish.png")["cover"],
            "final/finish.png",
        )

    def test_roles(self):
        self.assertEqual(role("final/timelapse_round1.mp4"), "延时摄影")
        self.assertEqual(role("final/with_guides.png"), "分析报告")
        self.assertEqual(role("final/layers/01_reference.png"), "图层")
        self.assertEqual(role("intermediate/copy/pass-002/render/final.png"), "过程图")
        self.assertEqual(role("final/trace.json"), "笔触数据")
        self.assertEqual(role("intermediate/crop_ref.png"), "临时分析")

    def test_incomplete_script(self):
        self.img("final/final.png")
        (self.work / "final/trace.json").write_text(
            json.dumps({"trace": [{"action": "batch_script", "args": {"lines": 55}}]})
        )
        v = describe(self.work, tree(self.work), "", {".json", ".png"})
        self.assertIn("脚本", v["reason"])
        self.assertEqual(len(v["logs"]), 1)

    def test_pixel_check_and_steps(self):
        # Replay a real local recorded work, never the running daemon.
        root = (
            Path(__file__).resolve().parents[1] / "sessions/minimax/incandescence_gaz"
        )
        if not (root / "final/trace.json").is_file():
            self.skipTest("local replay fixture absent")
        paths = tree(root)
        v = describe(root, paths, "", {".json", ".png"})
        player = Player()
        self.addCleanup(player.stop)
        data = player.verify("fixture", root, paths, v)
        self.assertGreater(data["total"], 2)
        for i in (0, 1, 2, 1):
            player.proc.stdin.write(f"{i}\n".encode())
            player.proc.stdin.flush()
            self.assertEqual(player.receive()["index"], i)
        player.stop()
        with self.assertRaisesRegex(HTTPException, "像素"):
            player.verify("fixture", root, paths, {"finals": ["reference.png"]})
        self.assertFalse(player.proc)
