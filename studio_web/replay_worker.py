"""Run in a short-lived isolated Python process. No recorded code is executed."""

import json
import os
import sys
from contextlib import closing
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import daemon as d
from engine.techniques import replay as oil


class Rewind(Exception):
    pass


def send(**data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def read():
    line = sys.stdin.readline()
    if not line:
        raise SystemExit
    return int(line)


class Playback:
    def __init__(self, root, trace, final, folder):
        self.root = root
        self.trace = trace
        self.folder = folder
        self.final = Image.open(final).convert("RGBA")
        self.total = 0
        self.drawn = []
        self.position = 0
        self.request = None
        self.batches = []
        self.records = []
        self.inputs = {}

    def compare(self, image):
        if (
            image.size != self.final.size
            or image.convert("RGBA").tobytes() != self.final.tobytes()
        ):
            raise ValueError("还原画面与成图像素不一致，已禁用回放。")

    def local(self, path):
        p = Path(path)
        if not p.is_absolute():
            p = self.root / p
        if (
            p.resolve() != p
            or not p.is_relative_to(self.root)
            or not p.is_file()
            or any(x.startswith(".") for x in p.relative_to(self.root).parts)
        ):
            raise ValueError("参考图或初始工程不在本作品目录内，无法严格还原。")
        return str(p)

    def present(self, canvas):
        while self.request == self.position:
            canvas.render(include_guides=False).save(self.folder / "frame.png")
            send(index=self.position)
            self.request = read()
            if self.request < self.position:
                raise Rewind

    def batch(self, canvas, args):
        expected = len(args["strokes"])
        if self.request is None:
            count = canvas.draw_brush_strokes(**args)
            self.drawn.append(count)
            self.total += count
            return count
        expected = next(self.counts)
        self.present(canvas)
        end = self.position + expected
        if self.request >= end:
            canvas.draw_brush_strokes(**args)
            self.position = end
        else:

            def capture(*a, **kw):
                if self.position >= end:
                    return
                self.position += 1
                if self.position < end:
                    self.present(canvas)

            canvas.capture_frame = capture
            try:
                canvas.draw_brush_strokes(**{**args, "capture_every": 1})
            finally:
                canvas.capture_frame = lambda *a, **kw: None
            if self.position != end:
                raise ValueError("无法建立精确的笔触索引。")
        return expected

    def standard(self):
        sid = "studio_replay"
        init = d.InitReq(**self.records[0]["args"])
        if self.records[0]["action"] != "init" or not (
            0 < init.width <= 8192 and 0 < init.height <= 8192
        ):
            raise ValueError("缺少有效的初始画布。")
        init.out_dir = str(self.folder)
        init.session_id = sid
        if init.from_ora:
            init.from_ora = self.local(init.from_ora)
        d.init_session(init)
        canvas = d._SESSIONS[sid].canvas
        canvas.capture_frame = lambda *a, **kw: None
        handlers = {
            "create_layer": (d.create_layer, d.LayerCreateReq),
            "set_layer_props": (d.set_layer_props, d.LayerPropsReq),
            "selection": (d.manage_selection, d.SelectionReq),
            "clear_layer": (d.clear_layer, d.ClearLayerReq),
            "palette": (d.set_palette, d.PaletteReq),
            "reference": (d.load_reference, d.ReferenceReq),
        }
        try:
            for event in self.records[1:]:
                args = event["args"]
                action = event["action"]
                if action == "stroke":
                    self.batch(canvas, d.StrokeReq(**args).model_dump())
                elif action == "undo":
                    if canvas.undo(**d.UndoReq(**args).model_dump()) != args["count"]:
                        raise ValueError("撤销历史不完整。")
                elif action in handlers:
                    if action == "reference":
                        args = {**args, "image_path": self.local(args["image_path"])}
                    fn, req = handlers[action]
                    fn(sid, req(**args))
                else:
                    raise ValueError("存在缺失或不支持的绘画操作。")
            self.compare(canvas.render(include_guides=False))
            if self.request is not None:
                self.present(canvas)
        finally:
            canvas.close()
            d._SESSIONS.pop(sid, None)

    def verify_oil(self):
        with self.trace.open() as f:
            header = json.loads(f.readline())
        signature = header["signature"]
        base = self.root.parents[1]
        refs = [self.root / "reference.png", base.parent / "reference.png"]
        runs = [self.root] + [
            r
            for r in self.root.parent.iterdir()
            if r.is_dir() and not r.name.startswith(".")
        ]
        import hashlib

        def matches(p, name):
            if not p.is_file() or p.resolve() != p:
                return False
            with p.open("rb") as f:
                return (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    == signature["inputs"][name]
                )

        ref = next((p for p in refs if matches(p, "reference")), None)
        if not ref:
            raise ValueError("缺少与记录摘要匹配的原始参考图。")
        for run in runs:
            paths = oil.sources(ref, run)
            if all(matches(p, k) for k, p in paths.items()):
                break
        else:
            raise ValueError("缺少匹配的底画、分区或标签。")
        if oil.identity(paths) != signature:
            raise ValueError("油画引擎版本与轨迹签名不匹配。")
        self.inputs = paths
        original = oil.draw

        def observe(canvas, layer, brush, strokes):
            self.batches.append(
                (
                    canvas.selection_mask.copy(),
                    {
                        "layer": layer,
                        "stage": "detail",
                        "brush_type": brush,
                        "strokes": strokes,
                        "capture_every": 0,
                    },
                )
            )
            count = original(canvas, layer, brush, strokes)
            if count != len(strokes):
                raise ValueError("批内存在未执行的笔触。")
            self.drawn.append(count)
            return count

        oil.draw = observe
        out = self.folder / "verified"
        try:
            self.total = oil.replay(ref, run, self.trace, out)["strokes"]
        finally:
            oil.draw = original
        self.compare(Image.open(out / "painting.png"))

    def play_oil(self):
        with closing(oil.MyPaintCanvas.from_ora(self.inputs["review.ora"])) as canvas:
            canvas.capture_frame = lambda *a, **kw: None
            for mask, args in self.batches:
                canvas.selection_mask = mask
                self.batch(canvas, args)
                canvas._undo_stack.clear()
            canvas.clear_selection()
            self.compare(canvas.render())
            self.present(canvas)

    def run(self):
        if self.trace.suffix == ".jsonl":
            self.verify_oil()
            play = self.play_oil
        else:
            self.records = json.loads(self.trace.read_bytes())["trace"]
            self.standard()
            play = self.standard
        if self.total < 1:
            raise ValueError("没有可重放的有效笔触。")
        send(total=self.total)
        self.request = read()
        while True:
            self.position = 0
            self.counts = iter(self.drawn)
            try:
                play()
            except Rewind:
                continue
            raise ValueError("回放位置超出记录范围。")


if __name__ == "__main__":
    try:
        os.nice(8)
        Playback(*map(Path, sys.argv[1:])).run()
    except Exception as e:  # noqa: BLE001 - isolate worker failures from the studio
        send(
            error=str(e)
            if type(e) is ValueError
            else "轨迹、初始状态或引擎版本不兼容。"
        )
