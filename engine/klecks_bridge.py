from __future__ import annotations

import base64
import functools
import http.server
import io
import socketserver
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from playwright.sync_api import Browser, Page, Playwright, sync_playwright

from engine.canvas_board import TimelineFrame

ROOT_DIR = Path(__file__).resolve().parent.parent
KLECKS_DIST_DIR = ROOT_DIR / "third_party" / "klecks" / "dist"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass


class KlecksBridge:
    """Manages a local Klecks dist server + Playwright page and exposes window.__aiPainter."""

    def __init__(self, dist_dir: str | Path = KLECKS_DIST_DIR, headless: bool = True) -> None:
        self.dist_dir = Path(dist_dir)
        if not (self.dist_dir / "index.html").exists():
            raise FileNotFoundError(f"Klecks dist not found at {self.dist_dir}. Run npm run build first.")
        self.headless = headless
        self._httpd: socketserver.TCPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self.page: Page | None = None
        self.timeline: list[TimelineFrame] = []
        self.guides_visible: bool = True

    def __enter__(self) -> KlecksBridge:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def start(self) -> None:
        handler = functools.partial(_QuietHandler, directory=str(self.dist_dir))
        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
        port = self._httpd.server_address[1]
        self._server_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._server_thread.start()

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=self.headless)
        context = self._browser.new_context(viewport={"width": 1400, "height": 960})
        self.page = context.new_page()
        self.page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="domcontentloaded")
        self.page.wait_for_function("() => Boolean(window.__aiPainter)", timeout=20000)

    def close(self) -> None:
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._pw is not None:
            self._pw.stop()
            self._pw = None
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def _call(self, fn: str, *args: Any) -> Any:
        assert self.page is not None
        return self.page.evaluate(
            "([fn, args]) => window.__aiPainter[fn](...args)",
            [fn, list(args)],
        )

    def init_canvas(self, width: int = 1024, height: int = 1024, bg_color: list[int] | None = None) -> dict[str, Any]:
        res = self._call("initCanvas", width, height, bg_color)
        self.capture_frame(stage="setup", layer="background", note="初始化画布与底色")
        return res

    def list_layers(self) -> list[dict[str, Any]]:
        return self._call("listLayers")

    def create_layer(
        self,
        name: str,
        below_layer: str | None = None,
        above_layer: str | None = None,
        mix_mode: str = "source-over",
        opacity: float = 1.0,
        has_clipping: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": name,
            "mixMode": mix_mode,
            "opacity": opacity,
            "hasClipping": has_clipping,
            "activate": True,
        }
        if below_layer:
            payload["belowLayer"] = below_layer
        if above_layer:
            payload["aboveLayer"] = above_layer
        return self._call("createLayer", payload)

    def set_layer_props(
        self,
        layer: str | int,
        visible: bool | None = None,
        opacity: float | None = None,
        mix_mode: str | None = None,
        has_clipping: bool | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        props: dict[str, Any] = {}
        if visible is not None:
            props["visible"] = visible
        if opacity is not None:
            props["opacity"] = opacity
        if mix_mode is not None:
            props["mixMode"] = mix_mode
        if has_clipping is not None:
            props["hasClipping"] = has_clipping
        res = self._call("setLayerProps", layer, props)
        if note:
            self.capture_frame(stage="refine", layer=str(layer), note=note)
        return res

    def clear_layer(self, layer: str | int, note: str = "") -> dict[str, Any]:
        res = self._call("clearLayer", layer)
        self.capture_frame(stage="refine", layer=str(layer), note=note or f"清空图层 {layer}")
        return res

    def draw_guides(self, guides: list[dict[str, Any]], note: str = "") -> dict[str, Any]:
        self.guides_visible = True
        res = self._call("drawGuides", guides)
        self.capture_frame(stage="construction", layer="construction", note=note or "绘制构图辅助线")
        return res

    def draw_brush_strokes(
        self,
        layer: str | int,
        stage: str,
        brush_type: str,
        strokes: list[dict[str, Any]],
        color: list[int] | None = None,
        size_norm: float | None = None,
        opacity: float | None = None,
        note: str = "",
        capture_every: int = 5,
    ) -> dict[str, Any]:
        total = 0
        for i in range(0, len(strokes), max(1, capture_every)):
            chunk = strokes[i : i + max(1, capture_every)]
            payload: dict[str, Any] = {
                "layer": layer,
                "brushType": brush_type,
                "strokes": chunk,
            }
            if color is not None:
                payload["color"] = color
            if size_norm is not None:
                payload["sizeNorm"] = size_norm
            if opacity is not None:
                payload["opacity"] = opacity
            res = self._call("drawBrushStrokes", payload)
            total += res.get("strokesDrawn", 0)
            self.capture_frame(stage=stage, layer=str(layer), note=note)
        return {"strokesDrawn": total, "layer": layer, "brushType": brush_type}

    def draw_polygon(
        self,
        layer: str | int,
        stage: str,
        points: list[list[float]],
        fill_color: list[int] | None = None,
        opacity: float = 1.0,
        outline_color: list[int] | None = None,
        outline_width_norm: float = 0.003,
        note: str = "",
    ) -> dict[str, Any]:
        res = self._call(
            "drawPolygon",
            {
                "layer": layer,
                "points": points,
                "fillColor": fill_color,
                "opacity": opacity,
                "outlineColor": outline_color,
                "outlineWidthNorm": outline_width_norm,
            },
        )
        self.capture_frame(stage=stage, layer=str(layer), note=note)
        return res

    def draw_gradient(
        self,
        layer: str | int,
        stage: str,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color0: list[int],
        color1: list[int],
        grad_type: str = "linear",
        opacity: float = 1.0,
        note: str = "",
    ) -> dict[str, Any]:
        res = self._call(
            "drawGradient",
            {
                "layer": layer,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "color0": color0,
                "color1": color1,
                "type": grad_type,
                "opacity": opacity,
            },
        )
        self.capture_frame(stage=stage, layer=str(layer), note=note)
        return res

    def flood_fill(
        self,
        layer: str | int,
        stage: str,
        x: float,
        y: float,
        color: list[int],
        tolerance: int = 18,
        grow: int = 1,
        note: str = "",
    ) -> dict[str, Any]:
        res = self._call(
            "floodFill",
            {
                "layer": layer,
                "x": x,
                "y": y,
                "color": color,
                "tolerance": tolerance,
                "grow": grow,
            },
        )
        self.capture_frame(stage=stage, layer=str(layer), note=note)
        return res

    def undo(self, count: int = 1, note: str = "") -> dict[str, Any]:
        ok = True
        for _ in range(max(1, count)):
            res = self._call("undo")
            ok = ok and bool(res.get("ok"))
        self.capture_frame(stage="refine", layer="all", note=note or f"撤销 {count} 步")
        return {"ok": ok}

    def export_png_b64(self, include_guides: bool = True, max_dim: int = 1024) -> str:
        return self._call("exportPngBase64", include_guides, max_dim)

    def export_region_png_b64(
        self, x0: float, y0: float, x1: float, y1: float, include_guides: bool = True, out_dim: int = 768
    ) -> str:
        return self._call("exportRegionPngBase64", x0, y0, x1, y1, include_guides, out_dim)

    def export_pil(self, include_guides: bool = True, max_dim: int = 1024) -> Image.Image:
        b64 = self.export_png_b64(include_guides=include_guides, max_dim=max_dim)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

    def capture_frame(self, stage: str, layer: str, note: str) -> None:
        img = self.export_pil(include_guides=self.guides_visible, max_dim=1024)
        self.timeline.append(
            TimelineFrame(
                frame_index=len(self.timeline),
                stage=stage,
                layer=layer,
                note=note,
                image_rgb=np.array(img, dtype=np.uint8),
            )
        )
