"""Rendering, cel anti-clipping, timelapse frame capture, and OpenRaster (.ora) I/O mixin."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from engine.canvas_board import TimelineFrame
from engine.oil_engine import light
from engine.canvas_geometry import _blend_layer, _clamp01

class CanvasIOMixin:
    def _overlay_coord_grid(
        self, img: Image.Image, x0: float = 0.0, y0: float = 0.0, x1: float = 1.0, y1: float = 1.0
    ) -> Image.Image:
        """Overlay faint normalized coordinate ruler lines (0..1) on inspect/region images for precise grounding."""
        out = img.convert("RGBA")
        ov = Image.new("RGBA", out.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)
        w, h = out.size
        span_x = max(1e-4, x1 - x0)
        span_y = max(1e-4, y1 - y0)
        step = 0.05 if max(span_x, span_y) <= 0.45 else 0.10

        gx = math.ceil(x0 / step) * step
        while gx < x1 - 1e-4:
            px = int(round(((gx - x0) / span_x) * w))
            draw.line([(px, 0), (px, h)], fill=(40, 140, 220, 95), width=1)
            draw.rectangle([(px + 2, 2), (px + 34, 15)], fill=(20, 20, 24, 150))
            draw.text((px + 4, 3), f"{gx:.2f}", fill=(255, 235, 140, 235))
            gx += step

        gy = math.ceil(y0 / step) * step
        while gy < y1 - 1e-4:
            py = int(round(((gy - y0) / span_y) * h))
            draw.line([(0, py), (w, py)], fill=(40, 140, 220, 95), width=1)
            draw.rectangle([(2, py + 2), (34, py + 15)], fill=(20, 20, 24, 150))
            draw.text((4, py + 3), f"{gy:.2f}", fill=(255, 235, 140, 235))
            gy += step

        return Image.alpha_composite(out, ov).convert("RGB")

    def apply_cel_anti_clipping(self) -> None:
        """Algorithmically attenuate lineart at highlight strokes (高光断线) and hair-over-brow crossings (眉发半透防穿模)."""
        if self._lineart_orig_rgba is None:
            return
        l_idx = self._find_idx("lineart")
        if l_idx < 0:
            return
        rgba = self._lineart_orig_rgba.copy()
        alpha_f = rgba[:, :, 3].astype(np.float32) / 255.0

        # 1. Highlight line break: attenuate lineart alpha to ~18% where bright highlight strokes overlap
        if self._highlight_mask is not None:
            hl = cv2.GaussianBlur(self._highlight_mask, (5, 5), sigmaX=1.2)
            hl_factor = 1.0 - 0.82 * np.clip(hl * 1.4, 0.0, 1.0)
            alpha_f = alpha_f * hl_factor

        # 2. Hair-over-eyebrow/upper-face translucency: detect where hair layer meets upper skin/brow zone
        hair_idx = next((i for i, l in enumerate(self.layers) if "hair" in l.name.lower() and l.visible), -1)
        skin_idx = next((i for i, l in enumerate(self.layers) if "skin" in l.name.lower() and l.visible), -1)
        if hair_idx >= 0 and skin_idx >= 0:
            hair_a = (self._get_layer_rgba(self.layers[hair_idx])[:, :, 3] > 140).astype(np.uint8)
            skin_a = (self._get_layer_rgba(self.layers[skin_idx])[:, :, 3] > 140).astype(np.uint8)
            ys_s, xs_s = np.where(skin_a > 0)
            if len(ys_s) > 0:
                y_min, y_max = int(ys_s.min()), int(ys_s.max())
                brow_cut = y_min + int(0.32 * (y_max - y_min))  # upper forehead / eyebrow / upper-lid zone
                skin_upper = skin_a.copy()
                skin_upper[brow_cut:, :] = 0
                hair_dil = cv2.dilate(hair_a, np.ones((7, 7), np.uint8), iterations=1)
                skin_dil = cv2.dilate(skin_upper, np.ones((9, 9), np.uint8), iterations=1)
                overlap = (hair_dil > 0) & (skin_dil > 0)
                if np.any(overlap):
                    ov_f = cv2.GaussianBlur(overlap.astype(np.float32), (7, 7), sigmaX=1.5)
                    alpha_f = alpha_f * (1.0 - 0.58 * np.clip(ov_f, 0.0, 1.0))

        rgba[:, :, 3] = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)
        self._np_to_layer(self.layers[l_idx].ptr, rgba)
        self._mark_dirty(l_idx)

    def render(self, include_guides: bool | None = None, grayscale: bool = False, grid: bool = False,
               *, relief: bool = True, light_angle: float | None = None) -> Image.Image:
        self.apply_cel_anti_clipping()
        show_guides = self.guides_visible if include_guides is None else include_guides
        comp = np.zeros((self.height, self.width, 3), dtype=np.float32)

        prev_rgba: np.ndarray | None = None
        for l in self.layers:
            if not l.visible:
                continue
            if l.name in ("construction", "reference") and not show_guides:
                continue
            rgba = self._get_layer_rgba(l)
            if l.has_clipping and prev_rgba is not None:
                # Clip alpha to the non-transparent pixels of the base layer directly below
                clip_a = prev_rgba[:, :, 3].astype(np.float32) / 255.0
                rgba = rgba.copy()
                rgba[:, :, 3] = np.clip(rgba[:, :, 3].astype(np.float32) * clip_a, 0, 255).astype(np.uint8)
            else:
                prev_rgba = rgba
            if relief and l.oil is not None and self.oil_strength:
                angle = self.oil_angle if light_angle is None else light_angle
                delta = light(l.oil[:, :, 0], self.canvas_height, angle, self.oil_strength)
                rgba = rgba.copy()
                rgba[:, :, :3] = np.clip(np.rint(rgba[:, :, :3]+255*delta), 0, 255).astype(np.uint8)
            comp = _blend_layer(comp, rgba, l.mix_mode, l.opacity)

        if self._grain_map is not None and self.grain > 0.0:
            # Subtle linen canvas tooth modulation (~3.5% max at grain=1.0)
            comp = np.clip(comp + self._grain_map * (0.032 * self.grain), 0.0, 1.0)

        if grayscale:
            lum = 0.299 * comp[:, :, 0] + 0.587 * comp[:, :, 1] + 0.114 * comp[:, :, 2]
            comp = np.repeat(lum[:, :, None], 3, axis=2)

        img = Image.fromarray(np.clip(comp * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        return self._overlay_coord_grid(img) if grid else img

    def render_compare_ref(
        self,
        include_guides: bool | None = None,
        grayscale: bool = False,
        grid: bool = True,
        overlay_alpha: float = 0.0,
    ) -> Image.Image:
        """Render side-by-side [Reference | Canvas] (or semi-transparent overlay) for form & value verification."""
        canvas_img = self.render(include_guides=include_guides, grayscale=grayscale, grid=False)
        if self._ref_rgb is None:
            return self._overlay_coord_grid(canvas_img) if grid else canvas_img

        ref_arr = self._ref_rgb.astype(np.float32) / 255.0
        if grayscale:
            lum = 0.299 * ref_arr[:, :, 0] + 0.587 * ref_arr[:, :, 1] + 0.114 * ref_arr[:, :, 2]
            ref_arr = np.repeat(lum[:, :, None], 3, axis=2)
        ref_img = Image.fromarray(np.clip(ref_arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")

        if overlay_alpha > 0.0:
            a = max(0.0, min(1.0, float(overlay_alpha)))
            blended = Image.blend(canvas_img, ref_img, a)
            return self._overlay_coord_grid(blended) if grid else blended

        if grid:
            ref_panel = self._overlay_coord_grid(ref_img)
            can_panel = self._overlay_coord_grid(canvas_img)
        else:
            ref_panel, can_panel = ref_img, canvas_img

        gap = 8
        out = Image.new("RGB", (self.width * 2 + gap, self.height), (24, 24, 28))
        out.paste(ref_panel, (0, 0))
        out.paste(can_panel, (self.width + gap, 0))
        return out

    def render_region(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        include_guides: bool = False,
        out_dim: int = 0,
        grid: bool = False,
    ) -> Image.Image:
        full = self.render(include_guides=include_guides, grid=False)
        cx0, cy0, cx1, cy1 = _clamp01(x0), _clamp01(y0), _clamp01(x1), _clamp01(y1)
        sx = max(0, int(math.floor(cx0 * self.width)))
        sy = max(0, int(math.floor(cy0 * self.height)))
        ex = min(self.width, int(math.ceil(cx1 * self.width)))
        ey = min(self.height, int(math.ceil(cy1 * self.height)))
        if ex <= sx + 8:
            ex = min(self.width, sx + 16)
        if ey <= sy + 8:
            ey = min(self.height, sy + 16)
        crop = full.crop((sx, sy, ex, ey))
        if out_dim and out_dim > 0:
            scale = out_dim / max(crop.size)
            resized = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))), Image.Resampling.LANCZOS)
        else:
            resized = crop
        return self._overlay_coord_grid(resized, cx0, cy0, cx1, cy1) if grid else resized

    def capture_frame(self, stage: str, layer: str, note: str) -> None:
        img = self.render(include_guides=self.guides_visible)
        self.timeline.append(
            TimelineFrame(
                frame_index=len(self.timeline),
                stage=stage,
                layer=layer,
                note=note,
                image_rgb=np.array(img, dtype=np.uint8),
            )
        )

    def export_ora(
        self,
        ora_path: str | Path,
        layers_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Export full multi-layer canvas to OpenRaster (.ora) + optional loose PNG layers/ folder."""
        import io
        import xml.etree.ElementTree as ET
        import zipfile

        _ORA_OP = {
            "normal": "svg:src-over",
            "multiply": "svg:multiply",
            "screen": "svg:screen",
            "overlay": "svg:overlay",
            "darken": "svg:darken",
            "lighten": "svg:lighten",
        }

        ora_p = Path(ora_path)
        ora_p.parent.mkdir(parents=True, exist_ok=True)
        l_dir = Path(layers_dir) if layers_dir else None
        if l_dir is not None:
            l_dir.mkdir(parents=True, exist_ok=True)

        root = ET.Element("image", {"version": "0.0.5", "w": str(self.width), "h": str(self.height)})
        if any(l.oil is not None for l in self.layers):
            root.attrib.update(oil_version="1", oil_angle=str(self.oil_angle),
                               oil_strength=str(self.oil_strength), paper=self.paper_style, grain=str(self.grain))
        stack = ET.SubElement(root, "stack")

        layer_files: list[str] = []
        with zipfile.ZipFile(ora_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("mimetype", b"image/openraster", compress_type=zipfile.ZIP_STORED)

            # OpenRaster stack lists top-most layer first
            for idx in range(len(self.layers) - 1, -1, -1):
                l = self.layers[idx]
                rgba = self._get_layer_rgba(l)
                safe_name = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in l.name)
                rel_png = f"data/{idx:02d}_{safe_name}.png"
                buf = io.BytesIO()
                Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
                zf.writestr(rel_png, buf.getvalue())
                if l.oil is not None:
                    zf.writestr(rel_png + ".oil", l.oil.astype("<f4", copy=False).tobytes())

                if l_dir is not None:
                    out_png = l_dir / f"{idx:02d}_{safe_name}.png"
                    out_png.write_bytes(buf.getvalue())
                    layer_files.append(str(out_png))

                ET.SubElement(
                    stack,
                    "layer",
                    {
                        **({"oil_clip": "1"} if l.has_clipping and "oil_version" in root.attrib else {}),
                        "name": l.name,
                        "src": rel_png,
                        "x": "0",
                        "y": "0",
                        "opacity": f"{float(l.opacity):.3f}",
                        "visibility": "visible" if l.visible else "hidden",
                        "composite-op": _ORA_OP.get(l.mix_mode, "svg:src-over"),
                    },
                )

            merged = self.render(include_guides=False, grid=False)
            m_buf = io.BytesIO()
            merged.save(m_buf, format="PNG")
            zf.writestr("mergedimage.png", m_buf.getvalue())

            thumb = merged.copy()
            thumb.thumbnail((256, 256), Image.Resampling.LANCZOS)
            t_buf = io.BytesIO()
            thumb.save(t_buf, format="PNG")
            zf.writestr("Thumbnails/thumbnail.png", t_buf.getvalue())

            xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            zf.writestr("stack.xml", xml_bytes)

        return {"ora_path": str(ora_p), "layers_dir": str(l_dir) if l_dir else None, "layer_files": layer_files}

    @classmethod
    def from_ora(cls, ora_path: str | Path, style: str | None = None) -> "MyPaintCanvas":
        """Load an OpenRaster (.ora) project edited by a human artist back into MyPaintCanvas."""
        import io
        import xml.etree.ElementTree as ET
        import zipfile

        _INV_OP = {
            "svg:src-over": "normal",
            "svg:multiply": "multiply",
            "svg:screen": "screen",
            "svg:overlay": "overlay",
            "svg:darken": "darken",
            "svg:lighten": "lighten",
        }

        ora_p = Path(ora_path)
        if not ora_p.exists():
            raise FileNotFoundError(f"ORA file not found: {ora_p}")

        with zipfile.ZipFile(ora_p, "r") as zf:
            root = ET.fromstring(zf.read("stack.xml"))
            w = int(root.attrib.get("w", "1024"))
            h = int(root.attrib.get("h", "1024"))
            canvas = cls(width=w, height=h, style=style)
            has_oil = root.get("oil_version") == "1"
            if has_oil:
                canvas.oil_angle = float(root.attrib["oil_angle"])
                canvas.oil_strength = float(root.attrib["oil_strength"])
                canvas.set_paper_style(root.attrib["paper"],grain=float(root.attrib["grain"]))
            # Remove default layers before restoring stack bottom-to-top
            for l in canvas.layers:
                from engine.mypaint_canvas import _BRIDGE
                _BRIDGE.mp_layer_destroy(l.ptr)
            canvas.layers.clear()

            stack = root.find("stack")
            elems = list(stack.findall("layer")) if stack is not None else []
            # Reverse back to bottom-to-top order
            for el in reversed(elems):
                name = el.attrib.get("name", f"layer_{len(canvas.layers)}")
                src = el.attrib.get("src", "")
                opacity = float(el.attrib.get("opacity", "1.0"))
                visible = el.attrib.get("visibility", "visible") != "hidden"
                mix_mode = _INV_OP.get(el.attrib.get("composite-op", "svg:src-over"), "normal")

                canvas.create_layer(name, mix_mode=mix_mode, opacity=opacity)
                meta = canvas.layers[canvas._find_idx(name)]
                if has_oil:
                    meta.has_clipping = el.get("oil_clip") == "1"
                    if src + ".oil" in zf.namelist():
                        if zf.getinfo(src + ".oil").file_size != w*h*8:
                            raise ValueError("Invalid oil field dimensions")
                        meta.oil = np.frombuffer(zf.read(src + ".oil"), dtype="<f4").reshape(h,w,2).copy()
                meta.visible = visible
                if src and src in zf.namelist():
                    with Image.open(io.BytesIO(zf.read(src))) as im:
                        rgba = np.array(im.convert("RGBA"), dtype=np.uint8)
                        if rgba.shape[:2] != (h, w):
                            rgba = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_LINEAR)
                        canvas._np_to_layer(meta.ptr, rgba)
                        meta.dirty = True

            if not canvas.layers:
                canvas.create_layer("background", mix_mode="normal", opacity=1.0)
            canvas.active_layer = canvas.layers[-1].name
        return canvas
