"""Unified lineart entry point.

Every source resolves to the same thing: a dark-ink-on-white uint8 gray image of the requested size, plus a
flag saying whether the source guarantees closed outlines (vector strokes do; raster/diffusion output does not).

Sources
-------
- ``external``      : raster file from a diffusion model or a human (PNG/JPG, white / transparent / gray paper).
- ``agent_vector``  : polylines/curves emitted by an LLM agent (normalized 0..1 coordinates). Kept as a ready
                      interface for future models with stronger spatial ability.
- ``ora_layer``     : the ``lineart`` layer of an OpenRaster project.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from engine.lineart_diagnostics import normalize_lineart


@dataclass
class LineartResult:
    gray: np.ndarray  # uint8 HxW, dark ink on white
    origin: str
    trusted_closed: bool
    normalize_report: dict[str, Any]


def _fit(img: np.ndarray, width: int, height: int, pad: int = 255) -> np.ndarray:
    """Aspect-preserving contain-fit onto a (height, width) canvas."""
    h, w = img.shape[:2]
    s = min(width / max(1, w), height / max(1, h))
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    out = np.full((height, width), pad, dtype=np.uint8)
    y0, x0 = (height - nh) // 2, (width - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = resized
    return out


def from_external(path: str | Path, width: int, height: int) -> LineartResult:
    arr = np.array(Image.open(Path(path).expanduser()).convert("RGBA"))
    gray, rep = normalize_lineart(arr)
    return LineartResult(_fit(gray, width, height), "external", False, rep)


def from_agent_vector(strokes: list[dict[str, Any]], width: int, height: int, line_px: float = 3.0) -> LineartResult:
    """strokes: [{"points": [[x, y], ...], "closed": bool, "width": px?}] with 0..1 normalized coordinates."""
    canvas = np.full((height, width), 255, dtype=np.uint8)
    for st in strokes:
        pts = np.array([[p[0] * width, p[1] * height] for p in st.get("points", []) if len(p) >= 2], dtype=np.float32)
        if len(pts) < 2:
            continue
        cv2.polylines(
            canvas, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], bool(st.get("closed", False)),
            0, thickness=max(1, int(round(st.get("width", line_px)))), lineType=cv2.LINE_AA,
        )
    # Vector strokes are only "trusted closed" if the agent declared every stroke closed.
    trusted = bool(strokes) and all(st.get("closed", False) for st in strokes)
    return LineartResult(canvas, "agent_vector", trusted, {"notes": [], "changed": False})


def from_ora_layer(ora_path: str | Path, width: int, height: int, layer_name: str = "lineart") -> LineartResult:
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(ora_path) as zf:
        root = ET.fromstring(zf.read("stack.xml"))
        for el in root.iter("layer"):
            if el.attrib.get("name") == layer_name:
                arr = np.array(Image.open(io.BytesIO(zf.read(el.attrib["src"]))).convert("RGBA"))
                gray, rep = normalize_lineart(arr)
                return LineartResult(_fit(gray, width, height), "ora_layer", False, rep)
    raise ValueError(f"layer '{layer_name}' not found in {ora_path}")


def load_lineart(source: str, width: int, height: int, **kw: Any) -> LineartResult:
    if source == "external":
        return from_external(kw["path"], width, height)
    if source == "agent_vector":
        return from_agent_vector(kw["strokes"], width, height, kw.get("line_px", 3.0))
    if source == "ora_layer":
        return from_ora_layer(kw["path"], width, height, kw.get("layer_name", "lineart"))
    raise ValueError(f"unknown lineart source: {source}")
