"""Phase A semantic guidance using existing local ONNX models (depth + face parsing) with graceful CV fallback."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class SemanticGuidance:
    """Pixel-wise semantic priority, foreground mask, face mask, and protected facial parts."""

    priority_map: np.ndarray  # float32 (H, W), ~0.4 (bg) to ~1.8 (face/hero)
    fg_mask: np.ndarray  # bool (H, W)
    face_mask: np.ndarray  # bool (H, W)
    protected_face_mask: np.ndarray  # bool (H, W) eyes, brows, nose, lips/mouth
    backend: str


def build_semantic_guidance(content_rgb: np.ndarray, sem_cfg: dict[str, Any] | None) -> SemanticGuidance:
    """Compute foreground/face semantic masks and priority weights, or neutral fallback if disabled."""
    h, w = content_rgb.shape[:2]
    neutral = SemanticGuidance(
        priority_map=np.ones((h, w), dtype=np.float32),
        fg_mask=np.ones((h, w), dtype=bool),
        face_mask=np.zeros((h, w), dtype=bool),
        protected_face_mask=np.zeros((h, w), dtype=bool),
        backend="none",
    )
    if not sem_cfg or not sem_cfg.get("enabled"):
        return neutral

    fg_pri = float(sem_cfg.get("foreground_priority", 1.25))
    bg_pri = float(sem_cfg.get("background_priority", 0.55))
    face_pri = float(sem_cfg.get("face_priority", 1.65))

    fg_mask = np.ones((h, w), dtype=bool)
    face_mask = np.zeros((h, w), dtype=bool)
    protected_face_mask = np.zeros((h, w), dtype=bool)
    backends: list[str] = []

    # 1. Depth-based foreground/background separation (weights/depth_anything_v2_vits.onnx)
    try:
        from engine.lighting import _ESTIMATOR

        est = _ESTIMATOR.estimate_from_image(content_rgb, model_name="depth_anything_v2_vits")
        if est is not None:
            depth01 = est[3]
            if depth01.shape[:2] != (h, w):
                depth01 = cv2.resize(depth01, (w, h), interpolation=cv2.INTER_LINEAR)
            thresh = float(np.percentile(depth01, 42))
            fg_mask = depth01 >= thresh
            backends.append("depth_v2")
    except Exception:
        pass

    # 2. Face & facial-part parsing (weights/face_detection_yunet_2023mar.onnx + face_parsing_segformer_b0.onnx)
    try:
        from engine.face_extractor import extract_faces

        f_res = extract_faces(content_rgb, run_parsing=True, max_faces=3)
        if f_res.get("detected"):
            part_masks = f_res.get("part_masks_full") or {}
            for pname, pm in part_masks.items():
                if pm is not None and pm.shape[:2] == (h, w):
                    pm_b = pm.astype(bool)
                    face_mask |= pm_b
                    if not pname.endswith("_skin") and not pname.endswith("_hair"):
                        protected_face_mask |= pm_b
            if not np.any(face_mask):
                for f in f_res.get("faces", []):
                    bx = f.get("bbox")
                    if bx and len(bx) == 4:
                        x0, y0, bw, bh = [int(v) for v in bx]
                        face_mask[max(0, y0) : min(h, y0 + bh), max(0, x0) : min(w, x0 + bw)] = True
            if np.any(face_mask):
                fg_mask |= face_mask
                backends.append("face_parsing")
    except Exception:
        pass

    if not backends:
        return neutral

    pri = np.where(fg_mask, fg_pri, bg_pri).astype(np.float32)
    if np.any(face_mask):
        pri = np.where(face_mask, face_pri, pri).astype(np.float32)

    return SemanticGuidance(
        priority_map=pri,
        fg_mask=fg_mask,
        face_mask=face_mask,
        protected_face_mask=protected_face_mask,
        backend="+".join(backends),
    )


def classify_point_semantic_tag(nx: float, ny: float, guidance: SemanticGuidance) -> str:
    """Return semantic tag ('semantic_face', 'semantic_fg', or 'semantic_bg') for normalized (nx, ny)."""
    if guidance.backend == "none":
        return "semantic_all"
    h, w = guidance.fg_mask.shape
    px = max(0, min(w - 1, int(round(nx * (w - 1)))))
    py = max(0, min(h - 1, int(round(ny * (h - 1)))))
    if guidance.face_mask[py, px]:
        return "semantic_face"
    if guidance.fg_mask[py, px]:
        return "semantic_fg"
    return "semantic_bg"
