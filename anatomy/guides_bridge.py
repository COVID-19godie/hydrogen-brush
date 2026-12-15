"""Bridge between Anatomy Studio LandmarkReport and Hydrogen Brush session guides."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

from anatomy.schemas import LandmarkReport
from engine.cli_dispatch import ensure_daemon, http_json

HAND_CHAINS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),      # thumb
    (0, 5, 6, 7, 8),      # index
    (0, 9, 10, 11, 12),   # middle
    (0, 13, 14, 15, 16),  # ring
    (0, 17, 18, 19, 20),  # pinky
)

POSE_LINKS: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _line(p0: dict[str, Any], p1: dict[str, Any], color: list[int]) -> dict[str, Any]:
    return {
        "type": "line",
        "x0": round(_clamp01(p0["x"]), 5),
        "y0": round(_clamp01(p0["y"]), 5),
        "x1": round(_clamp01(p1["x"]), 5),
        "y1": round(_clamp01(p1["y"]), 5),
        "color": color,
    }


def report_to_guides(
    report: LandmarkReport | dict[str, Any],
    include: Iterable[str] = ("face", "pose", "hands"),
) -> list[dict[str, Any]]:
    """Convert facial/body/hand landmarks into Hydrogen Brush construction guide primitives."""
    data = report.to_dict() if isinstance(report, LandmarkReport) else report
    inc = set(include)
    guides: list[dict[str, Any]] = []

    if "face" in inc:
        for face in data.get("faces", []):
            anchors = face.get("anchors") or {}
            bbox = face.get("bbox")
            if bbox:
                cx = 0.5 * (bbox["x0"] + bbox["x1"])
                cy = 0.5 * (bbox["y0"] + bbox["y1"])
                bw = max(0.02, bbox["x1"] - bbox["x0"])
                bh = max(0.02, bbox["y1"] - bbox["y0"])
                guides.append(
                    {
                        "type": "ellipse",
                        "x": round(_clamp01(cx), 5),
                        "y": round(_clamp01(cy), 5),
                        "w": round(_clamp01(bw), 5),
                        "h": round(_clamp01(bh), 5),
                        "color": [70, 190, 245],
                    }
                )
            # Center axis (forehead -> nose_tip -> chin)
            if "forehead" in anchors and "chin" in anchors:
                pts = [anchors["forehead"]]
                if "nose_tip" in anchors:
                    pts.append(anchors["nose_tip"])
                pts.append(anchors["chin"])
                guides.append(
                    {
                        "type": "curve",
                        "points": [[round(_clamp01(p["x"]), 5), round(_clamp01(p["y"]), 5)] for p in pts],
                        "color": [255, 190, 60],
                    }
                )
            # Eye line & brow line & mouth line
            if "left_eye_outer" in anchors and "right_eye_outer" in anchors:
                guides.append(_line(anchors["left_eye_outer"], anchors["right_eye_outer"], [70, 220, 180]))
            if "left_brow_outer" in anchors and "right_brow_outer" in anchors:
                guides.append(_line(anchors["left_brow_outer"], anchors["right_brow_outer"], [120, 210, 255]))
            if "mouth_left" in anchors and "mouth_right" in anchors:
                guides.append(_line(anchors["mouth_left"], anchors["mouth_right"], [255, 140, 140]))

    if "pose" in inc:
        for pose in data.get("poses", []):
            named = pose.get("named") or {}
            for a, b in POSE_LINKS:
                pa, pb = named.get(a), named.get(b)
                if not (pa and pb):
                    continue
                if min(pa.get("visibility", 1.0), pb.get("visibility", 1.0)) < 0.35:
                    continue
                guides.append(_line(pa, pb, [110, 235, 130]))
            # Spine center axis
            ls, rs = named.get("left_shoulder"), named.get("right_shoulder")
            lh, rh = named.get("left_hip"), named.get("right_hip")
            if ls and rs and lh and rh:
                smid = {"x": 0.5 * (ls["x"] + rs["x"]), "y": 0.5 * (ls["y"] + rs["y"])}
                hmid = {"x": 0.5 * (lh["x"] + rh["x"]), "y": 0.5 * (lh["y"] + rh["y"])}
                guides.append(_line(smid, hmid, [255, 190, 60]))

    if "hands" in inc:
        for hand in data.get("hands", []):
            lms = hand.get("landmarks") or []
            if len(lms) < 21:
                continue
            for chain in HAND_CHAINS:
                pts = [[round(_clamp01(lms[idx]["x"]), 5), round(_clamp01(lms[idx]["y"]), 5)] for idx in chain]
                guides.append({"type": "curve", "points": pts, "color": [230, 150, 255]})

    return guides


def push_guides_to_session(
    root_dir: Path,
    sessions_root: Path,
    ai: str,
    session: str,
    guides: list[dict[str, Any]],
    note: str = "Anatomy Studio 同步结构辅助线",
) -> dict[str, Any]:
    """Push guides to the running Hydrogen Brush daemon for the target session."""
    host = os.environ.get("BRUSH_DAEMON_HOST", "127.0.0.1")
    port = int(os.environ.get("BRUSH_DAEMON_PORT", "18923"))
    base_url = f"http://{host}:{port}"
    daemon_log = sessions_root / ".daemon.log"

    ensure_daemon(root_dir, sessions_root, daemon_log, host, port, base_url)

    # Ensure session is loaded in daemon (if existing on disk, /sessions/{sid}/load or init)
    try:
        return http_json(base_url, "POST", f"/sessions/{session}/guides", {"guides": guides, "note": note})
    except SystemExit:
        # Try loading existing session from disk first
        session_dir = sessions_root / ai / session
        if session_dir.exists():
            http_json(base_url, "POST", "/sessions/load", {"ai": ai, "session_id": session})
            return http_json(base_url, "POST", f"/sessions/{session}/guides", {"guides": guides, "note": note})
        raise
