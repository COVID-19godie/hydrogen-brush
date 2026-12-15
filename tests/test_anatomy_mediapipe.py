"""Unit tests for guides bridge and MediaPipe adapter."""
from __future__ import annotations

from anatomy.guides_bridge import report_to_guides
from anatomy.schemas import LandmarkReport


def test_report_to_guides_generates_normalized_primitives() -> None:
    report = LandmarkReport(
        source="mediapipe",
        image_width=1000,
        image_height=1000,
        faces=[
            {
                "index": 0,
                "bbox": {"x0": 0.3, "y0": 0.1, "x1": 0.7, "y1": 0.5},
                "anchors": {
                    "forehead": {"x": 0.5, "y": 0.12},
                    "nose_tip": {"x": 0.52, "y": 0.30},
                    "chin": {"x": 0.5, "y": 0.48},
                    "left_eye_outer": {"x": 0.40, "y": 0.25},
                    "right_eye_outer": {"x": 0.60, "y": 0.26},
                    "left_brow_outer": {"x": 0.39, "y": 0.21},
                    "right_brow_outer": {"x": 0.61, "y": 0.22},
                    "mouth_left": {"x": 0.44, "y": 0.39},
                    "mouth_right": {"x": 0.56, "y": 0.39},
                },
            }
        ],
        poses=[
            {
                "index": 0,
                "named": {
                    "left_shoulder": {"x": 0.30, "y": 0.60, "visibility": 0.9},
                    "right_shoulder": {"x": 0.70, "y": 0.62, "visibility": 0.9},
                    "left_hip": {"x": 0.36, "y": 0.92, "visibility": 0.8},
                    "right_hip": {"x": 0.64, "y": 0.92, "visibility": 0.8},
                },
            }
        ],
        hands=[
            {
                "index": 0,
                "landmarks": [{"x": 0.2 + i * 0.01, "y": 0.7 + i * 0.005} for i in range(21)],
            }
        ],
    )

    guides = report_to_guides(report)
    types = [g["type"] for g in guides]
    assert "ellipse" in types
    assert "line" in types
    assert "curve" in types
    # 1 ellipse + 1 face axis + 3 face lines + 4 pose links + 1 spine + 5 hand chains = 15
    assert len(guides) == 15
    for g in guides:
        for k in ("x", "y", "w", "h", "x0", "y0", "x1", "y1"):
            if k in g:
                assert 0.0 <= g[k] <= 1.0
