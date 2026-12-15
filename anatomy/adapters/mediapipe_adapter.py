"""MediaPipe Tasks adapter for Face (478), Pose (33), and Hand (21x2) detection."""
from __future__ import annotations

import math
import urllib.request
from pathlib import Path
from typing import Any, Iterable

import mediapipe as mp
from PIL import Image

from anatomy.schemas import LandmarkReport

MODEL_URLS: dict[str, tuple[str, str]] = {
    "face": (
        "face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    ),
    "pose": (
        "pose_landmarker_full.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    ),
    "hand": (
        "hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    ),
}

POSE_LANDMARK_NAMES: dict[int, str] = {
    0: "nose",
    1: "left_eye_inner",
    2: "left_eye",
    3: "left_eye_outer",
    4: "right_eye_inner",
    5: "right_eye",
    6: "right_eye_outer",
    7: "left_ear",
    8: "right_ear",
    9: "mouth_left",
    10: "mouth_right",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    17: "left_pinky",
    18: "right_pinky",
    19: "left_index",
    20: "right_index",
    21: "left_thumb",
    22: "right_thumb",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}

FACE_ANCHOR_INDICES: dict[str, int] = {
    "forehead": 10,
    "glabella": 168,
    "nose_tip": 1,
    "nose_bridge": 6,
    "chin": 152,
    "left_cheek": 234,
    "right_cheek": 454,
    "left_eye_outer": 33,
    "left_eye_inner": 133,
    "right_eye_inner": 362,
    "right_eye_outer": 263,
    "left_brow_outer": 46,
    "left_brow_inner": 55,
    "right_brow_inner": 285,
    "right_brow_outer": 276,
    "mouth_left": 61,
    "mouth_right": 291,
    "upper_lip": 13,
    "lower_lip": 14,
}


def default_weights_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "weights" / "anatomy"


def ensure_model(task: str, weights_dir: Path | None = None) -> Path:
    """Ensure the requested MediaPipe .task model exists locally, downloading if needed."""
    if task not in MODEL_URLS:
        raise ValueError(f"Unknown MediaPipe task '{task}', expected one of {list(MODEL_URLS)}")
    wdir = (weights_dir or default_weights_dir()).resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    filename, url = MODEL_URLS[task]
    target = wdir / filename
    if target.exists() and target.stat().st_size > 0:
        return target
    tmp = target.with_suffix(".task.part")
    urllib.request.urlretrieve(url, str(tmp))
    tmp.replace(target)
    return target


def ensure_models(tasks: Iterable[str] = ("face", "pose", "hand"), weights_dir: Path | None = None) -> dict[str, Path]:
    return {t: ensure_model(t, weights_dir=weights_dir) for t in tasks}


def _pt_dict(lm: Any, width: int, height: int, idx: int | None = None, name: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "x": round(float(lm.x), 6),
        "y": round(float(lm.y), 6),
        "z": round(float(getattr(lm, "z", 0.0)), 6),
        "px": round(float(lm.x) * width, 2),
        "py": round(float(lm.y) * height, 2),
    }
    if idx is not None:
        out["index"] = idx
    if name is not None:
        out["name"] = name
    vis = getattr(lm, "visibility", None)
    pres = getattr(lm, "presence", None)
    if vis is not None:
        out["visibility"] = round(float(vis), 4)
    if pres is not None:
        out["presence"] = round(float(pres), 4)
    return out


def _euler_from_matrix(mat: Any) -> dict[str, float]:
    """Extract approximate yaw/pitch/roll (degrees) from a 4x4 transformation matrix."""
    r00, r01, r02 = float(mat[0][0]), float(mat[0][1]), float(mat[0][2])
    r10, r11, r12 = float(mat[1][0]), float(mat[1][1]), float(mat[1][2])
    r20, r21, r22 = float(mat[2][0]), float(mat[2][1]), float(mat[2][2])
    sy = math.sqrt(r00 * r00 + r10 * r10)
    if sy > 1e-6:
        pitch = math.atan2(-r20, sy)
        yaw = math.atan2(r10, r00)
        roll = math.atan2(r21, r22)
    else:
        pitch = math.atan2(-r20, sy)
        yaw = math.atan2(-r12, r11)
        roll = 0.0
    # Convert from rotation matrix convention to intuitive head yaw/pitch/roll
    # Note: MediaPipe facial matrix axes are camera-space; also provide geometric fallback.
    return {
        "pitch_deg": round(math.degrees(pitch), 2),
        "yaw_deg": round(math.degrees(math.atan2(r02, r22)), 2),
        "roll_deg": round(math.degrees(math.atan2(r10, r00)), 2),
    }


def _estimate_head_pose_geometric(anchors: dict[str, dict[str, Any]]) -> dict[str, float]:
    le = anchors.get("left_eye_outer")
    re = anchors.get("right_eye_outer")
    nose = anchors.get("nose_tip")
    forehead = anchors.get("forehead")
    chin = anchors.get("chin")
    if not (le and re and nose and forehead and chin):
        return {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
    eye_mid_x = 0.5 * (le["x"] + re["x"])
    eye_mid_y = 0.5 * (le["y"] + re["y"])
    eye_span = max(1e-4, math.hypot(re["x"] - le["x"], re["y"] - le["y"]))
    roll_deg = math.degrees(math.atan2(re["y"] - le["y"], re["x"] - le["x"]))
    yaw_deg = max(-75.0, min(75.0, ((nose["x"] - eye_mid_x) / eye_span) * 90.0))
    face_h = max(1e-4, chin["y"] - forehead["y"])
    pitch_ratio = (nose["y"] - eye_mid_y) / face_h
    pitch_deg = max(-60.0, min(60.0, (pitch_ratio - 0.22) * 140.0))
    return {
        "yaw_deg": round(yaw_deg, 2),
        "pitch_deg": round(pitch_deg, 2),
        "roll_deg": round(roll_deg, 2),
    }


def detect_landmarks(
    image_path: str | Path,
    tasks: Iterable[str] = ("face", "pose", "hand"),
    weights_dir: Path | None = None,
    min_face_conf: float = 0.45,
    min_pose_conf: float = 0.45,
    min_hand_conf: float = 0.45,
    num_faces: int = 2,
    num_poses: int = 2,
    num_hands: int = 4,
    include_all_points: bool = True,
) -> LandmarkReport:
    """Run MediaPipe Face, Pose, and Hand landmarkers on an image."""
    img_path = Path(image_path).resolve()
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        width, height = rgb.size
    mp_image = mp.Image.create_from_file(str(img_path))

    task_list = [t for t in tasks if t in MODEL_URLS]
    model_paths = ensure_models(task_list, weights_dir=weights_dir)
    vision = mp.tasks.vision

    faces_out: list[dict[str, Any]] = []
    poses_out: list[dict[str, Any]] = []
    hands_out: list[dict[str, Any]] = []
    warnings: list[str] = []

    if "face" in task_list:
        opts = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_paths["face"])),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=min_face_conf,
            min_face_presence_confidence=min_face_conf,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        with vision.FaceLandmarker.create_from_options(opts) as landmarker:
            res = landmarker.detect(mp_image)
        if not res.face_landmarks:
            warnings.append("MediaPipe FaceLandmarker detected 0 faces (stylized/profile portraits may require manual guides or 3D studio).")
        for i, lms in enumerate(res.face_landmarks):
            anchors = {
                name: _pt_dict(lms[idx], width, height, idx=idx, name=name)
                for name, idx in FACE_ANCHOR_INDICES.items()
                if idx < len(lms)
            }
            head_pose = _estimate_head_pose_geometric(anchors)
            if res.facial_transformation_matrixes and i < len(res.facial_transformation_matrixes):
                head_pose["matrix_euler"] = _euler_from_matrix(res.facial_transformation_matrixes[i])
            blendshapes: dict[str, float] = {}
            if res.face_blendshapes and i < len(res.face_blendshapes):
                blendshapes = {
                    b.category_name: round(float(b.score), 4)
                    for b in res.face_blendshapes[i]
                    if float(b.score) >= 0.05
                }
            xs = [float(p.x) for p in lms]
            ys = [float(p.y) for p in lms]
            face_entry: dict[str, Any] = {
                "index": i,
                "landmark_count": len(lms),
                "bbox": {
                    "x0": round(min(xs), 6),
                    "y0": round(min(ys), 6),
                    "x1": round(max(xs), 6),
                    "y1": round(max(ys), 6),
                },
                "head_pose": head_pose,
                "anchors": anchors,
                "blendshapes": blendshapes,
            }
            if include_all_points:
                face_entry["landmarks"] = [_pt_dict(p, width, height, idx=k) for k, p in enumerate(lms)]
            faces_out.append(face_entry)

    if "pose" in task_list:
        opts = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_paths["pose"])),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=num_poses,
            min_pose_detection_confidence=min_pose_conf,
            min_pose_presence_confidence=min_pose_conf,
        )
        with vision.PoseLandmarker.create_from_options(opts) as landmarker:
            res = landmarker.detect(mp_image)
        if not res.pose_landmarks:
            warnings.append("MediaPipe PoseLandmarker detected 0 bodies (close-up crops often lack full torso landmarks).")
        for i, lms in enumerate(res.pose_landmarks):
            named = {
                POSE_LANDMARK_NAMES[k]: _pt_dict(lms[k], width, height, idx=k, name=POSE_LANDMARK_NAMES[k])
                for k in range(len(lms))
                if k in POSE_LANDMARK_NAMES
            }
            vis_vals = [float(getattr(p, "visibility", 0.0)) for p in lms]
            mean_vis = round(sum(vis_vals) / max(1, len(vis_vals)), 4)
            if mean_vis < 0.5:
                warnings.append(f"Pose #{i} has low mean visibility ({mean_vis}); verify shoulder/hip alignment visually.")
            poses_out.append(
                {
                    "index": i,
                    "landmark_count": len(lms),
                    "mean_visibility": mean_vis,
                    "named": named,
                    "landmarks": [_pt_dict(p, width, height, idx=k, name=POSE_LANDMARK_NAMES.get(k)) for k, p in enumerate(lms)]
                    if include_all_points
                    else [],
                }
            )

    if "hand" in task_list:
        opts = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_paths["hand"])),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_conf,
            min_hand_presence_confidence=min_hand_conf,
        )
        with vision.HandLandmarker.create_from_options(opts) as landmarker:
            res = landmarker.detect(mp_image)
        for i, lms in enumerate(res.hand_landmarks):
            side = "unknown"
            score = 0.0
            if res.handedness and i < len(res.handedness) and res.handedness[i]:
                side = res.handedness[i][0].category_name.lower()
                score = round(float(res.handedness[i][0].score), 4)
            hands_out.append(
                {
                    "index": i,
                    "handedness": side,
                    "confidence": score,
                    "landmark_count": len(lms),
                    "landmarks": [_pt_dict(p, width, height, idx=k) for k, p in enumerate(lms)],
                }
            )

    return LandmarkReport(
        source="mediapipe",
        image_width=width,
        image_height=height,
        faces=faces_out,
        poses=poses_out,
        hands=hands_out,
        warnings=warnings,
    )
