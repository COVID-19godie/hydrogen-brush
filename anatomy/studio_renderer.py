"""Multi-pass 3D Virtual Studio renderer orchestrator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw

from anatomy.adapters.anatomy_assets import ensure_character_anatomy_glb, ensure_open_anatomy_asset
from anatomy.adapters.blender_runner import run_blender_script
from anatomy.adapters.makehuman_mpfb import character_to_proportions
from anatomy.schemas import CameraSpec, CharacterSpec, PoseSpec

RENDER_SCRIPT = Path(__file__).resolve().parent.parent / "assets" / "anatomy" / "blender_scripts" / "render_studio.py"

ALL_PASSES: tuple[str, ...] = (
    "clay",
    "muscle",
    "skeleton_3d",
    "xray",
    "skeleton",
    "construction",
    "silhouette",
    "depth",
    "normal",
    "object_id",
)

LAYER_TO_PASSES: dict[str, tuple[str, ...]] = {
    "all": ALL_PASSES,
    "skin": ("clay", "construction", "silhouette", "depth", "normal", "object_id"),
    "muscle": ("muscle", "construction", "silhouette", "depth", "normal", "object_id"),
    "skeleton": ("skeleton_3d", "skeleton", "construction", "silhouette", "depth", "normal", "object_id"),
    "xray": ("xray", "construction", "silhouette", "depth", "normal", "object_id"),
}

SKELETON_EDGES: tuple[tuple[str, str], ...] = (
    ("pelvis", "spine_lower"),
    ("spine_lower", "spine_upper"),
    ("spine_upper", "neck"),
    ("neck", "head"),
    ("spine_upper", "clavicle_L"),
    ("clavicle_L", "upper_arm_L"),
    ("upper_arm_L", "forearm_L"),
    ("forearm_L", "hand_L"),
    ("spine_upper", "clavicle_R"),
    ("clavicle_R", "upper_arm_R"),
    ("upper_arm_R", "forearm_R"),
    ("forearm_R", "hand_R"),
    ("pelvis", "thigh_L"),
    ("thigh_L", "shin_L"),
    ("shin_L", "foot_L"),
    ("pelvis", "thigh_R"),
    ("thigh_R", "shin_R"),
    ("shin_R", "foot_R"),
)


def _draw_skeleton_overlay(out_dir: Path, landmarks: dict[str, Any], width: int, height: int) -> Path:
    clay_path = out_dir / "clay.png"
    if clay_path.exists():
        base = Image.open(clay_path).convert("RGBA")
        # Dim clay slightly so skeleton lines pop cleanly
        dim = Image.new("RGBA", base.size, (18, 20, 26, 110))
        canvas = Image.alpha_composite(base, dim)
    else:
        canvas = Image.new("RGBA", (width, height), (18, 20, 26, 255))

    draw = ImageDraw.Draw(canvas)
    poses = landmarks.get("poses") or []
    if poses:
        bones = poses[0].get("bones") or {}
        lw = max(2, int(round(min(width, height) * 0.0035)))
        r = max(4, int(round(min(width, height) * 0.006)))

        for bname, binfo in bones.items():
            h_pt = binfo["head"]
            t_pt = binfo["tail"]
            col = (90, 230, 150, 240)
            if bname.endswith("_L"):
                col = (90, 200, 255, 240)
            elif bname.endswith("_R"):
                col = (255, 180, 90, 240)
            elif bname in ("head", "neck"):
                col = (255, 120, 140, 240)
            draw.line([(h_pt["px"], h_pt["py"]), (t_pt["px"], t_pt["py"])], fill=col, width=lw)
            draw.ellipse((h_pt["px"] - r, h_pt["py"] - r, h_pt["px"] + r, h_pt["py"] + r), fill=(255, 255, 255, 245), outline=col, width=2)

    out_path = out_dir / "skeleton.png"
    canvas.save(out_path, format="PNG")
    return out_path


def _draw_construction_overlay(out_dir: Path, landmarks: dict[str, Any], width: int, height: int) -> Path:
    clay_path = out_dir / "clay.png"
    if clay_path.exists():
        base = Image.open(clay_path).convert("RGBA")
        dim = Image.new("RGBA", base.size, (245, 242, 236, 150))
        canvas = Image.alpha_composite(base, dim)
    else:
        canvas = Image.new("RGBA", (width, height), (245, 242, 236, 255))

    draw = ImageDraw.Draw(canvas)
    lw = max(2, int(round(min(width, height) * 0.0028)))

    faces = landmarks.get("faces") or []
    if faces:
        anchors = faces[0].get("anchors") or {}
        bbox = faces[0].get("bbox") or {}
        if bbox:
            x0, y0 = bbox["x0"] * width, bbox["y0"] * height
            x1, y1 = bbox["x1"] * width, bbox["y1"] * height
            pad_x = (x1 - x0) * 0.18
            pad_y = (y1 - y0) * 0.12
            draw.ellipse((x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y), outline=(40, 130, 210, 235), width=lw)
        if "forehead" in anchors and "nose_tip" in anchors and "chin" in anchors:
            pts = [
                (anchors["forehead"]["px"], anchors["forehead"]["py"]),
                (anchors["nose_tip"]["px"], anchors["nose_tip"]["py"]),
                (anchors["chin"]["px"], anchors["chin"]["py"]),
            ]
            draw.line(pts, fill=(220, 90, 40, 245), width=lw + 1)
        for a, b, col in [
            ("left_eye_outer", "right_eye_outer", (30, 175, 130, 235)),
            ("left_brow_outer", "right_brow_outer", (40, 130, 210, 220)),
            ("mouth_left", "mouth_right", (200, 70, 90, 220)),
        ]:
            if a in anchors and b in anchors:
                draw.line([(anchors[a]["px"], anchors[a]["py"]), (anchors[b]["px"], anchors[b]["py"])], fill=col, width=lw)

    poses = landmarks.get("poses") or []
    if poses:
        named = poses[0].get("named") or {}
        ls, rs = named.get("left_shoulder"), named.get("right_shoulder")
        lh, rh = named.get("left_hip"), named.get("right_hip")
        if ls and rs and lh and rh:
            poly = [
                (ls["px"], ls["py"]),
                (rs["px"], rs["py"]),
                (rh["px"], rh["py"]),
                (lh["px"], lh["py"]),
                (ls["px"], ls["py"]),
            ]
            draw.line(poly, fill=(60, 150, 80, 230), width=lw)
            smid = ((ls["px"] + rs["px"]) * 0.5, (ls["py"] + rs["py"]) * 0.5)
            hmid = ((lh["px"] + rh["px"]) * 0.5, (lh["py"] + rh["py"]) * 0.5)
            draw.line([smid, hmid], fill=(220, 140, 30, 235), width=lw)

    out_path = out_dir / "construction.png"
    canvas.save(out_path, format="PNG")
    return out_path


def render_studio_passes(
    out_dir: Path,
    character: CharacterSpec,
    pose: PoseSpec,
    camera: CameraSpec,
    *,
    passes: Iterable[str] = ALL_PASSES,
    layer: str = "all",
    use_3layer_assets: bool = True,
    backend: str = "local",
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Render requested 3D studio passes into out_dir and return output manifest."""
    req_passes = [p.strip().lower() for p in passes if p.strip()]
    if "all" in req_passes:
        req_passes = list(LAYER_TO_PASSES.get(layer.lower(), ALL_PASSES))

    blender_passes = [
        p for p in req_passes if p in ("clay", "muscle", "skeleton_3d", "xray", "silhouette", "depth", "normal", "object_id")
    ]
    # Ensure clay exists if skeleton or construction is requested for clean visual context
    if ("skeleton" in req_passes or "construction" in req_passes) and "clay" not in blender_passes:
        blender_passes.append("clay")

    glb_path: str | None = None
    catalog_path: str | None = None
    if use_3layer_assets:
        glb_path = str(ensure_character_anatomy_glb(character.sex))
        catalog_path = str(ensure_open_anatomy_asset("catalog"))

    props = character_to_proportions(character)
    cfg = {
        "out_dir": str(out_dir.resolve()),
        "passes": blender_passes,
        "proportions": props,
        "pose": pose.to_dict(),
        "camera": camera.to_dict(),
        "sex": character.sex,
        "glb_path": glb_path,
        "catalog_path": catalog_path,
    }

    res = run_blender_script(RENDER_SCRIPT, args=cfg, backend=backend, timeout=timeout)
    if not res.ok or not res.payload or not res.payload.get("ok"):
        raise RuntimeError(
            f"Blender studio render failed (rc={res.returncode}):\n{res.stderr or res.stdout[-1200:]}"
        )

    files = dict(res.payload.get("files") or {})
    lm_path = Path(files["landmarks"])
    landmarks = json.loads(lm_path.read_text(encoding="utf-8"))

    if "skeleton" in req_passes:
        files["skeleton"] = str(_draw_skeleton_overlay(out_dir, landmarks, camera.width, camera.height))
    if "construction" in req_passes:
        files["construction"] = str(_draw_construction_overlay(out_dir, landmarks, camera.width, camera.height))

    return {
        "ok": True,
        "blender_bin": res.blender_bin,
        "backend": backend,
        "passes_rendered": sorted(files.keys()),
        "files": files,
    }
