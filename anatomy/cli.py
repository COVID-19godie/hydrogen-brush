"""CLI entrypoint for Hydrogen Brush Anatomy Studio (`brush_cli.py anatomy ...` / `pose ...`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from anatomy.adapters.makehuman_mpfb import probe_mpfb2
from anatomy.adapters.mediapipe_adapter import detect_landmarks
from anatomy.guides_bridge import push_guides_to_session, report_to_guides
from anatomy.pose_library import adjust_pose, pose_spec_from_preset, search_poses
from anatomy.schemas import CameraSpec, CharacterSpec, FaceSpec
from anatomy.session_store import (
    anatomy_dir,
    load_camera,
    load_character,
    load_pose,
    passes_dir,
    read_json,
    resolve_session_name,
    resolve_sessions_root,
    save_camera,
    save_character,
    save_pose,
    write_json,
)
from anatomy.studio_renderer import ALL_PASSES, render_studio_passes

ROOT_DIR = Path(__file__).resolve().parent.parent


def _print_json(data: dict[str, Any]) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _resolve_adir(args: argparse.Namespace) -> tuple[Path, str, Path]:
    sroot = resolve_sessions_root(ROOT_DIR)
    sname = resolve_session_name(sroot, args.ai, getattr(args, "session", None))
    return sroot, sname, anatomy_dir(sroot, args.ai, sname)


def _cmd_detect(args: argparse.Namespace) -> None:
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    report = detect_landmarks(
        image_path=args.image,
        tasks=tasks,
        min_face_conf=args.min_conf,
        min_pose_conf=args.min_conf,
        min_hand_conf=args.min_conf,
        include_all_points=not args.compact,
    )
    payload = report.to_dict()

    saved_to: str | None = None
    if args.out:
        out_path = Path(args.out).resolve()
        write_json(out_path, payload)
        saved_to = str(out_path)
    elif args.session or args.save_to_session:
        _, _, adir = _resolve_adir(args)
        target = adir / "landmarks_detect.json"
        write_json(target, payload)
        saved_to = str(target)

    summary = {
        "ok": True,
        "source": report.source,
        "image_size": [report.image_width, report.image_height],
        "faces_detected": len(report.faces),
        "poses_detected": len(report.poses),
        "hands_detected": len(report.hands),
        "head_poses": [f.get("head_pose") for f in report.faces],
        "warnings": report.warnings,
        "saved_to": saved_to,
    }
    if args.full_output:
        summary["report"] = payload
    _print_json(summary)


def _cmd_sync_guides(args: argparse.Namespace) -> None:
    sroot, sname, adir = _resolve_adir(args)

    if args.source == "detect":
        src_path = adir / "landmarks_detect.json"
    elif args.source == "render":
        src_path = adir / "passes" / "landmarks.json"
    else:
        src_path = Path(args.source).resolve()

    data = read_json(src_path)
    if not data:
        raise FileNotFoundError(f"Landmark report not found at {src_path}. Run `anatomy detect` or `anatomy render` first.")

    include = [x.strip() for x in args.include.split(",") if x.strip()]
    guides = report_to_guides(data, include=include)
    guides_path = adir / "guides.json"
    write_json(guides_path, {"guides": guides, "source": str(src_path)})

    if args.dry_run:
        _print_json({"ok": True, "dry_run": True, "guides_count": len(guides), "saved_to": str(guides_path)})
        return

    res = push_guides_to_session(
        ROOT_DIR,
        sroot,
        args.ai,
        sname,
        guides,
        note=args.note or f"Anatomy Studio ({args.source}) 结构辅助线",
    )
    _print_json({"ok": True, "session": sname, "guides_count": len(guides), "saved_to": str(guides_path), "daemon": res})


def _cmd_init_character(args: argparse.Namespace) -> None:
    _, sname, adir = _resolve_adir(args)
    if args.spec:
        spec_arg = Path(args.spec)
        if spec_arg.exists():
            raw = json.loads(spec_arg.read_text(encoding="utf-8"))
        else:
            raw = json.loads(args.spec)
        spec = CharacterSpec.from_dict(raw)
    else:
        spec = CharacterSpec(
            sex=args.sex,
            age=args.age,
            height_cm=args.height_cm,
            build=args.build,
            shoulders=args.shoulders,
            head_scale=args.head_scale,
            face=FaceSpec(jaw=args.jaw, nose=args.nose, brow_ridge=args.brow_ridge),
        )
    out = save_character(adir, spec)
    _print_json({"ok": True, "session": sname, "character": spec.to_dict(), "saved_to": str(out)})


def _cmd_camera(args: argparse.Namespace) -> None:
    _, sname, adir = _resolve_adir(args)
    cam = load_camera(adir)
    if args.focal_mm is not None:
        cam.focal_mm = args.focal_mm
    if args.distance_m is not None:
        cam.distance_m = args.distance_m
    if args.target_z_m is not None:
        cam.target_z_m = args.target_z_m
    if args.azimuth is not None:
        cam.azimuth_deg = args.azimuth
    if args.elevation is not None:
        cam.elevation_deg = args.elevation
    if args.light is not None:
        cam.light_preset = args.light
    if args.width is not None:
        cam.width = args.width
    if args.height is not None:
        cam.height = args.height
    out = save_camera(adir, cam)
    _print_json({"ok": True, "session": sname, "camera": cam.to_dict(), "saved_to": str(out)})


def _cmd_render(args: argparse.Namespace) -> None:
    sroot, sname, adir = _resolve_adir(args)
    pdir = passes_dir(sroot, args.ai, sname)
    character = load_character(adir)
    pose = load_pose(adir)
    camera = load_camera(adir)
    passes = [p.strip() for p in args.passes.split(",") if p.strip()]
    manifest = render_studio_passes(
        pdir,
        character,
        pose,
        camera,
        passes=passes,
        layer=args.layer,
        use_3layer_assets=not args.procedural_only,
        backend=args.backend,
    )
    manifest["session"] = sname
    _print_json(manifest)


def _cmd_probe(args: argparse.Namespace) -> None:
    _print_json({"ok": True, "mpfb2": probe_mpfb2(backend=args.backend)})


def _cmd_pose_search(args: argparse.Namespace) -> None:
    matches = search_poses(query=args.query or "", category=args.category)
    _print_json(
        {
            "ok": True,
            "count": len(matches),
            "poses": [
                {
                    "pose_id": m["pose_id"],
                    "title": m["title"],
                    "category": m["category"],
                    "tags": m.get("tags", []),
                    "camera_hint": m.get("camera_hint", {}),
                }
                for m in matches
            ],
        }
    )


def _cmd_pose_load(args: argparse.Namespace) -> None:
    _, sname, adir = _resolve_adir(args)
    pose_spec, cam_hint = pose_spec_from_preset(args.pose_id)
    out = save_pose(adir, pose_spec)
    cam_updated = None
    if args.apply_camera_hint and cam_hint:
        cam = load_camera(adir)
        for k in ("focal_mm", "distance_m", "target_z_m"):
            if k in cam_hint:
                setattr(cam, k, float(cam_hint[k]))
        cam_updated = str(save_camera(adir, cam))
    _print_json(
        {
            "ok": True,
            "session": sname,
            "pose": pose_spec.to_dict(),
            "saved_to": str(out),
            "camera_updated": cam_updated,
        }
    )


def _cmd_pose_adjust(args: argparse.Namespace) -> None:
    _, sname, adir = _resolve_adir(args)
    pose_spec = load_pose(adir)
    adjust_pose(
        pose_spec,
        head_yaw=args.head_yaw,
        head_pitch=args.head_pitch,
        head_roll=args.head_roll,
        torso_yaw=args.torso_yaw,
        torso_pitch=args.torso_pitch,
        torso_roll=args.torso_roll,
        left_shoulder_pitch=args.left_shoulder_pitch,
        right_shoulder_pitch=args.right_shoulder_pitch,
    )
    out = save_pose(adir, pose_spec)
    _print_json({"ok": True, "session": sname, "pose": pose_spec.to_dict(), "saved_to": str(out)})


def build_anatomy_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="brush_cli.py", description="Hydrogen Brush Anatomy Studio")
    sub = parser.add_subparsers(dest="top_cmd", required=True)

    # `brush_cli.py anatomy ...`
    p_anat = sub.add_parser("anatomy", help="Anatomy detection, 3D mannequin studio & guides")
    anat_sub = p_anat.add_subparsers(dest="anat_cmd", required=True)

    p_det = anat_sub.add_parser("detect", help="Detect Face(478)/Pose(33)/Hand(21x2) landmarks via MediaPipe")
    p_det.add_argument("--image", required=True, help="Path to reference or canvas image")
    p_det.add_argument("--tasks", default="face,pose,hand", help="Comma-separated tasks: face,pose,hand")
    p_det.add_argument("--min-conf", type=float, default=0.45, help="Minimum detection/presence confidence")
    p_det.add_argument("--ai", default="chatgpt", help="AI name for session storage")
    p_det.add_argument("--session", default=None, help="Session name to store landmarks_detect.json")
    p_det.add_argument("--save-to-session", action="store_true", help="Save into active session anatomy directory")
    p_det.add_argument("--out", default=None, help="Optional explicit JSON output path")
    p_det.add_argument("--compact", action="store_true", help="Omit full raw landmark arrays (keep anchors & summary)")
    p_det.add_argument("--full-output", action="store_true", help="Print full report JSON to stdout")
    p_det.set_defaults(func=_cmd_detect)

    p_sync = anat_sub.add_parser("sync-guides", help="Convert detected or projected landmarks into session guides")
    p_sync.add_argument("--ai", required=True, help="AI name")
    p_sync.add_argument("--session", default=None, help="Session name (defaults to .current_session)")
    p_sync.add_argument("--source", default="detect", help="'detect', 'render', or explicit JSON path")
    p_sync.add_argument("--include", default="face,pose,hands", help="Comma-separated parts: face,pose,hands")
    p_sync.add_argument("--note", default="", help="Construction frame note")
    p_sync.add_argument("--dry-run", action="store_true", help="Write anatomy/guides.json without pushing to daemon")
    p_sync.set_defaults(func=_cmd_sync_guides)

    p_char = anat_sub.add_parser("init-character", help="Configure parametric character spec for 3D studio")
    p_char.add_argument("--ai", required=True, help="AI name")
    p_char.add_argument("--session", default=None, help="Session name")
    p_char.add_argument("--spec", default=None, help="JSON string or path to character.json")
    p_char.add_argument("--sex", default="neutral", choices=["male", "female", "neutral"])
    p_char.add_argument("--age", type=int, default=30)
    p_char.add_argument("--height-cm", type=float, default=175.0)
    p_char.add_argument("--build", default="medium", choices=["slim", "medium", "athletic", "heavy"])
    p_char.add_argument("--shoulders", default="medium", choices=["narrow", "medium", "broad"])
    p_char.add_argument("--head-scale", type=float, default=1.0)
    p_char.add_argument("--jaw", default="medium", choices=["square", "oval", "tapered", "medium"])
    p_char.add_argument("--nose", default="straight", choices=["straight", "aquiline", "button", "broad"])
    p_char.add_argument("--brow-ridge", default="medium", choices=["subtle", "medium", "prominent"])
    p_char.set_defaults(func=_cmd_init_character)

    p_cam = anat_sub.add_parser("camera", help="Configure virtual studio camera & key light")
    p_cam.add_argument("--ai", required=True, help="AI name")
    p_cam.add_argument("--session", default=None, help="Session name")
    p_cam.add_argument("--focal-mm", type=float, default=None)
    p_cam.add_argument("--distance-m", type=float, default=None)
    p_cam.add_argument("--target-z-m", type=float, default=None)
    p_cam.add_argument("--azimuth", type=float, default=None)
    p_cam.add_argument("--elevation", type=float, default=None)
    p_cam.add_argument("--light", default=None, choices=["upper_left", "upper_right", "front", "rim", "dramatic"])
    p_cam.add_argument("--width", type=int, default=None)
    p_cam.add_argument("--height", type=int, default=None)
    p_cam.set_defaults(func=_cmd_camera)

    p_ren = anat_sub.add_parser("render", help="Render multi-pass 3D structural references via headless Blender")
    p_ren.add_argument("--ai", required=True, help="AI name")
    p_ren.add_argument("--session", default=None, help="Session name")
    p_ren.add_argument("--layer", default="all", choices=["all", "skin", "muscle", "skeleton", "xray"], help="Anatomical layer preset")
    p_ren.add_argument("--passes", default="all", help=f"Comma-separated passes or 'all' ({','.join(ALL_PASSES)})")
    p_ren.add_argument("--procedural-only", action="store_true", help="Use lightweight procedural mannequin instead of 3-layer Z-Anatomy GLB")
    p_ren.add_argument("--backend", default="local", choices=["local", "win", "macmini"])
    p_ren.set_defaults(func=_cmd_render)

    p_prb = anat_sub.add_parser("probe", help="Probe Blender version and MPFB2 availability")
    p_prb.add_argument("--backend", default="local", choices=["local", "win", "macmini"])
    p_prb.set_defaults(func=_cmd_probe)

    # `brush_cli.py pose ...`
    p_pose = sub.add_parser("pose", help="Search, load, and adjust 3D pose presets")
    pose_sub = p_pose.add_subparsers(dest="pose_cmd", required=True)

    p_ps = pose_sub.add_parser("search", help="Search CC0 pose library by keyword/category")
    p_ps.add_argument("query", nargs="?", default="", help="Keyword (Chinese or English)")
    p_ps.add_argument("--category", default=None, help="Optional category filter")
    p_ps.set_defaults(func=_cmd_pose_search)

    p_pl = pose_sub.add_parser("load", help="Load a pose preset into session anatomy/pose.json")
    p_pl.add_argument("pose_id", help="Pose preset ID")
    p_pl.add_argument("--ai", required=True, help="AI name")
    p_pl.add_argument("--session", default=None, help="Session name")
    p_pl.add_argument("--apply-camera-hint", action="store_true", help="Also apply preset's recommended camera framing")
    p_pl.set_defaults(func=_cmd_pose_load)

    p_pa = pose_sub.add_parser("adjust", help="Adjust head/torso/shoulder joint angles (degrees)")
    p_pa.add_argument("--ai", required=True, help="AI name")
    p_pa.add_argument("--session", default=None, help="Session name")
    p_pa.add_argument("--head-yaw", type=float, default=None)
    p_pa.add_argument("--head-pitch", type=float, default=None)
    p_pa.add_argument("--head-roll", type=float, default=None)
    p_pa.add_argument("--torso-yaw", type=float, default=None)
    p_pa.add_argument("--torso-pitch", type=float, default=None)
    p_pa.add_argument("--torso-roll", type=float, default=None)
    p_pa.add_argument("--left-shoulder-pitch", type=float, default=None)
    p_pa.add_argument("--right-shoulder-pitch", type=float, default=None)
    p_pa.set_defaults(func=_cmd_pose_adjust)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_anatomy_parser()
    args = parser.parse_args(argv)
    args.func(args)
