"""Blender 5.3.0 headless script: builds parametric mannequin, applies pose/camera, renders passes & projects 3D landmarks."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _deg_euler(xyz_deg: list[float] | tuple[float, float, float]) -> Euler:
    return Euler((math.radians(xyz_deg[0]), math.radians(xyz_deg[1]), math.radians(xyz_deg[2])), "XYZ")


def _make_clay_material(name: str = "StudioClay") -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.78, 0.75, 0.71, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.62
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_emission_material(name: str, rgba: tuple[float, float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = rgba
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_depth_material(near_m: float = 0.4, far_m: float = 4.5) -> bpy.types.Material:
    mat = bpy.data.materials.new(name="StudioDepth")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    cam = nt.nodes.new("ShaderNodeCameraData")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = near_m
    mr.inputs["From Max"].default_value = far_m
    mr.inputs["To Min"].default_value = 1.0  # Near = bright
    mr.inputs["To Max"].default_value = 0.0  # Far = dark
    nt.links.new(cam.outputs["View Z Depth"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_normal_material() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="StudioNormal")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    vtrans = nt.nodes.new("ShaderNodeVectorTransform")
    vtrans.vector_type = "NORMAL"
    vtrans.convert_from = "WORLD"
    vtrans.convert_to = "CAMERA"
    mul = nt.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY_ADD"
    mul.inputs[1].default_value = (0.5, 0.5, 0.5)
    mul.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geom.outputs["Normal"], vtrans.inputs["Vector"])
    nt.links.new(vtrans.outputs["Vector"], mul.inputs[0])
    nt.links.new(mul.outputs["Vector"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _add_mesh_part(
    collection: bpy.types.Collection,
    name: str,
    kind: str,
    location: tuple[float, float, float],
    scale: tuple[float, float, float],
    *,
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    armature: bpy.types.Object | None = None,
    bone_name: str | None = None,
    part_group: str = "torso",
) -> bpy.types.Object:
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, radius=1.0, location=(0, 0, 0))
    elif kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=1.0, depth=2.0, location=(0, 0, 0))
    else:
        bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0, 0, 0))

    obj = bpy.context.active_object
    obj.name = name
    obj["anatomy_group"] = part_group
    bpy.ops.object.shade_smooth()

    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)

    obj.scale = scale
    obj.rotation_euler = _deg_euler(rotation_deg)

    if armature is not None and bone_name is not None:
        obj.parent = armature
        obj.parent_type = "BONE"
        obj.parent_bone = bone_name
        # In BONE parenting, origin is at bone tail unless offset; shift relative to bone head
        bone = armature.data.bones[bone_name]
        bone_len = bone.length
        # Place relative to bone tail (-Y in bone space is back toward head in Blender bone local coords)
        obj.location = (location[0], location[1] - bone_len, location[2])
    else:
        obj.location = location
    return obj


def _build_armature(collection: bpy.types.Collection, props: dict[str, Any]) -> bpy.types.Object:
    h = float(props["height_scale"])
    sh = float(props["shoulder_scale"])
    hip = float(props["hip_scale"])
    hs = float(props["head_scale"])

    arm_data = bpy.data.armatures.new("AnatomyArmature")
    arm_obj = bpy.data.objects.new("AnatomyRig", arm_data)
    collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_bone(
        bname: str,
        head: tuple[float, float, float],
        tail: tuple[float, float, float],
        parent: str | None = None,
        connected: bool = False,
    ) -> bpy.types.EditBone:
        b = eb.new(bname)
        b.head = Vector((head[0], head[1], head[2] * h))
        b.tail = Vector((tail[0], tail[1], tail[2] * h))
        if parent:
            b.parent = eb[parent]
            b.use_connect = connected
        return b

    # Spine & Head
    add_bone("pelvis", (0, 0, 0.92), (0, 0, 1.03))
    add_bone("spine_lower", (0, 0, 1.03), (0, 0, 1.24), "pelvis", True)
    add_bone("spine_upper", (0, 0, 1.24), (0, -0.01, 1.46), "spine_lower", True)
    add_bone("neck", (0, -0.01, 1.46), (0, -0.015, 1.56), "spine_upper", True)
    add_bone("head", (0, -0.015, 1.56), (0, -0.015, 1.56 + 0.22 * hs), "neck", True)

    # Left Arm (+X is character left when facing -Y)
    sh_x = 0.19 * sh
    add_bone("clavicle_L", (0.03, -0.01, 1.44), (sh_x, 0.0, 1.44), "spine_upper", False)
    add_bone("upper_arm_L", (sh_x, 0.0, 1.44), (sh_x + 0.02, 0.0, 1.15), "clavicle_L", True)
    add_bone("forearm_L", (sh_x + 0.02, 0.0, 1.15), (sh_x + 0.03, -0.02, 0.90), "upper_arm_L", True)
    add_bone("hand_L", (sh_x + 0.03, -0.02, 0.90), (sh_x + 0.03, -0.03, 0.74), "forearm_L", True)

    # Right Arm (-X is character right when facing -Y)
    add_bone("clavicle_R", (-0.03, -0.01, 1.44), (-sh_x, 0.0, 1.44), "spine_upper", False)
    add_bone("upper_arm_R", (-sh_x, 0.0, 1.44), (-sh_x - 0.02, 0.0, 1.15), "clavicle_R", True)
    add_bone("forearm_R", (-sh_x - 0.02, 0.0, 1.15), (-sh_x - 0.03, -0.02, 0.90), "upper_arm_R", True)
    add_bone("hand_R", (-sh_x - 0.03, -0.02, 0.90), (-sh_x - 0.03, -0.03, 0.74), "forearm_R", True)

    # Legs
    hip_x = 0.105 * hip
    add_bone("thigh_L", (hip_x, 0.0, 0.92), (hip_x, 0.0, 0.50), "pelvis", False)
    add_bone("shin_L", (hip_x, 0.0, 0.50), (hip_x, 0.02, 0.08), "thigh_L", True)
    add_bone("foot_L", (hip_x, 0.02, 0.08), (hip_x, -0.14, 0.02), "shin_L", True)

    add_bone("thigh_R", (-hip_x, 0.0, 0.92), (-hip_x, 0.0, 0.50), "pelvis", False)
    add_bone("shin_R", (-hip_x, 0.0, 0.50), (-hip_x, 0.02, 0.08), "thigh_R", True)
    add_bone("foot_R", (-hip_x, 0.02, 0.08), (-hip_x, -0.14, 0.02), "shin_R", True)

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _build_mannequin_meshes(
    collection: bpy.types.Collection,
    arm_obj: bpy.types.Object,
    props: dict[str, Any],
) -> list[bpy.types.Object]:
    """Attach sculpted anatomical forms (including facial planes) to armature bones."""
    h = float(props["height_scale"])
    sh = float(props["shoulder_scale"])
    hip = float(props["hip_scale"])
    waist = float(props["waist_scale"])
    limb = float(props["limb_thickness"])
    hs = float(props["head_scale"])
    jaw_w = float(props["jaw_width_scale"])
    nose_p = float(props["nose_prominence"])
    brow_p = float(props["brow_prominence"])

    parts: list[bpy.types.Object] = []

    def attach(name: str, kind: str, bone: str, loc: tuple[float, float, float], scl: tuple[float, float, float], rot=(0, 0, 0), group="torso") -> bpy.types.Object:
        # Bone local coords: +Y points from head to tail!
        # In _add_mesh_part we subtract bone.length on Y so loc=(0, bone_mid, 0) puts it along bone.
        o = _add_mesh_part(collection, name, kind, loc, scl, rotation_deg=rot, armature=arm_obj, bone_name=bone, part_group=group)
        parts.append(o)
        return o

    # Torso & Pelvis (smoothly overlapping anatomical masses)
    pelvis_len = arm_obj.data.bones["pelvis"].length
    attach("PelvisBlock", "sphere", "pelvis", (0, pelvis_len * 0.55, 0), (0.142 * hip, pelvis_len * 0.78, 0.102 * hip), group="torso")

    sl_len = arm_obj.data.bones["spine_lower"].length
    attach("AbdomenBlock", "sphere", "spine_lower", (0, sl_len * 0.5, 0), (0.128 * waist, sl_len * 0.78, 0.098 * waist), group="torso")

    su_len = arm_obj.data.bones["spine_upper"].length
    attach("RibcageBlock", "sphere", "spine_upper", (0, su_len * 0.52, -0.008), (0.165 * sh, su_len * 0.78, 0.115 * waist), group="torso")

    # Neck (sleek cylinder bridging ribcage and skull)
    nk_len = arm_obj.data.bones["neck"].length
    attach("NeckCyl", "cylinder", "neck", (0, nk_len * 0.5, 0.008), (0.048 * limb, nk_len * 0.75, 0.050 * limb), group="head")

    # Sculpted Loomis Head (Cranium + Tapered Jaw + Brow + Nose + Eye Sockets + Ears)
    # Note: For a +Z world bone with roll=0, bone local +Z faces world -Y (front toward camera).
    hd_len = arm_obj.data.bones["head"].length
    attach("HeadCranium", "sphere", "head", (0, hd_len * 0.58, -0.014 * hs), (0.074 * hs, 0.088 * hs, 0.082 * hs), group="head")
    attach("HeadFacePlane", "cube", "head", (0, hd_len * 0.44, 0.052 * hs), (0.056 * jaw_w * hs, 0.052 * hs, 0.032 * hs), rot=(-6, 0, 0), group="head")
    attach("HeadJaw", "sphere", "head", (0, hd_len * 0.24, 0.044 * hs), (0.048 * jaw_w * hs, 0.044 * hs, 0.042 * hs), group="head")
    attach("FaceBrowRidge", "cube", "head", (0, hd_len * 0.58, 0.084 * brow_p * hs), (0.054 * hs, 0.012 * hs, 0.014 * brow_p * hs), group="head")
    attach("FaceNose", "cube", "head", (0, hd_len * 0.42, 0.100 * nose_p * hs), (0.013 * hs, 0.026 * hs, 0.020 * nose_p * hs), rot=(18, 0, 0), group="head")
    attach("EyeLeft", "sphere", "head", (0.028 * hs, hd_len * 0.50, 0.084 * hs), (0.011 * hs, 0.009 * hs, 0.009 * hs), group="head")
    attach("EyeRight", "sphere", "head", (-0.028 * hs, hd_len * 0.50, 0.084 * hs), (0.011 * hs, 0.009 * hs, 0.009 * hs), group="head")
    attach("EarLeft", "sphere", "head", (0.075 * hs, hd_len * 0.46, -0.005 * hs), (0.011 * hs, 0.024 * hs, 0.016 * hs), group="head")
    attach("EarRight", "sphere", "head", (-0.075 * hs, hd_len * 0.46, -0.005 * hs), (0.011 * hs, 0.024 * hs, 0.016 * hs), group="head")

    # Limbs helper
    for side in ("L", "R"):
        ua_len = arm_obj.data.bones[f"upper_arm_{side}"].length
        fa_len = arm_obj.data.bones[f"forearm_{side}"].length
        hd_a_len = arm_obj.data.bones[f"hand_{side}"].length
        attach(f"Shoulder_{side}", "sphere", f"upper_arm_{side}", (0, 0.01, 0), (0.055 * limb, 0.055 * limb, 0.055 * limb), group=f"arm_{side}")
        attach(f"UpperArm_{side}", "cylinder", f"upper_arm_{side}", (0, ua_len * 0.5, 0), (0.044 * limb, ua_len * 0.48, 0.044 * limb), group=f"arm_{side}")
        attach(f"Forearm_{side}", "cylinder", f"forearm_{side}", (0, fa_len * 0.5, 0), (0.036 * limb, fa_len * 0.48, 0.036 * limb), group=f"arm_{side}")
        attach(f"HandPalm_{side}", "cube", f"hand_{side}", (0, hd_a_len * 0.45, 0), (0.038 * limb, hd_a_len * 0.42, 0.016 * limb), group=f"hand_{side}")

        th_len = arm_obj.data.bones[f"thigh_{side}"].length
        sh_len = arm_obj.data.bones[f"shin_{side}"].length
        ft_len = arm_obj.data.bones[f"foot_{side}"].length
        attach(f"Thigh_{side}", "cylinder", f"thigh_{side}", (0, th_len * 0.5, 0), (0.072 * limb, th_len * 0.49, 0.072 * limb), group="legs")
        attach(f"Shin_{side}", "cylinder", f"shin_{side}", (0, sh_len * 0.5, 0), (0.050 * limb, sh_len * 0.49, 0.050 * limb), group="legs")
        attach(f"Foot_{side}", "cube", f"foot_{side}", (0, ft_len * 0.5, 0), (0.046 * limb, ft_len * 0.48, 0.032 * h), group="legs")

    return parts


def _apply_pose(arm_obj: bpy.types.Object, pose: dict[str, Any]) -> None:
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    pb = arm_obj.pose.bones

    def set_rot(bname: str, rx: float, ry: float, rz: float) -> None:
        if bname in pb:
            pb[bname].rotation_mode = "XYZ"
            pb[bname].rotation_euler = _deg_euler((rx, ry, rz))

    # Apply preset joint rotations first
    joints = pose.get("joints") or {}
    for bname, vals in joints.items():
        if isinstance(vals, (list, tuple)) and len(vals) >= 3:
            set_rot(bname, float(vals[0]), float(vals[1]), float(vals[2]))

    # Apply high-level semantic adjustments on torso & head
    ty = float(pose.get("torso_yaw", 0.0))
    tp = float(pose.get("torso_pitch", 0.0))
    tr = float(pose.get("torso_roll", 0.0))
    set_rot("spine_lower", tp * 0.4, ty * 0.4, tr * 0.4)
    set_rot("spine_upper", tp * 0.6, ty * 0.6, tr * 0.6)

    hy = float(pose.get("head_yaw", 0.0))
    hp = float(pose.get("head_pitch", 0.0))
    hr = float(pose.get("head_roll", 0.0))
    set_rot("neck", hp * 0.35, hy * 0.35, hr * 0.35)
    set_rot("head", hp * 0.65, hy * 0.65, hr * 0.65)

    lsp = float(pose.get("left_shoulder_pitch", 0.0))
    rsp = float(pose.get("right_shoulder_pitch", 0.0))
    if "upper_arm_L" in pb and lsp != 0.0 and "upper_arm_L" not in joints:
        set_rot("upper_arm_L", lsp, 0.0, -12.0)
    if "upper_arm_R" in pb and rsp != 0.0 and "upper_arm_R" not in joints:
        set_rot("upper_arm_R", rsp, 0.0, 12.0)

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()


def _setup_camera_and_lights(collection: bpy.types.Collection, cam_spec: dict[str, Any]) -> bpy.types.Object:
    focal_mm = float(cam_spec.get("focal_mm", 50.0))
    dist = float(cam_spec.get("distance_m", 1.8))
    tz = float(cam_spec.get("target_z_m", 1.45))
    az = math.radians(float(cam_spec.get("azimuth_deg", 0.0)))
    el = math.radians(float(cam_spec.get("elevation_deg", 0.0)))

    cam_data = bpy.data.cameras.new("StudioCam")
    cam_data.lens = focal_mm
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("StudioCam", cam_data)
    collection.objects.link(cam_obj)

    target = Vector((0.0, 0.0, tz))
    cx = dist * math.cos(el) * math.sin(az)
    cy = -dist * math.cos(el) * math.cos(az)
    cz = tz + dist * math.sin(el)
    cam_obj.location = Vector((cx, cy, cz))

    direction = target - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj

    # Key Light
    preset = str(cam_spec.get("light_preset", "upper_left")).lower()
    light_pos_map = {
        "upper_left": (-1.8, -2.0, tz + 1.4),
        "upper_right": (1.8, -2.0, tz + 1.4),
        "front": (0.2, -2.5, tz + 0.6),
        "rim": (1.4, 1.8, tz + 1.2),
        "dramatic": (-2.2, -0.8, tz + 1.6),
    }
    kpos = light_pos_map.get(preset, light_pos_map["upper_left"])
    key_data = bpy.data.lights.new("KeyLight", type="AREA")
    key_data.energy = 260.0
    key_data.size = 1.1
    key_obj = bpy.data.objects.new("KeyLight", key_data)
    collection.objects.link(key_obj)
    key_obj.location = Vector(kpos)
    key_obj.rotation_euler = (target - key_obj.location).to_track_quat("-Z", "Y").to_euler()

    # Soft Fill Light
    fill_data = bpy.data.lights.new("FillLight", type="AREA")
    fill_data.energy = 55.0 if preset == "dramatic" else 90.0
    fill_data.size = 2.0
    fill_obj = bpy.data.objects.new("FillLight", fill_data)
    collection.objects.link(fill_obj)
    fill_obj.location = Vector((-kpos[0] * 0.9, -2.2, tz + 0.3))
    fill_obj.rotation_euler = (target - fill_obj.location).to_track_quat("-Z", "Y").to_euler()

    return cam_obj


def _project_point(scene: bpy.types.Scene, cam: bpy.types.Object, world_pt: Vector, w: int, h: int) -> dict[str, Any]:
    co_ndc = world_to_camera_view(scene, cam, world_pt)
    x_norm = float(co_ndc.x)
    y_norm = float(1.0 - co_ndc.y)  # Top-left origin
    return {
        "x": round(x_norm, 6),
        "y": round(y_norm, 6),
        "z": round(float(co_ndc.z), 6),
        "px": round(x_norm * w, 2),
        "py": round(y_norm * h, 2),
    }


def _extract_projected_landmarks(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    arm_obj: bpy.types.Object,
    props: dict[str, Any],
    w: int,
    h: int,
) -> dict[str, Any]:
    mw = arm_obj.matrix_world
    bones_out: dict[str, Any] = {}
    for b in arm_obj.pose.bones:
        head_w = mw @ b.head
        tail_w = mw @ b.tail
        bones_out[b.name] = {
            "head": _project_point(scene, cam, head_w, w, h),
            "tail": _project_point(scene, cam, tail_w, w, h),
        }

    # Project facial anchor points from Head bone local space
    hs = float(props["head_scale"])
    head_bone = arm_obj.pose.bones["head"]
    head_mat = mw @ head_bone.matrix
    hd_len = arm_obj.data.bones["head"].length

    face_local = {
        "forehead": Vector((0, hd_len * 0.85, 0.075 * hs)),
        "glabella": Vector((0, hd_len * 0.60, 0.085 * hs)),
        "nose_tip": Vector((0, hd_len * 0.42, 0.112 * hs)),
        "chin": Vector((0, hd_len * 0.14, 0.068 * hs)),
        "left_eye_outer": Vector((0.044 * hs, hd_len * 0.52, 0.078 * hs)),
        "right_eye_outer": Vector((-0.044 * hs, hd_len * 0.52, 0.078 * hs)),
        "left_brow_outer": Vector((0.046 * hs, hd_len * 0.60, 0.082 * hs)),
        "right_brow_outer": Vector((-0.046 * hs, hd_len * 0.60, 0.082 * hs)),
        "mouth_left": Vector((0.024 * hs, hd_len * 0.28, 0.078 * hs)),
        "mouth_right": Vector((-0.024 * hs, hd_len * 0.28, 0.078 * hs)),
    }
    anchors = {k: _project_point(scene, cam, head_mat @ v, w, h) for k, v in face_local.items()}

    # Map pose joints to MediaPipe-compatible named dictionary for guides_bridge
    pose_named = {
        "nose": anchors["nose_tip"],
        "left_shoulder": bones_out["upper_arm_L"]["head"],
        "right_shoulder": bones_out["upper_arm_R"]["head"],
        "left_elbow": bones_out["forearm_L"]["head"],
        "right_elbow": bones_out["forearm_R"]["head"],
        "left_wrist": bones_out["hand_L"]["head"],
        "right_wrist": bones_out["hand_R"]["head"],
        "left_hip": bones_out["thigh_L"]["head"],
        "right_hip": bones_out["thigh_R"]["head"],
        "left_knee": bones_out["shin_L"]["head"],
        "right_knee": bones_out["shin_R"]["head"],
        "left_ankle": bones_out["foot_L"]["head"],
        "right_ankle": bones_out["foot_R"]["head"],
    }

    xs = [p["x"] for p in anchors.values()]
    ys = [p["y"] for p in anchors.values()]
    return {
        "source": "blender_projection",
        "image_width": w,
        "image_height": h,
        "faces": [
            {
                "index": 0,
                "bbox": {"x0": round(min(xs), 6), "y0": round(min(ys), 6), "x1": round(max(xs), 6), "y1": round(max(ys), 6)},
                "anchors": anchors,
            }
        ],
        "poses": [{"index": 0, "named": pose_named, "bones": bones_out}],
        "hands": [],
        "warnings": [],
    }


def _assign_material(objs: list[bpy.types.Object], mat: bpy.types.Material) -> None:
    for obj in objs:
        obj.data.materials.clear()
        obj.data.materials.append(mat)


def _render_to(scene: bpy.types.Scene, path: Path, color_mode: str = "RGBA", color_depth: str = "8") -> None:
    scene.render.filepath = str(path)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = color_mode
    scene.render.image_settings.color_depth = color_depth
    bpy.ops.render.render(write_still=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--args-json", required=True)
    ns = parser.parse_args(argv)
    cfg = json.loads(ns.args_json)

    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    passes = set(cfg.get("passes") or ["clay", "silhouette", "depth", "normal", "object_id"])
    props = cfg["proportions"]
    pose = cfg["pose"]
    cam_spec = cfg["camera"]

    _clear_scene()
    scene = bpy.context.scene
    col = bpy.data.collections.new("AnatomyStudio")
    scene.collection.children.link(col)

    w = int(cam_spec.get("width", 1024))
    h = int(cam_spec.get("height", 1024))
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.04, 0.04, 0.045, 1.0)
        bg.inputs[1].default_value = 0.6

    arm_obj = _build_armature(col, props)
    meshes = _build_mannequin_meshes(col, arm_obj, props)
    _apply_pose(arm_obj, pose)
    cam_obj = _setup_camera_and_lights(col, cam_spec)

    rendered_files: dict[str, str] = {}

    if "clay" in passes:
        scene.render.film_transparent = True
        clay_mat = _make_clay_material()
        _assign_material(meshes, clay_mat)
        clay_path = out_dir / "clay.png"
        _render_to(scene, clay_path, "RGBA", "8")
        rendered_files["clay"] = str(clay_path)

    # For data passes, use Standard view transform & opaque black background
    scene.view_settings.view_transform = "Standard"
    scene.render.film_transparent = False
    if bg:
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs[1].default_value = 1.0

    if "silhouette" in passes:
        sil_mat = _make_emission_material("StudioSilhouette", (1.0, 1.0, 1.0, 1.0))
        _assign_material(meshes, sil_mat)
        sil_path = out_dir / "silhouette.png"
        _render_to(scene, sil_path, "RGB", "8")
        rendered_files["silhouette"] = str(sil_path)

    if "depth" in passes:
        depth_mat = _make_depth_material(near_m=0.35, far_m=4.5)
        _assign_material(meshes, depth_mat)
        depth_path = out_dir / "depth_16bit.png"
        _render_to(scene, depth_path, "RGB", "16")
        rendered_files["depth"] = str(depth_path)

    if "normal" in passes:
        norm_mat = _make_normal_material()
        _assign_material(meshes, norm_mat)
        norm_path = out_dir / "normal_16bit.png"
        _render_to(scene, norm_path, "RGB", "16")
        rendered_files["normal"] = str(norm_path)

    if "object_id" in passes:
        group_colors = {
            "head": (0.92, 0.30, 0.30, 1.0),
            "torso": (0.28, 0.56, 0.92, 1.0),
            "arm_L": (0.30, 0.82, 0.46, 1.0),
            "hand_L": (0.58, 0.96, 0.66, 1.0),
            "arm_R": (0.96, 0.64, 0.25, 1.0),
            "hand_R": (1.0, 0.86, 0.42, 1.0),
            "legs": (0.68, 0.42, 0.92, 1.0),
        }
        mats = {k: _make_emission_material(f"ID_{k}", c) for k, c in group_colors.items()}
        for obj in meshes:
            grp = obj.get("anatomy_group", "torso")
            obj.data.materials.clear()
            obj.data.materials.append(mats.get(grp, mats["torso"]))
        id_path = out_dir / "object_id.png"
        _render_to(scene, id_path, "RGB", "8")
        rendered_files["object_id"] = str(id_path)

    landmarks = _extract_projected_landmarks(scene, cam_obj, arm_obj, props, w, h)
    lm_path = out_dir / "landmarks.json"
    lm_path.write_text(json.dumps(landmarks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rendered_files["landmarks"] = str(lm_path)

    print("__ANATOMY_JSON__:" + json.dumps({"ok": True, "files": rendered_files}, ensure_ascii=False))


if __name__ == "__main__":
    main()
