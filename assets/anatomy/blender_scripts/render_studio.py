"""Blender 5.3.0 headless script: 3-layer Z-Anatomy (skin/muscle/skeleton/xray) + procedural fallback."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector

SKELETON_BONE_MAP: dict[str, tuple[str, str]] = {
    "skull": ("head", "head"),
    "mandible": ("head", "head"),
    "teeth": ("head", "head"),
    "spine_cervical": ("neck", "head"),
    "spine_thoracic": ("spine_upper", "torso"),
    "ribs_l": ("spine_upper", "torso"),
    "ribs_r": ("spine_upper", "torso"),
    "sternum": ("spine_upper", "torso"),
    "scapula_l": ("spine_upper", "torso"),
    "scapula_r": ("spine_upper", "torso"),
    "spine_lumbar": ("spine_lower", "torso"),
    "pelvis": ("pelvis", "torso"),
    "clavicle_l": ("clavicle_L", "torso"),
    "clavicle_r": ("clavicle_R", "torso"),
    "humerus_l": ("upper_arm_L", "arm_L"),
    "humerus_r": ("upper_arm_R", "arm_R"),
    "forearm_l": ("forearm_L", "arm_L"),
    "forearm_r": ("forearm_R", "arm_R"),
    "hand_l": ("hand_L", "hand_L"),
    "hand_r": ("hand_R", "hand_R"),
    "femur_l": ("thigh_L", "legs"),
    "femur_r": ("thigh_R", "legs"),
    "patella_l": ("shin_L", "legs"),
    "patella_r": ("shin_R", "legs"),
    "lower_leg_l": ("shin_L", "legs"),
    "lower_leg_r": ("shin_R", "legs"),
    "foot_l": ("foot_L", "legs"),
    "foot_r": ("foot_R", "legs"),
}

MUSCLE_BONE_MAP: dict[str, tuple[str, str]] = {
    "neck_muscles_l": ("neck", "head"),
    "neck_muscles_r": ("neck", "head"),
    "trapezius_l": ("spine_upper", "torso"),
    "trapezius_r": ("spine_upper", "torso"),
    "chest_muscles_l": ("spine_upper", "torso"),
    "chest_muscles_r": ("spine_upper", "torso"),
    "back_muscles_l": ("spine_upper", "torso"),
    "back_muscles_r": ("spine_upper", "torso"),
    "intercostals_l": ("spine_upper", "torso"),
    "intercostals_r": ("spine_upper", "torso"),
    "diaphragm": ("spine_upper", "torso"),
    "abdominal_muscles": ("spine_lower", "torso"),
    "pelvic_floor": ("pelvis", "torso"),
    "gluteal_l": ("pelvis", "torso"),
    "gluteal_r": ("pelvis", "torso"),
    "iliopsoas_l": ("pelvis", "torso"),
    "iliopsoas_r": ("pelvis", "torso"),
    "deltoid_l": ("upper_arm_L", "arm_L"),
    "deltoid_r": ("upper_arm_R", "arm_R"),
    "shoulder_muscles_l": ("upper_arm_L", "arm_L"),
    "shoulder_muscles_r": ("upper_arm_R", "arm_R"),
    "rotator_cuff_l": ("upper_arm_L", "arm_L"),
    "rotator_cuff_r": ("upper_arm_R", "arm_R"),
    "upper_arm_muscles_l": ("upper_arm_L", "arm_L"),
    "upper_arm_muscles_r": ("upper_arm_R", "arm_R"),
    "forearm_muscles_l": ("forearm_L", "arm_L"),
    "forearm_muscles_r": ("forearm_R", "arm_R"),
    "hand_muscles_l": ("hand_L", "hand_L"),
    "hand_muscles_r": ("hand_R", "hand_R"),
    "quadriceps_l": ("thigh_L", "legs"),
    "quadriceps_r": ("thigh_R", "legs"),
    "hamstrings_l": ("thigh_L", "legs"),
    "hamstrings_r": ("thigh_R", "legs"),
    "adductors_l": ("thigh_L", "legs"),
    "adductors_r": ("thigh_R", "legs"),
    "calf_l": ("shin_L", "legs"),
    "calf_r": ("shin_R", "legs"),
    "shin_muscles_l": ("shin_L", "legs"),
    "shin_muscles_r": ("shin_R", "legs"),
    "foot_muscles_l": ("foot_L", "legs"),
    "foot_muscles_r": ("foot_R", "legs"),
}


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _deg_euler(xyz_deg: list[float] | tuple[float, float, float]) -> Euler:
    return Euler((math.radians(xyz_deg[0]), math.radians(xyz_deg[1]), math.radians(xyz_deg[2])), "XYZ")


def _make_clay_material(name: str = "StudioClay", color: tuple[float, float, float, float] = (0.78, 0.75, 0.71, 1.0), roughness: float = 0.60) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_xray_skin_material(name: str = "StudioXraySkin") -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.72, 0.78, 0.88, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.45
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 0.14
    mr.inputs["To Max"].default_value = 0.62
    nt.links.new(lw.outputs["Facing"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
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


def _make_depth_material(near_m: float = 0.35, far_m: float = 4.5) -> bpy.types.Material:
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
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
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


def _build_armature(
    collection: bpy.types.Collection,
    props: dict[str, Any],
    anchors: dict[str, tuple[float, float, float]] | None = None,
) -> bpy.types.Object:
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
        scale_z: bool = True,
    ) -> bpy.types.EditBone:
        b = eb.new(bname)
        hz = head[2] * h if scale_z else head[2]
        tz = tail[2] * h if scale_z else tail[2]
        b.head = Vector((head[0], head[1], hz))
        b.tail = Vector((tail[0], tail[1], tz))
        if parent:
            b.parent = eb[parent]
            b.use_connect = connected
        return b

    if anchors:
        # Calibrated to imported Z-Anatomy mesh coordinates (already scaled)
        sh_l = anchors["shoulder_l"]
        sh_r = anchors["shoulder_r"]
        el_l = anchors["elbow_l"]
        el_r = anchors["elbow_r"]
        wr_l = anchors["wrist_l"]
        wr_r = anchors["wrist_r"]
        hp_l = anchors["hip_l"]
        hp_r = anchors["hip_r"]
        kn_l = anchors["knee_l"]
        kn_r = anchors["knee_r"]
        ak_l = anchors["ankle_l"]
        ak_r = anchors["ankle_r"]
        top_z = anchors["top_z"]
        hip_mid = ((hp_l[0] + hp_r[0]) * 0.5, (hp_l[1] + hp_r[1]) * 0.5, (hp_l[2] + hp_r[2]) * 0.5)
        sh_mid = ((sh_l[0] + sh_r[0]) * 0.5, (sh_l[1] + sh_r[1]) * 0.5, (sh_l[2] + sh_r[2]) * 0.5)
        lumbar_z = hip_mid[2] + (sh_mid[2] - hip_mid[2]) * 0.25
        thorax_z = hip_mid[2] + (sh_mid[2] - hip_mid[2]) * 0.60
        neck_base_z = sh_mid[2] + 0.02
        head_base_z = sh_mid[2] + (top_z - sh_mid[2]) * 0.34

        add_bone("pelvis", hip_mid, (0, hip_mid[1], lumbar_z), scale_z=False)
        add_bone("spine_lower", (0, hip_mid[1], lumbar_z), (0, sh_mid[1], thorax_z), "pelvis", True, scale_z=False)
        add_bone("spine_upper", (0, sh_mid[1], thorax_z), (0, sh_mid[1], neck_base_z), "spine_lower", True, scale_z=False)
        add_bone("neck", (0, sh_mid[1], neck_base_z), (0, sh_mid[1], head_base_z), "spine_upper", True, scale_z=False)
        add_bone("head", (0, sh_mid[1], head_base_z), (0, sh_mid[1], top_z), "neck", True, scale_z=False)

        add_bone("clavicle_L", (0.02, sh_mid[1], sh_mid[2]), sh_l, "spine_upper", False, scale_z=False)
        add_bone("upper_arm_L", sh_l, el_l, "clavicle_L", True, scale_z=False)
        add_bone("forearm_L", el_l, wr_l, "upper_arm_L", True, scale_z=False)
        add_bone("hand_L", wr_l, (wr_l[0] + 0.03, wr_l[1], wr_l[2] - 0.16), "forearm_L", True, scale_z=False)

        add_bone("clavicle_R", (-0.02, sh_mid[1], sh_mid[2]), sh_r, "spine_upper", False, scale_z=False)
        add_bone("upper_arm_R", sh_r, el_r, "clavicle_R", True, scale_z=False)
        add_bone("forearm_R", el_r, wr_r, "upper_arm_R", True, scale_z=False)
        add_bone("hand_R", wr_r, (wr_r[0] - 0.03, wr_r[1], wr_r[2] - 0.16), "forearm_R", True, scale_z=False)

        add_bone("thigh_L", hp_l, kn_l, "pelvis", False, scale_z=False)
        add_bone("shin_L", kn_l, ak_l, "thigh_L", True, scale_z=False)
        add_bone("foot_L", ak_l, (ak_l[0], ak_l[1] - 0.16, 0.02), "shin_L", True, scale_z=False)

        add_bone("thigh_R", hp_r, kn_r, "pelvis", False, scale_z=False)
        add_bone("shin_R", kn_r, ak_r, "thigh_R", True, scale_z=False)
        add_bone("foot_R", ak_r, (ak_r[0], ak_r[1] - 0.16, 0.02), "shin_R", True, scale_z=False)
    else:
        add_bone("pelvis", (0, 0, 0.92), (0, 0, 1.03))
        add_bone("spine_lower", (0, 0, 1.03), (0, 0, 1.24), "pelvis", True)
        add_bone("spine_upper", (0, 0, 1.24), (0, -0.01, 1.46), "spine_lower", True)
        add_bone("neck", (0, -0.01, 1.46), (0, -0.015, 1.56), "spine_upper", True)
        add_bone("head", (0, -0.015, 1.56), (0, -0.015, 1.56 + 0.22 * hs), "neck", True)

        sh_x = 0.19 * sh
        add_bone("clavicle_L", (0.03, -0.01, 1.44), (sh_x, 0.0, 1.44), "spine_upper", False)
        add_bone("upper_arm_L", (sh_x, 0.0, 1.44), (sh_x + 0.02, 0.0, 1.15), "clavicle_L", True)
        add_bone("forearm_L", (sh_x + 0.02, 0.0, 1.15), (sh_x + 0.03, -0.02, 0.90), "upper_arm_L", True)
        add_bone("hand_L", (sh_x + 0.03, -0.02, 0.90), (sh_x + 0.03, -0.03, 0.74), "forearm_L", True)

        add_bone("clavicle_R", (-0.03, -0.01, 1.44), (-sh_x, 0.0, 1.44), "spine_upper", False)
        add_bone("upper_arm_R", (-sh_x, 0.0, 1.44), (-sh_x - 0.02, 0.0, 1.15), "clavicle_R", True)
        add_bone("forearm_R", (-sh_x - 0.02, 0.0, 1.15), (-sh_x - 0.03, -0.02, 0.90), "upper_arm_R", True)
        add_bone("hand_R", (-sh_x - 0.03, -0.02, 0.90), (-sh_x - 0.03, -0.03, 0.74), "forearm_R", True)

        hip_x = 0.105 * hip
        add_bone("thigh_L", (hip_x, 0.0, 0.92), (hip_x, 0.0, 0.50), "pelvis", False)
        add_bone("shin_L", (hip_x, 0.0, 0.50), (hip_x, 0.02, 0.08), "thigh_L", True)
        add_bone("foot_L", (hip_x, 0.02, 0.08), (hip_x, -0.14, 0.02), "shin_L", True)

        add_bone("thigh_R", (-hip_x, 0.0, 0.92), (-hip_x, 0.0, 0.50), "pelvis", False)
        add_bone("shin_R", (-hip_x, 0.0, 0.50), (-hip_x, 0.02, 0.08), "thigh_R", True)
        add_bone("foot_R", (-hip_x, 0.02, 0.08), (-hip_x, -0.14, 0.02), "shin_R", True)

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _point_to_segment_dist(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    len_sq = ab.length_squared
    if len_sq < 1e-8:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / len_sq))
    proj = a + ab * t
    return (p - proj).length


def _bind_skin_nearest_bones(skin_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> None:
    """Bind continuous skin mesh to AnatomyRig using smooth inverse-distance weights to bone segments."""
    bones = arm_obj.data.bones
    segments: list[tuple[str, Vector, Vector]] = []
    for b in bones:
        if b.name.startswith("clavicle_"):
            continue
        segments.append((b.name, b.head_local.copy(), b.tail_local.copy()))
        skin_obj.vertex_groups.new(name=b.name)

    mw = skin_obj.matrix_world
    sigma_sq = 0.085 * 0.085
    for v in skin_obj.data.vertices:
        wpos = mw @ v.co
        dists = [(bname, _point_to_segment_dist(wpos, a, b)) for bname, a, b in segments]
        dists.sort(key=lambda x: x[1])
        top = dists[:4]
        weights = [(bname, math.exp(-(d * d) / (2.0 * sigma_sq))) for bname, d in top]
        total = max(1e-8, sum(w for _, w in weights))
        for bname, w in weights:
            if w / total > 0.01:
                skin_obj.vertex_groups[bname].add([v.index], w / total, "REPLACE")

    mod = skin_obj.modifiers.new("AnatomyArmatureMod", "ARMATURE")
    mod.object = arm_obj
    smooth = skin_obj.modifiers.new("AnatomySkinSmooth", "CORRECTIVE_SMOOTH")
    smooth.iterations = 6
    smooth.smooth_type = "LENGTH_WEIGHTED"
    skin_obj.parent = arm_obj


def _bind_rigid_to_bone(obj: bpy.types.Object, arm_obj: bpy.types.Object, bone_name: str) -> None:
    vg = obj.vertex_groups.new(name=bone_name)
    v_indices = [v.index for v in obj.data.vertices]
    if v_indices:
        vg.add(v_indices, 1.0, "REPLACE")
    mod = obj.modifiers.new("AnatomyArmatureMod", "ARMATURE")
    mod.object = arm_obj
    obj.parent = arm_obj


def _load_z_anatomy_scene(
    collection: bpy.types.Collection,
    glb_path: Path,
    catalog_path: Path,
    props: dict[str, Any],
    sex: str,
) -> tuple[bpy.types.Object, dict[str, list[bpy.types.Object]], dict[str, tuple[float, float, float]]]:
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    anchor_key = "anchorFemale" if sex == "female" else "anchor"
    raw_anchors = {item["key"]: item.get(anchor_key) or item.get("anchor") for item in cat if item.get("anchor")}

    # Inspect height and scale to match CharacterSpec height_m
    all_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    h_scale = float(props["height_scale"])
    sh_scale = float(props["shoulder_scale"])
    # In Z-Anatomy GLB, character faces +Y (or -Y? check nose/feet). Let's normalize scale & ensure facing -Y.
    for obj in all_meshes:
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.select_all(action="DESELECT")

    # Check foot orientation via foot_l/foot_r Y bounds to determine if character faces +Y or -Y
    face_flip = False
    foot_obj = bpy.data.objects.get("foot_l")
    if foot_obj:
        ys = [(foot_obj.matrix_world @ Vector(c)).y for c in foot_obj.bound_box]
        # Toes extend further forward than heels
        if abs(max(ys)) > abs(min(ys)):
            face_flip = True

    sx = h_scale * (0.5 + 0.5 * sh_scale)
    sy = h_scale
    sz = h_scale

    def transform_pt(pt: list[float]) -> tuple[float, float, float]:
        # Catalog anchors are Y-up (GLTF space: x, y_up, z_fwd) -> Blender Z-up: (x, -z_fwd, y_up)
        x = float(pt[0]) * sx
        y = -float(pt[2]) * sy
        z = float(pt[1]) * sz
        if face_flip:
            x = -x
            y = -y
        return (x, y, z)

    for obj in all_meshes:
        obj.scale = (-sx if face_flip else sx, -sy if face_flip else sy, sz)
        if face_flip:
            obj.rotation_euler = (0.0, 0.0, math.pi)
        obj.scale = (sx, sy, sz)
    bpy.context.view_layer.update()
    for obj in all_meshes:
        obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.select_all(action="DESELECT")

    top_z = max((o.matrix_world @ Vector(c)).z for o in all_meshes for c in o.bound_box)
    anchors: dict[str, Any] = {
        k: transform_pt(raw_anchors[k])
        for k in (
            "shoulder_l",
            "shoulder_r",
            "elbow_l",
            "elbow_r",
            "wrist_l",
            "wrist_r",
            "hip_l",
            "hip_r",
            "knee_l",
            "knee_r",
            "ankle_l",
            "ankle_r",
        )
        if k in raw_anchors
    }
    anchors["top_z"] = top_z

    arm_obj = _build_armature(collection, props, anchors=anchors)

    layers: dict[str, list[bpy.types.Object]] = {"skin": [], "muscle": [], "skeleton": []}
    to_remove: list[bpy.types.Object] = []

    for obj in all_meshes:
        name = obj.name
        for col in list(obj.users_collection):
            col.objects.unlink(obj)

        if name.startswith("skin"):
            collection.objects.link(obj)
            obj["anatomy_group"] = "torso"
            _bind_skin_nearest_bones(obj, arm_obj)
            layers["skin"].append(obj)
        elif name in SKELETON_BONE_MAP:
            collection.objects.link(obj)
            bname, grp = SKELETON_BONE_MAP[name]
            obj["anatomy_group"] = grp
            _bind_rigid_to_bone(obj, arm_obj, bname)
            layers["skeleton"].append(obj)
        elif name in MUSCLE_BONE_MAP:
            collection.objects.link(obj)
            bname, grp = MUSCLE_BONE_MAP[name]
            obj["anatomy_group"] = grp
            _bind_rigid_to_bone(obj, arm_obj, bname)
            layers["muscle"].append(obj)
        else:
            to_remove.append(obj)

    for obj in to_remove:
        bpy.data.objects.remove(obj, do_unlink=True)

    return arm_obj, layers, anchors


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
        bone_len = armature.data.bones[bone_name].length
        obj.location = (location[0], location[1] - bone_len, location[2])
    else:
        obj.location = location
    return obj


def _build_procedural_mannequin(
    collection: bpy.types.Collection,
    props: dict[str, Any],
) -> tuple[bpy.types.Object, dict[str, list[bpy.types.Object]]]:
    arm_obj = _build_armature(collection, props, anchors=None)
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
        o = _add_mesh_part(collection, name, kind, loc, scl, rotation_deg=rot, armature=arm_obj, bone_name=bone, part_group=group)
        parts.append(o)
        return o

    pelvis_len = arm_obj.data.bones["pelvis"].length
    attach("PelvisBlock", "sphere", "pelvis", (0, pelvis_len * 0.55, 0), (0.142 * hip, pelvis_len * 0.78, 0.102 * hip), group="torso")
    sl_len = arm_obj.data.bones["spine_lower"].length
    attach("AbdomenBlock", "sphere", "spine_lower", (0, sl_len * 0.5, 0), (0.128 * waist, sl_len * 0.78, 0.098 * waist), group="torso")
    su_len = arm_obj.data.bones["spine_upper"].length
    attach("RibcageBlock", "sphere", "spine_upper", (0, su_len * 0.52, -0.008), (0.165 * sh, su_len * 0.78, 0.115 * waist), group="torso")
    nk_len = arm_obj.data.bones["neck"].length
    attach("NeckCyl", "cylinder", "neck", (0, nk_len * 0.5, 0.008), (0.048 * limb, nk_len * 0.75, 0.050 * limb), group="head")

    hd_len = arm_obj.data.bones["head"].length
    attach("HeadCranium", "sphere", "head", (0, hd_len * 0.58, -0.014 * hs), (0.074 * hs, 0.088 * hs, 0.082 * hs), group="head")
    attach("HeadFacePlane", "cube", "head", (0, hd_len * 0.44, 0.052 * hs), (0.056 * jaw_w * hs, 0.052 * hs, 0.032 * hs), rot=(-6, 0, 0), group="head")
    attach("HeadJaw", "sphere", "head", (0, hd_len * 0.24, 0.044 * hs), (0.048 * jaw_w * hs, 0.044 * hs, 0.042 * hs), group="head")
    attach("FaceBrowRidge", "cube", "head", (0, hd_len * 0.58, 0.084 * brow_p * hs), (0.054 * hs, 0.012 * hs, 0.014 * brow_p * hs), group="head")
    attach("FaceNose", "cube", "head", (0, hd_len * 0.42, 0.100 * nose_p * hs), (0.013 * hs, 0.026 * hs, 0.020 * nose_p * hs), rot=(18, 0, 0), group="head")
    attach("EyeLeft", "sphere", "head", (0.028 * hs, hd_len * 0.50, 0.084 * hs), (0.011 * hs, 0.009 * hs, 0.009 * hs), group="head")
    attach("EyeRight", "sphere", "head", (-0.028 * hs, hd_len * 0.50, 0.084 * hs), (0.011 * hs, 0.009 * hs, 0.009 * hs), group="head")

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

    return arm_obj, {"skin": parts, "muscle": [], "skeleton": []}


def _apply_pose(arm_obj: bpy.types.Object, pose: dict[str, Any]) -> None:
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    pb = arm_obj.pose.bones

    def set_rot(bname: str, rx: float, ry: float, rz: float) -> None:
        if bname in pb:
            pb[bname].rotation_mode = "XYZ"
            pb[bname].rotation_euler = _deg_euler((rx, ry, rz))

    joints = pose.get("joints") or {}
    for bname, vals in joints.items():
        if isinstance(vals, (list, tuple)) and len(vals) >= 3:
            set_rot(bname, float(vals[0]), float(vals[1]), float(vals[2]))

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
    cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj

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
    y_norm = float(1.0 - co_ndc.y)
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
        bones_out[b.name] = {
            "head": _project_point(scene, cam, mw @ b.head, w, h),
            "tail": _project_point(scene, cam, mw @ b.tail, w, h),
        }

    hs = float(props["head_scale"])
    head_bone = arm_obj.pose.bones["head"]
    head_mat = mw @ head_bone.matrix
    hd_len = arm_obj.data.bones["head"].length

    face_local = {
        "forehead": Vector((0, hd_len * 0.82, 0.070 * hs)),
        "glabella": Vector((0, hd_len * 0.58, 0.080 * hs)),
        "nose_tip": Vector((0, hd_len * 0.40, 0.105 * hs)),
        "chin": Vector((0, hd_len * 0.12, 0.065 * hs)),
        "left_eye_outer": Vector((0.042 * hs, hd_len * 0.50, 0.075 * hs)),
        "right_eye_outer": Vector((-0.042 * hs, hd_len * 0.50, 0.075 * hs)),
        "left_brow_outer": Vector((0.044 * hs, hd_len * 0.58, 0.080 * hs)),
        "right_brow_outer": Vector((-0.044 * hs, hd_len * 0.58, 0.080 * hs)),
        "mouth_left": Vector((0.024 * hs, hd_len * 0.26, 0.075 * hs)),
        "mouth_right": Vector((-0.024 * hs, hd_len * 0.26, 0.075 * hs)),
    }
    anchors = {k: _project_point(scene, cam, head_mat @ v, w, h) for k, v in face_local.items()}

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


def _set_visible_layers(layers: dict[str, list[bpy.types.Object]], visible_keys: set[str]) -> list[bpy.types.Object]:
    active: list[bpy.types.Object] = []
    for k, objs in layers.items():
        hide = k not in visible_keys
        for o in objs:
            o.hide_render = hide
            o.hide_viewport = hide
            if not hide:
                active.append(o)
    return active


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
    passes = set(cfg.get("passes") or ["clay", "muscle", "skeleton_3d", "xray", "silhouette", "depth", "normal", "object_id"])
    props = cfg["proportions"]
    pose = cfg["pose"]
    cam_spec = cfg["camera"]
    sex = str(cfg.get("sex", "male")).lower()
    glb_path = Path(cfg["glb_path"]) if cfg.get("glb_path") else None
    catalog_path = Path(cfg["catalog_path"]) if cfg.get("catalog_path") else None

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

    has_3layer = bool(glb_path and catalog_path and glb_path.exists() and catalog_path.exists())
    if has_3layer:
        arm_obj, layers, _ = _load_z_anatomy_scene(col, glb_path, catalog_path, props, sex)
    else:
        arm_obj, layers = _build_procedural_mannequin(col, props)

    _apply_pose(arm_obj, pose)
    cam_obj = _setup_camera_and_lights(col, cam_spec)

    rendered_files: dict[str, str] = {}

    if "clay" in passes:
        scene.render.film_transparent = True
        objs = _set_visible_layers(layers, {"skin"})
        _assign_material(objs, _make_clay_material("StudioClay", (0.79, 0.76, 0.72, 1.0), 0.58))
        p = out_dir / "clay.png"
        _render_to(scene, p, "RGBA", "8")
        rendered_files["clay"] = str(p)

    if "muscle" in passes and layers["muscle"]:
        scene.render.film_transparent = True
        objs = _set_visible_layers(layers, {"muscle", "skeleton"})
        _assign_material(layers["muscle"], _make_clay_material("StudioMuscle", (0.68, 0.24, 0.22, 1.0), 0.52))
        _assign_material(layers["skeleton"], _make_clay_material("StudioBone", (0.86, 0.83, 0.75, 1.0), 0.48))
        p = out_dir / "muscle.png"
        _render_to(scene, p, "RGBA", "8")
        rendered_files["muscle"] = str(p)

    if "skeleton_3d" in passes and layers["skeleton"]:
        scene.render.film_transparent = True
        objs = _set_visible_layers(layers, {"skeleton"})
        _assign_material(objs, _make_clay_material("StudioSkeletonBone", (0.88, 0.85, 0.78, 1.0), 0.45))
        p = out_dir / "skeleton_3d.png"
        _render_to(scene, p, "RGBA", "8")
        rendered_files["skeleton_3d"] = str(p)

    if "xray" in passes and layers["skeleton"]:
        scene.render.film_transparent = True
        _set_visible_layers(layers, {"skin", "skeleton"})
        _assign_material(layers["skin"], _make_xray_skin_material())
        _assign_material(layers["skeleton"], _make_clay_material("StudioXrayBone", (0.94, 0.90, 0.80, 1.0), 0.40))
        p = out_dir / "xray.png"
        _render_to(scene, p, "RGBA", "8")
        rendered_files["xray"] = str(p)

    # Data passes use skin layer (or skeleton fallback) with Standard view transform
    data_objs = _set_visible_layers(layers, {"skin"} if layers["skin"] else {"skeleton"})
    scene.view_settings.view_transform = "Standard"
    scene.render.film_transparent = False
    if bg:
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs[1].default_value = 1.0

    if "silhouette" in passes:
        _assign_material(data_objs, _make_emission_material("StudioSilhouette", (1.0, 1.0, 1.0, 1.0)))
        p = out_dir / "silhouette.png"
        _render_to(scene, p, "RGB", "8")
        rendered_files["silhouette"] = str(p)

    if "depth" in passes:
        _assign_material(data_objs, _make_depth_material(near_m=0.35, far_m=4.5))
        p = out_dir / "depth_16bit.png"
        _render_to(scene, p, "RGB", "16")
        rendered_files["depth"] = str(p)

    if "normal" in passes:
        _assign_material(data_objs, _make_normal_material())
        p = out_dir / "normal_16bit.png"
        _render_to(scene, p, "RGB", "16")
        rendered_files["normal"] = str(p)

    if "object_id" in passes:
        id_objs = _set_visible_layers(layers, {"skeleton"} if layers["skeleton"] else {"skin"})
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
        for obj in id_objs:
            grp = obj.get("anatomy_group", "torso")
            obj.data.materials.clear()
            obj.data.materials.append(mats.get(grp, mats["torso"]))
        p = out_dir / "object_id.png"
        _render_to(scene, p, "RGB", "8")
        rendered_files["object_id"] = str(p)

    landmarks = _extract_projected_landmarks(scene, cam_obj, arm_obj, props, w, h)
    lm_path = out_dir / "landmarks.json"
    lm_path.write_text(json.dumps(landmarks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rendered_files["landmarks"] = str(lm_path)

    print("__ANATOMY_JSON__:" + json.dumps({"ok": True, "has_3layer": has_3layer, "files": rendered_files}, ensure_ascii=False))


if __name__ == "__main__":
    main()
