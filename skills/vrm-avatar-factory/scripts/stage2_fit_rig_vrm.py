"""Fit Stage 1 pixel-locked T-pose modules to a VRoid base, build VRM 1.0 physics, and export.

Usage from Blender:
  blender --background --factory-startup --python stage2_fit_rig_vrm.py -- --spec spec.json --workdir char_dir

Generalized, fast (<45s) pipeline:
  1. Fresh-import VRoid base VRM and extract real humanoid bone landmarks.
  2. Landmark registration (fingertip span, sole Z=0, trunk-enclosure yaw/Y search, ankle X taper).
  3. Proven generated-skin stripping (texture color + base-surface proximity + wrist-bracelet protection
     + connected-island & stranded-sliver cleanup) so VRoid bare arms, hands/fingers, and bare thighs
     show seamlessly beneath puff sleeves, bracelets, dress, slouch warmers, and boots.
  4. Surface-based base occlusion + geodesic cuff-ring sinking (zero gaps, zero poke-through).
  5. Separate-BVH anatomical domain-isolated weight transfer (arm_L/R, leg_L/R, torso, head, wings)
     + single-tube skirt hip-anchoring + vectorized topological weight smoothing + Soft-Top-4.
  6. Region-scoped Gaussian Soft-Top-4 VRM 1.0 SpringBones (SEC_Ear_L/R, SEC_Wing_L/R,
     SEC_Skirt_0..7, SEC_Tail) + full-femur colliders (rest_overlap == 0).
  7. Standard PBR normalization, non-destructive 2K export texture cap, canonical VRM 1.0 export.
"""

from __future__ import annotations

import argparse
from hashlib import file_digest
import heapq
from importlib.util import find_spec
import json
import math
import sys
import time
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc

# Blender's --python entry point does not add this script directory to sys.path.
SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import apply_cel_shader
import skirt_physics
import underskirt_leg_textures
from vrm_glb import (
    GLB,
    collider_signed_clearance,
    node_world_matrices,
    nonnegative_number,
    read_accessor,
    read_glb,
    require_index,
    spring_collider_indices,
    spring_rest_samples,
    transform_points,
    world_to_local,
    write_glb,
)


def log(*values):
    print("[stage2]", *values, flush=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def enable_vrm():
    try:
        bpy.ops.preferences.addon_enable(module="bl_ext.user_default.vrm")
    except Exception as exc:
        log("VRM add-on enable skipped", exc)


def mesh_objects(objects):
    return [obj for obj in objects if obj.type == "MESH" and obj.data and len(obj.data.vertices)]


def world_coords_np(obj) -> np.ndarray:
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    mat = np.array(obj.matrix_world, dtype=np.float64)
    if np.allclose(mat, np.eye(4)):
        return co
    return co @ mat[:3, :3].T + mat[:3, 3]


def write_coords_np(obj, pts: np.ndarray) -> None:
    obj.data.vertices.foreach_set("co", np.asarray(pts, dtype=np.float32).reshape(-1))
    obj.data.update()


def bounds(objects):
    arrays = [world_coords_np(obj) for obj in objects if obj.type == "MESH" and len(obj.data.vertices)]
    if not arrays:
        raise RuntimeError("module has no mesh vertices")
    pts = np.vstack(arrays)
    return Vector(pts.min(axis=0).tolist()), Vector(pts.max(axis=0).tolist())


def bake_world_transform(obj):
    if obj.type != "MESH" or not obj.data:
        return
    mat = obj.matrix_world.copy()
    if mat == Matrix.Identity(4):
        return
    obj.data.transform(mat)
    obj.matrix_world = Matrix.Identity(4)
    obj.data.update()


def imported_since(before):
    return [obj for obj in bpy.data.objects if obj.name not in before]


def import_asset(path: Path, join_meshes: bool = True):
    before = {obj.name for obj in bpy.data.objects}
    if path.suffix.lower() in {".glb", ".gltf"}:
        result = bpy.ops.import_scene.gltf(filepath=str(path))
    elif path.suffix.lower() == ".fbx":
        result = bpy.ops.import_scene.fbx(filepath=str(path), automatic_bone_orientation=False)
    else:
        raise ValueError(f"unsupported Stage 1 module format: {path}")
    if "FINISHED" not in result:
        raise RuntimeError(f"module import failed: {result}")
    new_objs = imported_since(before)
    meshes = mesh_objects(new_objs)
    for m in meshes:
        world = m.matrix_world.copy()
        m.parent = None
        m.matrix_world = world
        bake_world_transform(m)
    for obj in new_objs:
        if obj not in meshes:
            bpy.data.objects.remove(obj, do_unlink=True)
    if join_meshes and len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for m in meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
        meshes = [bpy.context.view_layer.objects.active]
        bake_world_transform(meshes[0])
    return meshes


HUMANOID_ALIASES = {
    "head": ("J_Bip_C_Head", "Head", "head"),
    "neck": ("J_Bip_C_Neck", "Neck", "neck"),
    "chest": ("J_Bip_C_Chest", "Chest", "chest"),
    "upperChest": ("J_Bip_C_UpperChest", "UpperChest", "upperChest"),
    "spine": ("J_Bip_C_Spine", "Spine", "spine"),
    "hips": ("J_Bip_C_Hips", "Hips", "hips"),
    "leftShoulder": ("J_Bip_L_Shoulder", "LeftShoulder", "leftShoulder"),
    "rightShoulder": ("J_Bip_R_Shoulder", "RightShoulder", "rightShoulder"),
    "leftUpperArm": ("J_Bip_L_UpperArm", "LeftUpperArm", "leftUpperArm"),
    "rightUpperArm": ("J_Bip_R_UpperArm", "RightUpperArm", "rightUpperArm"),
    "leftLowerArm": ("J_Bip_L_LowerArm", "LeftLowerArm", "leftLowerArm"),
    "rightLowerArm": ("J_Bip_R_LowerArm", "RightLowerArm", "rightLowerArm"),
    "leftHand": ("J_Bip_L_Hand", "LeftHand", "leftHand"),
    "rightHand": ("J_Bip_R_Hand", "RightHand", "rightHand"),
    "leftUpperLeg": ("J_Bip_L_UpperLeg", "LeftUpperLeg", "leftUpperLeg"),
    "rightUpperLeg": ("J_Bip_R_UpperLeg", "RightUpperLeg", "rightUpperLeg"),
    "leftLowerLeg": ("J_Bip_L_LowerLeg", "LeftLowerLeg", "leftLowerLeg"),
    "rightLowerLeg": ("J_Bip_R_LowerLeg", "RightLowerLeg", "rightLowerLeg"),
    "leftFoot": ("J_Bip_L_Foot", "LeftFoot", "leftFoot"),
    "rightFoot": ("J_Bip_R_Foot", "RightFoot", "rightFoot"),
}


def humanoid_names(base_vrm: Path, armature):
    names = {}
    try:
        doc = read_glb(base_vrm).document
        nodes = doc.get("nodes", [])
        for key, item in doc.get("extensions", {}).get("VRMC_vrm", {}).get("humanoid", {}).get("humanBones", {}).items():
            node = item.get("node") if isinstance(item, dict) else None
            if node is not None and node < len(nodes) and nodes[node].get("name") in armature.data.bones:
                names[key] = nodes[node]["name"]
    except Exception as exc:
        log("humanoid GLB map fallback", exc)
    for key, candidates in HUMANOID_ALIASES.items():
        if key in names:
            continue
        for candidate in candidates:
            if candidate in armature.data.bones:
                names[key] = candidate
                break
    return names


def point(armature, bone_name, tail=False):
    bone = armature.data.bones[bone_name]
    return armature.matrix_world @ (bone.tail_local if tail else bone.head_local)


def landmark(armature, names, key, tail=False):
    name = names.get(key)
    if not name:
        raise KeyError(f"base VRM has no mapped humanoid bone: {key}")
    return point(armature, name, tail)


def anatomy_metrics(armature, names, body=None) -> dict:
    """Derive character-relative anatomical dimensions from real humanoid bone landmarks
    so all cutoffs, clearances, and offsets scale cleanly across 135-185 cm characters."""
    def _opt(key):
        return landmark(armature, names, key) if key in names else None

    head_p = _opt("head")
    neck_p = _opt("neck")
    chest_p = _opt("upperChest") or _opt("chest")
    hips_p = _opt("hips")
    l_sh, r_sh = _opt("leftUpperArm"), _opt("rightUpperArm")
    l_el, r_el = _opt("leftLowerArm"), _opt("rightLowerArm")
    l_ha, r_ha = _opt("leftHand"), _opt("rightHand")
    l_ul, r_ul = _opt("leftUpperLeg"), _opt("rightUpperLeg")
    l_kn, r_kn = _opt("leftLowerLeg"), _opt("rightLowerLeg")
    l_ft, r_ft = _opt("leftFoot"), _opt("rightFoot")

    sole_z = 0.0
    body_h = None
    if body is not None and body.type == "MESH" and len(body.data.vertices):
        bb = world_coords_np(body)
        sole_z = float(bb[:, 2].min())
        body_h = max(float(bb[:, 2].max() - sole_z), 0.5)

    ankle_z = 0.5 * (l_ft.z + r_ft.z) if (l_ft and r_ft) else (sole_z + (body_h * 0.055 if body_h else 0.085))
    knee_z = 0.5 * (l_kn.z + r_kn.z) if (l_kn and r_kn) else (ankle_z + (body_h * 0.23 if body_h else 0.35))
    uleg_z = 0.5 * (l_ul.z + r_ul.z) if (l_ul and r_ul) else (knee_z + (body_h * 0.235 if body_h else 0.36))
    hips_z = float(hips_p.z) if hips_p else (uleg_z + (body_h * 0.032 if body_h else 0.05))
    neck_z = float(neck_p.z) if neck_p else (hips_z + (body_h * 0.275 if body_h else 0.42))
    head_z = float(head_p.z) if head_p else (neck_z + (body_h * 0.049 if body_h else 0.075))
    chest_z = float(chest_p.z) if chest_p else (hips_z + 0.62 * max(neck_z - hips_z, 0.15))

    if body_h is not None:
        char_h = body_h
    else:
        char_h = max((head_z - ankle_z) / 0.825, 0.80)
        sole_z = ankle_z - 0.055 * char_h

    h_scale = char_h / 1.54
    cx = 0.5 * (l_sh.x + r_sh.x) if (l_sh and r_sh) else (float(hips_p.x) if hips_p else 0.0)
    sh_half_w = max(0.5 * (abs(l_sh.x - cx) + abs(r_sh.x - cx)), 0.06 * h_scale) if (l_sh and r_sh) else (0.12 * h_scale)
    wrist_x = 0.5 * (abs(l_ha.x - cx) + abs(r_ha.x - cx)) if (l_ha and r_ha) else (0.55 * h_scale)
    elbow_x = 0.5 * (abs(l_el.x - cx) + abs(r_el.x - cx)) if (l_el and r_el) else (0.5 * (sh_half_w + wrist_x))
    arm_len = max(wrist_x - sh_half_w, 0.16 * h_scale)
    arm_z = 0.5 * (l_ha.z + r_ha.z) if (l_ha and r_ha) else (neck_z - 0.05 * h_scale)
    torso_len = max(neck_z - hips_z, 0.15 * h_scale)
    neck_to_head = max(head_z - neck_z, 0.04 * h_scale)
    thigh_len = max(uleg_z - knee_z, 0.12 * h_scale)
    shin_len = max(knee_z - ankle_z, 0.12 * h_scale)
    leg_len = max(uleg_z - ankle_z, 0.24 * h_scale)

    return {
        "char_h": float(char_h),
        "h_scale": float(h_scale),
        "sole_z": float(sole_z),
        "ankle_z": float(ankle_z),
        "knee_z": float(knee_z),
        "uleg_z": float(uleg_z),
        "hips_z": float(hips_z),
        "chest_z": float(chest_z),
        "neck_z": float(neck_z),
        "head_z": float(head_z),
        "cx": float(cx),
        "sh_half_w": float(sh_half_w),
        "elbow_x": float(elbow_x),
        "wrist_x": float(wrist_x),
        "arm_len": float(arm_len),
        "arm_z": float(arm_z),
        "torso_len": float(torso_len),
        "neck_to_head": float(neck_to_head),
        "thigh_len": float(thigh_len),
        "shin_len": float(shin_len),
        "leg_len": float(leg_len),
    }


def base_body(objects):
    meshes = mesh_objects(objects)
    for obj in meshes:
        if obj.name.lower() == "body":
            return obj
    return max(meshes, key=lambda obj: len(obj.data.vertices))


def apply_chibi_reproportion(armature, base_meshes: list, names: dict, spec: dict) -> dict:
    """Rest-pose C0/C1-smooth anatomical reproportioning & Chibi Face Sculpting for true 3.2-4.2 head
    Chibi / Q-version avatars (大脑袋 + 高额头 + 低眼位 + 包子圆脸短下巴).
    Applies ONE exact continuous coordinate map W(x, y, z) identically to:
      - ALL base armature edit-bones (head & tail, preserving unit scale & hierarchy), and
      - ALL base meshes (Body, Face, Hair, etc.) INCLUDING EVERY Shape Key (Basis + all morph targets)
    so VRoid native Face BlendShapes (blink, aa/ih/ou/ee/oh, happy) and lookAt eye-tracking stay 100% intact!"""
    cfg = spec.get("chibi_reproportion") if isinstance(spec.get("chibi_reproportion"), dict) else {}
    body_enabled = bool(cfg.get("enabled", False))
    fs_raw = spec.get("chibi_face_sculpt") if isinstance(spec.get("chibi_face_sculpt"), dict) else (
        cfg.get("face_sculpt") if isinstance(cfg.get("face_sculpt"), dict) else None
    )
    if fs_raw is not None:
        face_sculpt_enabled = bool(fs_raw.get("enabled", True))
    elif body_enabled and cfg.get("face_sculpt") is not False:
        face_sculpt_enabled = True
        fs_raw = {}
    else:
        face_sculpt_enabled = False
        fs_raw = {}

    if not body_enabled and not face_sculpt_enabled:
        return {"applied": False}

    head_scale = float(cfg.get("head_scale", 1.24)) if body_enabled else 1.0
    head_width_scale = float(cfg.get("head_width_scale", 1.04)) if body_enabled else 1.0
    torso_z_scale = float(cfg.get("torso_z_scale", 0.88)) if body_enabled else 1.0
    leg_z_scale = float(cfg.get("leg_z_scale", 0.84)) if body_enabled else 1.0
    arm_len_scale = float(cfg.get("arm_len_scale", 0.86)) if body_enabled else 1.0
    hand_scale = float(cfg.get("hand_scale", 1.04)) if body_enabled else 1.0
    body_xy_scale = float(cfg.get("body_xy_scale", 1.00)) if body_enabled else 1.0

    # Chibi Face Sculpt params (visual-first baby-round anime face: wide round warm eyes, petite soft oval chin!)
    eye_enlarge = float(fs_raw.get("eye_enlarge", 1.14)) if face_sculpt_enabled else 1.0
    eye_scale_x_ovr = fs_raw.get("eye_scale_x")
    eye_scale_z_ovr = fs_raw.get("eye_scale_z")
    eye_drop_m = float(fs_raw.get("eye_drop_m", -0.008)) if face_sculpt_enabled else 0.0
    lower_face_scale = float(fs_raw.get("lower_face_scale", 0.72)) if face_sculpt_enabled else 1.0
    cranium_dome_scale = float(fs_raw.get("cranium_dome_scale", 1.00)) if face_sculpt_enabled else 1.0
    face_width_scale = float(fs_raw.get("face_width_scale", 0.82)) if face_sculpt_enabled else 1.0
    jaw_taper = float(fs_raw.get("jaw_taper", 0.91)) if face_sculpt_enabled else 1.0
    chin_round_lift = float(fs_raw.get("chin_round_lift", 0.005)) if face_sculpt_enabled else 0.0
    resting_expr_spec = fs_raw.get("resting_expression", "cute_smile") if face_sculpt_enabled else None

    if (
        abs(head_scale - 1.0) < 1e-4
        and abs(head_width_scale - 1.0) < 1e-4
        and abs(torso_z_scale - 1.0) < 1e-4
        and abs(leg_z_scale - 1.0) < 1e-4
        and abs(arm_len_scale - 1.0) < 1e-4
        and abs(hand_scale - 1.0) < 1e-4
        and abs(body_xy_scale - 1.0) < 1e-4
        and not face_sculpt_enabled
    ):
        return {"applied": False, "reason": "identity_params"}

    # Step 0: Optional cute resting expression baked cleanly into Face Basis (delta-compensated on Shape Keys!)
    resting_baked = {}
    face_obj_b = next((o for o in base_meshes if "face" in o.name.lower()), None)
    if face_sculpt_enabled and face_obj_b is not None and resting_expr_spec and resting_expr_spec != "none":
        RESTING_PRESETS = {
            "cute_smile": {
                "Fcl_MTH_Up": 0.52,
                "Fcl_MTH_Small": 0.35,
                "Fcl_MTH_Fun": 0.42,
                "Fcl_BRW_Fun": 0.20,
            },
            "open_happy": {
                "Fcl_MTH_Up": 0.55,
                "Fcl_MTH_Small": 0.38,
                "Fcl_MTH_A": 0.24,
                "Fcl_MTH_Fun": 0.40,
                "Fcl_HA_Hide": 0.85,
                "Fcl_BRW_Fun": 0.22,
            },
        }
        r_map = RESTING_PRESETS.get(str(resting_expr_spec).lower(), {}) if isinstance(resting_expr_spec, str) else (
            dict(resting_expr_spec) if isinstance(resting_expr_spec, dict) else {}
        )
        # Safety guardrail: NEVER bake Fcl_EYE_Close into Basis (causes 114% eyelid overshoot on Blink/Wink!)
        r_map = {k: v for k, v in r_map.items() if not k.startswith("Fcl_EYE_Close")}
        sk_f = face_obj_b.data.shape_keys
        if r_map and sk_f and sk_f.key_blocks:
            nv_f = len(face_obj_b.data.vertices)
            b_co = np.empty(nv_f * 3, dtype=np.float64)
            sk_f.key_blocks[0].data.foreach_get("co", b_co)
            b_pts = b_co.reshape(-1, 3)
            d_tot = np.zeros_like(b_pts)
            d_mth = np.zeros_like(b_pts)
            d_brw = np.zeros_like(b_pts)
            for kname, wval in r_map.items():
                kb = sk_f.key_blocks.get(kname)
                if kb is not None and abs(float(wval)) > 1e-4:
                    arr = np.empty(nv_f * 3, dtype=np.float64)
                    kb.data.foreach_get("co", arr)
                    dk = (arr.reshape(-1, 3) - b_pts) * float(wval)
                    d_tot += dk
                    if kname.startswith(("Fcl_MTH_", "Fcl_HA_")):
                        d_mth += dk
                    elif kname.startswith("Fcl_BRW_"):
                        d_brw += dk
                    resting_baked[kname] = float(wval)
            if resting_baked:
                new_b = b_pts + d_tot
                sk_f.key_blocks[0].data.foreach_set("co", new_b.astype(np.float32).ravel())
                face_obj_b.data.vertices.foreach_set("co", new_b.astype(np.float32).ravel())
                # Zero-overshoot composite clamping:
                # - Any Fcl_MTH_* / Fcl_HA_* key keeps its EXACT original mouth target (never adds d_mth twice!)
                # - Any Fcl_BRW_* key keeps its EXACT original brow target (never adds d_brw twice!)
                # - Any Fcl_ALL_* composite key keeps its EXACT original mouth & brow targets (zero 180% Cheerful overshoot!)
                # - Pure Fcl_EYE_* keys (Blink / Wink / Joy) shift cleanly by d_tot so mouth stays resting while eyes blink 100% natively!
                for kb in sk_f.key_blocks[1:]:
                    if kb.name in resting_baked:
                        continue
                    arr = np.empty(nv_f * 3, dtype=np.float64)
                    kb.data.foreach_get("co", arr)
                    orig_p = arr.reshape(-1, 3)
                    d_k = orig_p - b_pts
                    if kb.name.startswith("Fcl_ALL_"):
                        # Keep original mouth+brow target, preserve only non-mouth/non-brow offset if any
                        p_k = orig_p + (d_tot - d_mth - d_brw)
                    elif kb.name.startswith(("Fcl_MTH_", "Fcl_HA_")):
                        p_k = orig_p + (d_tot - d_mth)
                    elif kb.name.startswith("Fcl_BRW_"):
                        p_k = orig_p + (d_tot - d_brw)
                    else:
                        p_k = new_b + d_k
                    kb.data.foreach_set("co", p_k.astype(np.float32).ravel())
                face_obj_b.data.update()

    base_lo_b, base_hi_b = bounds(base_meshes)
    sole_z = float(base_lo_b.z)
    crown_z = float(base_hi_b.z)
    before_h = max(crown_z - sole_z, 0.1)

    hips_p = landmark(armature, names, "hips")
    neck_p = landmark(armature, names, "neck")
    head_p = landmark(armature, names, "head")
    l_sh = landmark(armature, names, "leftUpperArm")
    r_sh = landmark(armature, names, "rightUpperArm")
    l_ha = landmark(armature, names, "leftHand")
    r_ha = landmark(armature, names, "rightHand")

    hips_z = float(hips_p.z)
    neck_z = float(neck_p.z)
    head_z = float(head_p.z)
    head_y = float(head_p.y)
    cx = 0.5 * (float(l_sh.x) + float(r_sh.x))
    sh_x = 0.5 * (abs(float(l_sh.x) - cx) + abs(float(r_sh.x) - cx))
    wr_x = 0.5 * (abs(float(l_ha.x) - cx) + abs(float(r_ha.x) - cx))
    arm_z = 0.5 * (float(l_ha.z) + float(r_ha.z))
    arm_y = 0.5 * (float(l_sh.y) + float(r_sh.y))

    # Measure exact Face & EyeIris landmarks for 2D-Matched Chibi Face Sculpting
    F_b = world_coords_np(face_obj_b) if face_obj_b is not None else np.zeros((0, 3), dtype=np.float64)
    chin_z_raw = float(F_b[:, 2].min()) if len(F_b) >= 20 else (head_z - 0.04)
    eye_bot_raw = eye_top_raw = eye_cz_raw = eye_cx_abs_raw = eye_cy_raw = None
    if face_obj_b is not None and len(F_b) >= 20:
        iris_v = []
        for mi, mat in enumerate(face_obj_b.data.materials):
            if mat and "iris" in mat.name.lower():
                for p in face_obj_b.data.polygons:
                    if p.material_index == mi:
                        iris_v.extend(p.vertices)
        if len(iris_v) >= 12:
            ip = F_b[sorted(set(iris_v))]
            eye_bot_raw = float(ip[:, 2].min())
            eye_top_raw = float(ip[:, 2].max())
            eye_cz_raw = 0.5 * (eye_bot_raw + eye_top_raw)
            eye_cx_abs_raw = float(np.median(np.abs(ip[:, 0] - cx)))
            eye_cy_raw = float(np.median(ip[:, 1]))
    if eye_cz_raw is None:
        if "leftEye" in names and "rightEye" in names:
            eye_cz_raw = 0.5 * (float(landmark(armature, names, "leftEye").z) + float(landmark(armature, names, "rightEye").z))
            eye_cx_abs_raw = 0.5 * abs(float(landmark(armature, names, "leftEye").x) - float(landmark(armature, names, "rightEye").x))
            eye_cy_raw = float(landmark(armature, names, "leftEye").y)
        else:
            eye_cz_raw = chin_z_raw + 0.44 * max(crown_z - chin_z_raw, 0.16)
            eye_cx_abs_raw = 0.045
            eye_cy_raw = head_y - 0.08
        eye_bot_raw = eye_cz_raw - 0.030
        eye_top_raw = eye_cz_raw + 0.030
    cheek_hw_raw = (
        float(np.percentile(np.abs(F_b[F_b[:, 2] < eye_cz_raw, 0] - cx), 95))
        if len(F_b) >= 40 and np.any(F_b[:, 2] < eye_cz_raw)
        else 0.085
    )

    # Neck-to-head blend band sits strictly inside the neck column (below chin!) so 100% of Face/eyes/mouth
    # receive pure uniform/chibi-width affine scaling with zero jaw shear or eyeball offset.
    n2h = max(head_z - neck_z, 0.04)
    w_z0 = neck_z - 0.16 * n2h
    w_z1 = neck_z + 0.45 * n2h

    z_hips_new = sole_z + (hips_z - sole_z) * leg_z_scale
    z_neck_new = z_hips_new + (neck_z - hips_z) * torso_z_scale
    arm_z_new = z_hips_new + (arm_z - hips_z) * torso_z_scale if arm_z >= hips_z else sole_z + (arm_z - sole_z) * leg_z_scale
    chin_z_s = z_neck_new + (chin_z_raw - neck_z) * head_scale
    eye_bot_s = z_neck_new + (eye_bot_raw - neck_z) * head_scale
    eye_top_s = z_neck_new + (eye_top_raw - neck_z) * head_scale
    eye_cz_s = z_neck_new + (eye_cz_raw - neck_z) * head_scale
    eye_h_s = max(eye_top_s - eye_bot_s, 0.04)
    eye_cx_abs_s = eye_cx_abs_raw * head_scale * head_width_scale
    eye_cy_s = head_y + (eye_cy_raw - head_y) * head_scale
    crown_z_s = z_neck_new + (crown_z - neck_z) * head_scale
    eye_to_chin_s = max(eye_bot_s - chin_z_s, 0.04)
    eye_to_crown_s = max(crown_z_s - eye_cz_s, 0.04)
    cheek_hw_s = cheek_hw_raw * head_scale * head_width_scale

    # Target-ratio-driven automatic solving with visual-safe artist clamps (NEVER alien V-chin, NEVER wide pancake, NEVER vertical pill eyes!)
    eye_scale_x = float(eye_scale_x_ovr) if eye_scale_x_ovr is not None else 1.0
    eye_scale_z = float(eye_scale_z_ovr) if eye_scale_z_ovr is not None else 1.0
    if face_sculpt_enabled:
        head_h_s = max(crown_z_s - chin_z_s, 0.12)
        cur_eye_h_ratio = eye_h_s / head_h_s
        if ("target_eye_h_over_head" in fs_raw) and ("eye_enlarge" not in fs_raw):
            tgt_eh = float(fs_raw["target_eye_h_over_head"])
            eye_enlarge = float(np.clip(tgt_eh / max(cur_eye_h_ratio, 0.08), 0.98, 1.16))
        cur_chin_gap_ratio = eye_to_chin_s / max(eye_h_s * eye_enlarge, 0.03)
        if ("target_chin_gap_over_eye_h" in fs_raw) and ("lower_face_scale" not in fs_raw):
            tgt_cg = float(fs_raw["target_chin_gap_over_eye_h"])
            lower_face_scale = float(np.clip(tgt_cg / max(cur_chin_gap_ratio, 0.30), 0.70, 0.98))
        # Visual-safe face width solve: [0.80, 0.94] prevents both bloated pancake (>0.94) AND alien pointy chin (<0.80)!
        cur_face_w_ratio = (2.0 * cheek_hw_s) / head_h_s
        if ("target_face_w_over_head_h" in fs_raw) and ("face_width_scale" not in fs_raw):
            tgt_fw = float(fs_raw["target_face_w_over_head_h"])
            post_h_factor = 1.0 - (1.0 - lower_face_scale) * (eye_to_chin_s / head_h_s)
            face_width_scale = float(np.clip((tgt_fw * post_h_factor * 1.24) / max(cur_face_w_ratio, 0.25), 0.80, 0.94))
        # Guarantee WIDE cute anime eye aspect (scale_x compensates face_width_scale so eyes are always warm & round, never vertical pills!)
        if eye_scale_z_ovr is None:
            eye_scale_z = float(np.clip(eye_enlarge, 1.00, 1.16))
        if eye_scale_x_ovr is None:
            eye_scale_x = float(np.clip(eye_scale_z / max(face_width_scale, 0.78), 1.08, 1.36))
        log(
            f"chibi_face_sculpt solved: face_width_scale={face_width_scale:.3f} jaw_taper={jaw_taper:.3f} "
            f"eye_scale=({eye_scale_x:.3f}x, {eye_scale_z:.3f}z) lower_face_scale={lower_face_scale:.3f} "
            f"(cur_fw_ratio={cur_face_w_ratio:.3f}, cur_eye_h={cur_eye_h_ratio:.3f}, resting={resting_baked})"
        )

    before_head_h = max(crown_z - (neck_z + 0.15 * n2h), 0.10)
    before_ratio = before_h / before_head_h

    def warp_np(pts: np.ndarray) -> np.ndarray:
        P = np.asarray(pts, dtype=np.float64)
        x = P[:, 0]
        y = P[:, 1]
        z = P[:, 2]

        # 1. Continuous piecewise-linear Z scaling (legs -> torso -> head)
        z_new = np.where(
            z <= hips_z,
            sole_z + (z - sole_z) * leg_z_scale,
            np.where(
                z <= neck_z,
                z_hips_new + (z - hips_z) * torso_z_scale,
                z_neck_new + (z - neck_z) * head_scale,
            ),
        )

        # 2. Smooth C1 head weight (0 on body, 1 on entire chin/face/eyes/skull)
        th = np.clip((z - w_z0) / max(w_z1 - w_z0, 1e-5), 0.0, 1.0)
        wh = th * th * (3.0 - 2.0 * th)

        # 3. Body XY + arm shaft compression (keeping hands/fingers plump & undistorted!)
        dx = x - cx
        ax = np.abs(dx)
        sgn = np.where(dx >= 0.0, 1.0, -1.0)
        arm_band = np.clip(1.0 - np.abs(z - arm_z) / max(0.16 * before_h, 0.14), 0.0, 1.0)
        arm_band = arm_band * (1.0 - wh)

        # Piecewise arm X map: [0, sh_x] -> body_xy_scale; [sh_x, wr_x] -> arm_len_scale; [wr_x, +inf) -> hand_scale
        sh_x_new = sh_x * body_xy_scale
        wr_x_new = sh_x_new + max(wr_x - sh_x, 0.05) * arm_len_scale
        ax_arm = np.where(
            ax <= sh_x,
            ax * body_xy_scale,
            np.where(
                ax <= wr_x,
                sh_x_new + (ax - sh_x) * arm_len_scale,
                wr_x_new + (ax - wr_x) * hand_scale,
            ),
        )
        x_body = cx + sgn * (ax * body_xy_scale * (1.0 - arm_band) + ax_arm * arm_band)
        # Optional hand plumpness on Y/Z strictly past wrist
        hand_t = np.clip((ax - (wr_x - 0.015)) / 0.030, 0.0, 1.0) * arm_band
        y_body = (y - arm_y) * (body_xy_scale * (1.0 - hand_t) + hand_scale * hand_t) + arm_y
        z_new = z_new + hand_t * ((z_new - arm_z_new) * (hand_scale - 1.0))

        # 4. Head XY scaling around (cx, head_y) blended smoothly across neck
        x_head = cx + (x - cx) * (head_scale * head_width_scale)
        y_head = head_y + (y - head_y) * head_scale

        x_out = x_body * (1.0 - wh) + x_head * wh
        y_out = y_body * (1.0 - wh) + y_head * wh

        # 5. 2D-Matched Chibi Face Sculpting (小巧窄脸 + 大圆眼 + 紧凑精致圆下巴) — 100% C1 smooth & BlendShape-safe!
        if face_sculpt_enabled:
            # Face-full mask = 1.0 across 100% of chin/jaw/face (fades smoothly ONLY below chin on the neck!)
            face_z0 = min(z_neck_new - 0.025, chin_z_s - 0.040)
            face_z1 = chin_z_s - 0.004
            tf_mask = np.clip((z_new - face_z0) / max(face_z1 - face_z0, 0.020), 0.0, 1.0)
            w_face = tf_mask * tf_mask * (3.0 - 2.0 * tf_mask)

            # Broad head-front/mid mask so cheeks, temples & ears narrow together cleanly with ZERO step!
            front_w = np.clip(((head_y + 0.06 * head_scale) - y_out) / max(0.11 * head_scale, 0.05), 0.0, 1.0)
            front_w = front_w * front_w * (3.0 - 2.0 * front_w)

            # 5a. Narrow the face mask & bring eyes closer together FIRST (petite small face inside fluffy hair!)
            if abs(face_width_scale - 1.0) > 1e-4:
                low_w = np.clip(((eye_top_s + 0.14 * head_scale) - z_new) / max(0.12 * head_scale, 0.05), 0.0, 1.0)
                low_w = low_w * low_w * (3.0 - 2.0 * low_w) * w_face * front_w
                x_out = cx + (x_out - cx) * (1.0 + (face_width_scale - 1.0) * low_w)
            if abs(jaw_taper - 1.0) > 1e-4:
                u_jaw = np.clip((eye_bot_s - z_new) / max(eye_to_chin_s, 0.04), 0.0, 1.0)
                jaw_w = (u_jaw ** 1.20) * w_face * front_w
                x_out = cx + (x_out - cx) * (1.0 + (jaw_taper - 1.0) * jaw_w)

            # 5b. Wide cute anime eye enlargement around the NEW closer eye centers (warm wide-round eyes, never vertical pills!)
            if abs(eye_scale_x - 1.0) > 1e-4 or abs(eye_scale_z - 1.0) > 1e-4 or abs(eye_drop_m) > 1e-5:
                eye_cx_post = eye_cx_abs_s * face_width_scale
                r_ex = eye_h_s * 0.92
                r_ez = eye_h_s * 0.84
                r_ey = max(0.075 * head_scale, 0.05)
                for sx_e in (-1.0, 1.0):
                    ex_c = cx + sx_e * eye_cx_post
                    dx_e = x_out - ex_c
                    dz_e = z_new - eye_cz_s
                    dy_e = y_out - eye_cy_s
                    r2 = (dx_e / r_ex) ** 2 + (dz_e / r_ez) ** 2 + (dy_e / r_ey) ** 2
                    g_e = np.exp(-0.62 * r2) * w_face * front_w
                    x_out = x_out + dx_e * (eye_scale_x - 1.0) * g_e
                    z_new = z_new + dz_e * (eye_scale_z - 1.0) * g_e + (eye_drop_m * head_scale) * g_e

            # 5c. Compact lower face vertically (moderate floor >= 0.66 so chin stays cute oval, NEVER flat pancake!)
            if abs(lower_face_scale - 1.0) > 1e-4:
                below_e = np.clip(eye_bot_s - z_new, 0.0, eye_to_chin_s * 1.15)
                z_new = z_new + (1.0 - lower_face_scale) * below_e * w_face

            # 5d. Subtle vertical forehead lift above eyes
            if abs(cranium_dome_scale - 1.0) > 1e-4:
                dome_z0 = eye_top_s + 0.08 * eye_to_crown_s
                above_dome = np.maximum(0.0, z_new - dome_z0)
                td = np.clip(above_dome / max(0.45 * eye_to_crown_s, 0.04), 0.0, 1.0)
                wd = td * td * (3.0 - 2.0 * td)
                z_new = z_new + (cranium_dome_scale - 1.0) * above_dome * (0.65 + 0.35 * wd)

            # 5e. Very subtle chin-tip smoothing (keeps delicate rounded-V anime chin, zero flat bar!)
            if chin_round_lift > 1e-5:
                chin_post = chin_z_s + (1.0 - lower_face_scale) * eye_to_chin_s
                u_tz = np.clip(1.0 - (z_new - chin_post) / max(0.26 * eye_to_chin_s * lower_face_scale, 0.018), 0.0, 1.0)
                u_tx = np.clip(1.0 - np.abs(x_out - cx) / max(0.32 * cheek_hw_s * face_width_scale, 0.022), 0.0, 1.0)
                in_chin = (z_new >= chin_post - 0.015) & (z_new <= eye_bot_s)
                blunt_w = (u_tz * u_tz * (3.0 - 2.0 * u_tz)) * (u_tx * u_tx * (3.0 - 2.0 * u_tx)) * np.where(in_chin, 1.0, 0.0) * w_face * front_w
                z_new = z_new + (chin_round_lift * head_scale) * blunt_w

        return np.column_stack((x_out, y_out, z_new))

    # Apply W to every base mesh AND every shape key block (Basis + all Face/Body morph targets!)
    warped_meshes = []
    warped_shape_keys = 0
    for obj in base_meshes:
        me = obj.data
        mw = obj.matrix_world
        mw_inv = mw.inverted()
        nv = len(me.vertices)
        if nv == 0:
            continue
        if me.shape_keys and me.shape_keys.key_blocks:
            for kb in me.shape_keys.key_blocks:
                flat = np.empty(nv * 3, dtype=np.float64)
                kb.data.foreach_get("co", flat)
                pts_l = flat.reshape(-1, 3)
                # Local -> World -> Warp -> Local
                M = np.array(mw, dtype=np.float64)
                Mi = np.array(mw_inv, dtype=np.float64)
                pts_w = pts_l @ M[:3, :3].T + M[:3, 3]
                pts_w_new = warp_np(pts_w)
                pts_l_new = pts_w_new @ Mi[:3, :3].T + Mi[:3, 3]
                kb.data.foreach_set("co", pts_l_new.astype(np.float32).ravel())
                warped_shape_keys += 1
            # Keep base mesh vertices synced with Basis
            basis = me.shape_keys.key_blocks[0]
            bflat = np.empty(nv * 3, dtype=np.float32)
            basis.data.foreach_get("co", bflat)
            me.vertices.foreach_set("co", bflat)
        else:
            pts_w = world_coords_np(obj)
            write_coords_np(obj, warp_np(pts_w))
        me.update()
        warped_meshes.append(obj.name)

    # Apply the EXACT same W to every Armature edit-bone head & tail (preserving bone rolls & connections!)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    eb = armature.data.edit_bones
    amw = np.array(armature.matrix_world, dtype=np.float64)
    ami = np.array(armature.matrix_world.inverted(), dtype=np.float64)
    orig_connect = {b.name: bool(b.use_connect) for b in eb}
    orig_rolls = {b.name: float(b.roll) for b in eb}
    bone_names_list = [b.name for b in eb]
    heads_l = np.array([[b.head.x, b.head.y, b.head.z] for b in eb], dtype=np.float64)
    tails_l = np.array([[b.tail.x, b.tail.y, b.tail.z] for b in eb], dtype=np.float64)
    heads_w = heads_l @ amw[:3, :3].T + amw[:3, 3]
    tails_w = tails_l @ amw[:3, :3].T + amw[:3, 3]
    heads_w_new = warp_np(heads_w)
    tails_w_new = warp_np(tails_w)
    heads_l_new = heads_w_new @ ami[:3, :3].T + ami[:3, 3]
    tails_l_new = tails_w_new @ ami[:3, :3].T + ami[:3, 3]
    for b in eb:
        b.use_connect = False
    for idx, bname in enumerate(bone_names_list):
        b = eb[bname]
        b.head = Vector(heads_l_new[idx].tolist())
        t_vec = Vector(tails_l_new[idx].tolist())
        if (t_vec - b.head).length < 1e-4:
            t_vec = b.head + Vector((0.0, 0.0, 0.005))
        b.tail = t_vec
        b.roll = orig_rolls[bname]
    for bname, was_conn in orig_connect.items():
        if was_conn and eb[bname].parent is not None:
            if (eb[bname].head - eb[bname].parent.tail).length < 0.004:
                eb[bname].use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # Re-ground soles cleanly to Z = 0.000
    after_lo, after_hi = bounds(base_meshes)
    z_ground_shift = -float(after_lo.z)
    if abs(z_ground_shift) > 1e-5:
        for obj in base_meshes:
            me = obj.data
            nv = len(me.vertices)
            if nv == 0:
                continue
            mw = obj.matrix_world
            mw_inv = mw.inverted()
            M = np.array(mw, dtype=np.float64)
            Mi = np.array(mw_inv, dtype=np.float64)
            if me.shape_keys and me.shape_keys.key_blocks:
                for kb in me.shape_keys.key_blocks:
                    flat = np.empty(nv * 3, dtype=np.float64)
                    kb.data.foreach_get("co", flat)
                    pts_w = flat.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
                    pts_w[:, 2] += z_ground_shift
                    pts_l = pts_w @ Mi[:3, :3].T + Mi[:3, 3]
                    kb.data.foreach_set("co", pts_l.astype(np.float32).ravel())
                bflat = np.empty(nv * 3, dtype=np.float32)
                me.shape_keys.key_blocks[0].data.foreach_get("co", bflat)
                me.vertices.foreach_set("co", bflat)
            else:
                pts_w = world_coords_np(obj)
                pts_w[:, 2] += z_ground_shift
                write_coords_np(obj, pts_w)
            me.update()
        bpy.context.view_layer.objects.active = armature
        bpy.ops.object.mode_set(mode="EDIT")
        eb = armature.data.edit_bones
        dz_local = Vector((ami[:3, 2] * z_ground_shift).tolist())
        for b in eb:
            b.use_connect = False
        for b in eb:
            b.head = b.head + dz_local
            b.tail = b.tail + dz_local
        for bname, was_conn in orig_connect.items():
            if was_conn and eb[bname].parent is not None and (eb[bname].head - eb[bname].parent.tail).length < 0.004:
                eb[bname].use_connect = True
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        after_lo, after_hi = bounds(base_meshes)

    after_h = max(float(after_hi.z - after_lo.z), 0.1)
    neck_p_after = landmark(armature, names, "neck")
    head_p_after = landmark(armature, names, "head")
    after_head_h = max(float(after_hi.z) - (float(neck_p_after.z) + 0.15 * max(float(head_p_after.z - neck_p_after.z), 0.04)), 0.10)
    after_ratio = after_h / after_head_h
    report = {
        "applied": True,
        "params": {
            "head_scale": head_scale,
            "head_width_scale": head_width_scale,
            "torso_z_scale": torso_z_scale,
            "leg_z_scale": leg_z_scale,
            "arm_len_scale": arm_len_scale,
            "hand_scale": hand_scale,
            "body_xy_scale": body_xy_scale,
        },
        "before_height_m": round(before_h, 4),
        "after_height_m": round(after_h, 4),
        "before_head_ratio": round(before_ratio, 2),
        "after_head_ratio": round(after_ratio, 2),
        "warped_meshes": warped_meshes,
        "warped_shape_keys": warped_shape_keys,
        "warped_bones": len(bone_names_list),
    }
    log(
        f"chibi_reproportion: height {before_h:.3f}m -> {after_h:.3f}m, "
        f"head_ratio {before_ratio:.2f} -> {after_ratio:.2f} "
        f"(shape_keys={warped_shape_keys}, bones={len(bone_names_list)})"
    )
    return report


def resolve_module_asset(module: dict, workdir: Path) -> Path | None:
    """Resolve Stage 1 module path, ALWAYS preferring textured PBR output over raw untextured P2."""
    raw = module.get("asset") or module.get("model_file") or module.get("path")
    if raw:
        p = Path(raw)
        if not p.is_absolute():
            p = (workdir / p).resolve()
        if p.is_file():
            return p
    name = module["name"]
    mod_dir = workdir / "stage1" / name
    result_json = mod_dir / "module_result.json"
    if result_json.is_file():
        meta = read_json(result_json)
        for cand in (
            meta.get("model_file"),
            (meta.get("texture") or {}).get("model_file"),
            (meta.get("smart_uv") or {}).get("model_file"),
            (meta.get("p2") or {}).get("model_file"),
        ):
            if cand and Path(cand).is_file():
                return Path(cand)
    for sub in ("texture", "smart_uv", "p2"):
        sub_dir = mod_dir / sub
        if sub_dir.is_dir():
            files = sorted(
                (p for p in sub_dir.glob("**/*") if p.suffix.lower() in {".glb", ".fbx", ".gltf"}),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if files:
                return files[0]
    return None


def sample_vertex_colors(obj) -> tuple[np.ndarray, str | None]:
    """Sample active base-color image texture into per-vertex RGB array (vectorized)."""
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return np.ones((0, 3), dtype=np.float64), None
    outfit_imgs = []
    for mat in me.materials:
        if mat and mat.use_nodes and mat.node_tree:
            for nd in mat.node_tree.nodes:
                if nd.type == "TEX_IMAGE" and nd.image and nd.image.size[0] > 0:
                    if nd.image not in outfit_imgs:
                        outfit_imgs.append(nd.image)
    img = next((i for i in outfit_imgs if "base_color" in i.name.lower() or "albedo" in i.name.lower() or "color" in i.name.lower()), None)
    if img is None:
        img = next((i for i in outfit_imgs if i.colorspace_settings.name not in ("Non-Color", "Raw")), None)
    if img is None and outfit_imgs:
        img = outfit_imgs[0]
    if img is None or me.uv_layers.active is None:
        return np.ones((n, 3), dtype=np.float64) * 0.9, None

    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)

    n_loops = len(me.loops)
    uv = np.empty(n_loops * 2, dtype=np.float64)
    me.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(n_loops, 2)
    lv = np.empty(n_loops, dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    iu = np.clip((np.mod(uv[:, 0], 1.0) * w).astype(int), 0, w - 1)
    iv = np.clip((np.mod(uv[:, 1], 1.0) * h).astype(int), 0, h - 1)
    lc = px[iv, iu, :3].astype(np.float64)

    vcol = np.zeros((n, 3), dtype=np.float64)
    vcnt = np.zeros(n, dtype=np.float64)
    np.add.at(vcol, lv, lc)
    np.add.at(vcnt, lv, 1.0)
    vcol /= np.maximum(vcnt, 1.0)[:, None]
    del px
    return vcol, img.name


def rotate_z_np(pts: np.ndarray, deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return pts @ rot.T


def fit_outfit_body(obj, body, armature, names, module: dict, fit: dict) -> dict:
    """Landmark-locked T-pose fit: yaw verification, fingertip-span & sole Z=0 alignment,
    trunk-enclosure Y optimization, and ankle X taper."""
    P0 = world_coords_np(obj)
    BB = world_coords_np(body)
    bb_lo, bb_hi = BB.min(axis=0), BB.max(axis=0)
    cx = 0.5 * (bb_lo[0] + bb_hi[0])
    sole_z = float(bb_lo[2])

    l_hand = landmark(armature, names, "leftHand")
    r_hand = landmark(armature, names, "rightHand")
    hand_mid = 0.5 * (l_hand + r_hand)
    hips_p = landmark(armature, names, "hips")
    neck_p = landmark(armature, names, "neck")
    l_knee = landmark(armature, names, "leftLowerLeg")
    r_knee = landmark(armature, names, "rightLowerLeg")
    l_u_leg = landmark(armature, names, "leftUpperLeg")
    r_u_leg = landmark(armature, names, "rightUpperLeg")
    l_foot = landmark(armature, names, "leftFoot")
    r_foot = landmark(armature, names, "rightFoot")
    knee_z = 0.5 * (l_knee.z + r_knee.z)
    hip_z = 0.5 * (l_u_leg.z + r_u_leg.z)
    l_elbow = landmark(armature, names, "leftLowerArm")
    r_elbow = landmark(armature, names, "rightLowerArm")
    forearm_mid_x = 0.25 * (abs(l_elbow.x - cx) + abs(r_elbow.x - cx) + abs(l_hand.x - cx) + abs(r_hand.x - cx))

    anat = anatomy_metrics(armature, names, body)
    h_scale = anat["h_scale"]
    shin_len = anat["shin_len"]
    thigh_len = anat["thigh_len"]
    arm_len = anat["arm_len"]
    ankle_z = anat["ankle_z"]

    # Build sampled trunk (co, normal) points for trunk-enclosure yaw & Y search
    bme = body.data
    b_rot = body.matrix_world.to_3x3()
    trunk_pts = []
    for v in bme.vertices:
        w = body.matrix_world @ v.co
        if (hip_z - 0.04 * h_scale) < w.z < (neck_p.z - 0.02 * h_scale) and abs(w.x - cx) < forearm_mid_x * 0.55:
            trunk_pts.append((w, (b_rot @ v.normal).normalized()))
    step_t = max(1, len(trunk_pts) // 320)
    trunk_sample = trunk_pts[::step_t]

    polys = [tuple(p.vertices) for p in obj.data.polygons]
    platform_under = float(fit.get("platform_under_base_m", module.get("platform_under_base_m", 0.0)))
    ground = sole_z - platform_under
    depth_mult = float(fit.get("depth_multiplier", module.get("depth_multiplier", 1.0)))
    y_nudge = float(fit.get("y_nudge_m", module.get("y_nudge_m", 0.0)))
    z_scale_mult = float(fit.get("z_scale_mult", module.get("z_scale_mult", 1.0)))
    lock_x_to_span = bool(fit.get("lock_x_to_span", module.get("lock_x_to_span", False)))

    # Candidate yaw angles: spec rotation_deg[2] (default -90) vs +180 flip
    rot_cfg = fit.get("rotation_deg", module.get("rotation_deg", [0.0, 0.0, -90.0]))
    base_yaw = float(rot_cfg[2])
    # If raw mesh is already widest along X (|x| > |y| * 1.15), prefer 0 vs 180 unless locked
    raw_ext = P0.max(axis=0) - P0.min(axis=0)
    if not fit.get("lock_yaw", False):
        if raw_ext[0] > raw_ext[1] * 1.15 and abs(base_yaw % 180.0 - 90.0) < 15.0:
            base_yaw = 0.0
        elif raw_ext[1] > raw_ext[0] * 1.15 and abs(base_yaw % 180.0) < 15.0:
            base_yaw = -90.0

    def align_candidate(yaw_deg: float):
        Q = rotate_z_np(P0, yaw_deg)
        slo, shi = Q.min(axis=0), Q.max(axis=0)
        mid_x = 0.5 * (slo[0] + shi[0])
        half_x = max(0.5 * (shi[0] - slo[0]), 1e-4)
        # Check if outfit actually has outstretched T-pose arms
        has_tpose_arms = (shi[0] - slo[0]) > 0.72 * (shi[2] - slo[2])
        if has_tpose_arms:
            sx = (bb_hi[0] - bb_lo[0]) / (2.0 * half_x)
            distal = np.abs(Q[:, 0] - mid_x) > (0.89 * half_x)
            src_hand = np.median(Q[distal], axis=0) if distal.any() else np.array([mid_x, 0.5 * (slo[1] + shi[1]), slo[2] + 0.85 * (shi[2] - slo[2])])
            sz = (hand_mid.z - ground) / max(src_hand[2] - slo[2], 1e-4)
            if abs(z_scale_mult - 1.0) > 1e-6:
                sz *= z_scale_mult
            # Keep vertical height locked from ground (Z=0) to hand_mid.z so shoes NEVER float off the floor!
            # Only clamp aspect ratio by adjusting sx toward sz (within +-12%) when fingertip span differs slightly
            # (unless lock_x_to_span is enabled for loose outerwear so vertical stretch never bloats torso/shoulder width).
            if not lock_x_to_span and (sz / sx < 0.90 or sz / sx > 1.12):
                sx = float(np.clip(sx, sz * 0.88, sz * 1.12))
            Q2 = np.empty_like(Q)
            Q2[:, 0] = (Q[:, 0] - mid_x) * sx + cx
            Q2[:, 1] = (Q[:, 1] - src_hand[1]) * sx * depth_mult + hand_mid.y
            if abs(z_scale_mult - 1.0) > 1e-6:
                Q2[:, 2] = (Q[:, 2] - slo[2]) * sz + ground
            else:
                Q2[:, 2] = (Q[:, 2] - src_hand[2]) * sz + hand_mid.z
        else:
            target_h = float(fit.get("fit_by_height", module.get("fit_by_height") or (neck_p.z - ground)))
            sx = sz = target_h / max(shi[2] - slo[2], 1e-4)
            Q2 = np.empty_like(Q)
            Q2[:, 0] = (Q[:, 0] - mid_x) * sx + cx
            Q2[:, 1] = (Q[:, 1] - 0.5 * (slo[1] + shi[1])) * sx * depth_mult + hips_p.y
            Q2[:, 2] = (Q[:, 2] - slo[2]) * sz + ground

        # Foot-toe direction check: in VRoid (-Y forward), boots/toes extend toward -Y relative to lower calves!
        foot_top_z = max(ground + 0.05 * h_scale, ankle_z + 0.02 * shin_len)
        calf_lo_z = ankle_z + 0.12 * shin_len
        calf_hi_z = ankle_z + 0.60 * shin_len
        foot_band = Q2[:, 2] < foot_top_z
        calf_band = (Q2[:, 2] > calf_lo_z) & (Q2[:, 2] < calf_hi_z)
        toe_forward_score = 0.0
        if foot_band.any() and calf_band.any():
            # Positive when foot median Y is forward (-Y) of calf median Y
            toe_forward_score = float(np.median(Q2[calf_band, 1]) - np.median(Q2[foot_band, 1]))

        # Front-to-back Y alignment:
        # On pixel-locked T-pose meshes, align directly using hands + mid-thighs median Y (<1 mm error on both arms & legs!)
        if has_tpose_arms:
            limb_dys = []
            # 1. Distal hands Y delta
            q_hand_m = np.abs(Q2[:, 0] - cx) > max(abs(l_hand.x - cx), abs(r_hand.x - cx)) * 0.92
            b_hand_m = np.abs(BB[:, 0] - cx) > max(abs(l_hand.x - cx), abs(r_hand.x - cx)) * 0.92
            if q_hand_m.any() and b_hand_m.any():
                limb_dys.append(float(np.median(BB[b_hand_m, 1]) - np.median(Q2[q_hand_m, 1])))
            # 2. Mid-thighs Y delta (below hips, above knee)
            th_x_lim = max(anat["sh_half_w"] * 1.35, 0.12 * h_scale)
            q_th_m = (Q2[:, 2] > knee_z + 0.06 * thigh_len) & (Q2[:, 2] < hip_z - 0.38 * thigh_len) & (np.abs(Q2[:, 0] - cx) < th_x_lim)
            b_th_m = (BB[:, 2] > knee_z + 0.06 * thigh_len) & (BB[:, 2] < hip_z - 0.38 * thigh_len) & (np.abs(BB[:, 0] - cx) < th_x_lim)
            if q_th_m.sum() >= 20 and b_th_m.sum() >= 20:
                limb_dys.append(float(np.median(BB[b_th_m, 1]) - np.median(Q2[q_th_m, 1])))
            best_dy = float(np.clip(np.mean(limb_dys), -0.025, 0.025)) if limb_dys else 0.0
            tree = BVHTree.FromPolygons([tuple(q) for q in Q2], polys)
            trunk_ok = 0
            for co, n in trunk_sample:
                q = Vector((co.x, co.y - best_dy, co.z))
                if tree.ray_cast(q + n * 0.0005, n, 0.24)[0] is not None:
                    trunk_ok += 1
        else:
            tree = BVHTree.FromPolygons([tuple(q) for q in Q2], polys)

            def score_dy(dy: float) -> int:
                ok = 0
                for co, n in trunk_sample:
                    q = Vector((co.x, co.y - dy, co.z))
                    if tree.ray_cast(q + n * 0.0005, n, 0.24)[0] is None:
                        continue
                    hit = tree.ray_cast(q, -n, 0.09)
                    if hit[0] is None or hit[1].dot(n) <= 0.2:
                        ok += 1
                return ok

            shifts = np.linspace(-0.08, 0.08, 17)
            counts = np.array([score_dy(float(d)) for d in shifts], dtype=float)
            c0 = float(np.interp(0.0, shifts, counts))
            best_max = float(counts.max())
            if c0 >= best_max * 0.96:
                best_dy = 0.0
            else:
                good = shifts[counts >= best_max * 0.96]
                best_dy = float(0.5 * (good.min() + good.max()))
            trunk_ok = float(np.interp(best_dy, shifts, counts))
        Q2[:, 1] += best_dy + y_nudge
        return {
            "yaw_deg": yaw_deg,
            "Q": Q2,
            "scale_x": float(sx),
            "scale_z": float(sz),
            "dy": float(best_dy),
            "trunk_inside": float(trunk_ok),
            "trunk_total": len(trunk_sample),
            "toe_forward_m": float(toe_forward_score),
            "has_tpose_arms": bool(has_tpose_arms),
        }

    cands = [align_candidate(base_yaw)]
    if not fit.get("lock_yaw", False):
        cands.append(align_candidate(base_yaw + 180.0))
    for c in cands:
        log(
            f"yaw candidate {c['yaw_deg']:.1f} deg: trunk {c['trunk_inside']:.0f}/{c['trunk_total']}, "
            f"dy={c['dy']*1000:+.1f}mm, toe_fwd={c['toe_forward_m']*1000:+.1f}mm"
        )
    if len(cands) == 2:
        # Strongly prefer toes pointing forward (-Y) when clearly distinguishable (>8mm)
        if cands[1]["toe_forward_m"] > cands[0]["toe_forward_m"] + 0.008 and cands[1]["toe_forward_m"] > 0.005:
            chosen = cands[1]
        elif cands[0]["toe_forward_m"] > cands[1]["toe_forward_m"] + 0.008 and cands[0]["toe_forward_m"] > 0.005:
            chosen = cands[0]
        else:
            chosen = max(cands, key=lambda item: item["trunk_inside"])
    else:
        chosen = cands[0]

    P = chosen["Q"].copy()

    # Optional explicit scale / translation overrides from character_spec.json
    extra_scale = fit.get("scale", 1.0)
    if isinstance(extra_scale, (list, tuple)):
        es = np.array([float(v) for v in extra_scale], dtype=np.float64)
        pivot = np.array([cx, hips_p.y, ground], dtype=np.float64)
        P = (P - pivot) * es + pivot
    elif abs(float(extra_scale) - 1.0) > 1e-6:
        pivot = np.array([cx, hips_p.y, ground], dtype=np.float64)
        P = (P - pivot) * float(extra_scale) + pivot

    # Ankle X-alignment with linear taper through knee to hip (centers slouch warmers & boots on VRoid legs!)
    # Guard against inward shoe nudge pushing inner soles across midline X=cx (which causes L/R shoe weight cross-bleed!).
    foot_fit = {}
    left_sign = 1.0 if l_foot.x >= cx else -1.0
    for side, foot_pt, sign in (("left", l_foot, left_sign), ("right", r_foot, -left_sign)):
        low = ((P[:, 0] - cx) * sign > 0.01 * h_scale) & (P[:, 2] > ground + 0.55 * max(ankle_z - ground, 0.04)) & (P[:, 2] < ankle_z + 0.48 * shin_len)
        if low.any():
            ax = float(np.median(P[low, 0]))
            dx = float(np.clip(foot_pt.x - ax, -0.032 * h_scale, 0.032 * h_scale))
            shoe_band = ((P[:, 0] - cx) * sign > 0.0) & (P[:, 2] < ankle_z + 0.35 * shin_len)
            if shoe_band.any() and (dx * sign < 0.0):
                inner_clear = float(np.min((P[shoe_band, 0] - cx) * sign))
                max_inward = max(0.0, inner_clear - 0.005)
                if abs(dx) > max_inward:
                    dx = -sign * max_inward
            falloff = np.interp(P[:, 2], [ground, knee_z, max(hip_z, knee_z + 0.06 * h_scale)], [1.0, 0.72, 0.0])
            mask_side = ((P[:, 0] - cx) * sign > 0.0)
            P[:, 0] += mask_side * falloff * dx
            foot_fit[side] = {"source_x_m": round(ax, 4), "ankle_x_m": round(float(foot_pt.x), 4), "nudge_m": round(dx, 4)}

    # Apply declarative translation override
    trans = fit.get("translation", module.get("translation", [0.0, 0.0, 0.0]))
    if any(abs(float(v)) > 1e-7 for v in trans):
        P += np.array([float(v) for v in trans], dtype=np.float64)

    # Optional gentle upper-skirt X-waist slimming so wide Victorian bell skirts keep natural hand clearance in 68-deg standing pose!
    skirt_x_slim = float(fit.get("skirt_upper_x_scale", module.get("skirt_upper_x_scale", 1.0)))
    if abs(skirt_x_slim - 1.0) > 1e-4:
        z_mid_sk = float(hips_p.z) - 0.10 * h_scale
        z_hw = 0.20 * h_scale
        tz_sk = np.clip(1.0 - np.abs(P[:, 2] - z_mid_sk) / z_hw, 0.0, 1.0)
        tz_sk = tz_sk * tz_sk * (3.0 - 2.0 * tz_sk)
        r_out = np.abs(P[:, 0] - cx)
        tr_sk = np.clip((r_out - 0.14 * h_scale) / (0.08 * h_scale), 0.0, 1.0)
        w_sk = tz_sk * tr_sk
        P[:, 0] = cx + (P[:, 0] - cx) * (1.0 + w_sk * (skirt_x_slim - 1.0))

    # Clamp boot sole cleanly to Z = sole_z (0.0) when clamp_sole_z is enabled (default True when platform_under==0)
    if fit.get("clamp_sole_z", platform_under == 0.0):
        z_shift = sole_z - float(P[:, 2].min())
        if abs(z_shift) < 0.05 * h_scale:
            P[:, 2] += z_shift

    # Coaxial arm/sleeve Y+Z alignment onto VRoid UpperArm -> LowerArm -> Hand bone axis!
    # Prevents slim fitted sleeves from sitting 1-2 cm lower/behind the VRoid wrist/hand after sole clamping.
    # For baggy oversized sleeves (sleeve_align_mode="top_surface"), aligns the UPPER sleeve surface cleanly onto
    # the top of the arm bone (+sleeve_top_clearance_m) so gravity-draped sleeve fabric hangs BELOW the arm instead
    # of pushing the shoulder/sleeve top up toward the chin (which rotates outward into wide linebacker shoulders in A/standing pose!).
    arm_fit = {}
    if chosen["has_tpose_arms"] and fit.get("align_sleeves_to_arms", True):
        l_sh = landmark(armature, names, "leftUpperArm")
        r_sh = landmark(armature, names, "rightUpperArm")
        arm_z = 0.5 * (l_hand.z + r_hand.z)
        arm_y = 0.5 * (l_hand.y + r_hand.y)
        sh_x = 0.5 * (abs(l_sh.x - cx) + abs(r_sh.x - cx))
        wrist_x = 0.5 * (abs(l_hand.x - cx) + abs(r_hand.x - cx))
        sleeve_mode = str(fit.get("sleeve_align_mode", module.get("sleeve_align_mode", "median"))).lower()
        top_clear = float(fit.get("sleeve_top_clearance_m", module.get("sleeve_top_clearance_m", 0.032 * h_scale)))
        top_pct = float(fit.get("sleeve_top_percentile", module.get("sleeve_top_percentile", 95.0)))
        ramp_start = float(fit.get("sleeve_ramp_start_m", module.get("sleeve_ramp_start_m", 0.032 * h_scale)))
        ramp_width = float(fit.get("sleeve_ramp_width_m", module.get("sleeve_ramp_width_m", 0.30 * arm_len)))
        z_below = float(fit.get("sleeve_z_below_m", module.get("sleeve_z_below_m", 0.165 * h_scale)))
        for side, ha_pt, sh_pt, sign in (("left", l_hand, l_sh, left_sign), ("right", r_hand, r_sh, -left_sign)):
            sx_side = (P[:, 0] - cx) * sign
            if sleeve_mode == "top_surface":
                arm_band = (sx_side > sh_x + 0.15 * arm_len) & (sx_side < wrist_x - 0.015 * h_scale) & (P[:, 2] > arm_z - z_below) & (P[:, 2] < arm_z + 0.12 * h_scale)
                if arm_band.sum() >= 30:
                    med_y = float(np.median(P[arm_band, 1]))
                    top_z = float(np.percentile(P[arm_band, 2], top_pct))
                    target_top_z = float(ha_pt.z) + top_clear
                    dy_arm = float(np.clip(ha_pt.y - med_y, -0.030 * h_scale, 0.030 * h_scale))
                    dz_arm = float(np.clip(target_top_z - top_z, -0.045 * h_scale, 0.060 * h_scale))
                    # Smoothstep ramp outboard from shoulder cap so collar/torso stay locked and shoulder slopes softly!
                    tx_lin = np.clip((sx_side - (sh_x + ramp_start)) / max(ramp_width, 0.03 * h_scale), 0.0, 1.0)
                    t_x = tx_lin * tx_lin * (3.0 - 2.0 * tx_lin)
                    t_z = np.clip(1.0 - np.maximum(0.0, (arm_z - z_below) - P[:, 2]) / (0.070 * h_scale), 0.0, 1.0)
                    # Keep rear draped hood corners (behind arm_y + 0.038*h_scale, medial to sh_x + 0.068*h_scale) untouched by sleeve lift
                    hood_guard = np.where((P[:, 1] > arm_y + 0.038 * h_scale) & (sx_side < sh_x + 0.068 * h_scale), 0.0, 1.0)
                    w_arm = t_x * t_z * hood_guard
                    P[:, 1] += w_arm * dy_arm
                    P[:, 2] += w_arm * dz_arm
                    # Distal wrist cuff top safety lift so bare VRoid wrist top never pokes through a drooping cuff
                    cuff_band = (sx_side > wrist_x - 0.065 * h_scale) & (sx_side < wrist_x + 0.025 * h_scale) & (P[:, 2] > arm_z - z_below) & (P[:, 2] < arm_z + 0.12 * h_scale)
                    dz_cuff = 0.0
                    if cuff_band.sum() >= 15:
                        cuff_top = float(np.percentile(P[cuff_band, 2], 95.0))
                        min_cuff_top = float(ha_pt.z) + min(top_clear, 0.028 * h_scale)
                        if cuff_top < min_cuff_top:
                            dz_cuff = float(np.clip(min_cuff_top - cuff_top, 0.0, 0.022 * h_scale))
                            tc_lin = np.clip((sx_side - (wrist_x - 0.18 * h_scale)) / (0.13 * h_scale), 0.0, 1.0)
                            w_cuff = (tc_lin * tc_lin * (3.0 - 2.0 * tc_lin)) * t_z
                            P[:, 2] += w_cuff * dz_cuff
                    arm_fit[side] = {
                        "mode": "top_surface",
                        "src_y_topz": [round(med_y, 4), round(top_z, 4)],
                        "target_y_topz": [round(float(ha_pt.y), 4), round(target_top_z, 4)],
                        "nudge_yz_m": [round(dy_arm, 4), round(dz_arm, 4)],
                        "cuff_lift_m": round(dz_cuff, 4),
                    }
            else:
                arm_band = (sx_side > sh_x + 0.15 * arm_len) & (sx_side < wrist_x - 0.015 * h_scale) & (np.abs(P[:, 2] - arm_z) < 0.11 * h_scale)
                if arm_band.sum() >= 30:
                    med_y = float(np.median(P[arm_band, 1]))
                    med_z = float(np.median(P[arm_band, 2]))
                    dy_arm = float(np.clip(ha_pt.y - med_y, -0.030 * h_scale, 0.030 * h_scale))
                    dz_arm = float(np.clip(ha_pt.z - med_z, -0.035 * h_scale, 0.035 * h_scale))
                    # Smoothly ramp from 0 at shoulder cap to 1 along upper arm / forearm / wrist, zero effect below armpit
                    t_x = np.clip((sx_side - (sh_x + 0.015 * h_scale)) / (0.075 * h_scale), 0.0, 1.0)
                    t_z = np.clip(1.0 - np.maximum(0.0, np.abs(P[:, 2] - arm_z) - 0.085 * h_scale) / (0.065 * h_scale), 0.0, 1.0)
                    w_arm = t_x * t_z
                    P[:, 1] += w_arm * dy_arm
                    P[:, 2] += w_arm * dz_arm
                    arm_fit[side] = {
                        "src_yz": [round(med_y, 4), round(med_z, 4)],
                        "bone_yz": [round(float(ha_pt.y), 4), round(float(ha_pt.z), 4)],
                        "nudge_yz_m": [round(dy_arm, 4), round(dz_arm, 4)],
                    }

    write_coords_np(obj, P)
    return {
        "yaw_deg": chosen["yaw_deg"],
        "scale_x": round(chosen["scale_x"], 4),
        "scale_z": round(chosen["scale_z"], 4),
        "dy_m": round(chosen["dy"], 4),
        "toe_forward_m": round(chosen["toe_forward_m"], 4),
        "has_tpose_arms": chosen["has_tpose_arms"],
        "foot_fit": foot_fit,
        "arm_fit": arm_fit,
        "sole_z_m": round(float(P[:, 2].min()), 4),
    }


def strip_generated_skin(obj, body, armature, names, module: dict) -> dict:
    """Strip generated mannequin skin (bare arms/hands, neck stump, optional bare thighs/knees)
    while preserving puff sleeves, pearl wrist bracelets, skirt ruffles, slouch warmers, and boots."""
    if not module.get("strip_skin", False):
        return {"stripped_faces": 0, "skipped": True}

    cfg = dict(module.get("skin_strip") or {})
    do_arms = bool(cfg.get("strip_arms", True))
    do_neck = bool(cfg.get("strip_neck", True))
    do_legs = bool(cfg.get("strip_bare_legs", False))
    do_midriff = bool(cfg.get("strip_midriff", bool(module.get("midriff_exposed", False))))
    protect_bracelets = bool(cfg.get("preserve_wrist_bracelets", True))
    raw_arm_sides = cfg.get("strip_arm_sides")
    arm_sides = {str(s).lower() for s in raw_arm_sides} if raw_arm_sides is not None else {"left", "right"}
    raw_sample_sides = cfg.get("skin_sample_arm_sides")
    sample_sides = {str(s).lower() for s in raw_sample_sides} if raw_sample_sides is not None else arm_sides

    me = obj.data
    P = world_coords_np(obj)
    N = len(P)
    if N == 0:
        return {"stripped_faces": 0}

    # Base body BVH for distance & signed normal offset
    bme = body.data
    bme.calc_loop_triangles()
    b_verts = [body.matrix_world @ v.co for v in bme.vertices]
    b_tris = [tuple(t.vertices) for t in bme.loop_triangles]
    bvh = BVHTree.FromPolygons(b_verts, b_tris, all_triangles=True)

    d_body = np.empty(N, dtype=np.float64)
    s_dist = np.empty(N, dtype=np.float64)
    for i in range(N):
        loc, nrm, _, d = bvh.find_nearest(Vector(P[i]))
        d_body[i] = d
        s_dist[i] = float((Vector(P[i]) - loc).dot(nrm))

    vcol, tex_name = sample_vertex_colors(obj)

    # Anatomical landmarks
    l_sh = landmark(armature, names, "leftUpperArm")
    r_sh = landmark(armature, names, "rightUpperArm")
    l_el = landmark(armature, names, "leftLowerArm")
    r_el = landmark(armature, names, "rightLowerArm")
    l_ha = landmark(armature, names, "leftHand")
    r_ha = landmark(armature, names, "rightHand")
    hips_p = landmark(armature, names, "hips")
    chest_p = landmark(armature, names, "chest")
    neck_p = landmark(armature, names, "neck")
    l_kn = landmark(armature, names, "leftLowerLeg")
    r_kn = landmark(armature, names, "rightLowerLeg")
    l_ft = landmark(armature, names, "leftFoot")
    r_ft = landmark(armature, names, "rightFoot")

    anat = anatomy_metrics(armature, names, body)
    h_scale = anat["h_scale"]
    arm_len = anat["arm_len"]
    neck_to_head = anat["neck_to_head"]
    shin_len = anat["shin_len"]
    torso_len = anat["torso_len"]

    cx = 0.5 * (l_sh.x + r_sh.x)
    arm_z = 0.5 * (l_ha.z + r_ha.z)
    sh_x = 0.5 * (abs(l_sh.x - cx) + abs(r_sh.x - cx))
    elbow_x = 0.5 * (abs(l_el.x - cx) + abs(r_el.x - cx))
    wrist_x = 0.5 * (abs(l_ha.x - cx) + abs(r_ha.x - cx))
    knee_z = 0.5 * (l_kn.z + r_kn.z)
    ankle_z = 0.5 * (l_ft.z + r_ft.z)

    xa = np.abs(P[:, 0] - cx)
    half_span = max(float(xa.max()), 0.3)
    left_sign = 1.0 if l_sh.x >= cx else -1.0
    arm_side_mask = np.zeros(N, dtype=bool)
    if "left" in arm_sides:
        arm_side_mask |= ((P[:, 0] - cx) * left_sign >= 0.0)
    if "right" in arm_sides:
        arm_side_mask |= ((P[:, 0] - cx) * (-left_sign) >= 0.0)
    sample_side_mask = np.zeros(N, dtype=bool)
    if "left" in sample_sides:
        sample_side_mask |= ((P[:, 0] - cx) * left_sign >= 0.0)
    if "right" in sample_sides:
        sample_side_mask |= ((P[:, 0] - cx) * (-left_sign) >= 0.0)

    # Sample reference skin color strictly from bare distal fingertips (bare skin_sample_arm_sides only)
    arm_band = np.abs(P[:, 2] - arm_z) < 0.115
    tip_mask = arm_band & sample_side_mask & (xa > max(wrist_x + 0.015, 0.88 * half_span))
    if tip_mask.sum() >= 10:
        skin_ref = np.median(vcol[tip_mask], axis=0)
    else:
        skin_ref = np.array([0.96, 0.88, 0.84], dtype=np.float64)

    r_ch = np.maximum(vcol[:, 0], 1e-4)
    gr, br = vcol[:, 1] / r_ch, vcol[:, 2] / r_ch
    ref_gr = skin_ref[1] / max(skin_ref[0], 1e-4)
    ref_br = skin_ref[2] / max(skin_ref[0], 1e-4)
    tol_gr = float(cfg.get("color_tol_gr", 0.09))
    tol_br = float(cfg.get("color_tol_br", 0.13))
    tol_rgb = float(cfg.get("color_tol_rgb", 0.24))
    color_ok = (
        (np.abs(gr - ref_gr) < tol_gr)
        & (np.abs(br - ref_br) < tol_br)
        & (vcol[:, 0] > 0.42)
        & (np.linalg.norm(vcol - skin_ref, axis=1) < tol_rgb)
    )
    # Protect distinctly sky-blue / cool-tinted / neutral-white fabric when sampled skin is warm peach
    color_ok &= (vcol[:, 2] <= vcol[:, 0] + 0.015)
    ref_warmth = float(skin_ref[0] - skin_ref[2])
    if ref_warmth > 0.035:
        color_ok &= ((vcol[:, 0] - vcol[:, 2]) > max(0.015, 0.32 * ref_warmth))

    # Adjacency & open boundary vertices
    E = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    adj = [[] for _ in range(N)]
    for a, b in E:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))

    # A. Protect wrist bracelets (beaded/raised torus around wrist)
    protected = np.zeros(N, dtype=bool)
    if protect_bracelets:
        wrist_zone = arm_band & (xa > wrist_x - 0.075) & (xa < wrist_x + 0.022)
        # Bracelet beads bulge outward beyond the bare wrist surface (s_dist > 6.5 mm)
        # or have crisp neutral-white color distinct from warmer peach skin
        bulge_thresh = float(cfg.get("bracelet_bulge_m", 0.0065))
        bracelet_seed = wrist_zone & (s_dist > bulge_thresh)
        # Keep only compact ring clusters near the wrist (so a stray thick hand lump isn't mistaken)
        if bracelet_seed.sum() >= 12:
            protected |= bracelet_seed
            # Dilate 2 edge hops onto adjacent protruding/inner-bead vertices so the bracelet stays solid
            for _ in range(2):
                add = [b for a in np.flatnonzero(protected) for b in adj[int(a)] if wrist_zone[b] and s_dist[b] > 0.0025]
                if not add:
                    break
                protected[add] = True

    # B. Build candidate bare-skin mask across enabled anatomical zones
    raw_skin = np.zeros(N, dtype=bool)
    arm_skin_count = neck_skin_count = leg_skin_count = 0

    if do_arms and arm_sides:
        # 1. Distal hands/fingers beyond wrist on bare-hand/gloved-hand sides are ALWAYS stripped
        hand_off = float(cfg.get("distal_hand_offset_m", 0.012))
        gloved_sides = {str(s).lower() for s in (cfg.get("gloved_hand_sides") or [])}
        gloved_mask = np.zeros(N, dtype=bool)
        if "left" in gloved_sides:
            gloved_mask |= ((P[:, 0] - cx) * left_sign >= 0.0)
        if "right" in gloved_sides:
            gloved_mask |= ((P[:, 0] - cx) * (-left_sign) >= 0.0)
        # On gloved sides, strip cleanly right past the wrist cuff (never keep torn thumb-base remnants via bracelet protection!)
        gloved_off = float(cfg.get("gloved_hand_cut_offset_m", 0.002))
        distal_bare = arm_band & arm_side_mask & (~gloved_mask) & (xa > wrist_x + hand_off) & (~protected)
        distal_gloved = arm_band & arm_side_mask & gloved_mask & (xa > wrist_x + gloved_off)
        distal_hand = distal_bare | distal_gloved
        # 2. Forearm & bare upper arm skin hugging VRoid arm tightly (disabled for long-sleeve outfits via strip_forearm: false)
        do_forearm = bool(cfg.get("strip_forearm", True))
        if do_forearm:
            sleeve_guard_x = float(cfg.get("sleeve_guard_x_m", sh_x + 0.105 * arm_len))
            tight_arm_skin = arm_band & arm_side_mask & (xa > sleeve_guard_x) & (~protected) & color_ok & (d_body < 0.016 * h_scale) & (s_dist < 0.012 * h_scale)
            # Also catch shaded underside of bare forearm past elbow (away from puff sleeves)
            forearm_tube = arm_band & arm_side_mask & (xa > elbow_x + 0.010 * h_scale) & (~protected) & (d_body < 0.013 * h_scale) & (s_dist < 0.009 * h_scale)
            arm_cand = distal_hand | tight_arm_skin | forearm_tube
        else:
            # Long-sleeve outfit: strip ONLY generated hands past wrist cuff on bare-hand sides so sleeves stay 100% intact
            arm_cand = distal_hand
        raw_skin |= arm_cand
        arm_skin_count = int(arm_cand.sum())

    if do_neck:
        head_p_nk = landmark(armature, names, "head")
        if "neck_cut_z_m" in cfg:
            neck_cut_z = float(cfg["neck_cut_z_m"])
        elif "neck_cut_rel_neck_m" in cfg:
            neck_cut_z = float(neck_p.z) + float(cfg["neck_cut_rel_neck_m"]) * h_scale
        else:
            neck_cut_z = float(neck_p.z) - 0.42 * neck_to_head
        # Strip pale skin-colored mannequin neck stump above neck_cut_z; NEVER force-strip dark/colored high-collar cloth!
        if "neck_force_z_m" in cfg:
            force_z = float(cfg["neck_force_z_m"])
        elif "neck_force_rel_neck_m" in cfg:
            force_z = float(neck_p.z) + float(cfg["neck_force_rel_neck_m"]) * h_scale
        else:
            force_z = max(float(neck_p.z) + 0.78 * neck_to_head, float(head_p_nk.z) - 0.33 * neck_to_head)
        is_dark_cloth = vcol.max(axis=1) < 0.42
        neck_max_x = float(cfg.get("neck_max_x_m", 0.062 * h_scale))
        force_cap = (xa < neck_max_x) & (P[:, 2] > force_z) & (d_body < 0.045 * h_scale)
        neck_cand = ((xa < neck_max_x) & (P[:, 2] > neck_cut_z) & (d_body < 0.022 * h_scale) & (~is_dark_cloth) & color_ok) | force_cap
        if cfg.get("clean_collar_rim", False):
            # Catch ONLY warm-peach pink skin triangles hugging the top rim of a dark high collar (never white/ivory cloth!)
            rim_cand = (
                (xa < min(neck_max_x + 0.008, 0.072 * h_scale))
                & (P[:, 2] > neck_cut_z - 0.010 * h_scale)
                & (d_body < 0.028 * h_scale)
                & (~is_dark_cloth)
                & color_ok
                & (vcol[:, 0] > 0.65)
                & ((vcol[:, 0] - vcol[:, 2]) > 0.045)
            )
            neck_cand |= rim_cand
        raw_skin |= neck_cand
        neck_skin_count = int(neck_cand.sum())

    if do_legs:
        # Bare thighs & knees between skirt underside (hips_z) and top of slouch warmers/boots!
        # Slouch warmers bulge outward (s_dist > 13-35 mm) and sit below knee; skirt sits far out (d_body > 40 mm).
        leg_z_lo = float(cfg.get("bare_leg_z_lo_m", ankle_z + 0.40 * shin_len))
        leg_z_hi = float(cfg.get("bare_leg_z_hi_m", hips_p.z + 0.05 * torso_len))
        leg_s_max = float(cfg.get("bare_leg_s_max_m", 0.0105 * h_scale))
        leg_d_max = float(cfg.get("bare_leg_d_max_m", 0.0135 * h_scale))
        leg_zone = (P[:, 2] > leg_z_lo) & (P[:, 2] < leg_z_hi) & (xa < sh_x + 0.06 * h_scale)
        leg_cand = leg_zone & color_ok & (d_body < leg_d_max) & (s_dist < leg_s_max)
        # Filter leg candidates to connected islands of >= 40 verts whose median s_dist < 0.0085
        # so small white ribbed ridges or sock creases are NEVER touched!
        parent = np.arange(N)

        def _find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in E[leg_cand[E[:, 0]] & leg_cand[E[:, 1]]]:
            ra, rb = _find(int(a)), _find(int(b))
            if ra != rb:
                parent[ra] = rb
        l_roots = np.array([_find(i) if leg_cand[i] else -1 for i in range(N)])
        leg_keep = np.zeros(N, dtype=bool)
        for rid in np.unique(l_roots[l_roots >= 0]):
            mem = np.flatnonzero(l_roots == rid)
            if len(mem) >= 40 and float(np.median(s_dist[mem])) < 0.0090:
                leg_keep[mem] = True
        raw_skin |= leg_keep
        leg_skin_count = int(leg_keep.sum())

    midriff_skin_count = 0
    if do_midriff:
        # Exposed belly/midriff band between crop-top hem and miniskirt waistband -> strip Tripo fake belly skin
        # tightly hugging VRoid torso so seamless native VRoid Body belly & navel show through cleanly!
        m_cfg = module.get("midriff_exposed") if isinstance(module.get("midriff_exposed"), dict) else {}
        mid_z_lo = float(cfg.get("midriff_z_lo_m", m_cfg.get("z_lo_m", hips_p.z + 0.03 * torso_len)))
        mid_z_hi = float(cfg.get("midriff_z_hi_m", m_cfg.get("z_hi_m", chest_p.z - 0.05 * torso_len)))
        mid_max_x = float(cfg.get("midriff_max_x_m", m_cfg.get("max_x_m", sh_x + 0.015 * h_scale)))
        mid_d_max = float(cfg.get("midriff_d_max_m", 0.016 * h_scale))
        mid_s_max = float(cfg.get("midriff_s_max_m", 0.012 * h_scale))
        is_dark_mid = vcol.max(axis=1) < 0.44
        mid_cand = (
            (P[:, 2] >= mid_z_lo)
            & (P[:, 2] <= mid_z_hi)
            & (xa <= mid_max_x)
            & (d_body < mid_d_max)
            & (s_dist < mid_s_max)
            & (~is_dark_mid)
            & color_ok
        )
        raw_skin |= mid_cand
        midriff_skin_count = int(mid_cand.sum())

    # Connected-island integrity filter on full raw_skin (drop tiny isolated cloth specks < 16 verts)
    parent = np.arange(N)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in E[raw_skin[E[:, 0]] & raw_skin[E[:, 1]]]:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) if raw_skin[i] else -1 for i in range(N)])
    skin = np.zeros(N, dtype=bool)
    islands_kept = 0
    for rid in np.unique(roots[roots >= 0]):
        mem = np.flatnonzero(roots == rid)
        if len(mem) >= 16:
            skin[mem] = True
            islands_kept += 1

    # C. Far-out bare-arm debris: with no wrist jewelry, ANY outfit geometry beyond the forearm
    #    corridor (|x| > clear_arm_beyond_x_m at arm height) on bare-hand sides is a generated-skin shard left by Tripo.
    if do_arms and arm_sides and not protect_bracelets:
        clear_x = float(cfg.get("clear_arm_beyond_x_m", elbow_x + 0.45 * max(wrist_x - elbow_x, 0.10 * h_scale)))
        far_debris = arm_band & arm_side_mask & (xa > clear_x) & (~protected)
        if far_debris.any():
            skin |= far_debris
            arm_skin_count += int(far_debris.sum())

    # Expand 3 edge hops onto directly touching skin-colored cuff/sock-top fringe (excluding protected bracelets & high-neck blouse below neck_cut_z!)
    fringe_ok = color_ok & (d_body < 0.020) & (s_dist < 0.014) & (~protected)
    if do_neck and "neck_cut_z_m" in cfg:
        # Never let neck-skin fringe creep downward into high-neck cream/ivory blouse collarbones or chest ruffles!
        fringe_ok &= ~((xa < 0.12 * h_scale) & (P[:, 2] <= float(cfg["neck_cut_z_m"])))
    for _ in range(3):
        add = [b for a in np.flatnonzero(skin) for b in adj[int(a)] if fringe_ok[b] and not skin[b]]
        if not add:
            break
        skin[add] = True

    S = set(int(i) for i in np.flatnonzero(skin))
    if not S:
        return {"stripped_faces": 0, "texture": tex_name, "skin_ref": [round(float(x), 3) for x in skin_ref]}

    touched_skin = {b for a in S for b in adj[a] if b not in S}
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    vert_touched = {v: (v.index in touched_skin) for v in bm.verts}
    doomed = [f for f in bm.faces if any(v.index in S for v in f.verts)]
    n_before = len(bm.faces)
    bmesh.ops.delete(bm, geom=doomed, context="FACES")

    # Delete tiny (< 25 face) stranded skin-edge slivers left floating after deletion
    seen_f = set()
    stranded = []
    for f0 in bm.faces:
        if f0 in seen_f:
            continue
        comp_f, stk = [], [f0]
        seen_f.add(f0)
        while stk:
            cf = stk.pop()
            comp_f.append(cf)
            for v in cf.verts:
                for lf in v.link_faces:
                    if lf not in seen_f:
                        seen_f.add(lf)
                        stk.append(lf)
        if len(comp_f) < 25 and any(vert_touched.get(v, False) for cf in comp_f for v in cf.verts):
            stranded.extend(comp_f)
        elif gloved_sides and len(comp_f) < 180:
            # On gloved-hand sides, remove any tiny disconnected armor stud/shard left floating around the wrist/hand!
            c_pts = [v.co for cf in comp_f for v in cf.verts]
            if c_pts:
                c_med = sum(c_pts, Vector((0.0, 0.0, 0.0))) / len(c_pts)
                on_gloved = (
                    ("left" in gloved_sides and (c_med.x - cx) * left_sign > wrist_x - 0.032)
                    or ("right" in gloved_sides and (c_med.x - cx) * (-left_sign) > wrist_x - 0.032)
                )
                if on_gloved and abs(c_med.z - arm_z) < 0.12:
                    stranded.extend(comp_f)
    if stranded:
        bmesh.ops.delete(bm, geom=stranded, context="FACES")

    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    me.update()

    stats = {
        "texture": tex_name,
        "skin_ref": [round(float(x), 3) for x in skin_ref],
        "arm_skin_verts": arm_skin_count,
        "neck_skin_verts": neck_skin_count,
        "leg_skin_verts": leg_skin_count,
        "bracelet_protected_verts": int(protected.sum()),
        "islands_kept": islands_kept,
        "stripped_faces": len(doomed),
        "stranded_faces": len(stranded),
        "faces_before": n_before,
        "faces_after": len(me.polygons),
    }
    log("skin strip:", stats)
    return stats


def outfit_garment_type(module: dict, weight_cfg: dict) -> str:
    """Resolve the configured outfit route before measuring any closed skirt."""
    route = module.get("garment_type", "auto")
    if route not in {"auto", "skirt", "fitted", "flared_coat"}:
        raise ValueError(f"outfit_body.garment_type is invalid: {route!r}")
    if route == "auto" and weight_cfg.get("isolate_flared_coat_hem") is True:
        return "flared_coat"
    return route


def cut_interleg_bridges(obj, armature, names, module: dict, *, detect_closed_skirt: bool) -> dict:
    """Remove any thin Tripo bridge strands spanning across the midline between left and right boots/calves.
    Automatically preserves wide single-tube long skirts extending below the knee.
    Even when cut_interleg_bridges=False (e.g. long-skirt presets), ALWAYS snips inter-shoe/sole bridges
    strictly below ankle_z + 4.5cm so left & right shoes NEVER stretch into a horizontal shackle bar!"""
    shoes_only = bool(module and not bool(module.get("cut_interleg_bridges", True)))
    me = obj.data
    P = world_coords_np(obj)
    if len(P) == 0:
        return {"cut_faces": 0}
    l_kn = landmark(armature, names, "leftLowerLeg")
    r_kn = landmark(armature, names, "rightLowerLeg")
    l_ft = landmark(armature, names, "leftFoot")
    r_ft = landmark(armature, names, "rightFoot")
    hips_p = landmark(armature, names, "hips")
    l_ul = landmark(armature, names, "leftUpperLeg")
    r_ul = landmark(armature, names, "rightUpperLeg")
    cx = 0.5 * (l_ft.x + r_ft.x)
    knee_z = 0.5 * (l_kn.z + r_kn.z)
    ankle_z = 0.5 * (l_ft.z + r_ft.z)
    uleg_z = 0.5 * (l_ul.z + r_ul.z)
    gap_half = min(0.026, max(0.014, abs(l_ft.x - r_ft.x) * 0.22))

    # Protect wide single-tube skirt components (calf/ankle-length dresses) from midline cuts!
    E = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    skirt_verts = detect_skirt_components(P, E, cx, hips_p.z, uleg_z) if detect_closed_skirt else set()
    is_skirt = np.zeros(len(P), dtype=bool)
    if skirt_verts:
        is_skirt[list(skirt_verts)] = True

    z_cut_hi = (ankle_z + 0.048) if shoes_only else (knee_z + 0.02)
    # ONLY cut when physical edges actually cross midline X=cx below z_cut_hi (never carve intact close-set Chibi shoes!)
    ea, eb = E[:, 0], E[:, 1]
    cross_mask = (
        (~is_skirt[ea])
        & (~is_skirt[eb])
        & (np.minimum(P[ea, 2], P[eb, 2]) < z_cut_hi)
        & (((P[ea, 0] - cx) * (P[eb, 0] - cx)) <= 0.0)
    )
    if not cross_mask.any():
        return {"cut_faces": 0, "crossing_edges": 0, "skirt_protected_verts": int(is_skirt.sum())}
    cross_verts = np.unique(E[cross_mask].reshape(-1))
    cross_z_min = float(P[cross_verts, 2].min()) - 0.02
    cross_z_max = min(z_cut_hi, float(P[cross_verts, 2].max()) + 0.02)
    bridge_half = min(0.012, max(0.006, abs(l_ft.x - r_ft.x) * 0.10))
    mid_vert = (~is_skirt) & (P[:, 2] >= cross_z_min) & (P[:, 2] <= cross_z_max) & (np.abs(P[:, 0] - cx) < bridge_half)
    mid_vert[cross_verts] = True
    if not mid_vert.any():
        return {"cut_faces": 0, "crossing_edges": int(cross_mask.sum()), "skirt_protected_verts": int(is_skirt.sum())}
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    doomed = [f for f in bm.faces if any(mid_vert[v.index] for v in f.verts)]
    if not doomed:
        bm.free()
        return {"cut_faces": 0}
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    # Also drop tiny (< 35 face) floating fragments left below knee_z after snipping the bridge
    seen = set()
    stray = []
    for f0 in bm.faces:
        if f0 in seen:
            continue
        comp, stk = [], [f0]
        seen.add(f0)
        while stk:
            cf = stk.pop()
            comp.append(cf)
            for v in cf.verts:
                for lf in v.link_faces:
                    if lf not in seen:
                        seen.add(lf)
                        stk.append(lf)
        if len(comp) < 35 and all(v.co.z < knee_z + 0.05 for cf in comp for v in cf.verts):
            stray.extend(comp)
    if stray:
        bmesh.ops.delete(bm, geom=stray, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    me.update()
    stats = {
        "cut_faces": len(doomed),
        "stray_faces": len(stray),
    }
    log("inter-leg bridge cleanup:", stats)
    return stats


def seal_skirt_waist_gap(obj, armature, names, module: dict) -> dict:
    """Seal open waist/navel gaps where a skirt's open top rim stops slightly below an overlying
    corset/bodice V-notch by extruding the skirt top-boundary loop smoothly upward (+2.8..3.0 cm)
    and slightly inward (4.5 mm) so it tucks cleanly inside the corset with matching skirt UVs
    and guaranteed outward-facing (Blue) normals."""
    if bool(module.get("midriff_exposed", False)):
        return {"sealed_edges": 0, "added_faces": 0, "skipped": True, "reason": "midriff_exposed"}
    raw_cfg = module.get("seal_skirt_waist_gap", False)
    if not raw_cfg:
        return {"sealed_edges": 0, "added_faces": 0, "skipped": True}
    cfg = dict(raw_cfg) if isinstance(raw_cfg, dict) else {}
    if not bool(cfg.get("enabled", True)):
        return {"sealed_edges": 0, "added_faces": 0, "skipped": True}

    me = obj.data
    if len(me.polygons) == 0:
        return {"sealed_edges": 0, "added_faces": 0}

    anat = anatomy_metrics(armature, names)
    h_scale = anat["h_scale"]
    cx = anat["cx"]
    hips_p = landmark(armature, names, "hips")
    cy_waist = float(hips_p.y)

    z_min = float(cfg.get("z_min_m", float(hips_p.z) + 0.105 * h_scale))
    z_max = float(cfg.get("z_max_m", float(hips_p.z) + 0.145 * h_scale))
    max_abs_x = float(cfg.get("max_abs_x_m", 0.045 * h_scale))
    extrude_open_rim = bool(cfg.get("extrude_open_rim", True))
    extrude_dz = float(cfg.get("extrude_dz_m", 0.030 * h_scale))
    inward_frac = float(cfg.get("inward_frac", 0.06))
    inward_min = float(cfg.get("inward_min_m", 0.0045 * h_scale))
    inward_max = float(cfg.get("inward_max_m", 0.0080 * h_scale))

    mw = obj.matrix_world
    mw_inv = mw.inverted()
    rot3 = mw.to_3x3()

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.active

    # 0.2mm positional weld to identify TRUE geometric open boundaries & largest skirt/waist shell
    def _vk(v):
        w = mw @ v.co
        return (int(round(w.x * 5000.0)), int(round(w.y * 5000.0)), int(round(w.z * 5000.0)))

    vks = {v: _vk(v) for v in bm.verts}
    k2v: dict[tuple[int, int, int], list] = {}
    for v, k in vks.items():
        k2v.setdefault(k, []).append(v)

    edge_counts: dict[tuple, int] = {}
    for f in bm.faces:
        fvs = list(f.verts)
        nf_v = len(fvs)
        for k in range(nf_v):
            a, b = vks[fvs[k]], vks[fvs[(k + 1) % nf_v]]
            ek = (a, b) if a <= b else (b, a)
            edge_counts[ek] = edge_counts.get(ek, 0) + 1

    # Connected components (positionally welded) -> restrict strictly to large skirt-bearing shell(s)
    vis = set()
    skirt_shell_verts = set()
    for v in bm.verts:
        if v in vis:
            continue
        stk = [v]
        vis.add(v)
        comp = []
        z_lo_c = 1e9
        while stk:
            u = stk.pop()
            comp.append(u)
            wz = (mw @ u.co).z
            if wz < z_lo_c:
                z_lo_c = wz
            for e in u.link_edges:
                ov = e.other_vert(u)
                if ov not in vis:
                    vis.add(ov)
                    stk.append(ov)
            for sib in k2v[vks[u]]:
                if sib not in vis:
                    vis.add(sib)
                    stk.append(sib)
        if len(comp) >= 1200 and z_lo_c < float(hips_p.z) - 0.15 * h_scale:
            skirt_shell_verts.update(comp)

    # Select TRUE open top-rim edges on the skirt shell inside [z_min, z_max] (faces strictly BELOW edge!)
    rim_edges = []
    if extrude_open_rim:
        for e in bm.edges:
            v0, v1 = e.verts[0], e.verts[1]
            if v0 not in skirt_shell_verts or v1 not in skirt_shell_verts:
                continue
            a, b = vks[v0], vks[v1]
            ek = (a, b) if a <= b else (b, a)
            if edge_counts.get(ek, 0) != 1 or not e.link_faces:
                continue
            w0, w1 = mw @ v0.co, mw @ v1.co
            zm = 0.5 * (w0.z + w1.z)
            xm = 0.5 * (w0.x + w1.x)
            if not (z_min <= zm <= z_max and abs(xm - cx) <= max_abs_x):
                continue
            f0 = e.link_faces[0]
            fc_z = (mw @ f0.calc_center_median()).z
            if fc_z < zm - 0.0005:
                rim_edges.append((e, f0))

    if not rim_edges:
        bm.free()
        added_faces = 0
    else:
        # Extrude 2 smooth tiers (mid + top) inward toward waist centerline so extension tucks cleanly inside corset
        mid_map: dict = {}
        top_map: dict = {}

        def _get_extruded(v_orig, tier_map, dz_off: float, in_scale: float):
            nv = tier_map.get(v_orig)
            if nv is not None:
                return nv
            w = mw @ v_orig.co
            rad = Vector((w.x - cx, w.y - cy_waist, 0.0))
            r_len = rad.length
            if r_len > 1e-4:
                pull = max(inward_min, min(inward_max, r_len * inward_frac)) * in_scale
                w_new = Vector((w.x - rad.x / r_len * pull, w.y - rad.y / r_len * pull, w.z + dz_off))
            else:
                w_new = Vector((w.x, w.y, w.z + dz_off))
            nv = bm.verts.new(mw_inv @ w_new)
            tier_map[v_orig] = nv
            return nv

        added_faces = 0
        for e, f0 in rim_edges:
            v0, v1 = e.verts[0], e.verts[1]
            # Sample exact UVs from linked skirt face loops for v0 and v1 (seamless ivory pleated skirt texture!)
            uv0 = uv1 = None
            if uv_layer is not None:
                for lp in f0.loops:
                    if lp.vert == v0:
                        uv0 = lp[uv_layer].uv.copy()
                    elif lp.vert == v1:
                        uv1 = lp[uv_layer].uv.copy()
            m0 = _get_extruded(v0, mid_map, 0.5 * extrude_dz, 0.55)
            m1 = _get_extruded(v1, mid_map, 0.5 * extrude_dz, 0.55)
            t0 = _get_extruded(v0, top_map, extrude_dz, 1.0)
            t1 = _get_extruded(v1, top_map, extrude_dz, 1.0)

            for quad_vs, quad_uvs in (
                ([v0, v1, m1, m0], [uv0, uv1, uv1, uv0]),
                ([m0, m1, t1, t0], [uv0, uv1, uv1, uv0]),
            ):
                try:
                    nf = bm.faces.new(quad_vs)
                except ValueError:
                    continue
                nf.material_index = f0.material_index
                nf.smooth = True
                nf.normal_update()
                fc_w = mw @ nf.calc_center_median()
                fn_w = (rot3 @ nf.normal).normalized()
                rad_w = Vector((fc_w.x - cx, fc_w.y - cy_waist, 0.0))
                if rad_w.length > 1e-4 and fn_w.dot(rad_w) < 0.0:
                    nf.normal_flip()
                if uv_layer is not None and uv0 is not None and uv1 is not None:
                    uv_by_v = {quad_vs[0]: quad_uvs[0], quad_vs[1]: quad_uvs[1], quad_vs[2]: quad_uvs[2], quad_vs[3]: quad_uvs[3]}
                    for lp in nf.loops:
                        u_c = uv_by_v.get(lp.vert)
                        if u_c is not None:
                            lp[uv_layer].uv = u_c.copy()
                added_faces += 1

        bm.normal_update()
        bm.to_mesh(me)
        bm.free()
        me.update()

    # Pass 2: Front waist/navel raycast gap detector & dynamic corset-tucked UV-matched seal patch
    # Catches flat-capped skirt plateaus stopping below an overlying corset inverted-V notch (e.g. Z=1.073..1.092)!
    me.calc_loop_triangles()
    v_w = [mw @ v.co for v in me.vertices]
    t_idx = [tuple(t.vertices) for t in me.loop_triangles]
    obvh = BVHTree.FromPolygons(v_w, t_idx, all_triangles=True) if t_idx else None

    patch_faces = 0
    gap_hits_found = 0
    if obvh is not None:
        scan_z_lo = float(cfg.get("scan_z_min_m", float(hips_p.z) + 0.08 * h_scale))
        scan_z_hi = float(cfg.get("scan_z_max_m", float(hips_p.z) + 0.19 * h_scale))
        scan_x_lim = float(cfg.get("scan_x_max_m", 0.060 * h_scale))
        xs_s = np.linspace(cx - scan_x_lim, cx + scan_x_lim, 31)
        zs_s = np.linspace(scan_z_lo, scan_z_hi, 29)
        gap_pts = []
        for x_q in xs_s:
            for z_q in zs_s:
                h_f = obvh.ray_cast(Vector((float(x_q), cy_waist - 1.0, float(z_q))), Vector((0.0, 1.0, 0.0)), 2.0)
                if h_f[0] is None or h_f[0].y > cy_waist + 0.025 * h_scale:
                    gap_pts.append((float(x_q), float(z_q)))
        gap_hits_found = len(gap_pts)

        if gap_pts:
            gx0 = min(p[0] for p in gap_pts)
            gx1 = max(p[0] for p in gap_pts)
            gz0 = min(p[1] for p in gap_pts)
            gz1 = max(p[1] for p in gap_pts)

            # Sample skirt material & exact UV directly below the front waist gap (white pleated skirt!)
            sample_uv = Vector((0.5, 0.5))
            sample_mat = 0
            h_sk = obvh.ray_cast(Vector((0.5 * (gx0 + gx1), cy_waist - 1.0, gz0 - 0.012 * h_scale)), Vector((0.0, 1.0, 0.0)), 2.0)
            y_ref_skirt = float(h_sk[0].y) if (h_sk[0] is not None and h_sk[0].y < cy_waist) else (cy_waist - 0.035 * h_scale)
            if h_sk[0] is not None and h_sk[2] is not None and me.uv_layers.active is not None:
                lt_s = me.loop_triangles[h_sk[2]]
                sample_mat = int(lt_s.material_index)
                uv_d = me.uv_layers.active.data
                u_avg = sum(uv_d[li].uv.x for li in lt_s.loops) / 3.0
                v_avg = sum(uv_d[li].uv.y for li in lt_s.loops) / 3.0
                sample_uv = Vector((u_avg, v_avg))

            # Build a 9x7 dynamic corset-tucked curved seal patch with generous overlap behind corset & skirt
            pad_x = float(cfg.get("patch_pad_x_m", 0.026 * h_scale))
            pad_z_dn = float(cfg.get("patch_pad_z_down_m", 0.018 * h_scale))
            pad_z_up = float(cfg.get("patch_pad_z_up_m", 0.024 * h_scale))
            inset_m = float(cfg.get("patch_corset_inset_m", 0.0055 * h_scale))
            pxs = np.linspace(gx0 - pad_x, gx1 + pad_x, 9)
            pzs = np.linspace(gz0 - pad_z_dn, gz1 + pad_z_up, 7)

            # Determine safe Y(x, z) per grid point: behind existing corset/skirt wall (+inset_m), smoothly bridging gap!
            grid_y = np.full((len(pzs), len(pxs)), np.nan, dtype=np.float64)
            for iz, z_q in enumerate(pzs):
                for ix, x_q in enumerate(pxs):
                    h_q = obvh.ray_cast(Vector((float(x_q), cy_waist - 1.0, float(z_q))), Vector((0.0, 1.0, 0.0)), 2.0)
                    if h_q[0] is not None and h_q[0].y < cy_waist + 0.020 * h_scale:
                        grid_y[iz, ix] = float(h_q[0].y) + inset_m
            # Fill interior gap cells by linear interpolation along X, then fallback to y_ref_skirt + 2mm
            for iz in range(len(pzs)):
                row = grid_y[iz]
                valid = np.flatnonzero(~np.isnan(row))
                if len(valid) >= 2:
                    grid_y[iz] = np.interp(np.arange(len(pxs)), valid, row[valid])
                elif len(valid) == 1:
                    grid_y[iz] = row[valid[0]]
                else:
                    grid_y[iz] = y_ref_skirt + 0.002 * h_scale
            # Ensure gap cells sit flush behind the skirt plane (never protruding ahead of y_ref_skirt)
            grid_y = np.maximum(grid_y, y_ref_skirt + 0.0015 * h_scale)

            bm2 = bmesh.new()
            bm2.from_mesh(me)
            uv_l2 = bm2.loops.layers.uv.active
            g_verts = []
            for iz, z_q in enumerate(pzs):
                row_v = []
                for ix, x_q in enumerate(pxs):
                    w_pt = Vector((float(x_q), float(grid_y[iz, ix]), float(z_q)))
                    row_v.append(bm2.verts.new(mw_inv @ w_pt))
                g_verts.append(row_v)

            for iz in range(len(pzs) - 1):
                for ix in range(len(pxs) - 1):
                    v00 = g_verts[iz][ix]
                    v10 = g_verts[iz][ix + 1]
                    v11 = g_verts[iz + 1][ix + 1]
                    v01 = g_verts[iz + 1][ix]
                    try:
                        nf = bm2.faces.new([v00, v10, v11, v01])
                    except ValueError:
                        continue
                    nf.material_index = sample_mat
                    nf.smooth = True
                    nf.normal_update()
                    fn_w = (rot3 @ nf.normal).normalized()
                    # Strictly outward front-facing (-Y) so Face Orientation is 100% BLUE!
                    if fn_w.y > 0.0:
                        nf.normal_flip()
                    if uv_l2 is not None:
                        for lp in nf.loops:
                            lp[uv_l2].uv = sample_uv.copy()
                    patch_faces += 1

            bm2.normal_update()
            bm2.to_mesh(me)
            bm2.free()
            me.update()

    stats = {
        "sealed_edges": len(rim_edges),
        "added_faces": added_faces + patch_faces,
        "rim_faces": added_faces,
        "waist_gap_hits": gap_hits_found,
        "patch_faces": patch_faces,
        "z_band_m": [round(z_min, 4), round(z_max, 4)],
        "extrude_dz_m": round(extrude_dz, 4),
        "faces_after": len(me.polygons),
    }
    log("seal_skirt_waist_gap:", stats)
    return stats


def fit_head_wig(obj, face_obj, armature, names, module: dict, fit: dict, outfit_obj=None) -> dict:
    """Register a 4-view Tripo hair/ears wig module onto the VRoid Face skull (keeping Face intact)."""
    rot_deg = fit.get("rotation_deg", module.get("rotation_deg", [0.0, 0.0, -90.0]))
    P = world_coords_np(obj)
    rot_mat = np.array(Euler(tuple(math.radians(float(v)) for v in rot_deg), "XYZ").to_matrix(), dtype=np.float64)
    c0 = 0.5 * (P.min(axis=0) + P.max(axis=0))
    P = (P - c0) @ rot_mat.T + c0
    lo, hi = P.min(axis=0), P.max(axis=0)
    ext = np.maximum(hi - lo, 1e-5)

    head_p = landmark(armature, names, "head")
    F = world_coords_np(face_obj) if face_obj is not None else np.zeros((0, 3), dtype=np.float64)
    if len(F) >= 20:
        f_lo, f_hi = F.min(axis=0), F.max(axis=0)
        head_h = float(f_hi[2] - f_lo[2])
        head_cx = float(0.5 * (f_lo[0] + f_hi[0]))
        head_cy = float(0.5 * (f_lo[1] + f_hi[1]))
        chin_z = float(f_lo[2])
        face_front_y = float(np.percentile(F[:, 1], 4))
    else:
        head_h = 0.22
        head_cx, head_cy, chin_z = float(head_p.x), float(head_p.y), float(head_p.z - 0.05)
        face_front_y = head_cy - 0.09
    # Full VRoid skull height (Face + Body cranium above chin_z) — invariant anchor for auto chroma-cap scaling!
    vroid_skull_h = head_h
    try:
        body_ref = next((o for o in bpy.context.scene.objects if o.type == "MESH" and o.name.lower() == "body"), None)
        if body_ref is not None:
            B_sk = world_coords_np(body_ref)
            b_above = B_sk[B_sk[:, 2] >= chin_z]
            if len(b_above) >= 20:
                vroid_skull_h = max(head_h, float(b_above[:, 2].max() - chin_z))
    except Exception:
        pass

    # Detect chroma-green or chroma-cyan mannequin face cavity FIRST so both scale AND X/Y/Z anchor
    # lock automatically onto the real head cavity (immune to waist-length hair, cat/bunny ears, or ahoge!)
    src_cx = 0.5 * (lo[0] + hi[0])
    src_mid_y = 0.5 * (lo[1] + hi[1])
    chroma_piv_used = False
    auto_chroma_scale_ref = None
    chin_to_cap96 = None
    fstrip_cfg = dict(module.get("face_strip") or {})
    fstrip_mode = str(fstrip_cfg.get("mode", "")).lower()
    # Auto-detect chroma face mode even if spec omitted explicit anchor_by_chroma_face!
    want_chroma_anchor = fit.get("anchor_by_chroma_face")
    if want_chroma_anchor is None:
        want_chroma_anchor = module.get("anchor_by_chroma_face", True)
    if bool(want_chroma_anchor):
        vcol_w, _ = sample_vertex_colors(obj)
        cmax_w = vcol_w.max(axis=1)
        cmin_w = vcol_w.min(axis=1)
        sat_w = (cmax_w - cmin_w) / np.maximum(cmax_w, 1e-4)
        zf_w = (P[:, 2] - lo[2]) / ext[2]
        z_cap_frac = float(fit.get("chroma_face_max_z_frac", 0.88))
        exc_g = vcol_w[:, 1] - np.maximum(vcol_w[:, 0], vcol_w[:, 2])
        exc_c = 0.5 * (vcol_w[:, 1] + vcol_w[:, 2]) - vcol_w[:, 0]
        if fstrip_mode == "chroma_green":
            min_e = float(fstrip_cfg.get("min_green_excess", 0.14))
            min_s = float(fstrip_cfg.get("min_green_sat", 0.22))
            gm_face = (exc_g > min_e) & (sat_w > min_s) & (zf_w < z_cap_frac) & (P[:, 1] < src_mid_y + 0.10 * ext[1])
        elif fstrip_mode == "chroma_cyan":
            min_e = float(fstrip_cfg.get("min_cyan_excess", 0.14))
            min_s = float(fstrip_cfg.get("min_cyan_sat", 0.22))
            gm_face = (exc_c > min_e) & (sat_w > min_s) & (zf_w < z_cap_frac) & (P[:, 1] < src_mid_y + 0.10 * ext[1])
        else:
            # Auto-detect chroma-green mannequin face (strictly high-green excess so blue/cyan hair is never mistaken!)
            gm_g = (exc_g > 0.16) & (sat_w > 0.26) & (zf_w < z_cap_frac) & (P[:, 1] < src_mid_y + 0.10 * ext[1])
            gm_face = gm_g if int(gm_g.sum()) >= 40 else np.zeros(len(P), dtype=bool)
        if int(gm_face.sum()) >= 20:
            gp = P[gm_face]
            # Default ON: isolate front mannequin face cluster (excludes back-of-head green pixels)
            if bool(fit.get("anchor_front_face_only", module.get("anchor_front_face_only", True))):
                g_min_y = float(np.percentile(gp[:, 1], 2))
                front_band = float(fit.get("chroma_front_face_depth_m", max(0.080, 0.16 * ext[1])))
                gp_front = gp[gp[:, 1] <= g_min_y + front_band]
                if len(gp_front) >= 20:
                    gp = gp_front
            # Default ON: X center from symmetric lower chin of green mannequin face (avoids asymmetric hairclips!)
            if bool(fit.get("anchor_x_by_chroma_chin", module.get("anchor_x_by_chroma_chin", True))) and len(gp) >= 20:
                g_chin = gp[gp[:, 2] <= float(np.percentile(gp[:, 2], 35))]
                src_cx = float(np.median(g_chin[:, 0])) if len(g_chin) >= 10 else float(np.median(gp[:, 0]))
            else:
                crown_m = (zf_w >= 0.78) & (zf_w <= 0.96)
                if crown_m.sum() >= 40:
                    cp5, cp95 = np.percentile(P[crown_m, 0], [5.0, 95.0])
                    src_cx = 0.5 * float(cp5 + cp95)
                else:
                    src_cx = 0.5 * float(lo[0] + hi[0])
            src_chin_z = float(np.percentile(gp[:, 2], 2))
            src_front_y = float(np.percentile(gp[:, 1], 8))
            chroma_piv_used = True
            # Measure central skull-cap height from chroma chin to central crown (excluding tall ears & ahoge!)
            gp_w = float(np.percentile(gp[:, 0], 96) - np.percentile(gp[:, 0], 4))
            g_min_y_cap = float(np.percentile(gp[:, 1], 2))
            if gp_w > 0.04 * ext[0]:
                cap_m = (
                    (np.abs(P[:, 0] - src_cx) < 0.42 * gp_w)
                    & (P[:, 2] > src_chin_z)
                    & (P[:, 1] < g_min_y_cap + 1.35 * gp_w)
                )
                if int(cap_m.sum()) >= 25:
                    cap_z96 = float(np.percentile(P[cap_m, 2], 96))
                    if cap_z96 - src_chin_z > 0.12 * ext[2]:
                        chin_to_cap96 = cap_z96 - src_chin_z
                        # Slightly fuller hair/ear dome ratio (1.14) when lower face is compacted into Chibi proportions!
                        def_cap_ratio = 1.14 if bool(fit.get("_chibi_face_active", False)) else 1.06
                        cap_ratio = float(fit.get("cap_height_ratio", module.get("cap_height_ratio", def_cap_ratio)))
                        auto_chroma_scale_ref = (vroid_skull_h * cap_ratio) / chin_to_cap96

    scale = float(fit.get("scale", module.get("scale", 1.0)))
    explicit_wig_mult = ("wig_height_mult" in fit) or ("wig_height_mult" in module)
    scale_method = "default_ext"
    if fit.get("fit_by_height", module.get("fit_by_height")):
        scale *= float(fit.get("fit_by_height", module.get("fit_by_height"))) / float(ext[2])
        scale_method = "fit_by_height"
    elif fit.get("fit_by_span", module.get("fit_by_span")):
        scale *= float(fit.get("fit_by_span", module.get("fit_by_span"))) / float(ext[0])
        scale_method = "fit_by_span"
    elif explicit_wig_mult:
        wig_height_mult = float(fit.get("wig_height_mult", module.get("wig_height_mult", 1.24)))
        scale *= (head_h * wig_height_mult) / float(ext[2])
        scale_method = f"explicit_wig_height_mult({wig_height_mult})"
    elif auto_chroma_scale_ref is not None and bool(fit.get("auto_scale_by_chroma_face", module.get("auto_scale_by_chroma_face", True))):
        # Calibrated invariant across bob, long wavy, cat-ear, bunny-ear, chibi & tall anime: <2% error on Run #1!
        scale *= float(auto_chroma_scale_ref)
        scale_method = "auto_chroma_cap96"
        log(
            f"fit_head_wig AUTO chroma-cap scale: scale={scale:.4f} "
            f"(vroid_skull_h={vroid_skull_h:.4f}m, chin_to_cap96={chin_to_cap96:.4f}m)"
        )
    else:
        wig_height_mult = float(fit.get("wig_height_mult", module.get("wig_height_mult", 1.24)))
        scale *= (head_h * wig_height_mult) / float(ext[2])
        scale_method = f"fallback_wig_height_mult({wig_height_mult})"

    if not chroma_piv_used:
        # Measure central front chin & face plane (excludes lateral hair tendrils hanging below chin)
        center_front = (np.abs(P[:, 0] - src_cx) < 0.09 * ext[0]) & (P[:, 1] < src_mid_y)
        if center_front.sum() >= 20:
            src_chin_z = float(np.percentile(P[center_front, 2], 2))
        else:
            src_chin_z = float(lo[2])
        face_band = (
            (np.abs(P[:, 0] - src_cx) < 0.14 * ext[0])
            & (P[:, 2] > src_chin_z + 0.06 * ext[2])
            & (P[:, 2] < src_chin_z + 0.40 * ext[2])
        )
        if face_band.sum() >= 20:
            src_front_y = float(np.percentile(P[face_band, 1], 8))
        else:
            src_front_y = float(np.percentile(P[:, 1], 10))

    src_piv = np.array([src_cx, src_front_y, src_chin_z], dtype=np.float64)
    tgt_piv = np.array([head_cx, face_front_y - 0.006, chin_z - 0.004], dtype=np.float64)
    trans = np.array([float(v) for v in fit.get("translation", module.get("translation", [0.0, 0.0, 0.0]))], dtype=np.float64)
    scale_xyz = fit.get("scale_xyz", module.get("scale_xyz"))
    if scale_xyz is not None:
        s_vec = np.array([float(v) for v in scale_xyz], dtype=np.float64) * scale
    else:
        s_vec = np.array([scale, scale, scale], dtype=np.float64)
    P = (P - src_piv) * s_vec + tgt_piv + trans

    # Cranium-anchored front overhang seating: smoothly compress excessive Tripo front-bangs/crown
    # protrusion (-Y in Blender) toward the actual VRoid forehead/face depth while leaving rear hair
    # (+Y back curls) and vertical height completely untouched (zero foldover, zero visor overhang!).
    front_seat_info = None
    if bool(fit.get("seat_front_overhang", module.get("seat_front_overhang", False))) and len(F) >= 20:
        face_min_y = float(F[:, 1].min())
        target_gap = float(fit.get("target_bangs_front_m", module.get("target_bangs_front_m", 0.028)))
        y_anchor = float(head_cy) + float(fit.get("cranium_y_anchor_offset_m", module.get("cranium_y_anchor_offset_m", 0.020)))
        # Measure actual frontmost upper cranium/bangs protrusion (chin..crown band)
        upper_m = (P[:, 2] > chin_z - 0.02) & (P[:, 2] < float(f_hi[2]) + 0.08) & (np.abs(P[:, 0] - head_cx) < 0.16)
        if upper_m.any():
            cur_min_y = float(np.percentile(P[upper_m, 1], 0.5))
            cur_gap = face_min_y - cur_min_y
            if cur_gap > target_gap + 0.004:
                dy_max = max(y_anchor - cur_min_y, 0.04)
                dy_tgt = max(y_anchor - (face_min_y - target_gap), 0.03)
                alpha = max(float(fit.get("front_seat_min_alpha", 0.78)), min(1.0, dy_tgt / dy_max))
                # Smooth Z ramp: 1.0 across entire head/bangs/cheek locks, smoothly fading to 0.0 on lower torso curls
                z0_ramp = chin_z - float(fit.get("front_seat_z_fade_below_chin_m", 0.24))
                z1_ramp = chin_z - 0.03
                tz = np.clip((P[:, 2] - z0_ramp) / max(z1_ramp - z0_ramp, 0.04), 0.0, 1.0)
                wz = tz * tz * (3.0 - 2.0 * tz)
                front_m = P[:, 1] < y_anchor
                if front_m.any():
                    dy = y_anchor - P[front_m, 1]
                    scale_y_eff = 1.0 - wz[front_m] * (1.0 - alpha)
                    P[front_m, 1] = y_anchor - dy * scale_y_eff
                new_min_y = float(np.percentile(P[upper_m, 1], 0.5))
                front_seat_info = {
                    "face_min_y": round(face_min_y, 4),
                    "y_anchor": round(y_anchor, 4),
                    "before_front_gap_m": round(cur_gap, 4),
                    "after_front_gap_m": round(face_min_y - new_min_y, 4),
                    "alpha": round(alpha, 4),
                }
                log("head wig front-overhang seating:", front_seat_info)

    # Optional rest-pose lateral ear repose: smoothly yaw overly backward-swept Tripo animal/whale-fin
    # ears outward toward +/-X (and optionally lift pitch slightly + preserve front silhouette width)
    # BEFORE SpringBone rigging so SEC_Ear_L/R automatically trace along the outward-facing ear blades!
    ear_repose_cfg = fit.get("lateral_ear_repose") or module.get("lateral_ear_repose") or {}
    ear_repose_info = None
    if bool(ear_repose_cfg.get("enabled", False)):
        er_root_x = float(ear_repose_cfg.get("root_x_m", 0.102))
        er_z_min = float(head_p.z) + float(ear_repose_cfg.get("z_min_offset_m", -0.015))
        er_z_max = float(head_p.z) + float(ear_repose_cfg.get("z_max_offset_m", 0.155))
        er_y_min = float(head_p.y) + float(ear_repose_cfg.get("y_min_offset_m", -0.040))
        er_yaw_deg = float(ear_repose_cfg.get("yaw_forward_deg", 36.0))
        er_pitch_deg = float(ear_repose_cfg.get("pitch_up_deg", 9.0))
        er_len_scale = float(ear_repose_cfg.get("length_scale", 0.82))
        er_blend_w = max(float(ear_repose_cfg.get("blend_width_m", 0.034)), 0.010)
        er_tube_r = float(ear_repose_cfg.get("tube_radius_m", 0.068))
        reposed_counts = {}
        for side_lbl, sign in (("L", 1.0), ("R", -1.0)):
            dx_all = (P[:, 0] - head_cx) * sign
            # Trace ear centerline on this side
            cand_m = (dx_all > er_root_x) & (P[:, 2] >= er_z_min) & (P[:, 2] <= er_z_max) & (P[:, 1] >= er_y_min)
            if int(cand_m.sum()) < 25:
                continue
            ep = P[cand_m]
            dx_ep = (ep[:, 0] - head_cx) * sign
            x_max = float(dx_ep.max()) - 0.006
            if x_max - er_root_x < 0.04:
                continue
            xs = np.linspace(er_root_x, x_max, 4)
            poly_pts = []
            for xa in xs:
                band = ep[np.abs(dx_ep - xa) < 0.018]
                if len(band) >= 4:
                    poly_pts.append(np.array([head_cx + sign * xa, float(np.median(band[:, 1])), float(np.median(band[:, 2]))], dtype=np.float64))
                else:
                    order = np.argsort(np.abs(dx_ep - xa))[:6]
                    poly_pts.append(np.array([head_cx + sign * xa, float(np.median(ep[order, 1])), float(np.median(ep[order, 2]))], dtype=np.float64))
            p_root = poly_pts[0].copy()

            # Compute distance of candidate ear vertices (including narrow root transition band) to ear polyline
            near_m = (dx_all > er_root_x - 0.006) & (P[:, 2] >= er_z_min - 0.012) & (P[:, 2] <= er_z_max + 0.012) & (P[:, 1] >= er_y_min - 0.015)
            idxs = np.nonzero(near_m)[0]
            if len(idxs) == 0:
                continue
            Q = P[idxs]
            best_d2 = np.full(len(idxs), 1e9, dtype=np.float64)
            for a, b in zip(poly_pts[:-1], poly_pts[1:]):
                ab = b - a
                ab2 = float(np.dot(ab, ab))
                if ab2 < 1e-10:
                    d2 = np.sum((Q - a[None, :]) ** 2, axis=1)
                else:
                    t_seg = np.clip(((Q - a[None, :]) @ ab) / ab2, 0.0, 1.0)
                    proj_pt = a[None, :] + t_seg[:, None] * ab[None, :]
                    d2 = np.sum((Q - proj_pt) ** 2, axis=1)
                best_d2 = np.minimum(best_d2, d2)
            tube_m = best_d2 <= (er_tube_r * er_tube_r)
            if not np.any(tube_m):
                continue
            sel = idxs[tube_m]
            # Smooth weight along lateral distance from root AND radial distance inside tube
            dx_sel = (P[sel, 0] - head_cx) * sign
            tx = np.clip((dx_sel - (er_root_x - 0.004)) / er_blend_w, 0.0, 1.0)
            wx = tx * tx * (3.0 - 2.0 * tx)
            d_tube = np.sqrt(best_d2[tube_m])
            tr = np.clip((er_tube_r - d_tube) / max(er_tube_r * 0.30, 0.012), 0.0, 1.0)
            wr = tr * tr * (3.0 - 2.0 * tr)
            w_eff = wx * wr

            V = P[sel] - p_root[None, :]
            # 1) Yaw forward toward +/-X (around +Z): -sign * yaw_forward_deg reduces backward +Y!
            yaw_a = -sign * math.radians(er_yaw_deg) * w_eff
            cy, sy = np.cos(yaw_a), np.sin(yaw_a)
            vx1 = V[:, 0] * cy - V[:, 1] * sy
            vy1 = V[:, 0] * sy + V[:, 1] * cy
            vz1 = V[:, 2]
            # 2) Pitch slightly upward in X-Z plane (+sign * pitch_up_deg lifts ear tips!)
            pit_a = sign * math.radians(er_pitch_deg) * w_eff
            cp, sp = np.cos(pit_a), np.sin(pit_a)
            vx2 = vx1 * cp - vz1 * sp
            vz2 = vx1 * sp + vz1 * cp
            # 3) Smooth radial length preservation so front silhouette stays balanced
            s_len = 1.0 - w_eff * (1.0 - er_len_scale)
            P[sel, 0] = p_root[0] + vx2 * s_len
            P[sel, 1] = p_root[1] + vy1 * s_len
            P[sel, 2] = p_root[2] + vz2 * s_len
            reposed_counts[side_lbl] = int(len(sel))
        ear_repose_info = {
            "yaw_forward_deg": er_yaw_deg,
            "pitch_up_deg": er_pitch_deg,
            "length_scale": er_len_scale,
            "verts_moved": reposed_counts,
        }
        log("lateral_ear_repose:", ear_repose_info)

    # Optional targeted smooth bang lift over eye zone (e.g. lifting an asymmetric drooping bang tip clear of an eye)
    bang_lift_cfg = fit.get("bang_eye_lift") or module.get("bang_eye_lift") or {}
    bang_lift_info = None
    if bool(bang_lift_cfg.get("enabled", False)):
        bl_x0 = float(bang_lift_cfg.get("x_min_m", 0.005))
        bl_x1 = float(bang_lift_cfg.get("x_max_m", 0.058))
        bl_z0 = float(bang_lift_cfg.get("z_min_m", chin_z + 0.020))
        bl_z1 = float(bang_lift_cfg.get("z_max_m", chin_z + 0.135))
        bl_ymax = float(bang_lift_cfg.get("y_max_m", head_cy - 0.020))
        bl_dz = float(bang_lift_cfg.get("lift_z_m", 0.032))
        bl_dx = float(bang_lift_cfg.get("shift_x_m", 0.006))
        bl_dy = float(bang_lift_cfg.get("shift_y_m", 0.0))
        x_ctr_b = 0.5 * (bl_x0 + bl_x1)
        x_hw_b = max(0.5 * (bl_x1 - bl_x0), 0.008)
        z_ctr_b = bl_z0 + 0.35 * (bl_z1 - bl_z0)
        z_hw_b = max(0.65 * (bl_z1 - bl_z0), 0.015)
        dx_n = np.abs(P[:, 0] - (head_cx + x_ctr_b)) / x_hw_b
        wx_b = np.where(dx_n < 1.0, 0.5 * (1.0 + np.cos(math.pi * dx_n)), 0.0)
        # Stronger lift near lower bang tips, smoothly tapering to 0 at forehead/crown
        tz_top = np.clip((bl_z1 - P[:, 2]) / max(bl_z1 - z_ctr_b, 0.015), 0.0, 1.0)
        tz_bot = np.clip((P[:, 2] - (bl_z0 - 0.025)) / 0.025, 0.0, 1.0)
        wz_b = (tz_top * tz_top * (3.0 - 2.0 * tz_top)) * (tz_bot * tz_bot * (3.0 - 2.0 * tz_bot))
        ty_b = np.clip((bl_ymax - P[:, 1]) / 0.030, 0.0, 1.0)
        wy_b = ty_b * ty_b * (3.0 - 2.0 * ty_b)
        w_bl = wx_b * wz_b * wy_b
        sel_bl = w_bl > 1e-4
        if np.any(sel_bl):
            P[sel_bl, 2] += bl_dz * w_bl[sel_bl]
            P[sel_bl, 0] += bl_dx * w_bl[sel_bl]
            P[sel_bl, 1] += bl_dy * w_bl[sel_bl]
            bang_lift_info = {
                "verts_lifted": int(sel_bl.sum()),
                "max_lift_z_m": round(float((bl_dz * w_bl[sel_bl]).max()), 4),
            }
            log("bang_eye_lift:", bang_lift_info)

    # Optional smooth rear-occiput curtain closure: gently draws parted upper-back hair strands
    # slightly inward toward X=0 across a Tripo rear-mannequin parting window so real textured hair
    # covers the back of the head seamlessly!
    occ_cfg = fit.get("back_occiput_close") or module.get("back_occiput_close") or {}
    occ_info = None
    if bool(occ_cfg.get("enabled", False)):
        oc_z0 = float(occ_cfg.get("z_min_m", chin_z - 0.060))
        oc_z1 = float(occ_cfg.get("z_max_m", float(f_hi[2]) - 0.030))
        oc_y0 = float(head_cy) + float(occ_cfg.get("y_min_offset_m", 0.020))
        oc_x_inner = float(occ_cfg.get("x_inner_m", 0.008))
        oc_x_outer = float(occ_cfg.get("x_outer_m", 0.095))
        oc_pull = float(occ_cfg.get("inward_pull_m", 0.016))
        z_ctr_o = 0.5 * (oc_z0 + oc_z1)
        z_hw_o = max(0.5 * (oc_z1 - oc_z0), 0.020)
        dz_o = np.abs(P[:, 2] - z_ctr_o) / z_hw_o
        wz_o = np.where(dz_o < 1.0, 0.5 * (1.0 + np.cos(math.pi * dz_o)), 0.0)
        ty_o = np.clip((P[:, 1] - oc_y0) / 0.035, 0.0, 1.0)
        wy_o = ty_o * ty_o * (3.0 - 2.0 * ty_o)
        dx_abs = np.abs(P[:, 0] - head_cx)
        # Smooth arch in |X|: 0 at centerline, peaks around x=0.035..0.055, smoothly fades to 0 at x_outer
        tx_in = np.clip((dx_abs - oc_x_inner) / 0.020, 0.0, 1.0)
        tx_out = np.clip((oc_x_outer - dx_abs) / max(oc_x_outer - 0.045, 0.025), 0.0, 1.0)
        wx_o = (tx_in * tx_in * (3.0 - 2.0 * tx_in)) * (tx_out * tx_out * (3.0 - 2.0 * tx_out))
        w_oc = wz_o * wy_o * wx_o
        sel_oc = w_oc > 1e-4
        if np.any(sel_oc):
            sign_x = np.sign(P[sel_oc, 0] - head_cx)
            shift_in = np.minimum(dx_abs[sel_oc] * 0.72, oc_pull * w_oc[sel_oc])
            P[sel_oc, 0] -= sign_x * shift_in
            occ_info = {"verts_closed": int(sel_oc.sum()), "max_pull_m": round(float(shift_in.max()), 4)}
            log("back_occiput_close:", occ_info)

    # Optional smooth below-neck vertical-drape straightening + outfit-back clearance
    # Removes Tripo's backward-swept "parachute" slant on long back hair so hair drapes vertically along the cape/waist/skirt!
    drape_cfg = fit.get("back_hair_drape") or module.get("back_hair_drape") or {}
    drape_info = None
    if bool(drape_cfg.get("enabled", False)):
        z_start = float(drape_cfg.get("z_start_m", chin_z - 0.020))
        z_full = float(drape_cfg.get("z_full_m", chin_z - 0.420))
        y_gate0 = float(head_cy) + float(drape_cfg.get("y_gate_start_m", 0.015))
        y_gate1 = float(head_cy) + float(drape_cfg.get("y_gate_full_m", 0.075))
        y_ref_top = float(drape_cfg.get("y_ref_top_m", 0.115))
        y_ref_bot = float(drape_cfg.get("y_ref_bot_m", 0.185))
        pull_ratio = float(drape_cfg.get("excess_pull_ratio", 0.58))
        base_pull = float(drape_cfg.get("base_pull_m", 0.032))
        max_pull = float(drape_cfg.get("max_pull_m", 0.115))
        z_bot_ref = float(P[:, 2].min())

        tz_d = np.clip((z_start - P[:, 2]) / max(z_start - z_full, 0.08), 0.0, 1.0)
        wz_d = tz_d * tz_d * (3.0 - 2.0 * tz_d)
        ty_d = np.clip((P[:, 1] - y_gate0) / max(y_gate1 - y_gate0, 0.02), 0.0, 1.0)
        wy_d = ty_d * ty_d * (3.0 - 2.0 * ty_d)
        w_d = wz_d * wy_d

        t_lin = np.clip((z_start - P[:, 2]) / max(z_start - z_bot_ref, 0.15), 0.0, 1.0)
        y_ref = y_ref_top + (y_ref_bot - y_ref_top) * t_lin
        excess = np.maximum(0.0, P[:, 1] - y_ref)
        pull = np.minimum(max_pull, (base_pull + excess * pull_ratio) * w_d)
        pulled_m = pull > 1e-4
        if np.any(pulled_m):
            P[pulled_m, 1] -= pull[pulled_m]

        # Outfit full-body clearance guarantee: keep EVERY hair vertex below the chin (front chest tendrils,
        # side curls, AND rear hair curtain) smoothly OUTSIDE the collar, cape, chest/bodice, corset, and skirt!
        pushed_back_cnt = 0
        pushed_front_cnt = 0
        clear_m = float(drape_cfg.get("outfit_back_clearance_m", 0.016))
        full_body_push = bool(drape_cfg.get("full_body_outfit_clearance", False))
        front_clear_m = float(drape_cfg.get("outfit_front_clearance_m", clear_m))
        if outfit_obj is not None and clear_m > 0.0:
            ome = outfit_obj.data
            ome.calc_loop_triangles()
            omw = outfit_obj.matrix_world
            overts = [omw @ v.co for v in ome.vertices]
            excluded_ov = set()
            for vi, wco in enumerate(overts):
                if full_body_push:
                    # Exclude extended T-pose upper-arm/forearm sleeves (|X|>0.145 above Z=1.20) so back-shoulder
                    # hair never gets yanked sideways past the T-pose arms, while keeping collar, cape core, bodice, corset & skirt!
                    is_arm_zone = float(wco.z) > 1.18
                    x_lim = 0.145 if is_arm_zone else 0.24
                    if abs(float(wco.x) - head_cx) > x_lim or float(wco.z) > chin_z + 0.02:
                        excluded_ov.add(vi)
                else:
                    is_lower = float(wco.z) < 0.96
                    x_lim = 0.24 if is_lower else 0.145
                    if abs(float(wco.x) - head_cx) > x_lim or float(wco.z) > chin_z + 0.02:
                        excluded_ov.add(vi)
            otris = [
                (t.vertices[0], t.vertices[1], t.vertices[2])
                for t in ome.loop_triangles
                if not (t.vertices[0] in excluded_ov or t.vertices[1] in excluded_ov or t.vertices[2] in excluded_ov)
            ]
            if otris:
                obvh = BVHTree.FromPolygons(overts, otris, all_triangles=True)
                N_h = len(P)
                if full_body_push:
                    # Full capelet+torso+skirt BVH (includes |X|<=0.22 shoulder capelet so back hair clears entire capelet!)
                    cape_excl = {
                        vi for vi, wco in enumerate(overts)
                        if (abs(float(wco.x) - head_cx) > (0.22 if float(wco.z) > 1.15 else 0.25))
                        or float(wco.z) > chin_z + 0.015
                    }
                    cape_tris = [
                        (t.vertices[0], t.vertices[1], t.vertices[2])
                        for t in ome.loop_triangles
                        if not (t.vertices[0] in cape_excl or t.vertices[1] in cape_excl or t.vertices[2] in cape_excl)
                    ]
                    cbvh = BVHTree.FromPolygons(overts, cape_tris, all_triangles=True) if cape_tris else obvh

                    # Build mesh adjacency for lock-aware connected-component front/back classification (ZERO strand tearing!)
                    me_h = obj.data
                    Eh = np.empty(len(me_h.edges) * 2, dtype=np.int64)
                    me_h.edges.foreach_get("vertices", Eh)
                    Eh = Eh.reshape(-1, 2)
                    degh = np.zeros(N_h, dtype=np.float64)
                    np.add.at(degh, Eh[:, 0], 1.0)
                    np.add.at(degh, Eh[:, 1], 1.0)

                    adj_sub = [[] for _ in range(N_h)]
                    sub_mask = P[:, 2] < (chin_z - 0.012)
                    for a_i, b_i in Eh:
                        if sub_mask[a_i] and sub_mask[b_i]:
                            adj_sub[int(a_i)].append(int(b_i))
                            adj_sub[int(b_i)].append(int(a_i))

                    # 1) Both anterior cheek tendrils (-X and +X, Y < +0.006, |X| in [0.042, 0.122]) + clear front-of-chest hair (Y < -0.018)
                    #    are classified FRONT TENDRILS so neither the right nor left tendril ever splits lengthwise!
                    ax_h = np.abs(P[:, 0] - head_cx)
                    is_front_lock = (P[:, 2] < (chin_z + 0.014)) & (
                        ((P[:, 1] < 0.006) & (ax_h >= 0.042) & (ax_h <= 0.122))
                        | ((P[:, 1] < -0.018) & (ax_h < 0.145))
                    )
                    # 2) Also label any coherent free lower tendril island (<= 35% of sub-chin verts, median Y < -0.010) as front
                    visited = np.zeros(N_h, dtype=bool)
                    total_sub = max(1, int(sub_mask.sum()))
                    front_comps = 0
                    for start_i in np.flatnonzero(sub_mask):
                        si = int(start_i)
                        if visited[si]:
                            continue
                        comp = []
                        stack = [si]
                        visited[si] = True
                        while stack:
                            u = stack.pop()
                            comp.append(u)
                            for nb in adj_sub[u]:
                                if not visited[nb]:
                                    visited[nb] = True
                                    stack.append(nb)
                        comp_arr = np.array(comp, dtype=np.int64)
                        comp_y = P[comp_arr, 1]
                        comp_x = np.abs(P[comp_arr, 0] - head_cx)
                        if len(comp_arr) <= int(0.35 * total_sub) and float(np.median(comp_y)) < -0.010 and float(np.percentile(comp_x, 50)) < 0.150:
                            is_front_lock[comp_arr] = True
                            front_comps += 1
                    # 3) Dilate front label across immediate tendril-edge neighbors still anterior to the shoulders (Y < +0.014)
                    #    so thick cylindrical front tendrils NEVER split lengthwise across their own rear face!
                    for _up in range(6):
                        for a_i, b_i in Eh:
                            if is_front_lock[a_i] and not is_front_lock[b_i] and P[b_i, 1] < 0.014 and P[b_i, 2] < (chin_z + 0.014) and abs(P[b_i, 0] - head_cx) < 0.130:
                                is_front_lock[b_i] = True
                            elif is_front_lock[b_i] and not is_front_lock[a_i] and P[a_i, 1] < 0.014 and P[a_i, 2] < (chin_z + 0.014) and abs(P[a_i, 0] - head_cx) < 0.130:
                                is_front_lock[a_i] = True

                    collar_front_m = float(drape_cfg.get("collar_front_clearance_m", 0.048))
                    cape_clear_m = float(drape_cfg.get("shoulder_cape_back_clearance_m", 0.026))
                    disp_f = np.zeros((N_h, 3), dtype=np.float64)
                    mask_f = np.zeros(N_h, dtype=bool)
                    disp_b = np.zeros((N_h, 3), dtype=np.float64)
                    mask_b = np.zeros(N_h, dtype=bool)

                    # Pass 1: sample per-vertex front bodice surface for front tendrils + back surface for back curtain
                    front_tgt_y_arr = np.full(N_h, np.nan, dtype=np.float64)
                    front_inward_dx = np.zeros(N_h, dtype=np.float64)
                    for i in range(N_h):
                        pz = float(P[i, 2])
                        if pz > chin_z + 0.012:
                            continue
                        px_i, py_i = float(P[i, 0]), float(P[i, 1])
                        dx_i = px_i - head_cx
                        ax_i = abs(dx_i)
                        if ax_i > 0.30:
                            continue

                        if is_front_lock[i]:
                            # FRONT TENDRIL: gentle smooth inward drift (no sharp elbow kink!) toward |X|<=0.088
                            inward_dx = 0.0
                            if 1.14 <= pz <= (chin_z + 0.008) and ax_i > 0.088:
                                zt_x = min(1.0, max(0.0, (pz - 1.14) / 0.080)) * min(1.0, max(0.0, (chin_z + 0.008 - pz) / 0.045))
                                pull_in = min(0.014, (ax_i - 0.088) * 0.55) * zt_x
                                inward_dx = (-pull_in if dx_i > 0.0 else pull_in)
                            front_inward_dx[i] = inward_dx
                            test_x = px_i + inward_dx
                            # Sample frontmost outfit surface across inner-to-outer bust band so true bust apex is captured!
                            front_y_surf = None
                            for ox in (test_x, test_x * 0.72, test_x * 0.52, test_x + (0.014 if dx_i >= 0.0 else -0.014)):
                                cur_o = Vector((ox, 0.14, min(pz, chin_z - 0.010)))
                                for _st in range(6):
                                    hl, hn, _fi, _hd = cbvh.ray_cast(cur_o, Vector((0.0, -1.0, 0.0)), 0.36)
                                    if hl is None:
                                        break
                                    if front_y_surf is None or float(hl.y) < front_y_surf:
                                        front_y_surf = float(hl.y)
                                    cur_o = hl + Vector((0.0, -0.002, 0.0))
                            if front_y_surf is not None:
                                zt_c = min(1.0, max(0.0, (pz - 1.10) / 0.055)) * min(1.0, max(0.0, (chin_z + 0.008 - pz) / 0.036))
                                tgt_f = front_clear_m + (collar_front_m - front_clear_m) * zt_c
                                front_tgt_y_arr[i] = front_y_surf - tgt_f
                        else:
                            # BACK & SIDE HAIR CURTAIN: route strictly BEHIND (+Y only!) the full shoulder capelet + bodice + skirt!
                            rear_y_surf = None
                            cur_o = Vector((px_i, -0.18, min(pz, chin_z - 0.010)))
                            for _st in range(8):
                                hl, hn, _fi, _hd = cbvh.ray_cast(cur_o, Vector((0.0, 1.0, 0.0)), 0.46)
                                if hl is None:
                                    break
                                if rear_y_surf is None or float(hl.y) > rear_y_surf:
                                    rear_y_surf = float(hl.y)
                                cur_o = hl + Vector((0.0, 0.002, 0.0))
                            if rear_y_surf is not None:
                                zt_b = min(1.0, max(0.0, (pz - 1.15) / 0.055)) * min(1.0, max(0.0, (chin_z + 0.010 - pz) / 0.036))
                                tgt_b = clear_m + (cape_clear_m - clear_m) * zt_b
                                need_y = (rear_y_surf + tgt_b) - py_i
                                if need_y > 1e-4:
                                    disp_b[i, 1] = need_y
                                    mask_b[i] = True
                                    pushed_back_cnt += 1

                    # Pass 2 (Monotonic Gravity Plumb-Line Envelope for Front Tendrils):
                    # Prevent front cheek tendrils from shrinkwrapping inward into the under-bust concavity below the bust apex!
                    # Once a tendril passes over the bust apex (Z ~ 1.18-1.26m), it hangs naturally straight down under gravity!
                    plumb_slope = float(drape_cfg.get("front_plumb_slope", 0.02))
                    for side_sign_f in (1.0, -1.0):
                        side_fm = is_front_lock & (((P[:, 0] - head_cx) * side_sign_f) >= 0.0)
                        bust_fm = side_fm & np.isfinite(front_tgt_y_arr) & (P[:, 2] >= 1.16) & (P[:, 2] <= 1.32)
                        y_bust_min = None
                        z_bust_apex = 1.25
                        if np.sum(bust_fm) >= 8:
                            y_bust_min = float(np.percentile(front_tgt_y_arr[bust_fm], 4))
                            apex_m = bust_fm & (front_tgt_y_arr <= y_bust_min + 0.010)
                            if np.any(apex_m):
                                z_bust_apex = float(np.percentile(P[apex_m, 2], 70))
                            log(f"front_plumb_line side={side_sign_f:+.0f}: y_bust_min={y_bust_min:.4f} z_bust_apex={z_bust_apex:.4f}")
                        for i in np.flatnonzero(side_fm):
                            pz = float(P[i, 2])
                            if pz > chin_z + 0.012:
                                continue
                            py_i = float(P[i, 1])
                            inward_dx = float(front_inward_dx[i])
                            ty = float(front_tgt_y_arr[i]) if np.isfinite(front_tgt_y_arr[i]) else None
                            if y_bust_min is not None and pz < z_bust_apex:
                                # Hang straight down vertically off the bust apex (zero under-bust shrinkwrap!)
                                plumb_y = y_bust_min + (z_bust_apex - pz) * plumb_slope
                                ty = plumb_y if ty is None else min(ty, plumb_y)
                            if ty is not None:
                                # Enforce exact vertical plumb line below bust apex even if rest vert was slightly behind!
                                dy_need = min(0.0, ty - py_i)
                                if dy_need < -1e-4 or abs(inward_dx) > 1e-4:
                                    disp_f[i, 0] = inward_dx
                                    disp_f[i, 1] = dy_need
                                    mask_f[i] = True
                                    pushed_front_cnt += 1

                    # Smooth front and back displacement fields separately along same-label edges (zero cross-label tearing!)
                    same_e = Eh[is_front_lock[Eh[:, 0]] == is_front_lock[Eh[:, 1]]]
                    deg_s = np.zeros(N_h, dtype=np.float64)
                    np.add.at(deg_s, same_e[:, 0], 1.0)
                    np.add.at(deg_s, same_e[:, 1], 1.0)

                    if np.any(mask_f):
                        raw_f = disp_f.copy()
                        for _ in range(20):
                            acc_f = np.zeros_like(disp_f)
                            np.add.at(acc_f, same_e[:, 0], disp_f[same_e[:, 1]])
                            np.add.at(acc_f, same_e[:, 1], disp_f[same_e[:, 0]])
                            avg_f = acc_f / np.maximum(deg_s, 1.0)[:, None]
                            disp_f = np.where(mask_f[:, None], 0.58 * disp_f + 0.42 * avg_f, 0.40 * disp_f + 0.60 * avg_f)
                            disp_f[:, 1] = np.where(mask_f, np.minimum(disp_f[:, 1], raw_f[:, 1] * 0.90), disp_f[:, 1])
                        disp_f[~is_front_lock] = 0.0

                    if np.any(mask_b):
                        raw_b = disp_b.copy()
                        for _ in range(12):
                            acc_b = np.zeros_like(disp_b)
                            np.add.at(acc_b, same_e[:, 0], disp_b[same_e[:, 1]])
                            np.add.at(acc_b, same_e[:, 1], disp_b[same_e[:, 0]])
                            avg_b = acc_b / np.maximum(deg_s, 1.0)[:, None]
                            disp_b = np.where(mask_b[:, None], 0.65 * disp_b + 0.35 * avg_b, 0.45 * disp_b + 0.55 * avg_b)
                            disp_b[:, 1] = np.where(mask_b, np.maximum(disp_b[:, 1], raw_b[:, 1] * 0.96), disp_b[:, 1])
                        disp_b[is_front_lock] = 0.0

                    # Wide smooth 5.2 cm cosine Z-fade into the jaw/neck + anti-tear smoothing on any cross-label boundary!
                    disp_tot = disp_f + disp_b
                    cross_e = Eh[is_front_lock[Eh[:, 0]] != is_front_lock[Eh[:, 1]]]
                    if len(cross_e) > 0:
                        seam_v = np.zeros(N_h, dtype=bool)
                        seam_v[cross_e[:, 0]] = True
                        seam_v[cross_e[:, 1]] = True
                        for _ in range(2):
                            nb_s = seam_v.copy()
                            nb_s[Eh[:, 0]] |= seam_v[Eh[:, 1]]
                            nb_s[Eh[:, 1]] |= seam_v[Eh[:, 0]]
                            seam_v = nb_s
                        for _ in range(6):
                            acc_t = np.zeros_like(disp_tot)
                            np.add.at(acc_t, Eh[:, 0], disp_tot[Eh[:, 1]])
                            np.add.at(acc_t, Eh[:, 1], disp_tot[Eh[:, 0]])
                            avg_t = acc_t / np.maximum(degh, 1.0)[:, None]
                            disp_tot = np.where(seam_v[:, None], 0.35 * disp_tot + 0.65 * avg_t, disp_tot)
                    z_fade = np.clip((chin_z + 0.014 - P[:, 2]) / 0.052, 0.0, 1.0)
                    z_fade = z_fade * z_fade * (3.0 - 2.0 * z_fade)
                    P += disp_tot * z_fade[:, None]

                    # =========================================================================
                    # Smooth Back-Hair Combing Pass (comb_back_hair_behind_arms_and_torso):
                    # Geometrically combs ALL back/side hair strictly BELOW chin/nape level
                    # smoothly BACKWARD (+Y) behind the virtual 72-deg lowered-arm & puffy-sleeve
                    # corridor, shoulder blades, back torso & back skirt, and gently gathers wide
                    # outer wings inward behind the back so lowered arms NEVER skewer hair sheets!
                    # 100% landmark-relative (safe for 1.05m Chibi through 1.85m tall characters)!
                    # =========================================================================
                    comb_cfg = drape_cfg.get("comb_back_hair") or {}
                    if bool(comb_cfg.get("enabled", False)):
                        anat_c = anatomy_metrics(armature, names)
                        h_sc_c = anat_c["h_scale"]
                        sh_z_c = anat_c["arm_z"]
                        hips_z_c = anat_c["hips_z"]
                        torso_c = anat_c["torso_len"]
                        sh_hw_c = anat_c["sh_half_w"]
                        # Landmark-relative defaults + HARD skull safety clamp so comb_back_hair NEVER deforms cranium/ears!
                        def_z_top = chin_z - 0.012 * h_sc_c
                        def_z_full = sh_z_c - 0.14 * torso_c
                        comb_z_top = min(float(comb_cfg.get("z_top_m", def_z_top)), chin_z + 0.012)
                        comb_z_full = min(float(comb_cfg.get("z_full_m", def_z_full)), comb_z_top - max(0.045 * h_sc_c, 0.04))
                        comb_margin_m = float(comb_cfg.get("rear_margin_m", 0.024 * h_sc_c))
                        comb_arm_extra_m = float(comb_cfg.get("lowered_arm_extra_m", 0.024 * h_sc_c))
                        comb_flank_m = float(comb_cfg.get("flank_sweep_m", 0.020 * h_sc_c))
                        comb_x_gather = float(comb_cfg.get("x_gather_ratio", 0.42))
                        comb_x_pivot = float(comb_cfg.get("x_gather_pivot_m", max(0.070, sh_hw_c * 0.92)))

                        # Build virtual lowered-arm (68 deg + 78 deg) + torso/skirt rear-Y envelope from fitted outfit_body
                        ov_np = np.array([(float(w.x), float(w.y), float(w.z)) for w in overts], dtype=np.float64)
                        l_ua_p = landmark(armature, names, "leftUpperArm") if "leftUpperArm" in names else Vector((head_cx + sh_hw_c, 0.026, sh_z_c))
                        r_ua_p = landmark(armature, names, "rightUpperArm") if "rightUpperArm" in names else Vector((head_cx - sh_hw_c, 0.026, sh_z_c))
                        l_sign_c = 1.0 if float(l_ua_p.x) >= head_cx else -1.0
                        arm_z_cut = sh_z_c - 0.14 * h_sc_c

                        arm_clouds = []
                        for deg_drop in (68.0, 78.0):
                            rad_d = math.radians(deg_drop)
                            c_d, s_d = math.cos(rad_d), math.sin(rad_d)
                            for side_s, piv_p in ((l_sign_c, l_ua_p), (-l_sign_c, r_ua_p)):
                                am = (((ov_np[:, 0] - head_cx) * side_s) > (sh_hw_c * 0.85)) & (ov_np[:, 2] > arm_z_cut)
                                if np.any(am):
                                    ap = ov_np[am].copy()
                                    dx_a = ap[:, 0] - float(piv_p.x)
                                    dz_a = ap[:, 2] - float(piv_p.z)
                                    # Lowering +X arm toward -Z: x' = px + dx*cos + dz*sin; z' = pz - dx*sin + dz*cos (opposite sign for -X arm)
                                    ap[:, 0] = float(piv_p.x) + dx_a * c_d + (side_s * dz_a) * s_d
                                    ap[:, 2] = float(piv_p.z) - (side_s * dx_a) * s_d + dz_a * c_d
                                    ap[:, 1] += comb_arm_extra_m
                                    arm_clouds.append(ap)
                        torso_cloud = ov_np[np.abs(ov_np[:, 0] - head_cx) < (sh_hw_c * 2.8 + 0.06)]
                        arm_cloud = np.vstack(arm_clouds) if arm_clouds else np.empty((0, 3), dtype=np.float64)

                        z_grid_lo = max(0.20, hips_z_c - 0.25 * h_sc_c)
                        z_grid_hi = chin_z + 0.04 * h_sc_c
                        z_grid = np.linspace(z_grid_lo, z_grid_hi, 38)
                        y_base_torso = float(head_cy) + 0.065 * h_sc_c
                        y_env_grid = np.full(len(z_grid), y_base_torso + comb_margin_m, dtype=np.float64)
                        for zi, zg in enumerate(z_grid):
                            yt = y_base_torso
                            mt = np.abs(torso_cloud[:, 2] - zg) < (0.032 * h_sc_c)
                            if np.sum(mt) >= 12:
                                yt = float(np.percentile(torso_cloud[mt, 1], 97))
                            ya = y_base_torso
                            if len(arm_cloud):
                                ma = np.abs(arm_cloud[:, 2] - zg) < (0.032 * h_sc_c)
                                if np.sum(ma) >= 8:
                                    ya = float(np.percentile(arm_cloud[ma, 1], 97))
                            lower_skirt_boost = (0.014 * h_sc_c) * max(0.0, min(1.0, ((hips_z_c + 0.06 * h_sc_c) - zg) / max(0.14 * h_sc_c, 0.05)))
                            y_env_grid[zi] = max(yt, ya) + comb_margin_m + lower_skirt_boost
                        for _sm in range(4):
                            y_env_grid[1:-1] = 0.25 * y_env_grid[:-2] + 0.50 * y_env_grid[1:-1] + 0.25 * y_env_grid[2:]

                        comb_disp = np.zeros((N_h, 3), dtype=np.float64)
                        comb_mask = np.zeros(N_h, dtype=bool)
                        flank_x0 = max(0.055, sh_hw_c * 0.72)
                        flank_xw = max(0.065, sh_hw_c * 0.90)
                        for i in range(N_h):
                            if is_front_lock[i]:
                                continue
                            pz = float(P[i, 2])
                            if pz >= comb_z_top:
                                continue
                            tz = max(0.0, min(1.0, (comb_z_top - pz) / max(comb_z_top - comb_z_full, 0.04)))
                            tz = tz * tz * (3.0 - 2.0 * tz)
                            dx_i = float(P[i, 0]) - head_cx
                            ax_i = abs(dx_i)
                            tf = max(0.0, min(1.0, (ax_i - flank_x0) / flank_xw))
                            tf = tf * tf * (3.0 - 2.0 * tf)
                            y_target = float(np.interp(pz, z_grid, y_env_grid)) + comb_flank_m * tf
                            need_cy = max(0.0, y_target - float(P[i, 1])) * tz

                            tx_z = max(0.0, min(1.0, (comb_z_top - pz) / max(0.20 * h_sc_c, 0.08)))
                            tx_z = tx_z * tx_z * (3.0 - 2.0 * tx_z)
                            need_cx = 0.0
                            if ax_i > comb_x_pivot and comb_x_gather > 1e-4:
                                pull_cx = (ax_i - comb_x_pivot) * comb_x_gather * tx_z
                                need_cx = (-pull_cx if dx_i > 0.0 else pull_cx)

                            if need_cy > 1e-4 or abs(need_cx) > 1e-4:
                                comb_disp[i, 0] = need_cx
                                comb_disp[i, 1] = need_cy
                                comb_mask[i] = True

                        if np.any(comb_mask):
                            raw_cd = comb_disp.copy()
                            for _ in range(10):
                                acc_c = np.zeros_like(comb_disp)
                                np.add.at(acc_c, same_e[:, 0], comb_disp[same_e[:, 1]])
                                np.add.at(acc_c, same_e[:, 1], comb_disp[same_e[:, 0]])
                                avg_c = acc_c / np.maximum(deg_s, 1.0)[:, None]
                                comb_disp = np.where(comb_mask[:, None], 0.65 * comb_disp + 0.35 * avg_c, 0.50 * comb_disp + 0.50 * avg_c)
                                comb_disp[:, 1] = np.where(comb_mask, np.maximum(comb_disp[:, 1], raw_cd[:, 1] * 0.96), comb_disp[:, 1])
                            comb_disp[is_front_lock] = 0.0
                            z_top_fade = np.clip((comb_z_top - P[:, 2]) / max(0.055 * h_sc_c, 0.03), 0.0, 1.0)
                            z_top_fade = z_top_fade * z_top_fade * (3.0 - 2.0 * z_top_fade)
                            P += comb_disp * z_top_fade[:, None]
                            log(
                                f"comb_back_hair: combed_verts={int(comb_mask.sum())} max_dy={float(comb_disp[:,1].max()):.3f}m "
                                f"max_dx={float(np.abs(comb_disp[:,0]).max()):.3f}m z_top={comb_z_top:.3f}m z_full={comb_z_full:.3f}m"
                            )

                    # Gentle gravity relax on wind-fanned lower back/side curls (landmark-relative below shoulder!)
                    relax_x = float(drape_cfg.get("lower_curl_gravity_relax", 0.0))
                    if relax_x > 1e-4:
                        anat_r = anatomy_metrics(armature, names)
                        h_sc_r = anat_r["h_scale"]
                        z_rel = np.clip(((chin_z - 0.08 * h_sc_r) - P[:, 2]) / max(0.32 * h_sc_r, 0.14), 0.0, 1.0)
                        z_rel = z_rel * z_rel * (3.0 - 2.0 * z_rel)
                        dx_rel = P[:, 0] - head_cx
                        ax_rel = np.abs(dx_rel)
                        excess_x = np.maximum(0.0, ax_rel - 0.135)
                        # Only relax back/side fanned locks (~is_front_lock) smoothly inward & slightly downward
                        rel_mask = (~is_front_lock) & (excess_x > 1e-4) & (z_rel > 1e-4)
                        if np.any(rel_mask):
                            inward_shift = excess_x * relax_x * z_rel
                            P[rel_mask, 0] -= np.sign(dx_rel[rel_mask]) * inward_shift[rel_mask]
                            P[rel_mask, 2] -= np.minimum(0.014, inward_shift[rel_mask] * 0.25)

                    # Final gentle snug radial clearance floor (1.0-1.2 cm) so embedded_front == 0 and embedded_back == 0
                    rad_b = np.zeros((N_h, 3), dtype=np.float64)
                    rad_mask = np.zeros(N_h, dtype=bool)
                    for i in range(N_h):
                        pz = float(P[i, 2])
                        if pz > chin_z - 0.005:
                            continue
                        cy_c = 0.024 if pz >= 1.25 else (0.015 if pz >= 1.00 else 0.020)
                        dx_c, dy_c = float(P[i, 0]) - head_cx, float(P[i, 1]) - cy_c
                        r_pt = math.hypot(dx_c, dy_c)
                        if r_pt > 0.36 or r_pt < 1e-4:
                            continue
                        rad_v = Vector((dx_c / r_pt, dy_c / r_pt, 0.0))
                        r_outer = -1.0
                        cur_o = Vector((head_cx, cy_c, pz))
                        for _st in range(8):
                            hl, hn, _fi, _hd = obvh.ray_cast(cur_o, rad_v, 0.38)
                            if hl is None:
                                break
                            r_hit = math.hypot(float(hl.x) - head_cx, float(hl.y) - cy_c)
                            if r_hit > r_outer:
                                r_outer = r_hit
                            cur_o = hl + rad_v * 0.002
                        tgt_rf = 0.010 if is_front_lock[i] else 0.012
                        if r_outer > 0.0 and r_pt < r_outer + tgt_rf:
                            need_r = (r_outer + tgt_rf) - r_pt
                            rad_b[i, 0] = rad_v.x * need_r
                            rad_b[i, 1] = rad_v.y * need_r
                            rad_mask[i] = True
                    if np.any(rad_mask):
                        raw_rb = rad_b.copy()
                        for _ in range(4):
                            acc_r = np.zeros_like(rad_b)
                            np.add.at(acc_r, same_e[:, 0], rad_b[same_e[:, 1]])
                            np.add.at(acc_r, same_e[:, 1], rad_b[same_e[:, 0]])
                            avg_r = acc_r / np.maximum(deg_s, 1.0)[:, None]
                            rad_b = np.where(rad_mask[:, None], 0.75 * rad_b + 0.25 * avg_r, 0.50 * rad_b + 0.50 * avg_r)
                        rn0 = np.linalg.norm(raw_rb, axis=1, keepdims=True)
                        rn1 = np.linalg.norm(rad_b, axis=1, keepdims=True)
                        rad_b *= np.where(rad_mask[:, None] & (rn1 > 1e-6) & (rn1 < rn0), rn0 / np.maximum(rn1, 1e-6), 1.0)
                        P += rad_b * z_fade[:, None]

                    log(
                        f"hair_lock_router: front_comps={front_comps} front_verts={int(is_front_lock.sum())} "
                        f"pushed_front={pushed_front_cnt} pushed_back={pushed_back_cnt} rad_back_fix={int(rad_mask.sum())} relax_x={relax_x}"
                    )
                else:
                    push_y = np.zeros(N_h, dtype=np.float64)
                    push_mask = np.zeros(N_h, dtype=bool)
                    for i in range(N_h):
                        if P[i, 2] > chin_z + 0.01 or P[i, 1] < head_cy + 0.015 or abs(P[i, 0] - head_cx) > 0.26:
                            continue
                        ray_origin = Vector((float(P[i, 0]), float(head_cy) - 0.02, float(P[i, 2])))
                        rear_y_surf = None
                        cur_o = ray_origin
                        for _step in range(6):
                            hl, hn, _f2, hd = obvh.ray_cast(cur_o, Vector((0.0, 1.0, 0.0)), 0.40)
                            if hl is None:
                                break
                            if float(hl.y) > head_cy:
                                rear_y_surf = float(hl.y)
                            cur_o = hl + Vector((0.0, 0.002, 0.0))
                        if rear_y_surf is not None:
                            need = (rear_y_surf + clear_m) - float(P[i, 1])
                            if need > 0.0:
                                push_y[i] = need
                                push_mask[i] = True
                    if np.any(push_mask):
                        me_h = obj.data
                        Eh = np.empty(len(me_h.edges) * 2, dtype=np.int64)
                        me_h.edges.foreach_get("vertices", Eh)
                        Eh = Eh.reshape(-1, 2)
                        degh = np.zeros(N_h, dtype=np.float64)
                        np.add.at(degh, Eh[:, 0], 1.0)
                        np.add.at(degh, Eh[:, 1], 1.0)
                        raw_push = push_y.copy()
                        for _ in range(5):
                            acc_p = np.zeros(N_h, dtype=np.float64)
                            np.add.at(acc_p, Eh[:, 0], push_y[Eh[:, 1]])
                            np.add.at(acc_p, Eh[:, 1], push_y[Eh[:, 0]])
                            avg_p = acc_p / np.maximum(degh, 1.0)
                            push_y = np.where(push_mask, np.maximum(raw_push, 0.65 * push_y + 0.35 * avg_p), 0.55 * push_y + 0.45 * avg_p)
                        z_fade = np.clip((chin_z + 0.01 - P[:, 2]) / 0.05, 0.0, 1.0)
                        P[:, 1] += push_y * z_fade
                        pushed_back_cnt = int(push_mask.sum())

        drape_info = {
            "verts_pulled": int(pulled_m.sum()),
            "max_pull_m": round(float(pull.max()), 4) if np.any(pulled_m) else 0.0,
            "outfit_clearance_pushed_back": pushed_back_cnt,
            "outfit_clearance_pushed_front": pushed_front_cnt,
            "full_body_push": full_body_push,
        }
        log("back_hair_drape:", drape_info)

    # Optional clean front-tendril trim & smooth anime-tip taper (removes messy Tripo waist claw webs & horizontal ladder rungs
    # below front_trim_z_m so the two sleek face-framing strands end gracefully over the white bodice like the reference art!)
    front_trim_z = drape_cfg.get("front_tendril_trim_z_m") if isinstance(drape_cfg, dict) else None
    if front_trim_z is not None and isinstance(drape_cfg, dict) and drape_cfg.get("enabled", False):
        tz_cut = float(front_trim_z)
        taper_len = float(drape_cfg.get("front_tendril_taper_m", 0.042))
        # Taper front tendril tips smoothly to sleek pointed locks across [tz_cut, tz_cut + taper_len] before trimming below tz_cut!
        for side_s_t in (1.0, -1.0):
            fm_s = is_front_lock & (((P[:, 0] - head_cx) * side_s_t) >= 0.0) & (P[:, 2] >= tz_cut) & (P[:, 2] <= tz_cut + taper_len + 0.02)
            if np.sum(fm_s) >= 10:
                ref_band = fm_s & (P[:, 2] >= tz_cut + taper_len * 0.45) & (P[:, 2] <= tz_cut + taper_len + 0.015)
                cx_tip = float(np.median(P[ref_band, 0])) if np.any(ref_band) else float(np.median(P[fm_s, 0]))
                cy_tip = float(np.median(P[ref_band, 1])) if np.any(ref_band) else float(np.median(P[fm_s, 1]))
                for vi_t in np.flatnonzero(fm_s):
                    pz_t = float(P[vi_t, 2])
                    if pz_t < tz_cut + taper_len:
                        u_t = max(0.0, min(1.0, (tz_cut + taper_len - pz_t) / max(taper_len, 1e-4)))
                        shrink_t = 0.86 * (u_t ** 1.45)
                        P[vi_t, 0] = P[vi_t, 0] * (1.0 - shrink_t) + cx_tip * shrink_t
                        P[vi_t, 1] = P[vi_t, 1] * (1.0 - shrink_t) + cy_tip * shrink_t

    write_coords_np(obj, P)
    # Cleanly snip any stretched front<->back bridging triangles in the neck/armpit zone (Z in [1.05, 1.39])
    # AND trim messy shredded lower front-tendril claw webs below front_tendril_trim_z_m!
    if isinstance(drape_cfg, dict) and drape_cfg.get("enabled", False) and bool(drape_cfg.get("full_body_outfit_clearance", False)):
        bm_br = bmesh.new()
        bm_br.from_mesh(obj.data)
        bm_br.verts.ensure_lookup_table()
        mw_br = obj.matrix_world
        doomed_br = []
        trimmed_front_faces = 0
        tz_cut = float(front_trim_z) if front_trim_z is not None else -99.0
        for f in bm_br.faces:
            wvs = [mw_br @ v.co for v in f.verts]
            cz = sum(w.z for w in wvs) / len(wvs)
            # 1) Trim messy shredded lower front claw webs & horizontal waist rungs below tz_cut
            if front_trim_z is not None and cz < tz_cut and any(v.index < len(is_front_lock) and is_front_lock[v.index] for v in f.verts):
                doomed_br.append(f)
                trimmed_front_faces += 1
                continue
            # 2) Snip stretched bridging triangles across neck/armpit or front<->back seams (including spiky front-tendril rim triangles)
            if 1.00 <= cz <= 1.39:
                max_el = max((wvs[k] - wvs[(k + 1) % len(wvs)]).length for k in range(len(wvs)))
                ys = [w.y for w in wvs]
                if max_el > 0.044 or ((max(ys) - min(ys)) > 0.032 and max_el > 0.034) or (1.26 <= cz <= 1.37 and min(ys) < -0.010 and max_el > 0.030):
                    doomed_br.append(f)
        if doomed_br:
            bmesh.ops.delete(bm_br, geom=doomed_br, context="FACES")
            # Also drop tiny disconnected front-tendril debris islands (< 35 faces) left after trimming!
            if trimmed_front_faces > 0:
                seen_f = set()
                debris_f = []
                for f0 in bm_br.faces:
                    if f0 in seen_f:
                        continue
                    comp_f, stk = [], [f0]
                    seen_f.add(f0)
                    while stk:
                        cf = stk.pop()
                        comp_f.append(cf)
                        for v in cf.verts:
                            for lf in v.link_faces:
                                if lf not in seen_f:
                                    seen_f.add(lf)
                                    stk.append(lf)
                    if len(comp_f) < 40:
                        c_med = sum((mw_br @ v.co for cf in comp_f for v in cf.verts), Vector((0, 0, 0))) / max(1, sum(len(cf.verts) for cf in comp_f))
                        if c_med.y < -0.020 and c_med.z < 1.32:
                            debris_f.extend(comp_f)
                if debris_f:
                    bmesh.ops.delete(bm_br, geom=debris_f, context="FACES")
            orphans = [v for v in bm_br.verts if not v.link_faces]
            if orphans:
                bmesh.ops.delete(bm_br, geom=orphans, context="VERTS")
            bm_br.to_mesh(obj.data)
            obj.data.update()
            log(f"hair_bridge_snip: deleted_faces={len(doomed_br)} trimmed_front={trimmed_front_faces} orphan_verts={len(orphans)}")
        bm_br.free()
        P = world_coords_np(obj)
    n_lo, n_hi = P.min(axis=0), P.max(axis=0)
    stats = {
        "anchor_mode": "head_wig",
        "scale": round(scale, 4),
        "rotation_deg": list(rot_deg),
        "vroid_head_h_m": round(head_h, 4),
        "vroid_chin_z_m": round(chin_z, 4),
        "vroid_face_front_y_m": round(face_front_y, 4),
        "wig_z_range_m": [round(float(n_lo[2]), 4), round(float(n_hi[2]), 4)],
        "translation": [round(float(v), 4) for v in trans],
        "front_seat": front_seat_info,
        "bang_eye_lift": bang_lift_info,
        "back_hair_drape": drape_info,
    }
    log("head wig fit:", stats)
    return stats


def strip_mannequin_face(obj, face_obj, armature, names, module: dict) -> dict:
    """Surgically strip the featureless mannequin face inside a Tripo hair/ears wig
    (supporting high-chroma cyan/green or legacy warm-peach), tuck VRoid's zero-delta bald
    scalp inward, and shrinkwrap front bangs outward so VRoid's real animated Face shows
    cleanly with ZERO jagged holes and ZERO forehead/crown poke-through."""
    if not module.get("strip_mannequin_face", False) or face_obj is None:
        return {"stripped_faces": 0, "skipped": True}
    cfg = dict(module.get("face_strip") or {})
    if not cfg.get("enabled", True):
        return {"stripped_faces": 0, "skipped": True}

    me = obj.data
    P = world_coords_np(obj)
    N = len(P)
    if N == 0:
        return {"stripped_faces": 0}

    fme = face_obj.data
    fme.calc_loop_triangles()
    f_verts = [face_obj.matrix_world @ v.co for v in fme.vertices]
    f_tris = [tuple(t.vertices) for t in fme.loop_triangles]
    fbvh = BVHTree.FromPolygons(f_verts, f_tris, all_triangles=True)
    F = world_coords_np(face_obj)
    f_lo, f_hi = F.min(axis=0), F.max(axis=0)
    cx = float(0.5 * (f_lo[0] + f_hi[0]))
    cy = float(0.5 * (f_lo[1] + f_hi[1]))
    head_h = max(float(f_hi[2] - f_lo[2]), 0.16)
    head_w = max(float(f_hi[0] - f_lo[0]), 0.14)

    d_face = np.empty(N, dtype=np.float64)
    s_dist = np.empty(N, dtype=np.float64)
    for i in range(N):
        loc, nrm, _, d = fbvh.find_nearest(Vector(P[i]))
        d_face[i] = d
        s_dist[i] = float((Vector(P[i]) - loc).dot(nrm))

    vcol, tex_name = sample_vertex_colors(obj)
    mode = str(cfg.get("mode", "chroma_cyan")).lower()
    max_d = float(cfg.get("max_face_dist_m", 0.070))
    max_s = float(cfg.get("max_s_dist_m", 0.065))

    max_y_off = float(cfg.get("max_y_offset_m", 0.035))
    max_z_off = float(cfg.get("max_z_offset_m", 0.015))
    face_box = (
        (np.abs(P[:, 0] - cx) < head_w * 0.68)
        & (P[:, 2] > f_lo[2] - 0.055)
        & (P[:, 2] < f_hi[2] + max_z_off)
        & (P[:, 1] < cy + max_y_off)
    )

    if mode in ("chroma_cyan", "chroma_green"):
        cmax = vcol.max(axis=1)
        cmin = vcol.min(axis=1)
        sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
        if mode == "chroma_cyan":
            chroma_excess = 0.5 * (vcol[:, 1] + vcol[:, 2]) - vcol[:, 0]
            min_exc = float(cfg.get("min_cyan_excess", 0.14))
            min_sat = float(cfg.get("min_cyan_sat", 0.22))
        else:
            chroma_excess = vcol[:, 1] - np.maximum(vcol[:, 0], vcol[:, 2])
            min_exc = float(cfg.get("min_green_excess", 0.14))
            min_sat = float(cfg.get("min_green_sat", 0.22))
        is_mannequin = (chroma_excess > min_exc) & (sat > min_sat)
        # Edge fringe cleanup catches anti-aliased cyan/green border pixels without touching blue/cyan hair
        if mode == "chroma_green":
            # Also catch dark emerald/teal green-to-blue mannequin rim flaps tightly inside face cavity (true blue/cyan hair has b - g > 0.08)
            teal_rim = ((vcol[:, 1] - vcol[:, 0]) > 0.05) & ((vcol[:, 1] - vcol[:, 2]) > -0.05) & (sat > 0.14) & (d_face < 0.048)
            is_mannequin |= teal_rim
            if bool(cfg.get("strip_olive_mannequin", False)):
                # For warm orange/red/brown hair (zero green accessories), catch shadowed olive-green mannequin bleed!
                olive_rim = (
                    (vcol[:, 1] > vcol[:, 0] * float(cfg.get("olive_g_over_r", 0.78)))
                    & (vcol[:, 1] > vcol[:, 2] + float(cfg.get("olive_g_minus_b", 0.04)))
                    & (vcol[:, 0] < float(cfg.get("olive_max_r", 0.68)))
                    & (sat > float(cfg.get("olive_min_sat", 0.16)))
                )
                is_mannequin |= olive_rim
                fringe_mask = ((chroma_excess > min_exc * 0.30) & (sat > min_sat * 0.40)) | teal_rim | olive_rim
            else:
                fringe_mask = ((chroma_excess > min_exc * 0.40) & (sat > min_sat * 0.45)) | teal_rim
        else:
            fringe_mask = (chroma_excess > min_exc * 0.45) & (sat > min_sat * 0.50)
        face_ref = np.median(vcol[face_box & is_mannequin], axis=0) if (face_box & is_mannequin).any() else np.array([0.0, 0.85, 0.85])
        # Also catch shaded dark underside of the mannequin chin/jaw cap right under VRoid's chin (never side locks!)
        chin_cap = (
            (np.abs(P[:, 0] - cx) < head_w * 0.30)
            & (P[:, 1] < cy - 0.016)
            & (P[:, 2] > f_lo[2] - 0.032)
            & (P[:, 2] < f_lo[2] + head_h * 0.22)
            & (d_face < 0.025)
            & (s_dist < 0.016)
        )
        raw_strip = (face_box & is_mannequin & (d_face < max_d) & (s_dist < max_s)) | chin_cap
    else:
        # Legacy warm-peach discriminator
        sample_zone = (
            (np.abs(P[:, 0] - cx) < head_w * 0.28)
            & (P[:, 2] > f_lo[2] + head_h * 0.08)
            & (P[:, 2] < f_lo[2] + head_h * 0.56)
            & (P[:, 1] < cy - 0.02)
            & (d_face < 0.028)
        )
        warm_sample = sample_zone & ((vcol[:, 0] - vcol[:, 2]) > 0.03) & ((vcol[:, 1] - vcol[:, 2]) < 0.22)
        face_ref = np.median(vcol[warm_sample], axis=0) if warm_sample.sum() >= 10 else np.array([0.95, 0.80, 0.74])
        tol_rgb = float(cfg.get("color_tol_rgb", 0.34))
        min_rg = float(cfg.get("min_rg_diff", 0.055))
        max_gb = float(cfg.get("max_gb_diff", 0.12))
        is_mannequin = (
            (vcol[:, 0] > 0.40)
            & ((vcol[:, 0] - vcol[:, 1]) > min_rg)
            & ((vcol[:, 1] - vcol[:, 2]) < max_gb)
            & ((vcol[:, 0] - vcol[:, 2]) > min_rg + 0.01)
            & (np.linalg.norm(vcol - face_ref, axis=1) < tol_rgb)
        )
        fringe_mask = is_mannequin
        is_silver_hair = ((vcol[:, 0] - vcol[:, 1]) < 0.045) & (vcol[:, 2] > 0.55)
        is_gold_hair = ((vcol[:, 1] - vcol[:, 2]) > 0.16) & (vcol[:, 0] > 0.55)
        raw_strip = face_box & (~(is_silver_hair | is_gold_hair)) & is_mannequin & (d_face < max_d) & (s_dist < max_s)

    E = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    adj = [[] for _ in range(N)]
    for a, b in E:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))

    parent = np.arange(N)

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in E[raw_strip[E[:, 0]] & raw_strip[E[:, 1]]]:
        ra, rb = _find(int(a)), _find(int(b))
        if ra != rb:
            parent[ra] = rb
    roots = np.array([_find(i) if raw_strip[i] else -1 for i in range(N)])
    strip_mask = np.zeros(N, dtype=bool)
    for rid in np.unique(roots[roots >= 0]):
        mem = np.flatnonzero(roots == rid)
        if len(mem) >= int(cfg.get("min_strip_island_verts", 10)):
            strip_mask[mem] = True

    # Dilate 1-3 hops strictly onto anti-aliased fringe pixels inside face_box
    fringe_ok = face_box & fringe_mask & (d_face < max_d + 0.012)
    fringe_hops = int(cfg.get("fringe_dilate_hops", 2 if mode in ("chroma_cyan", "chroma_green") else 1))
    for _ in range(fringe_hops):
        add = [b for a in np.flatnonzero(strip_mask) for b in adj[int(a)] if fringe_ok[b] and not strip_mask[b]]
        if not add:
            break
        strip_mask[add] = True

    S = set(int(i) for i in np.flatnonzero(strip_mask))
    n_before = len(me.polygons)
    doomed_cnt = 0
    stranded_cnt = 0
    if S:
        touched = {b for a in S for b in adj[a] if b not in S}
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        vert_touched = {v: (v.index in touched) for v in bm.verts}
        doomed = [f for f in bm.faces if any(v.index in S for v in f.verts)]
        doomed_cnt = len(doomed)
        bmesh.ops.delete(bm, geom=doomed, context="FACES")

        # Clean stranded slivers touching the stripped boundary OR tiny floating chin/jaw chips
        sliver_max = int(cfg.get("sliver_max_faces", 80))
        strip_untouched_slivers = bool(cfg.get("strip_untouched_slivers", mode != "chroma_green"))
        seen_f = set()
        stranded = []
        for f0 in bm.faces:
            if f0 in seen_f:
                continue
            comp_f, stk = [], [f0]
            seen_f.add(f0)
            while stk:
                cf = stk.pop()
                comp_f.append(cf)
                for v in cf.verts:
                    for lf in v.link_faces:
                        if lf not in seen_f:
                            seen_f.add(lf)
                            stk.append(lf)
            if len(comp_f) < sliver_max and (
                any(vert_touched.get(v, False) for cf in comp_f for v in cf.verts)
                or (strip_untouched_slivers and len(comp_f) < 45)
            ):
                stranded.extend(comp_f)
        if stranded:
            stranded_cnt = len(stranded)
            bmesh.ops.delete(bm, geom=stranded, context="FACES")

        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bm.to_mesh(me)
        bm.free()
        me.update()

    # Step 2: BlendShape-safe VRoid bald-scalp & rear-cranium tuck (NEVER moves any vertex with facial shape-key delta!)
    tucked_cnt = 0
    if cfg.get("tuck_bald_cranium", True) and fme.shape_keys is not None:
        sk_blocks = list(fme.shape_keys.key_blocks)
        basis = sk_blocks[0]
        nv_f = len(fme.vertices)
        sk_locked = np.zeros(nv_f, dtype=bool)
        if len(sk_blocks) > 1:
            b_co = np.empty(nv_f * 3, dtype=np.float64)
            basis.data.foreach_get("co", b_co)
            b_co = b_co.reshape(nv_f, 3)
            tmp_co = np.empty(nv_f * 3, dtype=np.float64)
            for kb in sk_blocks[1:]:
                kb.data.foreach_get("co", tmp_co)
                diff = np.linalg.norm(tmp_co.reshape(nv_f, 3) - b_co, axis=1)
                sk_locked |= (diff > 1e-4)

        tuck_z0 = f_lo[2] + head_h * float(cfg.get("cranium_tuck_z_frac", 0.62))
        crown_z0 = f_lo[2] + head_h * 0.68
        tuck_max = float(cfg.get("cranium_tuck_m", 0.018))
        crown_max = float(cfg.get("crown_tuck_m", 0.032))
        f_rot3 = face_obj.matrix_world.to_3x3()
        f_inv_rot = f_rot3.inverted()
        head_ctr = Vector((cx, cy, f_lo[2] + head_h * 0.46))

        for vi, v in enumerate(fme.vertices):
            w = face_obj.matrix_world @ v.co
            is_bald_crown = (w.z > crown_z0) or (w.y > cy + 0.022 and w.z > f_lo[2] + head_h * 0.25)
            # Never touch any expression-animated vertex in the lower/front face; bald top crown & rear skull have zero eye/mouth features
            if sk_locked[vi] and not is_bald_crown:
                continue
            ramp_top = max(0.0, min(1.0, (w.z - tuck_z0) / max(head_h * 0.14, 0.02)))
            ramp_crown = max(0.0, min(1.0, (w.z - crown_z0) / max(head_h * 0.10, 0.02)))
            ramp_back = max(0.0, min(1.0, (w.y - (cy + 0.012)) / 0.028)) if w.z > f_lo[2] + head_h * 0.22 else 0.0
            amt = max(tuck_max * max(ramp_top, ramp_back), crown_max * ramp_crown)
            if amt <= 1e-4:
                continue
            rad_dir = w - head_ctr
            if rad_dir.length < 1e-4:
                continue
            delta_local = f_inv_rot @ (-rad_dir.normalized() * amt)
            v.co += delta_local
            for kb in sk_blocks:
                kb.data[vi].co += delta_local
            tucked_cnt += 1
        fme.update()
        log(f"blendshape-safe scalp tuck: {tucked_cnt} verts tucked (face expression verts locked={int(sk_locked.sum())})")

    # Step 2B: Despill any residual cyan/green chroma flecks on hair_ears base-color texture (ear roots / bang rims)
    if mode in ("chroma_cyan", "chroma_green"):
        for mat in me.materials:
            if not mat or not mat.use_nodes or not mat.node_tree:
                continue
            for nd in mat.node_tree.nodes:
                if nd.type == "TEX_IMAGE" and nd.image and nd.image.colorspace_settings.name in ("sRGB", "sRGB EOTF"):
                    img = nd.image
                    if img.size[0] <= 0 or img.size[1] <= 0:
                        continue
                    buf = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
                    img.pixels.foreach_get(buf)
                    px = buf.reshape(-1, 4)
                    rgb = px[:, :3]
                    cmax = rgb.max(axis=1)
                    cmin = rgb.min(axis=1)
                    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
                    exc = (0.5 * (rgb[:, 1] + rgb[:, 2]) - rgb[:, 0]) if mode == "chroma_cyan" else (rgb[:, 1] - np.maximum(rgb[:, 0], rgb[:, 2]))
                    spill = (exc > 0.11) & (sat > 0.20)
                    # Also catch green-to-blue blended teal fringe (g > r + 0.06 and g >= b - 0.05) while preserving true sky-cyan/blue hair (where b - g > 0.08)!
                    teal_blend = (mode == "chroma_green") & ((rgb[:, 1] - rgb[:, 0]) > 0.06) & ((rgb[:, 1] - rgb[:, 2]) > -0.05) & (sat > 0.14)
                    soft_spill = (mode == "chroma_green") & (~spill) & (((exc > 0.015) & (sat > 0.07)) | teal_blend)
                    if mode == "chroma_green" and bool(cfg.get("despill_olive", False)):
                        olive_tex = (
                            (rgb[:, 1] > rgb[:, 0] * float(cfg.get("olive_g_over_r", 0.78)))
                            & (rgb[:, 1] > rgb[:, 2] + float(cfg.get("olive_g_minus_b", 0.04)))
                            & (rgb[:, 0] < float(cfg.get("olive_max_r", 0.68)))
                            & (sat > float(cfg.get("olive_min_sat", 0.16)))
                        )
                        soft_spill = soft_spill | ((~spill) & olive_tex)
                    if spill.any() or soft_spill.any():
                        if mode == "chroma_green":
                            # Neighbor-color UV dilation inpainting: white headdress crevices become pure white,
                            # while back-hair & bang-tip green slivers seamlessly inherit surrounding hair color!
                            h_i, w_i = img.size[1], img.size[0]
                            img_rgb = px[:, :3].reshape(h_i, w_i, 3).copy()
                            bad = (spill | soft_spill).reshape(h_i, w_i)
                            # Dilate the bad mask to swallow anti-aliased green/olive halo pixels before inpainting!
                            dil_px = int(cfg.get("despill_dilate_px", 5))
                            for _ in range(dil_px):
                                nb = bad.copy()
                                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                    nb |= np.roll(np.roll(bad, dy, axis=0), dx, axis=1)
                                bad = nb
                            valid = ~bad
                            for _ in range(max(16, dil_px * 3)):
                                if not bad.any():
                                    break
                                v_f = valid.astype(np.float32)
                                acc = np.zeros_like(img_rgb)
                                cnt = np.zeros((h_i, w_i), dtype=np.float32)
                                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                                    s_v = np.roll(np.roll(v_f, dy, axis=0), dx, axis=1)
                                    s_c = np.roll(np.roll(img_rgb * v_f[:, :, None], dy, axis=0), dx, axis=1)
                                    acc += s_c
                                    cnt += s_v
                                fill = bad & (cnt > 0.0)
                                if not fill.any():
                                    break
                                img_rgb[fill] = acc[fill] / cnt[fill, None]
                                valid[fill] = True
                                bad[fill] = False
                            if bad.any():
                                # Coarse-to-fine fallback: downsample 8x, dilate 48 passes, upsample so ZERO green texels survive anywhere!
                                ds = 8
                                h_c, w_c = max(h_i // ds, 8), max(w_i // ds, 8)
                                c_rgb = img_rgb[: h_c * ds : ds, : w_c * ds : ds].copy()
                                c_bad = bad[: h_c * ds : ds, : w_c * ds : ds].copy()
                                c_val = ~c_bad
                                for _ in range(48):
                                    if not c_bad.any():
                                        break
                                    vf = c_val.astype(np.float32)
                                    acc_c = np.zeros_like(c_rgb)
                                    cnt_c = np.zeros((h_c, w_c), dtype=np.float32)
                                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                                        sv = np.roll(np.roll(vf, dy, axis=0), dx, axis=1)
                                        sc = np.roll(np.roll(c_rgb * vf[:, :, None], dy, axis=0), dx, axis=1)
                                        acc_c += sc
                                        cnt_c += sv
                                    fl = c_bad & (cnt_c > 0.0)
                                    if not fl.any():
                                        break
                                    c_rgb[fl] = acc_c[fl] / cnt_c[fl, None]
                                    c_val[fl] = True
                                    c_bad[fl] = False
                                if c_bad.any():
                                    c_rgb[c_bad] = np.array([0.86, 0.86, 0.89], dtype=np.float32)
                                by, bx = np.nonzero(bad)
                                img_rgb[by, bx] = c_rgb[np.minimum(by // ds, h_c - 1), np.minimum(bx // ds, w_c - 1)]
                            px[:, :3] = img_rgb.reshape(-1, 3)
                        else:
                            px[spill, 0] = 0.86
                            px[spill, 1] = 0.86
                            px[spill, 2] = 0.89
                        img.pixels.foreach_set(px.ravel())
                        img.pack()
                        log(f"despilled {int(spill.sum())} hard + {int(soft_spill.sum())} soft {mode} texels on {img.name}")

    # Step 3: Bangs shrinkwrap-out clearance guarantee (keeps bangs floating cleanly in front of VRoid Face!)
    pushed_cnt = 0
    clearance = float(cfg.get("bangs_clearance_m", 0.0055))
    if clearance > 0.0 and len(me.vertices) > 0:
        fme.calc_loop_triangles()
        f_verts2 = [face_obj.matrix_world @ v.co for v in fme.vertices]
        f_tris2 = [tuple(t.vertices) for t in fme.loop_triangles]
        fbvh2 = BVHTree.FromPolygons(f_verts2, f_tris2, all_triangles=True)
        P2 = world_coords_np(obj)
        N2 = len(P2)
        disp = np.zeros((N2, 3), dtype=np.float64)
        pushed_mask = np.zeros(N2, dtype=bool)
        for i in range(N2):
            if abs(P2[i, 0] - cx) > head_w * 0.72 or P2[i, 2] > f_hi[2] + 0.04 or P2[i, 1] > cy + 0.03:
                continue
            loc, nrm, _, d = fbvh2.find_nearest(Vector(P2[i]))
            if d > 0.045:
                continue
            sd = float((Vector(P2[i]) - loc).dot(nrm))
            if sd < clearance:
                need = clearance - sd
                disp[i] = np.array([nrm.x, nrm.y, nrm.z], dtype=np.float64) * need
                pushed_mask[i] = True
        if pushed_mask.any():
            E2 = np.empty(len(me.edges) * 2, dtype=np.int64)
            me.edges.foreach_get("vertices", E2)
            E2 = E2.reshape(-1, 2)
            deg2 = np.zeros(N2, dtype=np.float64)
            np.add.at(deg2, E2[:, 0], 1.0)
            np.add.at(deg2, E2[:, 1], 1.0)
            for _ in range(3):
                acc = np.zeros_like(disp)
                np.add.at(acc, E2[:, 0], disp[E2[:, 1]])
                np.add.at(acc, E2[:, 1], disp[E2[:, 0]])
                avg = acc / np.maximum(deg2, 1.0)[:, None]
                # Preserve signed outward normal direction (critical for -Y front face!)
                disp = np.where(pushed_mask[:, None], 0.76 * disp + 0.24 * avg, 0.50 * disp + 0.50 * avg)
            P2 += disp
            for i in np.flatnonzero(pushed_mask):
                loc, nrm, _, d = fbvh2.find_nearest(Vector(P2[i]))
                sd = float((Vector(P2[i]) - loc).dot(nrm))
                if sd < clearance:
                    P2[i] += np.array([nrm.x, nrm.y, nrm.z], dtype=np.float64) * (clearance - sd)
            write_coords_np(obj, P2)
            pushed_cnt = int(pushed_mask.sum())
            log(f"bangs shrinkwrap-out: pushed {pushed_cnt} verts to >= {clearance*1000:.1f}mm outside Face")

    stats = {
        "mode": mode,
        "texture": tex_name,
        "face_ref": [round(float(x), 3) for x in face_ref],
        "stripped_verts": len(S),
        "stripped_faces": doomed_cnt,
        "stranded_faces": stranded_cnt,
        "scalp_tucked_verts": tucked_cnt,
        "bangs_pushed_verts": pushed_cnt,
        "faces_before": n_before,
        "faces_after": len(me.polygons),
    }
    log("mannequin face strip:", stats)
    return stats


def ensure_cull_back_solidity(obj, face_obj, armature, names, module: dict) -> dict:
    """Guarantee zero hollowed-out bunny ears / thin hair shells under Unity/Warudo Cull Back.

    1. Recalculates consistent outward normals via bmesh on all closed shells.
    2. Detects open thin-shell regions (concave ears above head crown, boundary-adjacent thin bangs,
       or any face whose normal still faces away from its local outward vector) and builds a clean
       physical back-wall (duplicated faces with flipped winding + subtle inward thickness offset,
       preserving UVs & material indices) so Unity Standard PBR Cull Back NEVER turns concave ears
       or open hair shells into hollow cutouts from any viewing angle.
    """
    cfg = dict(module.get("cull_back_solidity") or {})
    default_on = str(module.get("fit_overrides", {}).get("anchor_mode", module.get("anchor_mode", ""))) == "head_wig"
    if not bool(module.get("ensure_cull_back_solidity", cfg.get("enabled", default_on))):
        return {"skipped": True, "added_faces": 0}

    me = obj.data
    if len(me.polygons) == 0:
        return {"added_faces": 0}

    F = world_coords_np(face_obj) if face_obj is not None else np.zeros((0, 3), dtype=np.float64)
    if len(F) >= 20:
        f_lo, f_hi = F.min(axis=0), F.max(axis=0)
        head_crown_z = float(f_hi[2])
        head_cx = float(0.5 * (f_lo[0] + f_hi[0]))
        head_cy = float(0.5 * (f_lo[1] + f_hi[1]))
    else:
        head_p = landmark(armature, names, "head")
        head_crown_z = float(head_p.z + 0.14)
        head_cx, head_cy = float(head_p.x), float(head_p.y)

    thickness_m = float(cfg.get("thickness_m", 0.0009))
    ear_z_thresh = float(cfg.get("ear_z_thresh_m", head_crown_z - 0.012))
    include_open_bangs = bool(cfg.get("double_wall_open_shells", True))

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.active

    # Step 1: Recalculate consistent normals across all faces
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()

    # Step 2: Count any ear faces still inverted before solidification (for diagnostics)
    mw = obj.matrix_world
    mw_inv = mw.inverted()
    rot3 = mw.to_3x3()

    def _face_world_center_normal(f):
        c = mw @ f.calc_center_median()
        n = (rot3 @ f.normal).normalized()
        return c, n

    inverted_ear_before = 0
    for f in bm.faces:
        c, n = _face_world_center_normal(f)
        if c.z > ear_z_thresh and c.y < head_cy + 0.01 and n.y > 0.25:
            inverted_ear_before += 1

    # Step 3: Select faces needing physical back-wall solidity:
    #   (a) ALL faces in the bunny-ear zone (Z > ear_z_thresh) — ears are often concave/thin shells from Tripo!
    #   (b) Thin front-bang open-boundary rims (1 hop from boundary edges in front of head center)
    bang_z_lo = float(f_lo[2] + 0.04) if len(F) >= 20 else float(ear_z_thresh - 0.16)
    boundary_verts = {v for e in bm.edges if e.is_boundary for v in e.verts}
    open_verts = set()
    if include_open_bangs and boundary_verts:
        for v in boundary_verts:
            wv = mw @ v.co
            if wv.y < head_cy + 0.005 and wv.z > bang_z_lo:
                open_verts.add(v)
        nxt = {e.other_vert(v) for v in open_verts for e in v.link_edges if (mw @ e.other_vert(v).co).y < head_cy + 0.005}
        open_verts.update(nxt)

    shell_faces = []
    for f in bm.faces:
        c, _ = _face_world_center_normal(f)
        if c.z > ear_z_thresh or (include_open_bangs and open_verts and any(v in open_verts for v in f.verts)):
            shell_faces.append(f)

    added_faces = 0
    if shell_faces:
        # Build welded duplicated back-wall mesh for shell_faces with reversed winding & subtle inward offset
        v_map = {}
        # Accumulate averaged vertex normal strictly from shell_faces for smooth inward offset
        v_nrm = {}
        for f in shell_faces:
            fn = f.normal
            for v in f.verts:
                v_nrm[v] = v_nrm.get(v, Vector((0.0, 0.0, 0.0))) + fn
        for v, n_sum in v_nrm.items():
            n_dir = n_sum.normalized() if n_sum.length > 1e-8 else v.normal
            # Offset opposite to original face normal by thickness_m in world space
            w_co = mw @ v.co
            w_n = (rot3 @ n_dir).normalized()
            new_v = bm.verts.new(mw_inv @ (w_co - w_n * thickness_m))
            v_map[v] = new_v

        for f in shell_faces:
            orig_loops = list(f.loops)
            rev_verts = [v_map[lp.vert] for lp in reversed(orig_loops)]
            try:
                nf = bm.faces.new(rev_verts)
            except ValueError:
                continue
            nf.material_index = f.material_index
            nf.smooth = f.smooth
            if uv_layer is not None:
                orig_uvs = [lp[uv_layer].uv.copy() for lp in reversed(orig_loops)]
                for nlp, uv_co in zip(nf.loops, orig_uvs):
                    nlp[uv_layer].uv = uv_co
            added_faces += 1

    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()

    # Enable backface culling on Blender material too so saved .blend previews match Unity/Warudo
    for mat in me.materials:
        if mat is not None:
            mat.use_backface_culling = True

    stats = {
        "inverted_front_ear_faces_before": inverted_ear_before,
        "double_walled_shell_faces": added_faces,
        "thickness_mm": round(thickness_m * 1000.0, 2),
        "faces_after": len(me.polygons),
    }
    log("cull-back solidity:", stats)
    return stats


def ensure_outfit_cull_back_solidity(obj, armature, names, module: dict) -> dict:
    """Repair see-through clothing holes under Unity/Warudo Standard PBR Cull Back:
    1. Detects true geometric open cloth boundaries (ignoring glTF UV-split seams via 0.1mm positional weld).
    2. Detects inverted/inward-facing triangles (e.g. hollowed knee gems, shoulder/sleeve slits) against local limb/torso axes.
    3. Adds a clean welded 0.7mm physical back-wall strictly on open cloth sheets (coat tails, straps, lapels, hems)
       and inverted regions, preserving exact UVs & PBR materials, and enables backface culling."""
    cfg = dict(module.get("cull_back_solidity") or {})
    if not bool(module.get("ensure_cull_back_solidity", cfg.get("enabled", True))):
        return {"skipped": True, "added_faces": 0}

    me = obj.data
    if len(me.polygons) == 0:
        return {"added_faces": 0}

    thickness_m = float(cfg.get("thickness_m", 0.0007))
    open_hops = int(cfg.get("open_hops", 5))

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.active
    bm.normal_update()

    mw = obj.matrix_world
    mw_inv = mw.inverted()
    rot3 = mw.to_3x3()

    # Key anatomical axes for outward-normal sanity test
    hips_p = landmark(armature, names, "hips")
    chest_p = landmark(armature, names, "chest")
    l_sh = landmark(armature, names, "leftUpperArm")
    r_sh = landmark(armature, names, "rightUpperArm")
    l_ha = landmark(armature, names, "leftHand")
    r_ha = landmark(armature, names, "rightHand")
    l_ul = landmark(armature, names, "leftUpperLeg")
    r_ul = landmark(armature, names, "rightUpperLeg")
    l_ft = landmark(armature, names, "leftFoot")
    r_ft = landmark(armature, names, "rightFoot")
    cx = 0.5 * (l_sh.x + r_sh.x)
    arm_z = 0.5 * (l_ha.z + r_ha.z)
    sh_x = 0.5 * (abs(l_sh.x - cx) + abs(r_sh.x - cx))

    def _local_axis_pt(c: Vector) -> Vector:
        # Nearest body/limb centerline point for outward direction estimate
        if abs(c.z - arm_z) < 0.12 and abs(c.x - cx) > sh_x + 0.015:
            return Vector((c.x, l_sh.y, arm_z))
        if c.z < hips_p.z - 0.03:
            is_l = (c.x - cx) * (1.0 if l_ul.x >= cx else -1.0) >= 0.0
            top_p, bot_p = (l_ul, l_ft) if is_l else (r_ul, r_ft)
            t = max(0.0, min(1.0, (top_p.z - c.z) / max(top_p.z - bot_p.z, 0.1)))
            return top_p.lerp(bot_p, t)
        return Vector((cx, 0.5 * (hips_p.y + chest_p.y), c.z))

    # Step 1: Identify TRUE geometric open boundary edges (positionally welded, ignoring UV seam splits)
    def _vkey(v):
        w = mw @ v.co
        return (int(round(w.x * 5000.0)), int(round(w.y * 5000.0)), int(round(w.z * 5000.0)))

    vkeys = {v: _vkey(v) for v in bm.verts}
    edge_counts = {}
    for f in bm.faces:
        fvs = list(f.verts)
        m = len(fvs)
        for k in range(m):
            a, b = vkeys[fvs[k]], vkeys[fvs[(k + 1) % m]]
            ek = (a, b) if a <= b else (b, a)
            edge_counts[ek] = edge_counts.get(ek, 0) + 1

    true_bdr_keys = set()
    for ek, cnt in edge_counts.items():
        if cnt == 1:
            true_bdr_keys.add(ek[0])
            true_bdr_keys.add(ek[1])

    # Expand open_hops along mesh edges (bridging UV seams via position keys!)
    key_to_verts = {}
    for v, vk in vkeys.items():
        key_to_verts.setdefault(vk, []).append(v)

    open_verts = {v for v, vk in vkeys.items() if vk in true_bdr_keys}
    frontier = set(open_verts)
    for _ in range(open_hops):
        nxt = set()
        for v in frontier:
            for e in v.link_edges:
                ov = e.other_vert(v)
                if ov not in open_verts:
                    nxt.add(ov)
                    for sib in key_to_verts.get(vkeys[ov], ()):
                        if sib not in open_verts:
                            nxt.add(sib)
        if not nxt:
            break
        open_verts.update(nxt)
        frontier = nxt

    # Step 2: Detect inverted/inward-facing triangles (hollowed knee gems, shoulder/sleeve slits, flipped trims)
    inv_faces = set()
    for f in bm.faces:
        c = mw @ f.calc_center_median()
        n = (rot3 @ f.normal).normalized()
        out = c - _local_axis_pt(c)
        if out.length > 0.012:
            if n.dot(out.normalized()) < -0.18:
                inv_faces.add(f)

    # Expand inv_faces by 1 ring so repaired patches seal smoothly
    inv_ring = set(inv_faces)
    for f in inv_faces:
        for v in f.verts:
            for lf in v.link_faces:
                inv_ring.add(lf)

    shell_faces = [f for f in bm.faces if (f in inv_ring) or any(v in open_verts for v in f.verts)]
    added_faces = 0
    if shell_faces:
        v_nrm = {}
        for f in shell_faces:
            fn = f.normal
            for v in f.verts:
                v_nrm[v] = v_nrm.get(v, Vector((0.0, 0.0, 0.0))) + fn
        v_map = {}
        for v, n_sum in v_nrm.items():
            n_dir = n_sum.normalized() if n_sum.length > 1e-8 else v.normal
            w_co = mw @ v.co
            w_n = (rot3 @ n_dir).normalized()
            v_map[v] = bm.verts.new(mw_inv @ (w_co - w_n * thickness_m))
        for f in shell_faces:
            orig_loops = list(f.loops)
            rev_verts = [v_map[lp.vert] for lp in reversed(orig_loops)]
            try:
                nf = bm.faces.new(rev_verts)
            except ValueError:
                continue
            nf.material_index = f.material_index
            nf.smooth = f.smooth
            if uv_layer is not None:
                orig_uvs = [lp[uv_layer].uv.copy() for lp in reversed(orig_loops)]
                for nlp, uv_co in zip(nf.loops, orig_uvs):
                    nlp[uv_layer].uv = uv_co
            added_faces += 1

    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()

    for mat in me.materials:
        if mat is not None:
            mat.use_backface_culling = True

    stats = {
        "true_boundary_verts": len(true_bdr_keys),
        "inverted_faces_detected": len(inv_faces),
        "double_walled_shell_faces": added_faces,
        "thickness_mm": round(thickness_m * 1000.0, 2),
        "faces_after": len(me.polygons),
    }
    log("outfit cull-back solidity:", stats)
    return stats


def clamp_outfit_collar_below_chin(obj, face_obj, armature, names, module: dict, body_obj=None) -> dict:
    """Prevent high-collar outfit geometry from rising above VRoid's real chin and swallowing the neck,
    and optionally snug gaping rear/side collar openings cleanly onto the VRoid neck/trapezius."""
    if face_obj is None:
        return {"clamped_verts": 0, "skipped": True}
    cfg = dict(module.get("collar_clamp") or {})
    if not bool(cfg.get("enabled", True)):
        return {"clamped_verts": 0, "skipped": True}

    F = world_coords_np(face_obj)
    if len(F) < 20:
        return {"clamped_verts": 0}
    anat = anatomy_metrics(armature, names)
    h_scale = anat["h_scale"]
    neck_to_head = anat["neck_to_head"]
    sh_half_w = anat["sh_half_w"]
    chin_z = float(F[:, 2].min())
    cx = float(0.5 * (F[:, 0].min() + F[:, 0].max()))
    neck_p = landmark(armature, names, "neck")
    sh_z = 0.5 * (landmark(armature, names, "leftUpperArm").z + landmark(armature, names, "rightUpperArm").z)

    # Front/side collar must sit cleanly below chin (back of high collar may sit slightly higher behind nape)
    front_clearance = float(cfg.get("front_chin_clearance_m", 0.008 * h_scale))
    back_clearance = float(cfg.get("back_chin_clearance_m", 0.004 * h_scale))
    collar_r_max = float(cfg.get("collar_radius_m", min(0.072 * h_scale, sh_half_w * 0.68)))
    collar_lift_m = float(cfg.get("collar_lift_m", 0.0))
    max_front_z = chin_z - front_clearance
    max_back_z = chin_z + back_clearance
    if "max_back_z_from_neck_m" in cfg:
        max_back_z = min(max_back_z, float(neck_p.z) + float(cfg["max_back_z_from_neck_m"]) * h_scale)
    base_z = min(sh_z + 0.16 * neck_to_head, neck_p.z - 0.34 * neck_to_head)

    P = world_coords_np(obj)
    collar_r = np.hypot(P[:, 0] - cx, P[:, 1] - float(neck_p.y))
    collar_zone = (collar_r < collar_r_max) & (P[:, 2] > base_z)
    if not collar_zone.any():
        return {"clamped_verts": 0, "chin_z_m": round(chin_z, 4)}

    front_mask = collar_zone & (P[:, 1] < float(neck_p.y) + 0.015)
    before_front_max = float(P[front_mask, 2].max()) if front_mask.any() else 0.0
    before_all_max = float(P[collar_zone, 2].max())

    # Optional gentle stand-up collar height lift (strictly inside the tight neck collar tube, smoothly faded at base_z & outer radius)
    lifted = 0
    if collar_lift_m > 1e-4:
        r_fade_l = np.clip((collar_r_max - collar_r) / max(collar_r_max * 0.30, 0.018), 0.0, 1.0)
        z_fade_l = np.clip((P[:, 2] - base_z) / max(before_all_max - base_z, 0.025), 0.0, 1.0)
        lift_dz = collar_lift_m * r_fade_l * z_fade_l
        P[collar_zone, 2] += lift_dz[collar_zone]
        lifted = int(collar_zone.sum())
        before_all_max = float(P[collar_zone, 2].max())

    # Smoothly compress collar vertical span [base_z, before_max] into [base_z, target_max] when collar exceeds target
    clamped = 0
    y_back_t = np.clip((P[:, 1] - (float(neck_p.y) - 0.010)) / 0.055, 0.0, 1.0)
    target_cap = max_front_z * (1.0 - y_back_t) + max_back_z * y_back_t
    excess = collar_zone & (P[:, 2] > target_cap)
    if excess.any():
        # Smooth radial fade so shoulders/pauldrons stay 100% untouched
        r_fade = np.clip((collar_r_max - collar_r) / max(collar_r_max * 0.30, 0.018), 0.0, 1.0)
        span_src = max(before_all_max - base_z, 0.02)
        span_tgt = np.maximum(target_cap - base_z, 0.015)
        scale_z = np.minimum(1.0, span_tgt / span_src)
        new_z = base_z + (P[:, 2] - base_z) * scale_z
        apply_mask = collar_zone & (scale_z < 0.999)
        P[apply_mask, 2] = P[apply_mask, 2] * (1.0 - r_fade[apply_mask]) + new_z[apply_mask] * r_fade[apply_mask]
        hard = front_mask & (collar_r < collar_r_max * 0.85) & (P[:, 2] > max_front_z)
        P[hard, 2] = max_front_z
        clamped = int(apply_mask.sum())

    # Optional: snugly wrap gaping rear/side collar rim around VRoid Body neck/trapezius (eliminates hollow red bowl!)
    # while pushing any collar rim vertex dipping inside Body cleanly outward (+6mm) so pose_base_poke == 0!
    snug_stats = {}
    if bool(cfg.get("snug_to_neck", False)) and body_obj is not None:
        bme = body_obj.data
        bme.calc_loop_triangles()
        bm_w = body_obj.matrix_world
        b_pts_w = [bm_w @ v.co for v in bme.vertices]
        b_keep = [
            tuple(t.vertices)
            for t in bme.loop_triangles
            if max(b_pts_w[t.vertices[0]].z, b_pts_w[t.vertices[1]].z, b_pts_w[t.vertices[2]].z) >= float(neck_p.z) - 0.14 * h_scale
        ]
        if b_keep:
            b_bvh = BVHTree.FromPolygons(b_pts_w, b_keep, all_triangles=True)
            neck_b = np.array(
                [tuple(p) for p in b_pts_w if (float(neck_p.z) + 0.004 * h_scale) <= p.z <= (float(neck_p.z) + 0.045 * h_scale) and abs(p.x - cx) < 0.055 * h_scale],
                dtype=np.float64,
            )
            neck_cy = float(0.5 * (neck_b[:, 1].min() + neck_b[:, 1].max())) if len(neck_b) >= 8 else float(neck_p.y)
            snug_z0 = float(cfg.get("snug_z_start_m", float(neck_p.z) - 0.016 * h_scale))
            snug_z1 = float(cfg.get("snug_z_full_m", float(neck_p.z) + 0.014 * h_scale))
            snug_r_max = float(cfg.get("snug_r_max_m", 0.095 * h_scale))
            snug_r_full = float(cfg.get("snug_r_full_m", 0.066 * h_scale))
            tgt_clear = float(cfg.get("snug_target_clear_m", 0.0065 * h_scale))
            min_clear = float(cfg.get("snug_min_clear_m", 0.0060 * h_scale))
            front_max_clear = float(cfg.get("snug_front_max_clear_m", 0.016 * h_scale))
            pull_str = float(cfg.get("snug_pull_strength", 0.90))

            r_snug = np.hypot(P[:, 0] - cx, P[:, 1] - neck_cy)
            cand_idx = np.flatnonzero((P[:, 2] > snug_z0 - 0.008 * h_scale) & (r_snug < snug_r_max))
            pulled_in = 0
            pushed_out = 0
            w_smooth = np.zeros(len(P), dtype=np.float64)
            for vi in cand_idx:
                pz = float(P[vi, 2])
                py = float(P[vi, 1])
                pr = float(r_snug[vi])
                tz = float(np.clip((pz - snug_z0) / max(snug_z1 - snug_z0, 1e-4), 0.0, 1.0))
                tz = tz * tz * (3.0 - 2.0 * tz)
                rf = float(np.clip((snug_r_max - pr) / max(snug_r_max - snug_r_full, 1e-4), 0.0, 1.0))
                rf = rf * rf * (3.0 - 2.0 * rf)
                if rf <= 1e-4:
                    continue
                loc, nrm, _, _d = b_bvh.find_nearest(Vector(P[vi]))
                if loc is None:
                    continue
                n_vec = np.array((nrm.x, nrm.y, nrm.z), dtype=np.float64)
                l_vec = np.array((loc.x, loc.y, loc.z), dtype=np.float64)
                sd = float(np.dot(P[vi] - l_vec, n_vec))
                # Preserve sculpted front marigold brooch & chest jabot (y < neck_cy - 0.032) while snugging rear & side collar!
                y_back = float(np.clip((py - (neck_cy - 0.032 * h_scale)) / (0.038 * h_scale), 0.0, 1.0))
                y_back = y_back * y_back * (3.0 - 2.0 * y_back)
                if sd < min_clear and rf > 0.05:
                    # Collar rim dipping inside VRoid neck/clavicle: push cleanly outside (+min_clear)
                    push_w = min(1.0, rf * max(tz, float(np.clip((pz - (snug_z0 - 0.008 * h_scale)) / 0.015, 0.0, 1.0))))
                    tgt = l_vec + n_vec * (min_clear + 0.0005)
                    P[vi] = P[vi] * (1.0 - push_w) + tgt * push_w
                    pushed_out += 1
                    w_smooth[vi] = max(w_smooth[vi], 0.5 * push_w)
                elif tz > 1e-4:
                    # Rear/side collar gaping wide behind neck -> pull smoothly onto neck/trapezius + tgt_clear
                    if y_back > 0.02 and sd > tgt_clear:
                        w_p = tz * rf * y_back * pull_str
                        tgt = l_vec + n_vec * tgt_clear
                        P[vi] = P[vi] * (1.0 - w_p) + tgt * w_p
                        pulled_in += 1
                        w_smooth[vi] = max(w_smooth[vi], tz * rf * y_back)
                    elif y_back <= 0.02 and sd > front_max_clear and pz > float(neck_p.z) + 0.006 * h_scale:
                        w_p = tz * rf * 0.45
                        tgt = l_vec + n_vec * front_max_clear
                        P[vi] = P[vi] * (1.0 - w_p) + tgt * w_p
                        pulled_in += 1
                        w_smooth[vi] = max(w_smooth[vi], 0.4 * tz * rf)

            # Positionally welded Laplacian smooth strictly over snugged collar rim (8 passes)
            if pulled_in or pushed_out:
                me_c = obj.data
                n_v = len(P)
                vkeys = [
                    (int(round(P[k, 0] * 4000.0)), int(round(P[k, 1] * 4000.0)), int(round(P[k, 2] * 4000.0)))
                    for k in range(n_v)
                ]
                k_to_v: dict[tuple[int, int, int], list[int]] = {}
                for k, vk in enumerate(vkeys):
                    k_to_v.setdefault(vk, []).append(k)
                adj_c = [set() for _ in range(n_v)]
                for e in me_c.edges:
                    a, b = int(e.vertices[0]), int(e.vertices[1])
                    if w_smooth[a] > 1e-3 or w_smooth[b] > 1e-3:
                        for sa in k_to_v[vkeys[a]]:
                            adj_c[sa].add(b)
                        for sb in k_to_v[vkeys[b]]:
                            adj_c[sb].add(a)
                act = np.flatnonzero(w_smooth > 1e-3)
                for _ in range(8):
                    P_next = P.copy()
                    for vi in act:
                        nbs = [nb for nb in adj_c[vi] if nb != vi]
                        if nbs:
                            avg = P[nbs].mean(axis=0)
                            lam = 0.35 * float(w_smooth[vi])
                            P_next[vi] = P[vi] * (1.0 - lam) + avg * lam
                    P = P_next
                # Final safety pass: never let smoothing pull any collar vert closer than min_clear to Body!
                for vi in act:
                    loc, nrm, _, _d = b_bvh.find_nearest(Vector(P[vi]))
                    if loc is not None:
                        n_vec = np.array((nrm.x, nrm.y, nrm.z), dtype=np.float64)
                        l_vec = np.array((loc.x, loc.y, loc.z), dtype=np.float64)
                        sd = float(np.dot(P[vi] - l_vec, n_vec))
                        if sd < min_clear:
                            P[vi] = l_vec + n_vec * (min_clear + 0.0005)
            snug_stats = {"pulled_in": pulled_in, "pushed_out": pushed_out, "neck_cy": round(neck_cy, 4)}

    if lifted or clamped or snug_stats.get("pulled_in") or snug_stats.get("pushed_out"):
        write_coords_np(obj, P)

    after_front_max = float(P[front_mask, 2].max()) if front_mask.any() else 0.0
    stats = {
        "chin_z_m": round(chin_z, 4),
        "collar_front_max_before_m": round(before_front_max, 4),
        "collar_front_max_after_m": round(after_front_max, 4),
        "neck_visible_gap_cm": round((chin_z - after_front_max) * 100.0, 2) if after_front_max > 0 else 0.0,
        "lifted_verts": lifted,
        "clamped_verts": clamped,
        "snug_to_neck": snug_stats,
    }
    log("collar chin-clearance:", stats)
    return stats


def apply_gloved_hands(body, outfit_obj, armature, names, fit_ovr: dict, workdir: Path | None = None) -> dict:
    """Convert VRoid's native 5-finger articulated hand(s) on gloved_hand_sides into crisp
    armored/gloved hands with web-safe thickness inflation and projected Tripo armor PBR textures."""
    sides = [str(s).lower() for s in (fit_ovr.get("gloved_hand_sides") or [])]
    if not sides or outfit_obj is None:
        return {"gloved_sides": [], "skipped": True}

    gcfg = dict(fit_ovr.get("gloved_hand") or {})
    inflate_m = float(gcfg.get("inflate_m", 0.0012))
    web_inflate_m = float(gcfg.get("web_inflate_m", 0.0003))
    wrist_overlap_m = float(gcfg.get("wrist_overlap_m", 0.028))
    fallback_rgb = np.array(gcfg.get("fallback_rgba", [0.14, 0.145, 0.17, 1.0])[:3], dtype=np.float64)
    base_metal = float(gcfg.get("metallic", 0.45))
    base_rough = float(gcfg.get("roughness", 0.36))

    l_sh = landmark(armature, names, "leftUpperArm")
    r_sh = landmark(armature, names, "rightUpperArm")
    l_ha = landmark(armature, names, "leftHand")
    r_ha = landmark(armature, names, "rightHand")
    cx = 0.5 * (l_sh.x + r_sh.x)
    left_sign = 1.0 if l_sh.x >= cx else -1.0
    arm_z = 0.5 * (l_ha.z + r_ha.z)
    wrist_x = 0.5 * (abs(l_ha.x - cx) + abs(r_ha.x - cx))

    # Sample source Tripo outfit_body vertex colors BEFORE stripping Tripo hands
    o_vcol, _ = sample_vertex_colors(outfit_obj)
    o_pts = world_coords_np(outfit_obj)
    o_me = outfit_obj.data
    o_me.calc_loop_triangles()
    o_tris = [tuple(t.vertices) for t in o_me.loop_triangles]
    o_vlist = [Vector(p) for p in o_pts]

    bme = body.data
    b_pts = world_coords_np(body)
    b_mat = body.matrix_world
    b_rot3 = b_mat.to_3x3()
    b_inv_rot = b_rot3.inverted()
    b_nrms = np.array([tuple((b_rot3 @ v.normal).normalized()) for v in bme.vertices], dtype=np.float64)
    uv_layer = bme.uv_layers.active
    if uv_layer is None:
        return {"gloved_sides": [], "error": "Body has no active UV layer"}

    # Ensure Body normals are up to date and gather polygon UVs
    results = {}
    for side in sides:
        sign = left_sign if side == "left" else -left_sign
        # Build BVH strictly of Tripo hand triangles on this side
        o_side_mask = ((o_pts[:, 0] - cx) * sign > wrist_x - 0.045) & (np.abs(o_pts[:, 2] - arm_z) < 0.13)
        sub_tris = [t for t in o_tris if o_side_mask[t[0]] or o_side_mask[t[1]] or o_side_mask[t[2]]]
        o_bvh = BVHTree.FromPolygons(o_vlist, sub_tris, all_triangles=True) if sub_tris else None

        # Identify VRoid Body vertices & faces on this gloved hand (use any() so wrist seam tucks cleanly inside cuff!)
        sx = (b_pts[:, 0] - cx) * sign
        v_glove = (sx >= wrist_x - wrist_overlap_m) & (np.abs(b_pts[:, 2] - arm_z) < 0.12)
        glove_polys = [p for p in bme.polygons if any(v_glove[vi] for vi in p.vertices)]
        if not glove_polys:
            results[side] = {"faces": 0}
            continue
        glove_vset = {vi for p in glove_polys for vi in p.vertices}

        # 1. Project dorsal/knuckle/outer-finger gold-black armor colors from Tripo hand onto each gloved vertex
        #    Inter-finger side walls (|ny| > 0.58) get clean matte charcoal-black so finger gaps stay razor-clean!
        v_rgb = {}
        for vi in glove_vset:
            p_w = Vector(b_pts[vi])
            ny = abs(float(b_nrms[vi, 1]))
            col = fallback_rgb.copy()
            if o_bvh is not None and ny < 0.65:
                loc, nrm, fi, d = o_bvh.find_nearest(p_w, 0.045)
                if loc is not None and fi is not None:
                    tri = sub_tris[fi]
                    bary = poly_3d_calc([o_vlist[k] for k in tri], loc)
                    c_samp = (
                        max(0.0, float(bary[0])) * o_vcol[tri[0]]
                        + max(0.0, float(bary[1])) * o_vcol[tri[1]]
                        + max(0.0, float(bary[2])) * o_vcol[tri[2]]
                    )
                    # Blend smoothly to matte charcoal-black on lateral finger edges (ny in 0.42..0.65)
                    w_side = max(0.0, min(1.0, (0.65 - ny) / 0.23))
                    # Avoid sampling pale skin bleed if any near wrist
                    is_pink = (c_samp[0] > 0.72) and ((c_samp[0] - c_samp[2]) > 0.04) and ((c_samp[1] - c_samp[2]) < 0.14)
                    if not is_pink:
                        # Keep dark leather readable charcoal (never pitch-zero void) while preserving vibrant metallic gold!
                        c_samp = np.maximum(c_samp, fallback_rgb * 0.75)
                        col = w_side * c_samp + (1.0 - w_side) * fallback_rgb
            v_rgb[vi] = np.clip(col, 0.0, 1.0)

        # 2. Web-safe normal inflation (prevents adjacent fingers from ever touching or fusing!)
        inflated = 0
        for vi in glove_vset:
            ramp = max(0.0, min(1.0, (float(sx[vi]) - (wrist_x - wrist_overlap_m)) / 0.018))
            ny = abs(float(b_nrms[vi, 1]))
            # Attenuate inflation smoothly on inter-finger side walls (|ny| > 0.45)
            web_t = max(0.0, min(1.0, (ny - 0.40) / 0.35))
            amt = ramp * (inflate_m * (1.0 - web_t) + web_inflate_m * web_t)
            if amt > 1e-5:
                bme.vertices[vi].co += b_inv_rot @ (Vector(b_nrms[vi]) * amt)
                inflated += 1
        bme.update()

        # 3. Rasterize gloved-hand triangles into dedicated 1024x1024 Albedo + ORM (Roughness/Metallic) textures
        tex_sz = 1024
        albedo = np.zeros((tex_sz, tex_sz, 4), dtype=np.float32)
        albedo[:, :, :3] = fallback_rgb.astype(np.float32)
        albedo[:, :, 3] = 1.0
        orm = np.zeros((tex_sz, tex_sz, 4), dtype=np.float32)
        orm[:, :, 0] = 1.0
        orm[:, :, 1] = 0.46  # roughness (G channel)
        orm[:, :, 2] = 0.18  # metallic (B channel)
        orm[:, :, 3] = 1.0
        filled = np.zeros((tex_sz, tex_sz), dtype=bool)

        for p in glove_polys:
            lids = list(p.loop_indices)
            vids = list(p.vertices)
            # Fan-triangulate polygon
            for k in range(1, len(vids) - 1):
                i0, i1, i2 = vids[0], vids[k], vids[k + 1]
                u0 = uv_layer.data[lids[0]].uv
                u1 = uv_layer.data[lids[k]].uv
                u2 = uv_layer.data[lids[k + 1]].uv
                p0 = np.array([u0.x % 1.0 * (tex_sz - 1), u0.y % 1.0 * (tex_sz - 1)])
                p1 = np.array([u1.x % 1.0 * (tex_sz - 1), u1.y % 1.0 * (tex_sz - 1)])
                p2 = np.array([u2.x % 1.0 * (tex_sz - 1), u2.y % 1.0 * (tex_sz - 1)])
                x0 = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))) - 1)
                x1 = min(tex_sz - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))) + 1)
                y0 = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))) - 1)
                y1 = min(tex_sz - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))) + 1)
                denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
                if abs(denom) < 1e-6:
                    continue
                xs = np.arange(x0, x1 + 1, dtype=np.float64)[None, :]
                ys = np.arange(y0, y1 + 1, dtype=np.float64)[:, None]
                w0 = ((p1[1] - p2[1]) * (xs - p2[0]) + (p2[0] - p1[0]) * (ys - p2[1])) / denom
                w1 = ((p2[1] - p0[1]) * (xs - p2[0]) + (p0[0] - p2[0]) * (ys - p2[1])) / denom
                w2 = 1.0 - w0 - w1
                inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
                if not inside.any():
                    continue
                c0, c1, c2 = v_rgb[i0], v_rgb[i1], v_rgb[i2]
                bw0 = np.clip(w0[inside], 0.0, 1.0)
                bw1 = np.clip(w1[inside], 0.0, 1.0)
                bw2 = np.clip(w2[inside], 0.0, 1.0)
                bs = np.maximum(bw0 + bw1 + bw2, 1e-6)
                rgb = (bw0[:, None] * c0 + bw1[:, None] * c1 + bw2[:, None] * c2) / bs[:, None]
                yy, xx = np.nonzero(inside)
                py_i, px_i = y0 + yy, x0 + xx
                albedo[py_i, px_i, :3] = rgb.astype(np.float32)
                filled[py_i, px_i] = True
                # Gold armor pixels (warm R & G >> B) get gleaming metallic gold PBR; black leather stays matte
                is_gold = np.clip(((rgb[:, 0] - rgb[:, 2]) - 0.08) / 0.16, 0.0, 1.0)
                orm[py_i, px_i, 1] = (0.48 * (1.0 - is_gold) + 0.24 * is_gold).astype(np.float32)
                orm[py_i, px_i, 2] = (0.15 * (1.0 - is_gold) + 0.85 * is_gold).astype(np.float32)

        # 4-pass UV island dilation so mipmaps never bleed background seams
        for _ in range(4):
            edge = (~filled) & (
                np.roll(filled, 1, 0) | np.roll(filled, -1, 0) | np.roll(filled, 1, 1) | np.roll(filled, -1, 1)
            )
            if not edge.any():
                break
            ey, ex = np.nonzero(edge)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny_i = np.clip(ey + dy, 0, tex_sz - 1)
                nx_i = np.clip(ex + dx, 0, tex_sz - 1)
                ok = filled[ny_i, nx_i]
                if ok.any():
                    albedo[ey[ok], ex[ok]] = albedo[ny_i[ok], nx_i[ok]]
                    orm[ey[ok], ex[ok]] = orm[ny_i[ok], nx_i[ok]]
                    filled[ey[ok], ex[ok]] = True

        # Save PNGs to workdir/stage2_textures FIRST so Blender 5.3 pack() and glTF export preserve 100% of pixels!
        side_tag = side.upper()
        tex_dir = (workdir / "stage2_textures") if workdir else Path.cwd()
        tex_dir.mkdir(parents=True, exist_ok=True)
        alb_path = tex_dir / f"Glove_{side_tag}_Albedo.png"
        orm_path = tex_dir / f"Glove_{side_tag}_ORM.png"

        img_alb = bpy.data.images.new(f"Glove_{side_tag}_Albedo", width=tex_sz, height=tex_sz, alpha=True)
        img_alb.colorspace_settings.name = "sRGB"
        img_alb.pixels.foreach_set(albedo.ravel())
        img_alb.filepath_raw = str(alb_path)
        img_alb.file_format = "PNG"
        img_alb.save()
        img_alb.pack()

        img_orm = bpy.data.images.new(f"Glove_{side_tag}_ORM", width=tex_sz, height=tex_sz, alpha=True)
        img_orm.colorspace_settings.name = "Non-Color"
        img_orm.pixels.foreach_set(orm.ravel())
        img_orm.filepath_raw = str(orm_path)
        img_orm.file_format = "PNG"
        img_orm.save()
        img_orm.pack()

        mat = bpy.data.materials.new(f"Glove_{side_tag}_Armor")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Metallic"].default_value = base_metal
        bsdf.inputs["Roughness"].default_value = base_rough
        t_alb = nt.nodes.new("ShaderNodeTexImage")
        t_alb.image = img_alb
        t_orm = nt.nodes.new("ShaderNodeTexImage")
        t_orm.image = img_orm
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        mat["stage2_standard_pbr"] = True

        bme.materials.append(mat)
        mat_idx = len(bme.materials) - 1
        for p in glove_polys:
            p.material_index = mat_idx
            p.use_smooth = True
        bme.update()
        results[side] = {
            "faces": len(glove_polys),
            "verts_inflated": inflated,
            "material": mat.name,
            "source_hand_tris": len(sub_tris),
        }
        log(f"gloved hand {side}:", results[side])
    return {"gloved_sides": sides, "details": results}


def apply_translucent_sleeves(obj, armature, names, cfg_list, workdir: Path | None = None) -> dict:
    """Split sheer/translucent puff-sleeve regions onto a dedicated VRM 1.0 MToon1 BLEND material
    with pearlescent sheer organza alpha, crisp opaque/emissive golden lattice lines, and Fresnel rim glow."""
    if not cfg_list or obj is None or obj.type != "MESH":
        return {"applied": False}
    me = obj.data
    if not me.materials or not me.uv_layers.active:
        return {"applied": False, "reason": "no_material_or_uv"}

    base_mat = me.materials[0]
    if not base_mat or not base_mat.use_nodes or not base_mat.node_tree:
        return {"applied": False, "reason": "no_node_tree"}
    src_img = next(
        (n.image for n in base_mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image and not any(t in n.image.name.lower() for t in ("normal", "rough", "metal", "ao"))),
        None,
    )
    if src_img is None:
        return {"applied": False, "reason": "no_albedo_image"}

    w_src, h_src = src_img.size
    work_img = src_img.copy()
    work_img.name = "_tmp_sleeve_src"
    if max(w_src, h_src) > 2048:
        scale_f = 2048.0 / float(max(w_src, h_src))
        work_img.scale(max(1, int(round(w_src * scale_f))), max(1, int(round(h_src * scale_f))))
    w, h = work_img.size
    px = np.array(work_img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    bpy.data.images.remove(work_img)

    l_sh = landmark(armature, names, "leftUpperArm")
    r_sh = landmark(armature, names, "rightUpperArm")
    l_ha = landmark(armature, names, "leftHand")
    r_ha = landmark(armature, names, "rightHand")
    cx = 0.5 * (l_sh.x + r_sh.x)
    left_sign = 1.0 if l_sh.x >= cx else -1.0

    verts_w = world_coords_np(obj)
    uv_data = me.uv_layers.active.data
    n_polys = len(me.polygons)
    f_centers = np.zeros((n_polys, 3), dtype=np.float64)
    f_luma = np.zeros(n_polys, dtype=np.float32)
    for pi, p in enumerate(me.polygons):
        vidxs = list(p.vertices)
        f_centers[pi] = verts_w[vidxs].mean(axis=0)
        us = [uv_data[li].uv[0] % 1.0 for li in p.loop_indices]
        vs = [uv_data[li].uv[1] % 1.0 for li in p.loop_indices]
        u = int(np.clip(np.mean(us) * (w - 1), 0, w - 1))
        v = int(np.clip(np.mean(vs) * (h - 1), 0, h - 1))
        rgb = px[v, u, :3]
        f_luma[pi] = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]

    # Positional 0.5mm weld so glTF UV-seam splits never disconnect puff sleeve or nodes
    w_keys: dict[tuple[int, int, int], int] = {}
    v_canon = np.zeros(len(me.vertices), dtype=np.int64)
    for vi in range(len(me.vertices)):
        k = (int(round(verts_w[vi, 0] * 2000.0)), int(round(verts_w[vi, 1] * 2000.0)), int(round(verts_w[vi, 2] * 2000.0)))
        cid = w_keys.get(k)
        if cid is None:
            cid = len(w_keys)
            w_keys[k] = cid
        v_canon[vi] = cid
    v2f: list[list[int]] = [[] for _ in range(len(w_keys))]
    for pi, p in enumerate(me.polygons):
        seen_c = set()
        for vi in p.vertices:
            cid = int(v_canon[vi])
            if cid not in seen_c:
                seen_c.add(cid)
                v2f[cid].append(pi)

    reports = []
    for cfg in cfg_list:
        side = str(cfg.get("side", "right")).lower()
        side_sign = left_sign if side == "left" else -left_sign
        sh_pt = l_sh if side == "left" else r_sh
        ha_pt = l_ha if side == "left" else r_ha
        arm_z = float(sh_pt.z)
        x_min = abs(float(sh_pt.x) - cx) + float(cfg.get("start_from_shoulder_m", 0.095))
        x_max = abs(float(ha_pt.x) - cx) - float(cfg.get("stop_before_hand_m", 0.036))
        min_luma = float(cfg.get("min_luma", 0.36))

        ax = (f_centers[:, 0] - cx) * side_sign
        in_band = (ax >= x_min) & (ax <= x_max) & (np.abs(f_centers[:, 2] - arm_z) < 0.16)
        cand = set(np.flatnonzero(in_band & (f_luma >= min_luma)).tolist())
        if len(cand) < 100:
            reports.append({"side": side, "applied": False, "cand_faces": len(cand)})
            continue

        seen = set()
        selected = set()
        bead_faces = set()
        for f0 in cand:
            if f0 in seen:
                continue
            comp, stk = [], [f0]
            seen.add(f0)
            while stk:
                cf = stk.pop()
                comp.append(cf)
                for vi in me.polygons[cf].vertices:
                    for nf in v2f[int(v_canon[vi])]:
                        if nf in cand and nf not in seen:
                            seen.add(nf)
                            stk.append(nf)
            if len(comp) >= 120:
                selected.update(comp)
            elif len(comp) >= 6:
                # Check if small isolated sculpted 3D star-node bead sitting on the puff balloon surface
                c_pts = f_centers[comp]
                c_ax = float(np.mean((c_pts[:, 0] - cx) * side_sign))
                c_rad = float(np.mean(np.hypot(c_pts[:, 1] - sh_pt.y, c_pts[:, 2] - arm_z)))
                if (x_min + 0.022) <= c_ax <= (x_max - 0.010) and c_rad >= 0.030:
                    bead_faces.update(comp)

        # Also catch slightly darker-shaded sculpted 3D star-node beads inside pure puff balloon interior
        pure_puff = (ax >= x_min + 0.028) & (ax <= x_max - 0.012) & (np.abs(f_centers[:, 2] - arm_z) < 0.15)
        r_arm = np.hypot(f_centers[:, 1] - sh_pt.y, f_centers[:, 2] - arm_z)
        dark_beads = set(np.flatnonzero(pure_puff & (r_arm >= 0.032) & (f_luma >= 0.14)).tolist()) - selected - bead_faces
        if dark_beads:
            seen_b = set()
            for f0 in dark_beads:
                if f0 in seen_b:
                    continue
                comp, stk = [], [f0]
                seen_b.add(f0)
                while stk:
                    cf = stk.pop()
                    comp.append(cf)
                    for vi in me.polygons[cf].vertices:
                        for nf in v2f[int(v_canon[vi])]:
                            if nf in dark_beads and nf not in seen_b:
                                seen_b.add(nf)
                                stk.append(nf)
                if 4 <= len(comp) <= 400:
                    bead_faces.update(comp)

        for _ in range(2):
            add_holes = set()
            for pi in np.flatnonzero(in_band):
                pi = int(pi)
                if pi in selected or pi in bead_faces:
                    continue
                nbrs = set()
                for vi in me.polygons[pi].vertices:
                    for nf in v2f[int(v_canon[vi])]:
                        if nf != pi:
                            nbrs.add(nf)
                if nbrs and sum(1 for nf in nbrs if nf in selected) >= max(3, int(0.65 * len(nbrs))):
                    add_holes.add(pi)
            selected.update(add_holes)

        if not selected:
            reports.append({"side": side, "applied": False, "selected_faces": 0})
            continue

        base_alpha = float(cfg.get("base_alpha", 0.22))
        wire_alpha = float(cfg.get("wire_alpha", 0.96))
        gold_thresh = float(cfg.get("gold_thresh", 0.115))
        gold_span = float(cfg.get("gold_span", 0.085))
        detint = float(cfg.get("organza_detint", 0.72))
        emissive_gain = float(cfg.get("gold_emissive", 0.85))
        node_shrink = float(cfg.get("node_shrink", 0.62))

        rgb_in = px[:, :, :3]
        # Cleanly isolate razor-thin golden constellation wireframe lines using BOTH chroma AND local high-pass ridge contrast
        # (prevents warm gauze glow over the forearm from turning into a cloudy yellow fog!)
        gold_ex = (0.56 * rgb_in[:, :, 0] + 0.44 * rgb_in[:, :, 1]) - rgb_in[:, :, 2]
        # Fast separable 17x17 local mean via padded cumulative sums
        rad = 8
        pad2 = np.pad(gold_ex, ((rad + 1, rad), (rad + 1, rad)), mode="edge")
        cs_y = np.cumsum(pad2, axis=0)
        win_y = (cs_y[2 * rad + 1 :, :] - cs_y[: -2 * rad - 1, :]) / float(2 * rad + 1)
        cs_x = np.cumsum(win_y, axis=1)
        local_bg = (cs_x[:, 2 * rad + 1 :] - cs_x[:, : -2 * rad - 1]) / float(2 * rad + 1)
        gold_hp = np.maximum(0.0, gold_ex - local_bg)

        warm_ok = np.clip((rgb_in[:, :, 0] - 0.36) / 0.24, 0.0, 1.0)
        # Strict global gold mask (only saturated crisp gold threads) + high-pass ridge mask (crisp thin lines over sheer gauze!)
        m_global = np.clip((gold_ex - gold_thresh) / max(gold_span, 1e-4), 0.0, 1.0)
        m_ridge = np.clip((gold_hp - 0.022) / 0.048, 0.0, 1.0) * np.clip((gold_ex - (gold_thresh * 0.62)) / 0.06, 0.0, 1.0)
        wire_m = np.clip(np.maximum(m_global ** 1.35, m_ridge * 0.95) * warm_ok, 0.0, 1.0)

        organza_tint = np.array(cfg.get("organza_tint", [0.86, 0.92, 1.00]), dtype=np.float32)
        gold_tint = np.array(cfg.get("gold_line_tint", [1.00, 0.82, 0.22]), dtype=np.float32)
        gold_core = np.array(cfg.get("gold_core_tint", [1.00, 0.94, 0.56]), dtype=np.float32)
        # Crystal-clear cool ice-pearl organza between golden wireframe lines (never cloudy yellow!)
        lum_in = (0.299 * rgb_in[:, :, 0] + 0.587 * rgb_in[:, :, 1] + 0.114 * rgb_in[:, :, 2])[:, :, None]
        neutral_sheer = np.clip(lum_in * 0.25 + 0.72, 0.0, 1.0) * organza_tint[None, None, :]
        sheer_rgb = rgb_in * (1.0 - detint) + neutral_sheer * detint
        line_rgb = gold_tint[None, None, :] * (1.0 - (wire_m[:, :, None] ** 2.0) * 0.45) + gold_core[None, None, :] * ((wire_m[:, :, None] ** 2.0) * 0.45)
        out_rgb = np.clip(sheer_rgb * (1.0 - wire_m[:, :, None]) + line_rgb * wire_m[:, :, None], 0.0, 1.0)
        out_a = np.clip(base_alpha + (wire_alpha - base_alpha) * (wire_m ** 0.85), 0.04, 1.0)
        albedo_rgba = np.concatenate([out_rgb, out_a[:, :, None]], axis=2)

        # Emissive strictly on razor-thin golden wireframe lines (zero foggy bloom on sheer gauze!)
        emissive_rgba = np.zeros((h, w, 4), dtype=np.float32)
        emis_rgb = np.array(cfg.get("gold_emissive_tint", [1.00, 0.76, 0.16]), dtype=np.float32)
        emissive_rgba[:, :, :3] = np.clip((wire_m[:, :, None] ** 1.25) * emis_rgb[None, None, :] * emissive_gain, 0.0, 1.0)
        emissive_rgba[:, :, 3] = 1.0

        tag = f"Translucent_Sleeve_{side.upper()}"
        tex_dir = (workdir / "stage2_textures") if workdir else None
        if tex_dir is not None:
            tex_dir.mkdir(parents=True, exist_ok=True)

        img_albedo = bpy.data.images.new(f"{tag}_Albedo", width=w, height=h, alpha=True)
        img_albedo.colorspace_settings.name = "sRGB"
        img_albedo.pixels.foreach_set(albedo_rgba.ravel())
        if tex_dir is not None:
            img_albedo.filepath_raw = str(tex_dir / f"{tag}_Albedo.png")
            img_albedo.file_format = "PNG"
            img_albedo.save()
        img_albedo.pack()

        img_emis = bpy.data.images.new(f"{tag}_Emissive", width=w, height=h, alpha=True)
        img_emis.colorspace_settings.name = "sRGB"
        img_emis.pixels.foreach_set(emissive_rgba.ravel())
        if tex_dir is not None:
            img_emis.filepath_raw = str(tex_dir / f"{tag}_Emissive.png")
            img_emis.file_format = "PNG"
            img_emis.save()
        img_emis.pack()

        mat = bpy.data.materials.new(tag)
        mat.use_nodes = True
        mat.use_backface_culling = True
        if hasattr(mat, "blend_method"):
            try:
                mat.blend_method = "BLEND"
            except Exception:
                pass
        m1 = mat.vrm_addon_extension.mtoon1
        m1.enabled = True
        m1.alpha_mode = "BLEND"
        m1.transparent_with_z_write = False
        m1.double_sided = False
        m1.pbr_metallic_roughness.base_color_factor = (1.0, 1.0, 1.0, 1.0)
        m1.pbr_metallic_roughness.base_color_texture.index.source = img_albedo
        m1.emissive_texture.index.source = img_emis
        m1.emissive_factor = tuple(float(c) for c in cfg.get("emissive_factor", [1.0, 0.84, 0.30]))
        mtoon_ext = m1.extensions.vrmc_materials_mtoon
        mtoon_ext.shade_color_factor = tuple(float(c) for c in cfg.get("shade_color", [0.78, 0.85, 0.98]))
        mtoon_ext.shade_multiply_texture.index.source = img_albedo
        mtoon_ext.shading_shift_factor = -0.18
        mtoon_ext.shading_toony_factor = 0.38
        mtoon_ext.gi_equalization_factor = 0.82
        rim_tint = tuple(float(c) for c in cfg.get("rim_tint", [0.80, 0.89, 1.00]))
        mtoon_ext.parametric_rim_color_factor = rim_tint
        mtoon_ext.parametric_rim_fresnel_power_factor = float(cfg.get("rim_fresnel_power", 2.8))
        mtoon_ext.parametric_rim_lift_factor = float(cfg.get("rim_lift", 0.14))
        mtoon_ext.rim_lighting_mix_factor = 0.30
        mat["stage2_preserve_mtoon1"] = True

        mat_idx = len(me.materials)
        me.materials.append(mat)
        for pi in selected:
            me.polygons[pi].material_index = mat_idx
            me.polygons[pi].use_smooth = True

        # Assign refined warm-gold starlight pinpoint material to sculpted 3D beads on the puff sleeve!
        if bead_faces:
            bmat = bpy.data.materials.new(f"{tag}_Nodes")
            bmat.use_nodes = True
            bmat.use_backface_culling = True
            bm1 = bmat.vrm_addon_extension.mtoon1
            bm1.enabled = True
            bm1.alpha_mode = "OPAQUE"
            bm1.double_sided = False
            # Rich warm gold-amber starlight core that NEVER blows out to chalky white buttons in Unity/Warudo!
            bm1.pbr_metallic_roughness.base_color_factor = tuple(float(c) for c in cfg.get("node_base_color", [1.0, 0.82, 0.28, 1.0]))
            bm1.emissive_factor = tuple(float(c) for c in cfg.get("node_emissive", [0.78, 0.52, 0.08]))
            bm_ext = bm1.extensions.vrmc_materials_mtoon
            bm_ext.shade_color_factor = tuple(float(c) for c in cfg.get("node_shade_color", [0.95, 0.68, 0.16]))
            bm_ext.shading_shift_factor = -0.35
            bm_ext.shading_toony_factor = 0.35
            bm_ext.gi_equalization_factor = 0.85
            bm_ext.parametric_rim_color_factor = tuple(float(c) for c in cfg.get("node_rim_color", [1.0, 0.94, 0.62]))
            bm_ext.parametric_rim_fresnel_power_factor = 1.8
            bm_ext.parametric_rim_lift_factor = 0.18
            bm_ext.rim_lighting_mix_factor = 0.25
            bmat["stage2_preserve_mtoon1"] = True
            bmat["stage2_translucent_skip_occ"] = True
            bmat_idx = len(me.materials)
            me.materials.append(bmat)
            for pi in bead_faces:
                me.polygons[pi].material_index = bmat_idx
                me.polygons[pi].use_smooth = True

        mat["stage2_translucent_skip_occ"] = True

        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        # Shrink each isolated 3D star-node bead toward its own centroid so beads become delicate starlight pinpoints (not big white buttons!)
        shrunk_nodes = 0
        if bead_faces and 0.20 <= node_shrink < 0.99:
            seen_bf = set()
            for pi in bead_faces:
                if pi in seen_bf or pi >= len(bm.faces):
                    continue
                comp_f, stk = [], [pi]
                seen_bf.add(pi)
                while stk:
                    cf = stk.pop()
                    comp_f.append(cf)
                    for vi in me.polygons[cf].vertices:
                        for nf in v2f[int(v_canon[vi])]:
                            if nf in bead_faces and nf not in seen_bf:
                                seen_bf.add(nf)
                                stk.append(nf)
                # Collect unique bmesh verts belonging ONLY to this bead (not shared with organza shell)
                b_verts = {v for cf in comp_f for v in bm.faces[cf].verts}
                shell_v = {v for cf in comp_f for v in bm.faces[cf].verts if any(lf.index in selected for lf in v.link_faces)}
                move_v = b_verts - shell_v
                if len(move_v) >= 4:
                    ctr = sum((v.co for v in b_verts), Vector((0.0, 0.0, 0.0))) / float(len(b_verts))
                    for v in move_v:
                        v.co = ctr + (v.co - ctr) * node_shrink
                    shrunk_nodes += 1
        sel_faces = [bm.faces[pi] for pi in selected if pi < len(bm.faces)]
        flipped = 0
        for f in sel_faces:
            c = f.calc_center_median()
            rad_dir = Vector((0.0, c.y - sh_pt.y, c.z - arm_z))
            if rad_dir.length > 0.015 and f.normal.dot(rad_dir) < -0.15:
                f.normal_flip()
                flipped += 1
        # Clean stray opaque interior arm-cap faces sitting inside the bare VRoid bicep/forearm under the translucent sleeve
        cap_del = []
        for pi, f in enumerate(bm.faces):
            if pi in selected or pi in bead_faces:
                continue
            c = f.calc_center_median()
            c_ax = (c.x - cx) * side_sign
            if (x_min + 0.004) <= c_ax <= (x_max - 0.012) and abs(c.z - arm_z) < 0.08:
                c_rad = math.hypot(c.y - sh_pt.y, c.z - arm_z)
                if c_rad < 0.036:
                    cap_del.append(f)
        if cap_del:
            bmesh.ops.delete(bm, geom=cap_del, context="FACES")
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        if flipped or cap_del or shrunk_nodes:
            bm.normal_update()
            bm.to_mesh(me)
        bm.free()
        me.update()

        reports.append({
            "side": side,
            "applied": True,
            "selected_faces": len(selected),
            "bead_faces": len(bead_faces),
            "shrunk_node_islands": shrunk_nodes,
            "node_shrink": node_shrink,
            "deleted_inner_cap_faces": len(cap_del),
            "flipped_inward_faces": flipped,
            "x_band": [round(x_min, 4), round(x_max, 4)],
            "base_alpha": base_alpha,
            "wire_alpha": wire_alpha,
        })
        log(f"translucent sleeve [{side}]: faces={len(selected)}, beads={len(bead_faces)} (shrunk={shrunk_nodes} @ {node_shrink:.2f}), inner_cap_del={len(cap_del)}, flipped={flipped}, x=[{x_min:.3f},{x_max:.3f}]")

    return {"applied": any(r.get("applied") for r in reports), "sleeves": reports}


HIDDEN_BASE_MATERIAL_NAME = "M_Body_Occluded_Hidden"


def get_or_create_hidden_base_mtoon1_material():
    """Create a VRM 1.0 MToon1 MASK alpha=0 material that discards occluded base-body fragments
    in Blender, Unity/UniVRM, Warudo, and Three.js while keeping 100% of Body geometry & weights
    intact inside a single portable .vrm file."""
    existing = bpy.data.materials.get(HIDDEN_BASE_MATERIAL_NAME)
    if existing is not None:
        return existing
    mat = bpy.data.materials.new(HIDDEN_BASE_MATERIAL_NAME)
    mat.use_nodes = True
    mat.use_backface_culling = True
    m1 = mat.vrm_addon_extension.mtoon1
    m1.enabled = True
    m1.alpha_mode = "MASK"
    m1.alpha_cutoff = 1.0
    m1.double_sided = False
    m1.pbr_metallic_roughness.base_color_factor = (1.0, 1.0, 1.0, 0.0)
    ext = m1.extensions.vrmc_materials_mtoon
    ext.shade_color_factor = (1.0, 1.0, 1.0)
    ext.outline_width_mode = "none"
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "CLIP"
        except Exception:
            pass
    if hasattr(mat, "shadow_method"):
        try:
            mat.shadow_method = "NONE"
        except Exception:
            pass
    mat["stage2_preserve_mtoon1"] = True
    mat["stage2_hidden_base_occlusion"] = True
    return mat


def hide_and_sink_base_surface(
    base_meshes,
    covering_objects,
    hood_objects,
    names,
    armature,
    hide_head=True,
    clearance=0.008,
    full_sleeves=False,
    full_tights=False,
    full_sleeve_sides=None,
    occlude_hand_sides=None,
    gloved_hand_sides=None,
    translucent_sleeves=None,
    neck_keep_below_m=0.042,
    neck_keep_radius_m=None,
    occlude_full_torso=False,
    midriff_exposed=False,
    preserve_hidden_base=True,
    skirt_leg_cuffs=None,
):
    """Surface-based base body occlusion + geodesic cuff-ring sinking.
    When `preserve_hidden_base=True` (default), reassigns deep-covered Body polygons to a
    VRM 1.0 MToon1 MASK alpha=0 material (`M_Body_Occluded_Hidden`) so the single exported .vrm
    remains 100% visually clean while preserving an intact, restorable base body inside!"""
    sleeve_sides = (
        {str(s).lower() for s in full_sleeve_sides}
        if full_sleeve_sides is not None
        else ({"left", "right"} if full_sleeves else set())
    )
    hand_occ_sides = {str(s).lower() for s in occlude_hand_sides} if occlude_hand_sides is not None else set()
    gloved_sides = {str(s).lower() for s in (gloved_hand_sides or [])}
    translucent_side_map = {
        str(c.get("side", "")).lower(): float(c.get("start_from_shoulder_m", 0.095))
        for c in (translucent_sleeves or [])
        if c.get("side")
    }
    verts = []
    tris = []
    offset = 0
    for obj in covering_objects:
        obj.data.calc_loop_triangles()
        mat_w = obj.matrix_world
        # Skip translucent puff-sleeve & star-node faces when building opaque occlusion BVH so
        # the bare VRoid arm inside sheer sleeves is automatically preserved while opaque cuffs still occlude cleanly!
        skip_mat_idxs = {
            mi for mi, m in enumerate(obj.data.materials)
            if m is not None and m.get("stage2_translucent_skip_occ")
        }
        for v in obj.data.vertices:
            verts.append(mat_w @ v.co)
        for t in obj.data.loop_triangles:
            if skip_mat_idxs and t.material_index in skip_mat_idxs:
                continue
            tris.append((t.vertices[0] + offset, t.vertices[1] + offset, t.vertices[2] + offset))
        offset += len(obj.data.vertices)
    tree = BVHTree.FromPolygons(verts, tris, all_triangles=True) if tris else None

    body_ref = base_body(base_meshes) if base_meshes else None
    anat = anatomy_metrics(armature, names, body_ref)
    h_scale = anat["h_scale"]
    neck_to_head = anat["neck_to_head"]
    neck_z = anat["neck_z"]
    hips_z = anat["hips_z"]
    l_ha = landmark(armature, names, "leftHand") if "leftHand" in names else None
    r_ha = landmark(armature, names, "rightHand") if "rightHand" in names else None
    l_sh = landmark(armature, names, "leftUpperArm") if "leftUpperArm" in names else None
    r_sh = landmark(armature, names, "rightUpperArm") if "rightUpperArm" in names else None
    cx = anat["cx"]
    left_sign = 1.0 if (l_sh and l_sh.x >= cx) else -1.0
    sh_x = anat["sh_half_w"]
    wrist_x = anat["wrist_x"]
    arm_z = anat["arm_z"]
    hands = [h for h in (l_ha, r_ha) if h is not None]
    cover_pts = np.array([tuple(v) for v in verts], dtype=np.float64) if verts else np.zeros((0, 3))

    total_deleted_faces = 0
    total_hidden_faces = 0
    total_sunk_verts = 0
    total_removed_objs = []
    hidden_mat = get_or_create_hidden_base_mtoon1_material() if preserve_hidden_base else None

    for bm_obj in list(base_meshes):
        low_name = bm_obj.name.lower()
        if not hide_head and any(tok in low_name for tok in ("face", "hair")):
            # Preserve real VRoid Face/Hair meshes & blendshapes 100% untouched!
            continue
        if hide_head and hood_objects and any(tok in low_name for tok in ("face", "hair")):
            # Cleanly delete faces on hidden Face/Hair so anime eyes NEVER peek through the mask in any VRM viewer
            bm = bmesh.new()
            bm.from_mesh(bm_obj.data)
            n_f = len(bm.faces)
            bmesh.ops.delete(bm, geom=list(bm.faces), context="FACES")
            bmesh.ops.delete(bm, geom=list(bm.verts), context="VERTS")
            bm.to_mesh(bm_obj.data)
            bm.free()
            bm_obj.data.update()
            bm_obj.hide_viewport = True
            bm_obj.hide_render = True
            total_deleted_faces += n_f
            total_removed_objs.append(bm_obj.name)
            continue

        me = bm_obj.data
        nv = len(me.vertices)
        if nv == 0:
            continue
        mat = bm_obj.matrix_world
        rot3 = mat.to_3x3()
        inv_rot = rot3.inverted()
        if bm_obj == body_ref and skirt_leg_cuffs:
            fit_body_to_skirt_cuffs(bm_obj, skirt_leg_cuffs, cx, left_sign, anat['thigh_len'])
        pos = [mat @ v.co for v in me.vertices]
        nrm = [(rot3 @ v.normal).normalized() for v in me.vertices]

        covered = np.zeros(nv, dtype=bool)
        under_skirt = np.zeros(nv, dtype=bool)
        cuff_overlap = np.zeros(nv, dtype=bool)
        if bm_obj == body_ref and skirt_leg_cuffs:
            thigh = anat["thigh_len"]
            for i, w in enumerate(pos):
                side = "left" if (w.x - cx) * left_sign >= 0 else "right"
                profile = skirt_leg_cuffs.get(side)
                if profile is None or w.z >= hips_z + 0.08 * thigh:
                    continue
                cuff = profile['z']
                overlap = 0.13 * thigh if 'center_xy' in profile else 0.045 * thigh
                under_skirt[i] = w.z >= cuff - overlap
                cuff_overlap[i] = under_skirt[i] and w.z < cuff and 'center_xy' not in profile
        poke_sink = np.zeros(nv, dtype=np.float64)

        head_p_occ = landmark(armature, names, "head") if "head" in names else None
        head_y_occ = float(head_p_occ.y) if head_p_occ is not None else 0.0
        head_z_occ = float(head_p_occ.z) if head_p_occ is not None else (neck_z + neck_to_head)
        neck_keep_below = float(neck_keep_below_m) if neck_keep_below_m is not None else (0.56 * neck_to_head)
        neck_keep_r = float(neck_keep_radius_m) if neck_keep_radius_m is not None else (0.056 * h_scale)
        neck_keep_y_max = head_y_occ + 0.050 * h_scale
        do_neck_seal = (not hide_head) and ("body" in low_name) and (neck_keep_below > 0.0)

        for i in range(nv):
            w = pos[i]
            n = nrm[i]
            if hide_head and hood_objects and w.z > neck_z + 0.012:
                covered[i] = True
                continue
            # Neck-to-Collarbone Visibility Seal: keep VRoid neck, trapezius & upper clavicle skin 100% solid
            # through the open blouse collar (NEVER hide via loose Rule #3/#4 proximity or wide-ray!).
            if do_neck_seal and abs(w.x - cx) < neck_keep_r and (neck_z - neck_keep_below) <= w.z < (neck_z + 1.50 * neck_to_head) and (w.y <= neck_keep_y_max):
                if w.z >= neck_z + 0.018 * h_scale:
                    # Exposed upper neck: keep 100% anatomical & un-sunk
                    continue
                # Collar-tucked lower neck / trapezius / clavicle: keep visible, ONLY apply tight inward recess if cloth wraps/intersects!
                if tree is not None:
                    hit_in_n = tree.ray_cast(w - n * 0.0003, -n, 0.032)
                    if hit_in_n[0] is not None and hit_in_n[1].dot(n) > -0.10:
                        covered[i] = True
                        poke_sink[i] = max(poke_sink[i], hit_in_n[3] + 0.0035)
                    else:
                        hit_out_n = tree.ray_cast(w + n * 0.0005, n, 0.025)
                        if hit_out_n[0] is not None and hit_out_n[3] < 0.0040:
                            covered[i] = True
                            poke_sink[i] = max(poke_sink[i], 0.0040 - hit_out_n[3])
                continue
            side_name = "left" if (w.x - cx) * left_sign >= 0.0 else "right"
            # Keep VRoid articulated hands & fingers intact ONLY on bare-hand or gloved-hand sides; occlude inside armored gauntlet hands!
            hand_guard_x = wrist_x - (0.055 if side_name in gloved_sides else 0.006)
            if abs(w.z - arm_z) < 0.11 and abs(w.x - cx) >= hand_guard_x:
                if side_name in hand_occ_sides:
                    covered[i] = True
                    poke_sink[i] = max(poke_sink[i], 0.012)
                elif (side_name in sleeve_sides) and (side_name not in gloved_sides) and abs(w.x - cx) < (wrist_x + 0.020) and tree is not None:
                    # Catch wrist-joint skin enclosed inside puffed lace cuffs (gentle <=5mm sink so thin wrist NEVER self-inverts!)
                    ho_w = tree.ray_cast(w + n * 0.0005, n, 0.055)
                    hi_w = tree.ray_cast(w - n * 0.0003, -n, 0.022)
                    if ho_w[0] is not None or (hi_w[0] is not None and hi_w[1].dot(n) > -0.10):
                        covered[i] = True
                        poke_sink[i] = max(poke_sink[i], 0.0050)
                continue
            # Full-coverage long sleeves: occlude VRoid upper/forearm skin all the way to the wrist cuff on sleeved sides
            sleeve_stop_x = wrist_x - (0.055 if side_name in gloved_sides else 0.002)
            if (side_name in sleeve_sides) and abs(w.z - arm_z) < 0.11 and (sh_x - 0.025) < abs(w.x - cx) < sleeve_stop_x:
                covered[i] = True
                poke_sink[i] = max(poke_sink[i], 0.012 if abs(w.x - cx) > wrist_x - 0.050 else 0.0075)
                continue
            if under_skirt[i]:
                # Keep an anatomical surface through the opening, recessed
                # slightly only inside the retained cuff to avoid z-fighting.
                if cuff_overlap[i]:
                    covered[i] = True
                    poke_sink[i] = 0.012 * h_scale
                continue
            # Full-coverage tights/pants/boots (strip_bare_legs=False): occlude all VRoid leg/foot skin below hips
            if full_tights and w.z < hips_z - 0.015:
                covered[i] = True
                poke_sink[i] = max(poke_sink[i], 0.008)
                continue
            if tree is None:
                continue
            # 1. Outward normal ray: covered by opaque clothing wrapping closely around body (<= 6.8 cm)
            hit_out = tree.ray_cast(w + n * 0.0005, n, 0.068)
            if hit_out[0] is not None:
                covered[i] = True
                if hit_out[3] < 0.005:
                    poke_sink[i] = max(poke_sink[i], 0.005 - hit_out[3])
                continue
            # 2. Inward normal ray: body skin poking OUT past an opaque garment wall (e.g. bust/belly/shin)!
            max_in = 0.068 if abs(w.x - cx) < sh_x + 0.06 else 0.032
            hit_in = tree.ray_cast(w - n * 0.0003, -n, max_in)
            if hit_in[0] is not None and hit_in[1].dot(n) > -0.10:
                covered[i] = True
                poke_sink[i] = max(poke_sink[i], hit_in[3] + 0.005)
                continue
            # 3. Tight proximity fallback for bodice/sock/boot contact
            nearest, _near_n, _fi, dist = tree.find_nearest(w, 0.016 + clearance)
            if nearest is not None and dist < 0.012 + clearance:
                if (nearest - w).dot(n) > -0.012:
                    covered[i] = True
                    poke_sink[i] = max(poke_sink[i], 0.005)
            # 4. Torso/pelvis enclosed inside bodice or flared bell skirt (also protects bust/midriff poke-through!)
            if (hips_z - 0.08) < w.z < (neck_z + 0.005) and abs(w.x - cx) < sh_x + 0.02:
                hit_wide = tree.ray_cast(w + n * 0.0005, n, 0.25)
                if hit_wide[0] is not None:
                    covered[i] = True
                elif len(cover_pts):
                    # Check if the garment ring wraps around this torso height (front AND back cloth exist at this Z)
                    z_slice = cover_pts[(np.abs(cover_pts[:, 2] - w.z) < 0.025) & (np.abs(cover_pts[:, 0] - cx) < sh_x + 0.12)]
                    if len(z_slice) >= 20 and z_slice[:, 1].min() < w.y + 0.04 and z_slice[:, 1].max() > w.y - 0.04:
                        covered[i] = True

        # Geodesic distance along Body edges from exposed (~covered) vertices
        adj = [[] for _ in range(nv)]
        for e in me.edges:
            a, b = e.vertices
            d = (pos[a] - pos[b]).length
            adj[a].append((b, d))
            adj[b].append((a, d))
        gdist = np.full(nv, np.inf)
        heap = []
        for i in np.flatnonzero(~covered):
            gdist[i] = 0.0
            heap.append((0.0, int(i)))
        heapq.heapify(heap)
        while heap:
            d0, u = heapq.heappop(heap)
            if d0 > gdist[u]:
                continue
            for v2, w_e in adj[u]:
                nd = d0 + w_e
                if nd < gdist[v2]:
                    gdist[v2] = nd
                    heapq.heappush(heap, (nd, v2))

        deep_thresh = 0.026
        deep = covered & (gdist > deep_thresh)
        # On full-sleeve sides, hide forearm & wrist cuff-rim faces covered by the lace cuff so wrist-bend NEVER pokes!
        if sleeve_sides:
            for i in range(nv):
                w = pos[i]
                side_name = "left" if (w.x - cx) * left_sign >= 0.0 else "right"
                if (side_name in sleeve_sides) and covered[i] and abs(w.z - arm_z) < 0.11 and (sh_x - 0.025) < abs(w.x - cx) < (wrist_x + 0.008):
                    if gdist[i] > 0.003:
                        deep[i] = True
        # Head vertices above neck are always deep-deleted when hood_mask hides the head;
        # when real VRoid Face is kept (hide_head=False), deep-delete Body's bald cranium dome above eyebrows inside the hair wig!
        if hide_head and hood_objects:
            deep |= np.array([p.z > neck_z + 0.028 for p in pos], dtype=bool)
        elif not hide_head and "body" in low_name and any(m.get("strip_mannequin_face") for m in []):
            pass
        neck_keep = np.zeros(nv, dtype=bool)
        if (not hide_head) and ("body" in low_name) and tree is not None:
            # Body's bald scalp & rear occipital skull sit strictly inside hair_ears (VRoid Face provides real face/ears!)
            deep |= np.array(
                [(p.z > neck_z + 1.65 * neck_to_head) or (p.z > head_z_occ - 0.01 * h_scale and p.y > head_y_occ + 0.020 * h_scale) for p in pos],
                dtype=bool,
            )
            # Keep slender VRoid neck + trapezius + upper collarbone intact down into the collar opening (never leave a hollow neck cutout!)
            neck_keep = np.array(
                [abs(p.x - cx) < neck_keep_r and (neck_z - neck_keep_below) <= p.z < (neck_z + 1.50 * neck_to_head) and (p.y <= neck_keep_y_max) for p in pos],
                dtype=bool,
            )
            # Never sink exposed upper neck skin inward (prevents VRoid mouth/throat inner cavity poking through neck!)
            neck_exposed = np.array(
                [abs(p.x - cx) < neck_keep_r and (neck_z + 0.16 * neck_to_head) < p.z < (neck_z + 1.50 * neck_to_head) and (p.y <= neck_keep_y_max) for p in pos],
                dtype=bool,
            )
            covered &= ~neck_exposed
            poke_sink[neck_exposed] = 0.0
        if occlude_full_torso and ("body" in low_name):
            # Full-bodice + stand-collar outfits: hide covered torso/bust/upper-back strictly below neck_keep seal!
            torso_hi_z = neck_z - float(neck_keep_below_m) if (neck_keep_below_m is not None and float(neck_keep_below_m) < 0.0) else (neck_z - 0.008 * h_scale)
            deep |= np.array(
                [abs(p.x - cx) < sh_x + 0.035 * h_scale and (hips_z - 0.05 * h_scale) < p.z < torso_hi_z for p in pos],
                dtype=bool,
            )
        # Apply neck_keep visibility seal AFTER occlude_full_torso so collarbone/trapezius inside the open collar NEVER get hidden!
        if neck_keep.any():
            deep &= ~neck_keep
        # Exposed Midriff / Belly Visibility Seal: protect VRoid Body waist/belly/navel skin between crop top & miniskirt!
        midriff_keep = np.zeros(nv, dtype=bool)
        if bool(midriff_exposed) and ("body" in low_name):
            m_cfg = midriff_exposed if isinstance(midriff_exposed, dict) else {}
            torso_span_occ = max(neck_z - hips_z, 0.22 * h_scale)
            mid_z_lo = float(m_cfg.get("z_lo_m", hips_z + 0.02 * torso_span_occ))
            mid_z_hi = float(m_cfg.get("z_hi_m", hips_z + 0.44 * torso_span_occ))
            mid_max_x = float(m_cfg.get("max_x_m", sh_x + 0.020 * h_scale))
            for i in range(nv):
                w = pos[i]
                if mid_z_lo <= w.z <= mid_z_hi and abs(w.x - cx) <= mid_max_x:
                    # Protect belly/waist vertices not directly underneath close opaque cloth (< 1.6 cm)
                    n_i = nrm[i]
                    hit_close = tree.ray_cast(w + n_i * 0.0005, n_i, 0.016) if tree is not None else (None,)
                    if hit_close[0] is None:
                        midriff_keep[i] = True
                        covered[i] = False
                        poke_sink[i] = 0.0
            if midriff_keep.any():
                deep &= ~midriff_keep
        if full_tights:
            deep |= np.array([p.z < hips_z - 0.025 for p in pos], dtype=bool)
        if sleeve_sides:
            deep |= np.array(
                [
                    abs(p.z - arm_z) < 0.11
                    and (("left" if (p.x - cx) * left_sign >= 0.0 else "right") in sleeve_sides)
                    and (sh_x - 0.015)
                    < abs(p.x - cx)
                    < (wrist_x - (0.058 if ("left" if (p.x - cx) * left_sign >= 0.0 else "right") in gloved_sides else 0.022))
                    for p in pos
                ],
                dtype=bool,
            )
        if hand_occ_sides:
            deep |= np.array(
                [
                    abs(p.z - arm_z) < 0.11
                    and (("left" if (p.x - cx) * left_sign >= 0.0 else "right") in hand_occ_sides)
                    and abs(p.x - cx) >= (wrist_x - 0.024)
                    for p in pos
                ],
                dtype=bool,
            )

        deep &= ~under_skirt
        # Sink EVERY covered vertex that still belongs to any surviving (non-hidden) boundary face
        # (fixes mixed-deep boundary triangles where deep verts previously skipped sinking and poked out of lace cuffs!)
        surviving_verts = np.zeros(nv, dtype=bool)
        for poly in me.polygons:
            if not all(deep[vi] for vi in poly.vertices):
                for vi in poly.vertices:
                    surviving_verts[vi] = True
        ring = covered & surviving_verts
        sunk = 0
        for i in np.flatnonzero(ring):
            ramp = min(1.0, float(gdist[i]) / deep_thresh)
            if neck_keep[int(i)]:
                # Inside neck/collarbone visibility seal: apply ONLY exact cloth-clearance poke_sink (<= 8 mm)
                amt = min(float(poke_sink[i]), 0.0080)
            else:
                amt = max(float(poke_sink[i]), 0.0055 * ramp)
            # Cap sink on thin wrist/forearm cylinder to <= 5.5 mm so vertices NEVER invert through the opposite side!
            if abs(pos[int(i)].z - arm_z) < 0.11 and abs(pos[int(i)].x - cx) > (wrist_x - 0.045):
                amt = min(amt, 0.0055)
            if amt > 1e-4:
                me.vertices[int(i)].co -= inv_rot @ (nrm[int(i)] * amt)
                sunk += 1
        total_sunk_verts += sunk

        # Hide (non-destructive MASK alpha=0) OR delete strictly deep-covered faces
        if preserve_hidden_base and hidden_mat is not None:
            hidden_slot = None
            for mi, m in enumerate(me.materials):
                if m is hidden_mat or (m is not None and m.name == HIDDEN_BASE_MATERIAL_NAME):
                    hidden_slot = mi
                    break
            if hidden_slot is None:
                me.materials.append(hidden_mat)
                hidden_slot = len(me.materials) - 1
            hidden_here = 0
            for poly in me.polygons:
                if all(deep[vi] for vi in poly.vertices):
                    poly.material_index = hidden_slot
                    hidden_here += 1
            total_hidden_faces += hidden_here
            me.update()
        else:
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.verts.ensure_lookup_table()
            doomed = [f for f in bm.faces if all(deep[v.index] for v in f.verts)]
            if doomed:
                bmesh.ops.delete(bm, geom=doomed, context="FACES")
                bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
                bm.to_mesh(me)
                total_deleted_faces += len(doomed)
            bm.free()
            me.update()

    stats = {
        "preserve_hidden_base": bool(preserve_hidden_base),
        "hidden_faces": total_hidden_faces,
        "deleted_faces": total_deleted_faces,
        "sunk_boundary_verts": total_sunk_verts,
        "cleared_head_meshes": total_removed_objs,
    }
    log("base occlusion:", stats)
    return stats


def classify_group(name: str) -> str:
    low = name.lower()
    if any(token in low for token in ("left", "_l_", ".l")) or low.endswith("_l"):
        side = "L"
    elif any(token in low for token in ("right", "_r_", ".r")) or low.endswith("_r"):
        side = "R"
    else:
        side = "C"
    if any(token in low for token in ("hand", "arm", "shoulder", "forearm", "wrist", "finger", "thumb", "index", "middle", "ring", "little")):
        return f"arm_{side}"
    if any(token in low for token in ("leg", "foot", "toe", "thigh", "calf", "shin")):
        return f"leg_{side}"
    if any(token in low for token in ("head", "neck", "eye", "jaw", "face")):
        return "head"
    return "torso"


def build_body_weight_source(body, armature, hnames):
    """Build sparse body weights + separate per-domain BVHs (arm_L, arm_R, leg_L, leg_R, torso)."""
    names = [group.name for group in body.vertex_groups if group.name in armature.data.bones]
    gmap = {group.index: i for i, group in enumerate(body.vertex_groups) if group.name in armature.data.bones}
    regions = [classify_group(n) for n in names]
    n_verts = len(body.data.vertices)
    n_groups = len(names)
    BW = np.zeros((n_verts, n_groups), dtype=np.float32)
    dom_dom = []
    for vi, vertex in enumerate(body.data.vertices):
        reg_sum: dict[str, float] = {}
        for g in vertex.groups:
            idx = gmap.get(g.group)
            if idx is not None and g.weight > 1e-6:
                BW[vi, idx] = g.weight
                r = regions[idx]
                reg_sum[r] = reg_sum.get(r, 0.0) + float(g.weight)
        dom_dom.append(max(reg_sum.items(), key=lambda kv: kv[1])[0] if reg_sum else "torso")

    positions = [body.matrix_world @ v.co for v in body.data.vertices]
    body.data.calc_loop_triangles()
    all_tris = [tuple(t.vertices) for t in body.data.loop_triangles]

    def make_sub_bvh(pred):
        sub_tris = [t for t in all_tris if pred(t)]
        if not sub_tris:
            return all_tris, BVHTree.FromPolygons(positions, all_tris, all_triangles=True)
        return sub_tris, BVHTree.FromPolygons(positions, sub_tris, all_triangles=True)

    full_bvh = BVHTree.FromPolygons(positions, all_tris, all_triangles=True)
    arm_l_tris, arm_l_bvh = make_sub_bvh(lambda t: any(dom_dom[i] == "arm_L" for i in t))
    arm_r_tris, arm_r_bvh = make_sub_bvh(lambda t: any(dom_dom[i] == "arm_R" for i in t))
    leg_l_tris, leg_l_bvh = make_sub_bvh(lambda t: any(dom_dom[i] == "leg_L" for i in t))
    leg_r_tris, leg_r_bvh = make_sub_bvh(lambda t: any(dom_dom[i] == "leg_R" for i in t))
    pelvis_l_tris, pelvis_l_bvh = make_sub_bvh(lambda t: all(dom_dom[i] in ("torso", "leg_L") for i in t))
    pelvis_r_tris, pelvis_r_bvh = make_sub_bvh(lambda t: all(dom_dom[i] in ("torso", "leg_R") for i in t))
    torso_tris, torso_bvh = make_sub_bvh(lambda t: all(dom_dom[i] in ("torso", "head") for i in t))

    # Masks over bone columns for strict domain isolation
    reg_arr = np.array(regions)
    col_masks = {
        "arm_L": (reg_arr == "arm_L") | (reg_arr == "torso"),
        "arm_R": (reg_arr == "arm_R") | (reg_arr == "torso"),
        "arm_L_strict": (reg_arr == "arm_L"),
        "arm_R_strict": (reg_arr == "arm_R"),
        "leg_L": (reg_arr == "leg_L"),
        "leg_R": (reg_arr == "leg_R"),
        "pelvis_leg_L": (reg_arr == "leg_L") | (reg_arr == "torso"),
        "pelvis_leg_R": (reg_arr == "leg_R") | (reg_arr == "torso"),
        "torso": (reg_arr == "torso") | (reg_arr == "head"),
    }

    return {
        "names": names,
        "regions": regions,
        "BW": BW,
        "positions": positions,
        "all_tris": all_tris,
        "full_bvh": full_bvh,
        "domain_bvh": {
            "arm_L": (arm_l_tris, arm_l_bvh),
            "arm_R": (arm_r_tris, arm_r_bvh),
            "leg_L": (leg_l_tris, leg_l_bvh),
            "leg_R": (leg_r_tris, leg_r_bvh),
            "pelvis_leg_L": (pelvis_l_tris, pelvis_l_bvh),
            "pelvis_leg_R": (pelvis_r_tris, pelvis_r_bvh),
            "torso": (torso_tris, torso_bvh),
        },
        "col_masks": col_masks,
    }


def soft_top4_dict(values: dict[str, float]) -> dict[str, float]:
    values = {name: max(0.0, float(weight)) for name, weight in values.items() if weight > 1e-6}
    if not values:
        return {}
    ordered = sorted(values.items(), key=lambda item: -item[1])
    if len(ordered) > 4:
        fifth = ordered[4][1]
        ordered = [(name, weight - fifth) for name, weight in ordered[:4] if weight - fifth > 1e-6]
    total = sum(weight for _, weight in ordered)
    return {name: weight / total for name, weight in ordered} if total > 1e-8 else {ordered[0][0]: 1.0}


def detect_skirt_components(pts: np.ndarray, edges: np.ndarray, cx: float, hips_z: float, uleg_z: float) -> set[int]:
    """Position-welded topological single-tube skirt detection (bridges Tripo UV seams!):
    a connected component extending below upper_leg_z whose lower band bridges across cx."""
    n = len(pts)
    if n == 0:
        return set()
    # Bridge UV-split duplicate vertices at identical 3D positions (0.1 mm quantization)
    _, weld = np.unique(np.rint(pts * 1e4).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    nw = int(weld.max()) + 1
    wadj = [set() for _ in range(nw)]
    for a, b in edges:
        wa, wb = int(weld[int(a)]), int(weld[int(b)])
        if wa != wb:
            wadj[wa].add(wb)
            wadj[wb].add(wa)

    w_to_verts: list[list[int]] = [[] for _ in range(nw)]
    for vi, wi in enumerate(weld):
        w_to_verts[int(wi)].append(vi)

    def wcomps(wids):
        idset, seen, out = set(wids), set(), []
        for s in wids:
            if s in seen:
                continue
            stk, c = [s], []
            seen.add(s)
            while stk:
                u = stk.pop()
                c.append(u)
                for nb in wadj[u]:
                    if nb in idset and nb not in seen:
                        seen.add(nb)
                        stk.append(nb)
            out.append(c)
        return out

    # Representative 3D coord per welded vertex
    wpos = np.zeros((nw, 3), dtype=np.float64)
    wpos[weld] = pts

    skirt_verts: set[int] = set()
    h_sc_approx = max(hips_z / 0.88, 0.5)
    all_wcomps = wcomps(range(nw))
    has_wide_skirt = False
    detected_skirt_hem_z = hips_z
    detected_skirt_max_x = 0.22 * h_sc_approx
    for wcomp in all_wcomps:
        if len(wcomp) < 150:
            continue
        zs = wpos[wcomp, 2]
        zmin, zmax = float(zs.min()), float(zs.max())
        # Support BOTH full-length dresses AND short Chibi miniskirts whose hem sits near uleg_z!
        if zmin >= hips_z - 0.02:
            continue
        # Detect whether this component is fused to bare legs/shoes (separate left/right tubes at bottom)
        # OR fused all the way up to the arms/shoulders — if so, NEVER blindly add the whole component to skirt_verts!
        foot_band = [u for u in wcomp if wpos[u, 2] < 0.18 * h_sc_approx]
        mid_foot = [u for u in foot_band if abs(wpos[u, 0] - cx) < 0.012 * h_sc_approx]
        fused_to_legs_or_arms = (len(foot_band) >= 30 and len(mid_foot) < 4) or (zmax > hips_z + 0.36 * h_sc_approx)
        if fused_to_legs_or_arms:
            # Scan downward from hips_z in 1.5cm slices to find the exact miniskirt/skirt hem Z where midline-bridging cloth ends
            skirt_hem_z = None
            min_flare_span = max(0.18, 0.21 * h_sc_approx)
            w_arr = np.array(wcomp, dtype=np.int64)
            w_z = wpos[w_arr, 2]
            w_x = wpos[w_arr, 0]
            z_step = 0.015
            z_cur = hips_z
            z_floor = max(0.20 * h_sc_approx, zmin + 0.02)
            while z_cur >= z_floor:
                sl = (w_z >= z_cur - z_step) & (w_z < z_cur + z_step)
                if sl.any():
                    sx = w_x[sl]
                    # Only look at central torso/skirt column (ignore outer hanging furisode sleeves!)
                    central = np.abs(sx - cx) < 0.24 * h_sc_approx
                    if central.any():
                        cx_s = sx[central]
                        mid_cnt = int((np.abs(cx_s - cx) < 0.022 * h_sc_approx).sum())
                        if mid_cnt >= 6 and (cx_s.max() - cx_s.min()) >= min_flare_span * 0.78:
                            skirt_hem_z = z_cur - z_step
                        elif skirt_hem_z is not None:
                            break
                z_cur -= z_step
            if skirt_hem_z is not None and skirt_hem_z < hips_z - 0.03:
                # Topologically BFS inside the Z band [skirt_hem_z - 0.015, hips_z + 0.08*h_sc_approx]
                # starting ONLY from midline-bridging skirt vertices -> captures 100% of skirt/bow/ruffles,
                # 0% of bare legs/shoes below hem, and 0% of hanging furisode sleeves (which only join at shoulders)!
                z_lo_band = skirt_hem_z - 0.015
                z_hi_band = hips_z + 0.08 * h_sc_approx
                band_set = {u for u in wcomp if z_lo_band <= wpos[u, 2] <= z_hi_band}
                seeds = [u for u in band_set if abs(wpos[u, 0] - cx) < 0.03 * h_sc_approx and wpos[u, 2] < hips_z]
                if len(seeds) >= 8:
                    has_wide_skirt = True
                    detected_skirt_hem_z = min(detected_skirt_hem_z, skirt_hem_z)
                    seen_b = set(seeds)
                    stk_b = list(seeds)
                    while stk_b:
                        u = stk_b.pop()
                        for nb in wadj[u]:
                            if nb in band_set and nb not in seen_b:
                                seen_b.add(nb)
                                stk_b.append(nb)
                    if seen_b:
                        detected_skirt_max_x = max(detected_skirt_max_x, float(np.percentile(np.abs(wpos[list(seen_b), 0] - cx), 98)))
                    for wi in seen_b:
                        skirt_verts.update(w_to_verts[wi])
            continue

        z_cut = min(hips_z - 0.015, 0.55 * zmin + 0.45 * min(zmax, hips_z))
        low_w = [u for u in wcomp if wpos[u, 2] < z_cut]
        if len(low_w) < 20:
            continue
        for sub in wcomps(low_w):
            if len(sub) < 20:
                continue
            xs = wpos[sub, 0]
            min_flare_span = max(0.18, 0.21 * h_sc_approx)
            if xs.min() < cx - 0.05 and xs.max() > cx + 0.05 and (xs.max() - xs.min()) >= min_flare_span and int((np.abs(xs - cx) < 0.03).sum()) >= 4:
                has_wide_skirt = True
                detected_skirt_hem_z = min(detected_skirt_hem_z, zmin)
                detected_skirt_max_x = max(detected_skirt_max_x, float(np.percentile(np.abs(wpos[wcomp, 0] - cx), 98)))
                for wi in wcomp:
                    skirt_verts.update(w_to_verts[wi])
                break
    # When a wide single-tube skirt exists, also include ALL accompanying skirt/apron/petticoat/lace/ribbon
    # sub-components strictly inside the skirt's own Z and X envelope (NEVER ankle socks OR outboard sleeve charms!).
    if has_wide_skirt:
        accompany_z_floor = max(0.16 * h_sc_approx, detected_skirt_hem_z - 0.04)
        for wcomp in all_wcomps:
            zs = wpos[wcomp, 2]
            zmin, zmax = float(zs.min()), float(zs.max())
            if zmin >= uleg_z + 0.02 or zmax > hips_z + 0.28 * h_sc_approx:
                continue
            if zmin < accompany_z_floor:
                continue
            xs_abs = np.abs(wpos[wcomp, 0] - cx)
            if float(np.median(xs_abs)) > detected_skirt_max_x + 0.02:
                continue
            is_leg_shoe_comp = (zmin < 0.18 * h_sc_approx) and (float(np.percentile(xs_abs, 95)) < 0.16 * h_sc_approx)
            if not is_leg_shoe_comp:
                for wi in wcomp:
                    skirt_verts.update(w_to_verts[wi])
    return skirt_verts


def surface_labels(count, edges):
    """Connected components for an indexed surface graph."""
    label = np.arange(count, dtype=np.int32)
    a, b = edges.T
    while True:
        lo, hi = np.minimum(label[a], label[b]), np.maximum(label[a], label[b])
        changed = lo != hi
        if not changed.any():
            return label
        np.minimum.at(label, hi[changed], lo[changed])
        while not np.array_equal(label, label[label]):
            label = label[label]


def horizontal_sections(triangles, low, high, z, tolerance):
    """Return XY sections stitched across Tripo's coincident UV seams."""
    active = np.flatnonzero((low < z) & (high > z))
    if not len(active):
        return
    a = triangles[active]
    b = np.roll(a, -1, axis=1)
    cuts = (a[..., 2] < z) != (b[..., 2] < z)
    a, b = a[cuts], b[cuts]
    xy = a[:, :2] + ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None] * (b[:, :2] - a[:, :2])
    _, unique, inverse = np.unique(np.rint(xy / tolerance).astype(np.int64), axis=0,
                                   return_index=True, return_inverse=True)
    pairs = inverse.reshape(-1, 2)
    labels = surface_labels(len(unique), pairs)[pairs[:, 0]]
    for label in np.unique(labels):
        mask = labels == label
        if np.count_nonzero(mask) >= 6:
            yield xy.reshape(-1, 2, 2)[mask].reshape(-1, 2), active[mask]


def fit_body_to_skirt_cuffs(body, cuffs, center_x, left_sign, thigh):
    """Fit a recessed, skinned overlap to a retained stocking or boot rim."""
    body.data.calc_loop_triangles()
    points = world_coords_np(body)
    triangles = points[np.array([tuple(t.vertices) for t in body.data.loop_triangles], dtype=np.int32)]
    low, high = triangles[..., 2].min(axis=1), triangles[..., 2].max(axis=1)
    for side, profile in cuffs.items():
        if 'center_xy' not in profile:
            continue
        z = profile['z']
        sign = left_sign if side == 'left' else -left_sign
        rings = [ring for ring, _ in horizontal_sections(triangles, low, high, z, 0.0001)
                 if ((ring[:, 0] - center_x) * sign > 0).mean() >= 0.9]
        if not rings:
            continue
        ring = max(rings, key=len)
        lo, hi = ring.min(axis=0), ring.max(axis=0)
        center = 0.5 * (lo + hi)
        radius = 0.5 * (hi - lo)
        target_center = np.array(profile['center_xy'])
        target_radii = 0.92 * np.array(profile['radii_xy'])
        attached = ((points[:, 0] - center_x) * sign > 0) & (points[:, 2] > z - 0.25 * thigh)
        t = np.clip((points[:, 2] - z) / (0.32 * thigh), 0.0, 1.0)
        blend = (1.0 - t * t * (3.0 - 2.0 * t)) * attached
        fitted = (points[:, :2] - center) * (target_radii / np.maximum(radius, 1e-6)) + target_center
        points[:, :2] += (fitted - points[:, :2]) * blend[:, None]
    write_coords_np(body, points)
    body.data.update()


def prepare_skirt_surfaces(obj, armature, names, skirt_cfg):
    """Identify independent anatomical leg tubes before any skinning or occlusion.

    A leg section encloses one limb. A dress surrounds both, even if its inner
    lining is welded to the legs. Neither height alone nor existing weights can
    distinguish them. Use slices to find the tubes, and the welded graph to
    preserve their physical connectivity and handle split UVs.
    """
    if not skirt_cfg.get("enabled", True):
        return None
    mesh = obj.data
    points = world_coords_np(obj)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get('vertices', edges)
    edges = edges.reshape(-1, 2)
    hips = np.array(landmark(armature, names, 'hips'))
    joints = np.array([[tuple(landmark(armature, names, side + key))
                        for key in ('Foot', 'LowerLeg', 'UpperLeg')]
                       for side in ('left', 'right')])
    ankle, knee, upper = joints[:, :, 2].mean(axis=0)
    thigh = upper - knee
    if thigh <= 0 or not len(edges):
        return None
    legacy = detect_skirt_components(points, edges, hips[0], hips[2], upper)
    if not legacy:
        return None
    legacy_mask = np.isin(np.arange(len(points)), list(legacy))
    mesh.calc_loop_triangles()
    tri = np.array([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
    triangles = points[tri]
    low, high = triangles[..., 2].min(axis=1), triangles[..., 2].max(axis=1)
    tolerance = 0.0001 * thigh / 0.32
    _, weld = np.unique(np.rint(points / tolerance).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    welded_edges = weld[edges]
    n_welded = int(weld.max()) + 1
    labels = surface_labels(n_welded, welded_edges)[weld]
    step = 0.042 * thigh
    profiles = [[], []]
    skirt_sections = []
    closed_sections = {}
    hip_spacing = abs(joints[0, 2, 0] - joints[1, 2, 0])
    for z in np.arange(ankle + 0.06 * (knee - ankle), upper + 0.10 * thigh, step):
        axes = np.array([[np.interp(z, row[:, 2], row[:, dim]) for dim in (0, 1)] for row in joints])
        candidates = [[], []]
        for ring, face_ids in horizontal_sections(triangles, low, high, z, tolerance):
            lo, hi = ring.min(axis=0), ring.max(axis=0)
            center, radius = 0.5 * (lo + hi), 0.5 * (hi - lo)
            vertices = tri[face_ids].ravel()
            below_crotch = z < upper - 0.26 * thigh
            crosses_both = lo[0] < axes[:, 0].min() and hi[0] > axes[:, 0].max()
            # A short skirt can also clear the thighs immediately below the
            # crotch. Require an appreciable flare to distinguish shorts.
            wide_enough = 2 * radius[0] > hip_spacing * (1.65 if below_crotch else 2.0)
            if (crosses_both and wide_enough and legacy_mask[vertices].mean() > 0.55
                    and abs(center[0] - hips[0]) < 0.35 * hip_spacing):
                skirt_sections.append((z, vertices))
                scaled = (ring - center) / np.maximum(radius, tolerance)
                theta = np.arctan2(scaled[:, 1], scaled[:, 0])
                sectors = np.floor(theta * (12.0 / math.tau)).astype(int) % 12
                area = radius[0] * radius[1]
                if len(np.unique(sectors)) >= 11 and area > closed_sections.get(z, (0.0, 0.0))[0]:
                    closed_sections[z] = (area, center[1])
            dist = np.linalg.norm(center - axes, axis=1)
            side = int(np.argmin(dist))
            if (crosses_both or dist[side] > 0.53 * hip_spacing or radius[0] > 0.55 * hip_spacing
                    or radius[1] > 0.65 * hip_spacing or radius.min() < 0.06 * hip_spacing):
                continue
            phase = np.arctan2((ring[:, 1] - center[1]) / radius[1], (ring[:, 0] - center[0]) / radius[0])
            if len(np.unique(np.floor((phase + math.pi) * (8 / math.tau)).astype(int) % 8)) >= 7:
                candidates[side].append((dist[side], center, radius, vertices))
        for side, entries in enumerate(candidates):
            if entries:
                _, center, radius, vertices = min(entries, key=lambda row: row[0])
                profiles[side].append((z, center, radius, vertices))
    if len({row[0] for row in skirt_sections}) < 2:
        return None

    cloth_ids = {int(label) for _, vertices in skirt_sections for label in labels[vertices]}
    # A pullover hem or shorts' common pelvis can encircle both leg bones
    # above the crotch. Require cloth below it or an independent short shell.
    skirt_floor = min(z for z, _ in skirt_sections)
    if skirt_floor > upper - 0.27 * thigh:
        leg_ids = {int(label) for samples in profiles for z, _, _, vs in samples
                   if z < upper - 0.30 * thigh for label in labels[vs]}
        if not skirt_cfg.get('enabled', True) or not cloth_ids - leg_ids:
            return None
    anatomical = np.zeros(len(points), dtype=bool)
    fallback_cuffs = {}
    for side, (name, samples) in enumerate(zip(('left', 'right'), profiles)):
        sign = np.sign(joints[side, 2, 0] - hips[0])
        same_side = (points[:, 0] - hips[0]) * sign > 0
        shoe = (same_side & (points[:, 2] < ankle + 0.12 * (knee - ankle))
                & (np.abs(points[:, 0] - joints[side, 0, 0]) < 0.60 * hip_spacing))
        anatomical |= shoe
        if not samples:
            # With no generated footwear the original Body foot stays visible.
            cuff = min(ankle + 0.06 * (knee - ankle), float(points[shoe, 2].max())) if shoe.any() else float(points[:, 2].min())
            fallback_cuffs[name] = {'z': float(cuff)}
            continue
        heights = np.array([row[0] for row in samples])
        centers = np.array([row[1] for row in samples])
        radii = np.array([row[2] for row in samples])
        seed = np.unique(np.concatenate([row[3] for row in samples]))
        seed_labels, seed_counts = np.unique(labels[seed], return_counts=True)
        # Independent leg shells can include a joined anatomical pelvis above
        # the last two separate loops. Keep that original surface and its UVs.
        for label, count in zip(seed_labels, seed_counts):
            component = labels == label
            if label not in cloth_ids and count >= 8 and points[component, 2].max() < hips[2] + 0.34 * thigh:
                anatomical |= component
        centers_at_z = np.column_stack([np.interp(points[:, 2], heights, centers[:, i]) for i in range(2)])
        radii_at_z = np.column_stack([np.interp(points[:, 2], heights, radii[:, i]) for i in range(2)])
        # Slice evidence seeds a flood confined to the tube. The small radial
        # margin includes coarse vertices between planes, not skirt panels.
        distance = np.linalg.norm((points[:, :2] - centers_at_z) / (1.35 * radii_at_z + tolerance), axis=1)
        near = ((distance < 1.0) & same_side
                & (points[:, 2] <= min(upper + 0.10 * thigh, heights[-1] + 0.10 * thigh)))
        near[seed] = True
        candidate_edges = welded_edges[near[edges].all(axis=1)]
        local = surface_labels(n_welded, candidate_edges)[weld]
        anatomical |= near & np.isin(local, np.unique(local[seed]))
        # The continuous lower tube must reach the upper thigh. Above a real
        # gap the base replaces incomplete fragments as well as missing faces.
        gap = np.flatnonzero(np.diff(heights) > 3.1 * step)
        end = gap[0] if len(gap) else len(heights) - 1
        if heights[0] > ankle + 0.22 * (knee - ankle) or heights[end] < upper - 0.23 * thigh:
            if heights[0] < ankle + 0.22 * (knee - ankle):
                fallback_cuffs[name] = {'z': float(heights[end]), 'center_xy': centers[end].tolist(), 'radii_xy': radii[end].tolist()}
            else:
                fallback_cuffs[name] = {'z': float(ankle)}
    # Bring along disconnected shoe meshes (including soles lying below the
    # ankle scan). Keep their original material and geometry intact.
    for label in np.unique(labels[anatomical & (points[:, 2] < ankle)]):
        component = labels == label
        if points[component, 2].max() < ankle + 0.42 * (knee - ankle):
            anatomical |= component

    leg_faces = tri[anatomical[tri].all(axis=1)]
    if len(leg_faces):
        # Lace hooks, buttons and soles often export as independent shells.
        # Attach each lower accessory to its backing tube using the surface,
        # so it cannot stay behind when the sleeve of the boot swings out.
        leg_surface = BVHTree.FromPolygons(points.tolist(), leg_faces.tolist(), all_triangles=True)
        lower = points[:, 2] < knee
        for label in np.unique(labels[lower & ~anatomical]):
            if int(label) in cloth_ids:
                continue
            component = labels == label
            if points[component, 2].max() >= knee:
                continue
            samples = points[component]
            samples = samples[::max(1, len(samples) // 24)]
            distances = [leg_surface.find_nearest(Vector(pos))[3] for pos in samples]
            if np.percentile(distances, 65) < 0.14 * hip_spacing:
                anatomical |= component

    hem_band = legacy_mask & ~anatomical & (points[:, 2] < hips[2])
    # Section evidence locates the main skirt. Use the original panel envelope
    # to retain its uneven lower trim, excluding isolated inboard leg remnants.
    section_floor = min(row[0] for row in skirt_sections)
    hem_band &= points[:, 2] >= section_floor - 0.23 * thigh
    if not hem_band.any():
        return None
    hem = float(np.percentile(points[hem_band, 2], 0.3))
    waist = float(hips[2] + float(skirt_cfg.get('waist_offset_torso', 0.14)) *
                  (landmark(armature, names, 'neck').z - hips[2]))
    root_x = np.percentile(np.abs(points[hem_band, 0] - hips[0]), 98)
    cloth = (~anatomical & (points[:, 2] >= hem - 0.10 * thigh)
             & (points[:, 2] <= waist + 0.32 * thigh)
             & (legacy_mask | (np.isin(labels, list(cloth_ids))
                               & (np.abs(points[:, 0] - hips[0]) < root_x))))

    # Remove the transition faces where Tripo joined the inboard anatomy to
    # the garment. Keep the dress edge and all fully anatomical faces. The cut
    # is a real separation, not a second set of weights on a welded vertex.
    # A flattened skirt front needs a wider angular sector than its side.
    # Fit the ellipse once and use the same parameterization to lay out and
    # weight the chains, including both faces of folded or doubled panels.
    offset = points[hem_band, :2] - hips[:2]
    envelope = np.percentile(np.abs(offset), 88, axis=0)
    depth_ratio = float(np.clip(envelope[1] / max(envelope[0], 1e-8), 0.45, 1.5))
    # Do not put the chart origin in the ruffles where only one side of the
    # dress intersects the slice. Extend the nearest complete section instead.
    center_y = float(hips[1])
    if closed_sections:
        levels = sorted(closed_sections)
        # Use the main bell, away from the waist closure and any layered hem.
        mid = levels[len(levels) // 4 : max(len(levels) // 4 + 1, 3 * len(levels) // 4)]
        measured_y = float(np.median([closed_sections[level][1] for level in mid]))
        center_y += float(np.clip(measured_y - center_y, -0.35 * hip_spacing, 0.35 * hip_spacing))
    chart_centers = [[hem, waist], [center_y, float(hips[1])]]
    split_faces = 0
    refined_edges = 0
    if anatomical.any() or cloth.any():
        bm = bmesh.new()
        bm.from_mesh(mesh)
        layer = bm.verts.layers.int.new('skirt_surface_domain')
        for v in bm.verts:
            v[layer] = 2 if anatomical[v.index] else int(cloth[v.index])
        doomed = []
        for f in bm.faces:
            ids = [v.index for v in f.verts]
            leg = anatomical[ids]
            if leg.any() and not leg.all():
                doomed.append(f)
        split_faces = len(doomed)
        if doomed:
            bmesh.ops.delete(bm, geom=doomed, context='FACES')
        # Cut an actual planar opening at the last complete lower section. It
        # gives the replacement Body a smooth cuff with original cloth UVs.
        world = obj.matrix_world
        for side, name in enumerate(('left', 'right')):
            cuff = fallback_cuffs.get(name)
            if cuff is None:
                continue
            sign = np.sign(joints[side, 2, 0] - hips[0])
            faces = [f for f in bm.faces if all(v[layer] == 2 for v in f.verts)
                     and ((world @ f.calc_center_median()).x - hips[0]) * sign > 0]
            seam = {v for f in faces for v in f.verts}
            edges_to_cut = {e for f in faces for e in f.edges}
            if not faces:
                continue
            split_faces += sum((world @ f.calc_center_median()).z > cuff['z'] for f in faces)
            bmesh.ops.bisect_plane(bm, geom=[*seam, *edges_to_cut, *faces], dist=tolerance,
                                  plane_co=world.inverted() @ Vector((0, 0, cuff['z'])),
                                  plane_no=world.to_3x3().transposed() @ Vector((0, 0, 1)), clear_outer=True)
        if split_faces or fallback_cuffs:
            unused = [v for v in bm.verts if not v.link_faces]
            if unused:
                bmesh.ops.delete(bm, geom=unused, context='VERTS')
        if skirt_cfg.get('enabled', True):
            edge_limit = 0.054 * thigh
            world = obj.matrix_world
            linear = world.to_3x3()
            # The ring has an exact four-weight field. Refine only outward
            # garment edges too coarse to sample it, then evaluate on the new
            # coordinates. Refining before skinning preserves cloth UVs.
            for _ in range(2):
                long_edges = [e for e in bm.edges if all(v[layer] == 1 for v in e.verts)
                              and min((world @ v.co).z for v in e.verts) < waist
                              and (linear @ (e.verts[0].co - e.verts[1].co)).length > edge_limit]
                if not long_edges:
                    break
                refined_edges += len(long_edges)
                bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
        if split_faces or refined_edges or fallback_cuffs:
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
            domains = np.array([v[layer] for v in bm.verts], dtype=np.int8)
            bm.verts.layers.int.remove(layer)
            bm.to_mesh(mesh)
            mesh.update()
            anatomical, cloth = domains == 2, domains == 1
        bm.free()
    return {'anatomical': anatomical, 'cloth': cloth, 'waist': waist, 'hem': hem,
            'fallback_cuffs': fallback_cuffs, 'cut_faces': split_faces,
            'refined_edges': refined_edges, 'depth_ratio': depth_ratio,
            'chart_centers': chart_centers,
            'section_top_m': [float(s[-1][0]) if s else None for s in profiles]}


def transfer_weights(obj, body, armature, hnames, domain="auto", source_cache=None,
                     weight_cfg: dict | None = None, *, skirt_surface=None, garment_type: str | None = None):
    src = source_cache or build_body_weight_source(body, armature, hnames)
    anat = anatomy_metrics(armature, hnames, body)
    h_scale = anat["h_scale"]
    arm_len = anat["arm_len"]
    thigh_len = anat["thigh_len"]
    torso_len = anat["torso_len"]
    sh_half_w = anat["sh_half_w"]

    wcfg = dict(weight_cfg or {})
    arm_x_ratio = float(wcfg.get("arm_domain_x_ratio", 0.96))
    furisode_arm = bool(wcfg.get("furisode_mode", False))
    arm_z_above = float(wcfg.get("arm_domain_z_above_m", 0.12 * h_scale))
    arm_z_below = float(wcfg.get("arm_domain_z_below_m", 0.12 * h_scale))
    furisode_z_below = float(wcfg.get("furisode_z_below_m", 0.58 * h_scale))
    furisode_x_min = float(wcfg.get("furisode_x_min_m", sh_half_w + 0.16 * arm_len))
    arm_strict_outboard = float(wcfg.get("arm_strict_outboard_m", 0.105 * arm_len))
    if "hem_drop_below_uleg_m" in wcfg:
        hem_drop_below_uleg = float(wcfg["hem_drop_below_uleg_m"])
    elif "hem_drop_below_uleg_ratio" in wcfg:
        hem_drop_below_uleg = float(wcfg["hem_drop_below_uleg_ratio"]) * thigh_len
    else:
        hem_drop_below_uleg = 0.055 * thigh_len
    smooth_iters = int(wcfg.get("weight_smooth_iters", 4))
    anti_shrug_outboard = float(wcfg.get("shoulder_anti_shrug_outboard_m", 0.20 * arm_len))
    anti_shrug_fade = max(float(wcfg.get("shoulder_anti_shrug_fade_m", 0.15 * arm_len)), 0.020 * h_scale)
    anti_shrug_strength = float(wcfg.get("shoulder_anti_shrug_strength", 0.58))
    smooth_torso_leg_seam = bool(wcfg.get("smooth_torso_leg_seam", False))
    isolate_back_hood = bool(wcfg.get("isolate_back_hood", False))
    hood_y_offset = float(wcfg.get("hood_y_offset_m", 0.034 * h_scale))
    hood_x_margin = float(wcfg.get("hood_x_margin_m", 0.50 * sh_half_w))
    strip_collar_neck_weight = bool(wcfg.get("strip_collar_neck_weight", isolate_back_hood))
    names = src["names"]
    BW = src["BW"]
    positions = src["positions"]
    dom_bvh = src["domain_bvh"]
    col_masks = src["col_masks"]
    n_groups = len(names)

    me = obj.data
    P = world_coords_np(obj)
    N = len(P)

    hips_bone = hnames.get("hips") or next((n for n in names if "hips" in n.lower()), names[0])
    head_bone = hnames.get("head") or hips_bone
    chest_bone = hnames.get("upperChest") or hnames.get("chest") or hips_bone

    # Fast rigid-anchor domains
    if domain in {"head", "tail", "wings"}:
        target_bone = head_bone if domain == "head" else (hips_bone if domain == "tail" else chest_bone)
        obj.vertex_groups.clear()
        vg = obj.vertex_groups.new(name=target_bone)
        vg.add(list(range(N)), 1.0, "REPLACE")
        _bind_armature(obj, armature)
        return {"domain": domain, "groups": 1, "vertices": N}

    l_sh = landmark(armature, hnames, "leftUpperArm")
    r_sh = landmark(armature, hnames, "rightUpperArm")
    hips_p = landmark(armature, hnames, "hips")
    chest_p = landmark(armature, hnames, "chest")
    l_ha = landmark(armature, hnames, "leftHand")
    r_ha = landmark(armature, hnames, "rightHand")
    l_ul = landmark(armature, hnames, "leftUpperLeg")
    r_ul = landmark(armature, hnames, "rightUpperLeg")
    l_kn = landmark(armature, hnames, "leftLowerLeg")
    r_kn = landmark(armature, hnames, "rightLowerLeg")

    cx = 0.5 * (l_sh.x + r_sh.x)
    sh_x = max(0.5 * (abs(l_sh.x - cx) + abs(r_sh.x - cx)), 0.08 * h_scale)
    left_sign = 1.0 if l_sh.x >= cx else -1.0
    arm_z = 0.5 * (l_ha.z + r_ha.z)
    arm_y = 0.5 * (l_sh.y + r_sh.y)
    hood_min_z = float(wcfg.get("hood_min_z_m", chest_p.z + 0.10 * torso_len))
    uleg_z = 0.5 * (l_ul.z + r_ul.z)
    knee_z = 0.5 * (l_kn.z + r_kn.z)

    E = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)

    if skirt_surface is not None:
        skirt_verts = set(np.flatnonzero(skirt_surface["cloth"]))
    elif garment_type == "skirt":
        skirt_verts = detect_skirt_components(P, E, cx, hips_p.z, uleg_z)
        if not skirt_verts:
            raise ValueError(f"{obj.name}: skirt route requires a measurable skirt surface")
    else:
        skirt_verts = set()
    hips_col = names.index(hips_bone) if hips_bone in names else 0

    if garment_type == "flared_coat" and bool(wcfg.get("isolate_flared_coat_hem", True)) and N > 0:
        # First-principles open-front coat / split A-line hem isolation:
        # `detect_skirt_components` stops at the shorts crotch when centerline bridging ends, which would
        # otherwise glue open-front flared coat tails & side flaps below the crotch onto UpperLeg!
        coat_clear_m = float(wcfg.get("coat_hem_body_clear_m", 0.017)) * h_scale
        thigh_cyl_r = float(wcfg.get("coat_hem_thigh_cyl_r_m", 0.072)) * h_scale
        z_coat_floor = max(knee_z + 0.12 * h_scale, uleg_z - 0.72 * max(uleg_z - knee_z, 0.12))
        z_coat_ceil = hips_p.z + 0.08 * h_scale
        # Compute distance of each vertex from the left & right thigh bone centerlines so bare thigh skin
        # (radius ~4.5-6.5cm around thigh bone) can NEVER be mistaken for outboard flared coat hem!
        t_len_c = max(uleg_z - knee_z, 0.10)
        frac_t = np.clip((uleg_z - P[:, 2]) / t_len_c, 0.0, 1.0)
        l_ax_x = l_ul.x + (l_kn.x - l_ul.x) * frac_t
        l_ax_y = l_ul.y + (l_kn.y - l_ul.y) * frac_t
        r_ax_x = r_ul.x + (r_kn.x - r_ul.x) * frac_t
        r_ax_y = r_ul.y + (r_kn.y - r_ul.y) * frac_t
        d_thigh_axis = np.minimum(
            np.hypot(P[:, 0] - l_ax_x, P[:, 1] - l_ax_y),
            np.hypot(P[:, 0] - r_ax_x, P[:, 1] - r_ax_y),
        )
        outside_thigh_cyl = (P[:, 2] >= uleg_z - 0.02 * h_scale) | (d_thigh_axis >= thigh_cyl_r)
        cand_mask = (P[:, 2] >= z_coat_floor) & (P[:, 2] <= z_coat_ceil) & (np.abs(P[:, 2] - arm_z) > 0.14 * h_scale) & outside_thigh_cyl
        if cand_mask.any():
            body.data.calc_loop_triangles()
            b_mw = body.matrix_world
            b_verts = [b_mw @ v.co for v in body.data.vertices]
            b_tris = [tuple(t.vertices) for t in body.data.loop_triangles]
            if b_tris:
                b_bvh = BVHTree.FromPolygons(b_verts, b_tris, all_triangles=True)
                D_body = np.zeros(N, dtype=np.float64)
                for vi in np.flatnonzero(cand_mask):
                    _, _, _, d_b = b_bvh.find_nearest(Vector(P[int(vi)]))
                    D_body[int(vi)] = float(d_b) if d_b is not None else 0.0
                # Position-welded (0.2mm) topological BFS from waist/upper-skirt outboard cloth
                _, cweld = np.unique(np.rint(P * 5000.0).astype(np.int64), axis=0, return_inverse=True)
                cweld = cweld.reshape(-1)
                cnw = int(cweld.max()) + 1
                cadj = [[] for _ in range(cnw)]
                for a, b in E:
                    wa, wb = int(cweld[int(a)]), int(cweld[int(b)])
                    if wa != wb:
                        cadj[wa].append(wb)
                        cadj[wb].append(wa)
                cw_to_v = [[] for _ in range(cnw)]
                for vi, wi in enumerate(cweld):
                    cw_to_v[int(wi)].append(vi)
                cw_d = np.zeros(cnw, dtype=np.float64)
                cw_z = np.zeros(cnw, dtype=np.float64)
                cw_cand = np.zeros(cnw, dtype=bool)
                cw_d[cweld] = D_body
                cw_z[cweld] = P[:, 2]
                cw_cand[cweld] = cand_mask

                # Seed waist cloth floating clear of the body.
                c_seeds = [
                    wi for wi in range(cnw)
                    if cw_cand[wi]
                    and cw_d[wi] >= coat_clear_m
                    and hips_p.z - 0.03 * h_scale <= cw_z[wi] <= hips_p.z + 0.06 * h_scale
                ]
                c_vis = set(c_seeds)
                c_stk = list(c_seeds)
                while c_stk:
                    u = c_stk.pop()
                    for nb in cadj[u]:
                        if nb not in c_vis and cw_cand[nb] and cw_d[nb] >= coat_clear_m:
                            c_vis.add(nb)
                            c_stk.append(nb)

                # Also include small detached floating coat-hem/strap islands strictly outboard of thighs
                detach_clear = coat_clear_m + 0.004 * h_scale
                c_seen_det = set(c_vis)
                for wi in range(cnw):
                    if wi in c_seen_det or not cw_cand[wi] or cw_d[wi] < detach_clear or cw_z[wi] > hips_p.z + 0.04 * h_scale:
                        continue
                    comp, stk_d = [], [wi]
                    c_seen_det.add(wi)
                    while stk_d:
                        cur = stk_d.pop()
                        comp.append(cur)
                        for nb in cadj[cur]:
                            if nb not in c_seen_det and cw_cand[nb]:
                                c_seen_det.add(nb)
                                stk_d.append(nb)
                    if 10 <= len(comp) <= 800 and float(np.min(cw_d[comp])) >= detach_clear:
                        c_vis.update(comp)

                added_coat = 0
                for wi in c_vis:
                    for vi in cw_to_v[wi]:
                        if vi not in skirt_verts:
                            skirt_verts.add(vi)
                            added_coat += 1
                if added_coat > 0:
                    z_cmin = float(min(P[vi, 2] for wi in c_vis for vi in cw_to_v[wi]))
                    log(f"flared coat-hem isolation: added {added_coat} verts (total skirt_verts={len(skirt_verts)}, z_min={z_cmin:.3f}m, clear>={coat_clear_m*1000:.1f}mm)")

    # Topological 0.2mm-welded flood-fill for hanging Furisode sleeve panels:
    # captures 100% of each hanging sleeve (even inner drape edges near waist!) while NEVER stealing skirt/leg verts!
    furisode_verts: set[int] = set()
    if furisode_arm and N > 0:
        _, fweld = np.unique(np.rint(P * 5000.0).astype(np.int64), axis=0, return_inverse=True)
        fweld = fweld.reshape(-1)
        fnw = int(fweld.max()) + 1
        fadj = [[] for _ in range(fnw)]
        for a, b in E:
            wa, wb = int(fweld[int(a)]), int(fweld[int(b)])
            if wa != wb:
                fadj[wa].append(wb)
                fadj[wb].append(wa)
        fw_to_v = [[] for _ in range(fnw)]
        for vi, wi in enumerate(fweld):
            fw_to_v[int(wi)].append(vi)
        fw_pos = np.zeros((fnw, 3), dtype=np.float64)
        fw_pos[fweld] = P
        is_sk_w = np.zeros(fnw, dtype=bool)
        for vi in skirt_verts:
            is_sk_w[int(fweld[vi])] = True
        el_x_fw = anat["elbow_x"]
        # Seed strictly on outer sleeve tube at arm height; walk ONLY through non-skirt verts outboard of torso!
        seed_w = [
            wi for wi in range(fnw)
            if (not is_sk_w[wi])
            and abs(fw_pos[wi, 0] - cx) > (sh_x + 0.16 * arm_len)
            and (arm_z - 0.08 * h_scale) < fw_pos[wi, 2] < (arm_z + 0.08 * h_scale)
        ]
        fvis = np.zeros(fnw, dtype=bool)
        stk = []
        for s_w in seed_w:
            if not fvis[s_w]:
                fvis[s_w] = True
                stk.append(s_w)
        # Barrier: never cross into torso/chest/legs inboard of sh_x + 0.05*arm_len below arm height
        inboard_bar = sh_x + 0.05 * arm_len
        while stk:
            u = stk.pop()
            for nb in fadj[u]:
                if fvis[nb] or is_sk_w[nb]:
                    continue
                if fw_pos[nb, 2] < (arm_z - furisode_z_below) or fw_pos[nb, 2] > (arm_z + arm_z_above):
                    continue
                if abs(fw_pos[nb, 0] - cx) < inboard_bar:
                    continue
                # Never cross from left arm to right arm across cx
                if (fw_pos[nb, 0] - cx) * (fw_pos[u, 0] - cx) <= 0.0:
                    continue
                fvis[nb] = True
                stk.append(nb)
        for wi in np.flatnonzero(fvis):
            if fw_pos[wi, 2] < arm_z - 0.04 * h_scale:
                furisode_verts.update(fw_to_v[int(wi)])
        log(f"furisode_verts topologically isolated: {len(furisode_verts)} verts (skirt_verts={len(skirt_verts)})")

    l_ua_col = names.index(hnames["leftUpperArm"]) if ("leftUpperArm" in hnames and hnames["leftUpperArm"] in names) else -1
    r_ua_col = names.index(hnames["rightUpperArm"]) if ("rightUpperArm" in hnames and hnames["rightUpperArm"] in names) else -1
    l_la_col = names.index(hnames["leftLowerArm"]) if ("leftLowerArm" in hnames and hnames["leftLowerArm"] in names) else -1
    r_la_col = names.index(hnames["rightLowerArm"]) if ("rightLowerArm" in hnames and hnames["rightLowerArm"] in names) else -1
    el_x_tw = anat["elbow_x"]

    W = np.zeros((N, n_groups), dtype=np.float32)
    v_domains = []

    for i in range(N):
        q = Vector(P[i])
        is_left = ((q.x - cx) * left_sign) > 0.0
        hand_pt = l_ha if is_left else r_ha
        ax = abs(q.x - cx)

        if skirt_surface is not None and skirt_surface["anatomical"][i]:
            # Preserve the anatomical pelvis blend above the thigh, with exact
            # side-isolated weights below it. Anchor the blend start at -0.24*thigh
            # (gluteal fold) so the hip bend stays at the true anatomical hip height.
            dom = "leg_L" if is_left else "leg_R"
            pelvis_start = uleg_z - 0.24 * thigh_len
            tris, tree = dom_bvh[dom]
            loc, _, fi, _ = tree.find_nearest(q)
            tri = tris[fi]
            bary = np.maximum(poly_3d_calc([positions[k] for k in tri], loc), 0.0)
            row = (bary @ BW[list(tri)]) * col_masks[dom]
            if q.z > pelvis_start:
                # Blend smoothly into a shared pelvis at the crotch. Opposite
                # thigh BVHs never pull the inboard surface into a thin web.
                rise = float(np.clip((q.z - pelvis_start) / (hips_p.z - pelvis_start), 0.0, 1.0))
                hip_mix = rise * rise * (3.0 - 2.0 * rise)
                row *= (1.0 - hip_mix) / max(float(row.sum()), 1e-6)
                row[hips_col] += hip_mix
            if row.sum() > 1e-6:
                W[i] = row / row.sum()
            else:
                W[i, hips_col] = 1.0
            v_domains.append(dom if q.z <= pelvis_start else "inner_pelvis")
            continue

        # Single-tube skirt bell below waist (all cohesive skirt/petticoat/apron/lace components) -> Hips + optional smooth cliff-free front-thigh/shin drape!
        if i in skirt_verts and (skirt_surface is not None or
                (q.z < hips_p.z + 0.28 * torso_len and abs(q.z - arm_z) > 0.14 * h_scale)):
            sk_leg_follow = 0.0 if skirt_surface is not None else float(wcfg.get("skirt_leg_follow", 0.0))
            if sk_leg_follow > 1e-4 and q.z < hips_p.z and q.y < hips_p.y + 0.08 * h_scale:
                # Smoothly ramp UpperLeg -> LowerLeg drape on front/side skirt (zero cliff across midline x=cx or knee!)
                tz_f = max(0.0, min(1.0, (hips_p.z - q.z) / max(0.14 * h_scale, 0.07)))
                ty_f = max(0.0, min(1.0, ((hips_p.y + 0.08 * h_scale) - q.y) / (0.14 * h_scale)))
                dx_l = (q.x - cx) * left_sign
                tl = max(0.0, min(1.0, (dx_l + 0.065 * h_scale) / (0.13 * h_scale)))
                tr = max(0.0, min(1.0, (-dx_l + 0.065 * h_scale) / (0.13 * h_scale)))
                tl = tl * tl * (3.0 - 2.0 * tl)
                tr = tr * tr * (3.0 - 2.0 * tr)
                wl = sk_leg_follow * tz_f * ty_f * tl
                wr = sk_leg_follow * tz_f * ty_f * tr
                w_tot_l = wl + wr
                if w_tot_l > 0.95:
                    wl *= 0.95 / w_tot_l
                    wr *= 0.95 / w_tot_l
                # Wide smooth drape transition from UpperLeg (thigh/kneecap) to LowerLeg (shin) starting just above knee_z
                # so kneecap stays 100% clear of LBS shrinkage while lower hem drapes cleanly DOWN over the bent shin!
                t_lo_raw = max(0.0, min(1.0, ((knee_z + 0.02 * h_scale) - q.z) / max(0.18 * h_scale, 0.12)))
                t_lo = 0.62 * (t_lo_raw * t_lo_raw * (3.0 - 2.0 * t_lo_raw))
                l_ul_c = names.index(hnames["leftUpperLeg"]) if ("leftUpperLeg" in hnames and hnames["leftUpperLeg"] in names) else -1
                r_ul_c = names.index(hnames["rightUpperLeg"]) if ("rightUpperLeg" in hnames and hnames["rightUpperLeg"] in names) else -1
                l_ll_c = names.index(hnames["leftLowerLeg"]) if ("leftLowerLeg" in hnames and hnames["leftLowerLeg"] in names) else -1
                r_ll_c = names.index(hnames["rightLowerLeg"]) if ("rightLowerLeg" in hnames and hnames["rightLowerLeg"] in names) else -1
                if l_ul_c >= 0 and r_ul_c >= 0 and (wl + wr) > 1e-4:
                    if l_ll_c >= 0 and r_ll_c >= 0 and t_lo > 1e-4:
                        W[i, l_ul_c] = wl * (1.0 - t_lo)
                        W[i, l_ll_c] = wl * t_lo
                        W[i, r_ul_c] = wr * (1.0 - t_lo)
                        W[i, r_ll_c] = wr * t_lo
                    else:
                        W[i, l_ul_c] = wl
                        W[i, r_ul_c] = wr
                    W[i, hips_col] = max(0.0, 1.0 - wl - wr)
                else:
                    W[i, hips_col] = 1.0
            else:
                W[i, hips_col] = 1.0
            v_domains.append("skirt")
            continue

        # Draped back hood stays in torso domain (NEVER hijacked by arm_L/arm_R!)
        in_back_hood = isolate_back_hood and (q.y > arm_y + hood_y_offset) and (ax < sh_x + hood_x_margin) and (q.z > hood_min_z)

        # Hanging Furisode Sleeve Curtain: 100% pure smooth UpperArm->LowerArm blend (ZERO Finger/Hand/Leg/Skirt contamination!)
        in_furisode_tail = (i in furisode_verts) or (
            furisode_arm and (i not in skirt_verts) and (ax > furisode_x_min) and (arm_z - furisode_z_below) < q.z <= (arm_z - arm_z_below)
        )
        if in_furisode_tail and (not in_back_hood):
            ua_c = l_ua_col if is_left else r_ua_col
            la_c = l_la_col if is_left else r_la_col
            if ua_c >= 0 and la_c >= 0:
                # Smooth 1D ramp across elbow from UpperArm (inner puff/armpit) to 100% LowerArm (hanging sleeve panel)
                t_el = max(0.0, min(1.0, (ax - (sh_x + 0.14 * arm_len)) / max(el_x_tw - sh_x, 0.04)))
                t_el = t_el * t_el * (3.0 - 2.0 * t_el)
                W[i, ua_c] = 1.0 - t_el
                W[i, la_c] = t_el
            elif la_c >= 0:
                W[i, la_c] = 1.0
            else:
                W[i, hips_col] = 1.0
            v_domains.append("arm_L" if is_left else "arm_R")
            continue

        # Arm domain: strictly near arm height (arm_z - arm_z_below .. arm_z + arm_z_above) so flared skirts NEVER catch arm weights!
        if (not in_back_hood) and (
            (q - hand_pt).length < 0.13 * h_scale
            or (ax > sh_x * arm_x_ratio and (arm_z - arm_z_below) < q.z < (arm_z + arm_z_above))
        ):
            dom = "arm_L" if is_left else "arm_R"
            tris, tree = dom_bvh[dom]
            loc, _, fi, _ = tree.find_nearest(q)
            tri = tris[fi]
            bary = poly_3d_calc([positions[k] for k in tri], loc)
            w_row = max(float(bary[0]), 0.0) * BW[tri[0]] + max(float(bary[1]), 0.0) * BW[tri[1]] + max(float(bary[2]), 0.0) * BW[tri[2]]
            # Strictly isolate distal bracelets/forearms from torso; allow smooth shoulder blend near armscye
            mask = col_masks[dom + "_strict"] if ax > sh_x + arm_strict_outboard else col_masks[dom]
            w_row = np.where(mask, w_row, 0.0)
            s = float(w_row.sum())
            if s > 1e-6:
                W[i] = w_row / s
            else:
                fb = hnames.get("leftUpperArm" if is_left else "rightUpperArm", chest_bone)
                W[i, names.index(fb) if fb in names else hips_col] = 1.0
            v_domains.append(dom)
            continue

        # Non-skirt outfits (fitted shorts / pants / bodysuits): preserve VRoid Body's exact
        # anatomical Hips <-> UpperLeg gradient right at the true hip crease (~uleg_z - 3cm)
        # while staying strictly side-isolated (L never steals R thigh weights) so shorts follow
        # the thighs smoothly without rigid-Hips lock or buttocks flattening!
        if garment_type == "fitted" and q.z < hips_p.z + 0.14 * thigh_len:
            pelvis_cut = uleg_z - 0.24 * thigh_len
            if q.z < pelvis_cut:
                dom = "leg_L" if is_left else "leg_R"
                tris, tree = dom_bvh[dom]
                loc, _, fi, _ = tree.find_nearest(q)
                tri = tris[fi]
                bary = np.maximum(poly_3d_calc([positions[k] for k in tri], loc), 0.0)
                w_row = (bary @ BW[list(tri)]) * col_masks[dom]
                s = float(w_row.sum())
                if s > 1e-6:
                    W[i] = w_row / s
                else:
                    fb = hnames.get("leftLowerLeg" if is_left else "rightLowerLeg", hips_bone)
                    W[i, names.index(fb) if fb in names else hips_col] = 1.0
                v_domains.append(dom)
            else:
                pdom = "pelvis_leg_L" if is_left else "pelvis_leg_R"
                tris, tree = dom_bvh[pdom]
                # Keep height fixed and bias the nearest-surface query toward the same thigh.
                # Different shell radii can still hit different source triangles.
                leg_ref = l_ul if is_left else r_ul
                q_proj = Vector((
                    leg_ref.x + (q.x - leg_ref.x) * 0.50,
                    leg_ref.y + (q.y - leg_ref.y) * 0.50,
                    q.z,
                ))
                loc, _, fi, _ = tree.find_nearest(q_proj)
                tri = tris[fi]
                bary = np.maximum(poly_3d_calc([positions[k] for k in tri], loc), 0.0)
                w_row = (bary @ BW[list(tri)]) * col_masks[pdom]
                s = float(w_row.sum())
                if s > 1e-6:
                    W[i] = w_row / s
                else:
                    W[i, hips_col] = 1.0
                v_domains.append(pdom)
            continue

        # Lower-leg / sock / boot domain (strictly separated L vs R, never floods across midline!)
        if skirt_surface is None and (i not in skirt_verts) and (q.z < uleg_z - hem_drop_below_uleg):
            dom = "leg_L" if is_left else "leg_R"
            tris, tree = dom_bvh[dom]
            loc, _, fi, _ = tree.find_nearest(q)
            tri = tris[fi]
            bary = poly_3d_calc([positions[k] for k in tri], loc)
            w_row = max(float(bary[0]), 0.0) * BW[tri[0]] + max(float(bary[1]), 0.0) * BW[tri[1]] + max(float(bary[2]), 0.0) * BW[tri[2]]
            w_row = np.where(col_masks[dom], w_row, 0.0)
            s = float(w_row.sum())
            if s > 1e-6:
                W[i] = w_row / s
            else:
                fb = hnames.get("leftLowerLeg" if is_left else "rightLowerLeg", hips_bone)
                W[i, names.index(fb) if fb in names else hips_col] = 1.0
            v_domains.append(dom)
            continue

        # Torso / bodice domain
        tris, tree = dom_bvh["torso"]
        loc, _, fi, _ = tree.find_nearest(q)
        tri = tris[fi]
        bary = poly_3d_calc([positions[k] for k in tri], loc)
        w_row = max(float(bary[0]), 0.0) * BW[tri[0]] + max(float(bary[1]), 0.0) * BW[tri[1]] + max(float(bary[2]), 0.0) * BW[tri[2]]
        w_row = np.where(col_masks["torso"], w_row, 0.0)
        s = float(w_row.sum())
        if s > 1e-6:
            W[i] = w_row / s
        else:
            W[i, hips_col] = 1.0
        v_domains.append("torso")

    # Anti-shrug shoulder/pauldron weight correction (general for all T-pose rigged jackets & pauldrons!):
    # 1. Never let Neck/Head bleed onto jacket shoulders outboard of |x| > 0.055m.
    # 2. On upper shoulder caps & pauldrons (above arm_z + 0.006m, medial to sh_x + 0.130m), cap UpperArm weight
    #    and shift excess to Shoulder (clavicle) + UpperChest so dropping arms 55-70 deg NEVER shrugs pauldrons up!
    col_of = {bn: idx for idx, bn in enumerate(names)}
    uc_col = col_of.get(hnames.get("upperChest", ""), col_of.get(chest_bone, -1))
    nk_col = col_of.get(hnames.get("neck", ""), -1)
    hd_col = col_of.get(hnames.get("head", ""), -1)
    l_sh_col = col_of.get(hnames.get("leftShoulder", ""), -1)
    r_sh_col = col_of.get(hnames.get("rightShoulder", ""), -1)
    l_ua_col = col_of.get(hnames.get("leftUpperArm", ""), -1)
    r_ua_col = col_of.get(hnames.get("rightUpperArm", ""), -1)
    l_la_col = col_of.get(hnames.get("leftLowerArm", ""), -1)
    r_la_col = col_of.get(hnames.get("rightLowerArm", ""), -1)
    l_ul_col = col_of.get(hnames.get("leftUpperLeg", ""), -1)
    r_ul_col = col_of.get(hnames.get("rightUpperLeg", ""), -1)
    l_ll_col = col_of.get(hnames.get("leftLowerLeg", ""), -1)
    r_ll_col = col_of.get(hnames.get("rightLowerLeg", ""), -1)

    if uc_col >= 0:
        ax_all = np.abs(P[:, 0] - cx)
        sh_out = (P[:, 2] > hood_min_z) if strip_collar_neck_weight else (ax_all > 0.45 * sh_half_w)
        for c_rm in (nk_col, hd_col):
            if c_rm >= 0:
                mv = np.where(sh_out, W[:, c_rm], 0.0)
                W[:, uc_col] += mv
                W[:, c_rm] -= mv
        if isolate_back_hood:
            hood_mask = (P[:, 1] > arm_y + hood_y_offset) & (ax_all < sh_x + hood_x_margin) & (P[:, 2] > hood_min_z)
            if hood_mask.any():
                for c_rm in (nk_col, hd_col, l_sh_col, r_sh_col, l_ua_col, r_ua_col, l_la_col, r_la_col):
                    if c_rm >= 0:
                        mv = np.where(hood_mask, W[:, c_rm], 0.0)
                        W[:, uc_col] += mv
                        W[:, c_rm] -= mv

    # Fast vectorized topological smoothing (bridging glTF UV-seam splits via 0.2mm positional weld so
    # armpit/shoulder/chest UV seams NEVER tear apart under extreme arm-raise or dance poses!)
    if len(E) > 0:
        allowed_pairs = [{"torso", "arm_L"}, {"torso", "arm_R"}, {"torso", "skirt"},
                         {"inner_pelvis", "leg_L"}, {"inner_pelvis", "leg_R"},
                         {"torso", "pelvis_leg_L"}, {"torso", "pelvis_leg_R"},
                         {"pelvis_leg_L", "leg_L"}, {"pelvis_leg_R", "leg_R"}]
        if smooth_torso_leg_seam:
            allowed_pairs.extend([{"torso", "leg_L"}, {"torso", "leg_R"}])
        pelvis_mid_z = uleg_z - 0.14 * thigh_len
        same_ok = np.array([
            (v_domains[int(a)] == v_domains[int(b)])
            or ({v_domains[int(a)], v_domains[int(b)]} in allowed_pairs)
            or ({v_domains[int(a)], v_domains[int(b)]} == {"pelvis_leg_L", "pelvis_leg_R"}
                and min(P[int(a), 2], P[int(b), 2]) >= pelvis_mid_z)
            for a, b in E
        ], dtype=bool)
        Es = E[same_ok]
        # Build positional weld groups (0.2mm) so coincident UV-seam vertices always share identical weights!
        w_keys = {}
        for i in range(N):
            k = (int(round(P[i, 0] * 5000.0)), int(round(P[i, 1] * 5000.0)), int(round(P[i, 2] * 5000.0)))
            if skirt_surface is not None:
                k = (*k, bool(skirt_surface["anatomical"][i]))
            w_keys.setdefault(k, []).append(i)
        seam_groups = [idxs for idxs in w_keys.values() if len(idxs) > 1]

        def _unify_uv_seams(W_arr):
            for idxs in seam_groups:
                mean_w = W_arr[idxs].mean(axis=0)
                W_arr[idxs] = mean_w

        if len(Es) > 0:
            deg = np.zeros(N, dtype=np.float32)
            np.add.at(deg, Es[:, 0], 1.0)
            np.add.at(deg, Es[:, 1], 1.0)
            for _ in range(max(smooth_iters, 0)):
                _unify_uv_seams(W)
                acc = np.zeros_like(W)
                np.add.at(acc, Es[:, 0], W[Es[:, 1]])
                np.add.at(acc, Es[:, 1], W[Es[:, 0]])
                avg = acc / np.maximum(deg, 1.0)[:, None]
                W = np.where(deg[:, None] > 0, 0.55 * W + 0.45 * avg, W)
            _unify_uv_seams(W)

    # Post-smoothing Anti-Shrug Shoulder-Cap / Pauldron Cap — STRICTLY MEDIAL (ax < sh_x + anti_shrug_outboard)
    # so inner collar-side shoulder never shrugs up into neck, while outer sleeve/pauldron STILL drops sleekly
    # with UpperArm instead of sticking out wide like football shoulder pads!
    # For soft oversized drop-shoulder hoodies, narrow outboard & gentle strength let soft fleece drape naturally!
    if uc_col >= 0 and anti_shrug_strength > 1e-4 and anti_shrug_outboard > 1e-4:
        ax_all = np.abs(P[:, 0] - cx)
        for is_l_side, ua_c, sh_c in ((True, l_ua_col, l_sh_col), (False, r_ua_col, r_sh_col)):
            if ua_c < 0:
                continue
            side_m = ((P[:, 0] - cx) * left_sign > 0.0) if is_l_side else ((P[:, 0] - cx) * left_sign < 0.0)
            cap_zone = side_m & (P[:, 2] > arm_z + 0.010) & (ax_all < sh_x + anti_shrug_outboard)
            if not cap_zone.any():
                continue
            h_t = np.clip((P[cap_zone, 2] - (arm_z + 0.010)) / 0.040, 0.0, 1.0)
            m_t = np.clip((sh_x + anti_shrug_outboard - ax_all[cap_zone]) / anti_shrug_fade, 0.0, 1.0)
            cap_s = h_t * m_t
            max_ua = 1.0 - anti_shrug_strength * cap_s
            cur_ua = W[cap_zone, ua_c]
            excess = np.maximum(cur_ua - max_ua, 0.0)
            if excess.any():
                W[cap_zone, ua_c] -= excess
                if sh_c >= 0:
                    W[cap_zone, sh_c] += excess * 0.65
                    W[cap_zone, uc_col] += excess * 0.35
                else:
                    W[cap_zone, uc_col] += excess

    # Post-smoothing Back-Hood Isolation: keep draped hood cleanly anchored to UpperChest (zero Head/Neck/Arm stretch!)
    if uc_col >= 0 and isolate_back_hood:
        ax_all = np.abs(P[:, 0] - cx)
        # Smooth ramp from 0 at hood base seam to 1 on core draped hood body so seam stays crease-free
        y_t = np.clip((P[:, 1] - (arm_y + hood_y_offset - 0.004)) / 0.022, 0.0, 1.0)
        x_t = np.clip(((sh_x + hood_x_margin + 0.005) - ax_all) / 0.024, 0.0, 1.0)
        z_t = np.clip((P[:, 2] - (hood_min_z - 0.010)) / 0.025, 0.0, 1.0)
        hood_s = y_t * x_t * z_t
        hm = hood_s > 1e-3
        if hm.any():
            for c_rm in (nk_col, hd_col, l_sh_col, r_sh_col, l_ua_col, r_ua_col, l_la_col, r_la_col):
                if c_rm >= 0:
                    mv = W[hm, c_rm] * hood_s[hm]
                    W[hm, uc_col] += mv
                    W[hm, c_rm] -= mv
        if strip_collar_neck_weight:
            # Also prevent Head/Neck from dragging the front/side hoodie collar rim when nodding/turning head
            cm = P[:, 2] > hood_min_z
            for c_rm in (nk_col, hd_col):
                if c_rm >= 0:
                    mv = W[cm, c_rm]
                    W[cm, uc_col] += mv
                    W[cm, c_rm] -= mv

    # Volume-preserving anatomical hinge refinement for Elbows & Knees (stops LBS 90-deg pancake flattening!):
    # Keeps a crisp tight S-curve centered EXACTLY on LowerArm.head and LowerLeg.head instead of a wide 8cm 50/50 mush,
    # with tighter outer-cap preservation on the back of elbow & front kneecap/greave.
    l_el = landmark(armature, hnames, "leftLowerArm") if "leftLowerArm" in hnames else None
    r_el = landmark(armature, hnames, "rightLowerArm") if "rightLowerArm" in hnames else None
    for side_s, el_pt, ua_c, la_c in ((left_sign, l_el, l_ua_col, l_la_col), (-left_sign, r_el, r_ua_col, r_la_col)):
        if el_pt is None or ua_c < 0 or la_c < 0:
            continue
        s_along = (P[:, 0] - float(el_pt.x)) * side_s
        limb_tot = W[:, ua_c] + W[:, la_c]
        el_zone = (np.abs(s_along) < 0.068) & (np.abs(P[:, 2] - arm_z) < 0.115) & (limb_tot > 0.72)
        if el_zone.any():
            # Outer elbow point (+Y back) gets tighter ±1.5cm transition to preserve volume; inner crease (-Y front) ±2.3cm
            is_outer = P[el_zone, 1] > float(el_pt.y)
            hw = np.where(is_outer, 0.015, 0.023)
            t = np.clip((s_along[el_zone] + hw) / (2.0 * hw), 0.0, 1.0)
            w_lo = t * t * (3.0 - 2.0 * t)
            lt = limb_tot[el_zone]
            W[el_zone, la_c] = lt * w_lo
            W[el_zone, ua_c] = lt * (1.0 - w_lo)

    is_skirt_arr = np.array([d == "skirt" for d in v_domains], dtype=bool)
    for is_l_side, kn_pt, ul_c, ll_c in ((True, l_kn, l_ul_col, l_ll_col), (False, r_kn, r_ul_col, r_ll_col)):
        if kn_pt is None or ul_c < 0 or ll_c < 0:
            continue
        side_m = ((P[:, 0] - cx) * left_sign > 0.0) if is_l_side else ((P[:, 0] - cx) * left_sign < 0.0)
        dz = P[:, 2] - float(kn_pt.z)
        leg_tot = W[:, ul_c] + W[:, ll_c]
        kn_zone = side_m & (~is_skirt_arr) & (np.abs(dz) < 0.078) & (leg_tot > 0.72)
        if kn_zone.any():
            # Outer front kneecap/greave (-Y front) gets tight ±1.6cm transition shifted +6mm up so sculpted kneecap stays plump!
            is_front = P[kn_zone, 1] < float(kn_pt.y)
            hw = np.where(is_front, 0.016, 0.025)
            dz_eff = dz[kn_zone] - np.where(is_front, 0.006, 0.0)
            t = np.clip((hw - dz_eff) / (2.0 * hw), 0.0, 1.0)
            w_lo = t * t * (3.0 - 2.0 * t)
            lt = leg_tot[kn_zone]
            W[kn_zone, ll_c] = lt * w_lo
            W[kn_zone, ul_c] = lt * (1.0 - w_lo)

    # Single light smoothing pass (0.15 blend) + final UV-seam weight unification so ZERO UV seam can ever tear!
    if len(E) > 0 and len(Es) > 0:
        acc = np.zeros_like(W)
        np.add.at(acc, Es[:, 0], W[Es[:, 1]])
        np.add.at(acc, Es[:, 1], W[Es[:, 0]])
        avg = acc / np.maximum(deg, 1.0)[:, None]
        W = np.where(deg[:, None] > 0, 0.85 * W + 0.15 * avg, W)
        _unify_uv_seams(W)

    # Strict Soft-Top-4 normalization
    if n_groups > 4:
        part = np.partition(W, -5, axis=1)
        fifth = part[:, -5][:, None]
        W = np.maximum(W - fifth, 0.0)
    W[W < 0.004] = 0.0
    tot = W.sum(axis=1, keepdims=True)
    zero_rows = tot[:, 0] <= 1e-8
    if zero_rows.any():
        W[zero_rows, hips_col] = 1.0
        tot = W.sum(axis=1, keepdims=True)
    W /= tot

    # Fast per-group write into Blender vertex groups
    obj.vertex_groups.clear()
    used_groups = 0
    for j, bname in enumerate(names):
        col = W[:, j]
        nz = np.nonzero(col)[0]
        if len(nz) == 0:
            continue
        used_groups += 1
        vg = obj.vertex_groups.new(name=bname)
        for vi in nz:
            vg.add([int(vi)], float(col[vi]), "REPLACE")

    _bind_armature(obj, armature)
    return {
        "domain": domain,
        "groups": used_groups,
        "vertices": N,
        "skirt_tube_verts": len(skirt_verts),
    }


def _bind_armature(obj, armature):
    obj.parent = armature
    obj.parent_type = "OBJECT"
    obj.matrix_parent_inverse = armature.matrix_world.inverted()
    for modifier in list(obj.modifiers):
        if modifier.type == "ARMATURE":
            obj.modifiers.remove(modifier)
    modifier = obj.modifiers.new("Stage 2 armature deformation", "ARMATURE")
    modifier.object = armature
    modifier.use_deform_preserve_volume = True


def mirror_clean_face(obj, side: str = "+Y", max_half_thick: float = 0.010) -> dict:
    """For thin symmetric single-view props (e.g. fairy wings) whose unseen back-side has
    hallucinated bumps, keep ONLY the pristine photographed face, taper it smoothly into a
    sleek lenticular shell, and mirror across its seam plane while preserving 100% of UVs."""
    from mathutils.kdtree import KDTree

    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.normal_update()
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    sign = 1.0 if side.strip().upper().startswith("+") else -1.0
    if len(bm.verts) < 20:
        bm.free()
        return {"mirrored": False}

    # Build BVH of the full raw mesh to test true orthographic visibility from `sign * Y`!
    # Any hidden bump/peg on the opposite (-sign * Y) side is 100% occluded by the smooth wing blade!
    raw_verts = [v.co.copy() for v in bm.verts]
    raw_tris = []
    for f in bm.faces:
        vs = [v.index for v in f.verts]
        for k in range(1, len(vs) - 1):
            raw_tris.append((vs[0], vs[k], vs[k + 1]))
    raw_bvh = BVHTree.FromPolygons(raw_verts, raw_tris, all_triangles=True)
    ray_dir = Vector((0.0, sign, 0.0))

    keep_faces = []
    drop_faces = []
    for f in bm.faces:
        ny = float(f.normal.y) * sign
        if ny <= 0.12:
            drop_faces.append(f)
            continue
        c = f.calc_center_median()
        hit = raw_bvh.ray_cast(c + ray_dir * 0.0015, ray_dir, 1.0)
        if hit[0] is None:
            keep_faces.append(f)
        else:
            drop_faces.append(f)
    if len(keep_faces) < 50 or not drop_faces:
        bm.free()
        return {"mirrored": False, "kept": len(keep_faces), "dropped": len(drop_faces)}
    bmesh.ops.delete(bm, geom=drop_faces, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Keep only the main wing shell(s) (>= 500 faces), dropping any tiny stray seam chips
    seen = set()
    stray = []
    for f0 in bm.faces:
        if f0 in seen:
            continue
        comp, stk = [], [f0]
        seen.add(f0)
        while stk:
            cf = stk.pop()
            comp.append(cf)
            for v in cf.verts:
                for lf in v.link_faces:
                    if lf not in seen:
                        seen.add(lf)
                        stk.append(lf)
        if len(comp) < 300:
            stray.extend(comp)
    if stray:
        bmesh.ops.delete(bm, geom=stray, context="FACES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

    # Build 2D (X, Z) KDTree of open silhouette rim vertices for smooth lenticular edge taper
    rim_verts = [v for v in bm.verts if any(len(e.link_faces) == 1 for e in v.link_edges)]
    y_plane = float(np.median([v.co.y for v in rim_verts])) if rim_verts else float(np.median([v.co.y for v in bm.verts]))
    kd = KDTree(max(len(rim_verts), 1))
    for i, v in enumerate(rim_verts):
        kd.insert(Vector((v.co.x, 0.0, v.co.z)), i)
    kd.balance()
    rim_set = set(rim_verts)

    y_vals_kept = [v.co.y for v in bm.verts]
    y_lo = float(np.percentile(y_vals_kept, 10)) if sign > 0 else float(np.percentile(y_vals_kept, 90))
    for v in bm.verts:
        if v in rim_set or not rim_verts:
            v.co.y = y_plane
            continue
        _co, _idx, d_rim = kd.find(Vector((v.co.x, 0.0, v.co.z)))
        taper = math.sqrt(min(1.0, d_rim / 0.026))
        relief = max(0.0, min(0.015, (v.co.y - y_lo) * sign))
        half_t = max_half_thick * taper + 0.16 * relief * taper
        v.co.y = y_plane + sign * half_t

    orig_geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    dup = bmesh.ops.duplicate(bm, geom=orig_geom)
    dup_verts = [g for g in dup["geom"] if isinstance(g, bmesh.types.BMVert)]
    dup_faces = [g for g in dup["geom"] if isinstance(g, bmesh.types.BMFace)]
    for v in dup_verts:
        v.co.y = 2.0 * y_plane - v.co.y
    bmesh.ops.reverse_faces(bm, faces=dup_faces)
    bm.to_mesh(me)
    bm.free()
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    return {
        "mirrored": True,
        "side": side,
        "kept_orig_faces": len(keep_faces),
        "dropped_back_faces": len(drop_faces),
        "stray_faces_dropped": len(stray),
        "total_faces": len(me.polygons),
    }


def create_solid_material(name: str, rgba, roughness=0.45, metallic=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = tuple(rgba)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    bsdf.inputs["Metallic"].default_value = float(metallic)
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat["stage2_standard_pbr"] = True
    return mat


def build_standup_collar(armature, names, body_obj, face_obj, cfg: dict):
    """Build a crisp, solid double-walled techwear stand-up collar around VRoid's neck
    with optional metallic snap studs, cleanly weighted to UpperChest -> Neck."""
    neck_p = landmark(armature, names, "neck")
    sh_z = 0.5 * (landmark(armature, names, "leftUpperArm").z + landmark(armature, names, "rightUpperArm").z)
    F = world_coords_np(face_obj) if face_obj is not None else np.zeros((0, 3))
    chin_z = float(F[:, 2].min()) if len(F) >= 20 else float(neck_p.z + 0.065)

    B = world_coords_np(body_obj)
    # Sample strictly the narrow neck cylinder (above neck_p.z, never shoulders!)
    bn = B[(B[:, 2] > neck_p.z + 0.004) & (B[:, 2] < chin_z - 0.004) & (np.abs(B[:, 0]) < 0.052)]
    if len(bn) >= 12:
        cx = float(np.median(bn[:, 0]))
        cy = float(np.median(bn[:, 1]))
        r_neck = float(np.percentile(np.hypot(bn[:, 0] - cx, bn[:, 1] - cy), 80))
    else:
        cx, cy, r_neck = float(neck_p.x), float(neck_p.y), 0.036
    r_neck = min(max(r_neck, 0.030), 0.042)

    z_bot = float(cfg.get("z_bot_m", sh_z + 0.012))
    z_top = float(cfg.get("z_top_m", chin_z - float(cfg.get("chin_clearance_m", 0.008))))
    if z_top <= z_bot + 0.018:
        z_top = z_bot + 0.028
    r_in_top = float(cfg.get("r_in_top_m", r_neck + float(cfg.get("neck_clearance_m", 0.006))))
    r_in_bot = r_in_top + float(cfg.get("base_flare_m", 0.008))
    thick = float(cfg.get("thickness_m", 0.0032))
    n_seg = 40
    n_ring = 8
    front_gap_rad = math.radians(float(cfg.get("front_split_deg", 7.0)))

    col_rgba = cfg.get("color_rgba", [0.022, 0.024, 0.028, 1.0])
    mat_collar = bpy.data.materials.new("Standup_Collar_Cloth")
    mat_collar.use_nodes = True
    mat_collar.use_backface_culling = True
    bsdf = next(n for n in mat_collar.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = tuple(float(c) for c in col_rgba)
    bsdf.inputs["Roughness"].default_value = float(cfg.get("roughness", 0.72))
    bsdf.inputs["Metallic"].default_value = float(cfg.get("metallic", 0.05))

    bm = bmesh.new()
    angles = np.linspace(-math.pi / 2.0 + front_gap_rad, 3.0 * math.pi / 2.0 - front_gap_rad, n_seg)
    ts = np.linspace(0.0, 1.0, n_ring)
    outer_grid = []
    inner_grid = []
    for t in ts:
        z = z_bot + (z_top - z_bot) * t
        flare = (1.0 - t) ** 1.7
        rin = r_in_top + (r_in_bot - r_in_top) * flare
        rout = rin + thick
        orow, irow = [], []
        for ang in angles:
            frontness = max(0.0, -math.sin(ang))
            z_mod = z - 0.004 * frontness * (1.0 - t) + 0.004 * (1.0 - frontness) * t
            rx_in, ry_in = rin * 1.02, rin * 1.06
            rx_out, ry_out = rout * 1.02, rout * 1.06
            orow.append(bm.verts.new((cx + rx_out * math.cos(ang), cy + ry_out * math.sin(ang), z_mod)))
            irow.append(bm.verts.new((cx + rx_in * math.cos(ang), cy + ry_in * math.sin(ang), z_mod)))
        outer_grid.append(orow)
        inner_grid.append(irow)

    for r in range(n_ring - 1):
        for s in range(n_seg - 1):
            bm.faces.new((outer_grid[r][s], outer_grid[r][s + 1], outer_grid[r + 1][s + 1], outer_grid[r + 1][s]))
            bm.faces.new((inner_grid[r][s], inner_grid[r + 1][s], inner_grid[r + 1][s + 1], inner_grid[r][s + 1]))
    for s in range(n_seg - 1):
        bm.faces.new((outer_grid[-1][s], outer_grid[-1][s + 1], inner_grid[-1][s + 1], inner_grid[-1][s]))
        bm.faces.new((inner_grid[0][s], inner_grid[0][s + 1], outer_grid[0][s + 1], outer_grid[0][s]))
    for r in range(n_ring - 1):
        bm.faces.new((inner_grid[r][0], outer_grid[r][0], outer_grid[r + 1][0], inner_grid[r + 1][0]))
        bm.faces.new((outer_grid[r][-1], inner_grid[r][-1], inner_grid[r + 1][-1], outer_grid[r + 1][-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Standup_Collar")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(mat_collar)

    if cfg.get("snap_studs", True):
        mat_stud = bpy.data.materials.new("Standup_Collar_Studs")
        mat_stud.use_nodes = True
        mat_stud.use_backface_culling = True
        sbsdf = next(n for n in mat_stud.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        sbsdf.inputs["Base Color"].default_value = (0.78, 0.80, 0.84, 1.0)
        sbsdf.inputs["Metallic"].default_value = 0.88
        sbsdf.inputs["Roughness"].default_value = 0.22
        me.materials.append(mat_stud)
        bm_s = bmesh.new()
        bm_s.from_mesh(me)
        stud_r = 0.0025
        stud_angles = [-math.pi / 2.0 - 0.24, -math.pi / 2.0 - 0.44]
        stud_ts = [0.60, 0.80]
        for sa in stud_angles:
            for st in stud_ts:
                z = z_bot + (z_top - z_bot) * st
                flare = (1.0 - st) ** 1.7
                rout = r_in_top + (r_in_bot - r_in_top) * flare + thick
                sx = cx + (rout * 1.02 + 0.0008) * math.cos(sa)
                sy = cy + (rout * 1.06 + 0.0008) * math.sin(sa)
                ret = bmesh.ops.create_uvsphere(bm_s, u_segments=10, v_segments=6, radius=stud_r)
                for v in ret["verts"]:
                    v.co += Vector((sx, sy, z))
                for v in ret["verts"]:
                    for f in v.link_faces:
                        f.material_index = 1
                        f.smooth = True
        bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
        bm_s.to_mesh(me)
        bm_s.free()
    me.update()

    obj = bpy.data.objects.new("Standup_Collar", me)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = armature
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = armature

    nk_name = names.get("neck", "J_Bip_C_Neck")
    uc_name = names.get("upperChest", names.get("chest", "J_Bip_C_UpperChest"))
    vg_nk = obj.vertex_groups.new(name=nk_name)
    vg_uc = obj.vertex_groups.new(name=uc_name)
    for v in me.vertices:
        t = max(0.0, min(1.0, (v.co.z - z_bot) / max(z_top - z_bot, 1e-4)))
        w_nk = 0.15 + 0.80 * t
        w_uc = 1.0 - w_nk
        vg_nk.add([v.index], w_nk, "REPLACE")
        vg_uc.add([v.index], w_uc, "REPLACE")

    log(f"standup collar built: Z=[{z_bot:.4f}, {z_top:.4f}] (chin={chin_z:.4f}), r_in_top={r_in_top:.4f}, studs={cfg.get('snap_studs', True)}")
    return [obj]


def build_procedural_bunny_tail(armature, names, outfit_objects, cfg: dict):
    """Build a fluffy round plush bunny tail attached to the rear skirt/hips."""
    hips = landmark(armature, names, "hips")
    radius = float(cfg.get("radius_m", 0.056))
    color = cfg.get("color_rgba", [0.95, 0.96, 0.98, 1.0])
    roughness = float(cfg.get("roughness", 0.88))
    mat = create_solid_material("Stage2_BunnyTail_Mat", color, roughness=roughness, metallic=0.0)

    rear_y = hips.y + 0.135
    tail_z = hips.z - 0.03
    if outfit_objects:
        pts = np.vstack([world_coords_np(o) for o in outfit_objects])
        mask = (np.abs(pts[:, 0] - hips.x) < 0.06) & (np.abs(pts[:, 2] - tail_z) < 0.05) & (pts[:, 1] > hips.y)
        if mask.any():
            rear_y = float(pts[mask, 1].max()) + radius * 0.45
    offset = cfg.get("offset", [0.0, 0.0, 0.0])
    center = Vector((hips.x + offset[0], rear_y + offset[1], tail_z + offset[2]))

    bm = bmesh.new()
    ret = bmesh.ops.create_icosphere(bm, subdivisions=3, radius=radius)
    for v in ret["verts"]:
        n = v.co.normalized()
        bump = 1.0 + 0.07 * math.sin(n.x * 9.0) * math.cos(n.y * 9.0) * math.sin(n.z * 9.0)
        v.co = center + v.co * bump
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("tail__ProceduralBunnyTail")
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("tail__ProceduralBunnyTail", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return [obj]


def detect_embedded_rear_tail(outfit_objects, hips: Vector) -> dict | None:
    """Detect whether outfit_body already contains a sculpted rear bunny tail bulge on the back skirt."""
    if not outfit_objects:
        return None
    pts = np.vstack([world_coords_np(o) for o in outfit_objects])
    # Measure rear skirt center strip vs slightly off-center rear skirt to locate protruding tail sphere
    z_band = (pts[:, 2] > hips.z - 0.16) & (pts[:, 2] < hips.z + 0.06) & (pts[:, 1] > hips.y + 0.04)
    center_strip = z_band & (np.abs(pts[:, 0] - hips.x) < 0.055)
    flank_strip = z_band & (np.abs(pts[:, 0] - hips.x) >= 0.075) & (np.abs(pts[:, 0] - hips.x) < 0.15)
    if center_strip.sum() < 30 or flank_strip.sum() < 30:
        return None
    flank_y90 = float(np.percentile(pts[flank_strip, 1], 90))
    bulge = center_strip & (pts[:, 1] > flank_y90 + 0.015)
    if bulge.sum() < 25:
        return None
    bp = pts[bulge]
    tip_y = float(bp[:, 1].max())
    root_y = float(flank_y90)
    if tip_y - root_y < 0.028:
        return None
    cz = float(np.median(bp[:, 2]))
    cx_t = float(np.median(bp[:, 0]))
    return {
        "center": [cx_t, 0.5 * (root_y + tip_y), cz],
        "root_y": root_y,
        "tip_y": tip_y,
        "radius": max(0.055, 0.5 * (tip_y - root_y) + 0.025),
    }


def detect_front_bow_ribbons(outfit_objects, chest: Vector, hips: Vector, neck: Vector | None = None) -> dict | None:
    """Detect a long, vertically contiguous front collar bow & hanging ribbon tails on outfit_body.

    Strictly stays ABOVE the waistline (never grabs or tears a separate waist bow!) and requires
    contiguous protruding Z-slices so compact sculpted bows on watertight meshes stay cleanly rigid.
    """
    if not outfit_objects:
        return None
    pts = np.vstack([world_coords_np(o) for o in outfit_objects])
    z_top_lim = (neck.z + 0.025) if neck is not None else (chest.z + 0.14)
    # Never scan down into the waist bow band! Stay strictly in the upper-chest/collar zone.
    z_bot_lim = hips.z + max(0.09, (chest.z - hips.z) * 0.55)
    if z_top_lim - z_bot_lim < 0.14:
        return None

    z_edges = np.linspace(z_bot_lim, z_top_lim, 11)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    flank_y_profile = []
    slice_bulges: list[np.ndarray | None] = []
    for k in range(len(z_centers)):
        z0, z1 = float(z_edges[k]), float(z_edges[k + 1])
        sl = pts[(pts[:, 2] >= z0) & (pts[:, 2] < z1) & (pts[:, 1] < chest.y)]
        if len(sl) < 20:
            flank_y_profile.append(None)
            slice_bulges.append(None)
            continue
        c = sl[np.abs(sl[:, 0] - chest.x) < 0.080]
        f = sl[(np.abs(sl[:, 0] - chest.x) >= 0.080) & (np.abs(sl[:, 0] - chest.x) < 0.145)]
        if len(c) < 8 or len(f) < 8:
            flank_y_profile.append(None)
            slice_bulges.append(None)
            continue
        fy = float(np.percentile(f[:, 1], 15))
        flank_y_profile.append((float(z_centers[k]), fy))
        b = c[c[:, 1] < fy - 0.015]
        slice_bulges.append(b if len(b) >= 10 else None)

    valid_prof = [p for p in flank_y_profile if p is not None]
    if len(valid_prof) < 5:
        return None

    # Find the longest vertically CONTIGUOUS run of protruding ribbon slices (from top downward).
    # Prevents bridging a collar bow and a separate lower bow across flat bodice!
    best_run: list[np.ndarray] = []
    cur_run: list[np.ndarray] = []
    for sb_arr in reversed(slice_bulges):
        if sb_arr is not None:
            cur_run.append(sb_arr)
            if len(cur_run) > len(best_run):
                best_run = list(cur_run)
        else:
            cur_run = []
    if len(best_run) < 5:
        return None

    bp = np.vstack(best_run)
    if len(bp) < 140:
        return None
    z_hi = float(np.percentile(bp[:, 2], 97))
    z_lo = float(np.percentile(bp[:, 2], 3))
    if z_hi - z_lo < 0.14:
        return None
    x_span = float(np.percentile(bp[:, 0], 95) - np.percentile(bp[:, 0], 5))
    return {
        "z_top": z_hi,
        "z_bot": z_lo,
        "x_min": float(np.percentile(bp[:, 0], 2)),
        "x_max": float(np.percentile(bp[:, 0], 98)),
        "x_span": x_span,
        "flank_profile": valid_prof,
        "points": bp,
        "vertex_count": int(len(bp)),
    }


def split_hairclip_physics_part(module_objects: dict, armature, names: dict, spec: dict) -> dict:
    """Split a side hairclip ornament (e.g. black-gold bunny-crown badge + dangling golden bead charm)
    out of hair_ears into a standalone Hairclip_Physics mesh object so it can animate via dedicated
    SEC_Hairclip SpringBones without ever stretching adjacent white hair."""
    physics = spec.get("physics_spec", {})
    cfg = physics.get("hairclip") or {}
    if not cfg.get("enabled", False):
        return {"split": False}
    src_mod = str(cfg.get("module") or "hair_ears")
    src_objs = module_objects.get(src_mod, [])
    if not src_objs:
        return {"split": False, "reason": "no_source_module"}

    obj = src_objs[0]
    me = obj.data
    if not me.materials or not me.uv_layers.active:
        return {"split": False, "reason": "no_mat_or_uv"}

    base_img, _ = _find_material_images(me.materials[0])
    if base_img is None:
        return {"split": False, "reason": "no_base_image"}

    w, h = base_img.size[0], base_img.size[1]
    px = np.array(base_img.pixels[:], dtype=np.float32).reshape(h, w, 4)

    head = landmark(armature, names, "head")
    l_sh = landmark(armature, names, "leftUpperArm")
    r_sh = landmark(armature, names, "rightUpperArm")
    cx = 0.5 * (l_sh.x + r_sh.x)
    left_sign = 1.0 if l_sh.x >= cx else -1.0
    side = str(cfg.get("side", "left")).lower()
    side_sign = left_sign if side == "left" else -left_sign

    x_lo, x_hi = [float(v) for v in cfg.get("x_range_m", [0.060, 0.162])]
    y_lo, y_hi = [float(v) for v in cfg.get("y_range_m", [-0.075, 0.032])]
    z_lo_off, z_hi_off = [float(v) for v in cfg.get("z_offset_from_head_m", [0.108, 0.215])]
    z_lo, z_hi = float(head.z) + z_lo_off, float(head.z) + z_hi_off
    max_dark_lum = float(cfg.get("max_dark_luma", 0.30))
    min_gold_ex = float(cfg.get("min_gold_ex", 0.12))

    hpts = world_coords_np(obj)
    uv_data = me.uv_layers.active.data
    cand = set()
    for pi, p in enumerate(me.polygons):
        c = hpts[list(p.vertices)].mean(axis=0)
        sx = (float(c[0]) - float(head.x)) * side_sign
        if not (x_lo <= sx <= x_hi and y_lo <= float(c[1]) <= y_hi and z_lo <= float(c[2]) <= z_hi):
            continue
        us = [uv_data[li].uv[0] % 1.0 for li in p.loop_indices]
        vs = [uv_data[li].uv[1] % 1.0 for li in p.loop_indices]
        u = int(np.clip(np.mean(us) * (w - 1), 0, w - 1))
        v = int(np.clip(np.mean(vs) * (h - 1), 0, h - 1))
        rgb = px[v, u, :3]
        lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        gold_ex = min(float(rgb[0]), float(rgb[1])) - float(rgb[2])
        if lum < max_dark_lum or (gold_ex > min_gold_ex and float(rgb[0]) > 0.34):
            cand.add(pi)

    if len(cand) < 30:
        return {"split": False, "cand_faces": len(cand)}

    # Positional 0.5mm weld adjacency to keep clean ornament components (>= 12 faces)
    wk: dict[tuple[int, int, int], int] = {}
    vc = np.zeros(len(me.vertices), dtype=np.int64)
    for vi in range(len(me.vertices)):
        k = (int(round(hpts[vi, 0] * 2000.0)), int(round(hpts[vi, 1] * 2000.0)), int(round(hpts[vi, 2] * 2000.0)))
        vc[vi] = wk.setdefault(k, len(wk))
    v2f: list[list[int]] = [[] for _ in range(len(wk))]
    for pi, p in enumerate(me.polygons):
        for vi in p.vertices:
            v2f[int(vc[vi])].append(pi)

    seen = set()
    clip_faces = set()
    for f0 in cand:
        if f0 in seen:
            continue
        comp, stk = [], [f0]
        seen.add(f0)
        while stk:
            cf = stk.pop()
            comp.append(cf)
            for vi in me.polygons[cf].vertices:
                for nf in v2f[int(vc[vi])]:
                    if nf in cand and nf not in seen:
                        seen.add(nf)
                        stk.append(nf)
        if len(comp) >= 12:
            clip_faces.update(comp)

    if len(clip_faces) < 30:
        return {"split": False, "clip_faces": len(clip_faces)}

    # Duplicate object cleanly -> keep ONLY clip_faces on Hairclip_Physics, remove clip_faces from hair_ears!
    clip_me = me.copy()
    clip_me.name = "Hairclip_Physics"
    clip_obj = bpy.data.objects.new("Hairclip_Physics", clip_me)
    clip_obj.matrix_world = obj.matrix_world.copy()
    bpy.context.scene.collection.objects.link(clip_obj)

    bm_c = bmesh.new()
    bm_c.from_mesh(clip_me)
    bm_c.faces.ensure_lookup_table()
    drop_c = [bm_c.faces[i] for i in range(len(bm_c.faces)) if i not in clip_faces]
    bmesh.ops.delete(bm_c, geom=drop_c, context="FACES")
    bmesh.ops.delete(bm_c, geom=[v for v in bm_c.verts if not v.link_faces], context="VERTS")
    bm_c.to_mesh(clip_me)
    bm_c.free()
    clip_me.update()
    for p in clip_me.polygons:
        p.use_smooth = True

    bm_h = bmesh.new()
    bm_h.from_mesh(me)
    bm_h.faces.ensure_lookup_table()
    drop_h = [bm_h.faces[i] for i in clip_faces if i < len(bm_h.faces)]
    bmesh.ops.delete(bm_h, geom=drop_h, context="FACES")
    bmesh.ops.delete(bm_h, geom=[v for v in bm_h.verts if not v.link_faces], context="VERTS")
    # Fill tiny pin-attachment seam holes left on white hair behind clip so zero gap ever shows when clip bounces!
    open_edges = [e for e in bm_h.edges if e.is_boundary]
    pin_edges = []
    for e in open_edges:
        ec = 0.5 * (obj.matrix_world @ e.verts[0].co + obj.matrix_world @ e.verts[1].co)
        sx = (float(ec.x) - float(head.x)) * side_sign
        if (x_lo - 0.015) <= sx <= (x_hi + 0.015) and (y_lo - 0.015) <= float(ec.y) <= (y_hi + 0.015) and (z_lo - 0.015) <= float(ec.z) <= (z_hi + 0.015):
            pin_edges.append(e)
    filled_holes = 0
    if pin_edges:
        uv_lay = bm_h.loops.layers.uv.active
        ret_fill = bmesh.ops.holes_fill(bm_h, edges=pin_edges, sides=24)
        new_faces = ret_fill.get("faces", [])
        filled_holes = len(new_faces)
        if uv_lay and new_faces:
            # Copy adjacent white-hair UV onto filled patch loops so patch renders clean white hair!
            for nf in new_faces:
                nf.smooth = True
                for lp in nf.loops:
                    nbr_uvs = [ol[uv_lay].uv.copy() for ol in lp.vert.link_loops if ol.face not in new_faces]
                    if nbr_uvs:
                        lp[uv_lay].uv = nbr_uvs[0]
    bm_h.to_mesh(me)
    bm_h.free()
    me.update()

    # Bind Hairclip_Physics rigidly to Head first (add_scoped_secondary_weights will blend SEC_Hairclip!)
    head_bone = names.get("head", "J_Bip_C_Head")
    clip_obj.vertex_groups.clear()
    vg_hd = clip_obj.vertex_groups.new(name=head_bone)
    vg_hd.add(list(range(len(clip_me.vertices))), 1.0, "REPLACE")
    _bind_armature(clip_obj, armature)
    module_objects["hairclip"] = [clip_obj]
    log(f"split Hairclip_Physics: faces={len(clip_me.polygons)}, verts={len(clip_me.vertices)}, filled_hair_holes={filled_holes}")
    return {
        "split": True,
        "object": clip_obj.name,
        "faces": len(clip_me.polygons),
        "vertices": len(clip_me.vertices),
        "filled_hair_holes": filled_holes,
    }


def make_secondary_chains(armature, names, module_objects, spec, skirt_surfaces, *, build_skirt_chains: bool):
    physics = spec.get("physics_spec", {})
    all_chains = []
    inv = armature.matrix_world.inverted()
    head = landmark(armature, names, "head")
    hips = landmark(armature, names, "hips")
    chest_key = "upperChest" if "upperChest" in names else "chest"
    chest = landmark(armature, names, chest_key)
    skirt_drivers = {}
    left_sign = 1.0 if (landmark(armature, names, "leftUpperArm").x >= 0) else -1.0
    anat = anatomy_metrics(armature, names)
    h_scale = anat["h_scale"]
    torso_len = anat["torso_len"]
    thigh_len = anat["thigh_len"]
    arm_len = anat["arm_len"]
    sh_half_w = anat["sh_half_w"]
    uleg_z = anat["uleg_z"]
    neck_p = landmark(armature, names, "neck") if "neck" in names else None

    bpy.ops.object.select_all(action="DESELECT")
    armature.hide_set(False)
    armature.select_set(True)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        edit = armature.data.edit_bones

        def chain(label, points, parent_key, scope_module, scope_meta=None):
            root_parent_bone = names.get(parent_key) or (parent_key if parent_key in edit else None)
            parent = root_parent_bone
            bones = []
            for index, (start, end) in enumerate(zip(points, points[1:]), 1):
                bone = edit.new(f"SEC_{label}_{index}")
                bone.head = inv @ Vector(start)
                bone.tail = inv @ Vector(end)
                if parent and parent in edit:
                    bone.parent = edit[parent]
                elif bones:
                    bone.parent = edit[bones[-1]]
                bone.use_deform = True
                bones.append(bone.name)
                parent = bone.name
            terminal = edit.new(f"END_{label}")
            terminal.head = inv @ Vector(points[-1])
            dvec = Vector(points[-1]) - Vector(points[-2])
            if dvec.length < 1e-5:
                dvec = Vector((0, 0, 1))
            terminal.tail = inv @ (Vector(points[-1]) + dvec.normalized() * 0.025)
            terminal.parent = edit[bones[-1]]
            terminal.use_deform = False
            all_chains.append({
                "label": label,
                "bones": bones,
                "terminal": terminal.name,
                "points": [list(p) for p in points],
                "parent": parent_key,
                "parent_bone": root_parent_bone or "",
                "scope_module": scope_module,
                "scope_meta": scope_meta or {},
            })

        # 1. Ears (upright bunny/cat ears OR lateral whale-fin/elf/drooping ears)
        ear_cfg = physics.get("ears", {})
        ear_mod_name = str(ear_cfg.get("module") or ("hood_mask" if "hood_mask" in module_objects else ("hair_ears" if "hair_ears" in module_objects else "bunny_ears_clip")))
        hood = module_objects.get(ear_mod_name, [])
        ear_base_z_global = head.z + 0.16
        if ear_cfg.get("enabled", True) and hood:
            hpts = np.vstack([world_coords_np(o) for o in hood])
            if str(ear_cfg.get("orientation", "upright")).lower() == "lateral":
                root_x = float(ear_cfg.get("root_x_m", 0.100 * h_scale))
                z_floor = float(head.z) + float(ear_cfg.get("min_z_offset_m", 0.045)) * h_scale
                z_cap = float(head.z) + float(ear_cfg.get("max_z_offset_m", 0.175)) * h_scale
                n_e_pts = int(ear_cfg.get("joints", 3)) + 1
                for side, sign in (("L", left_sign), ("R", -left_sign)):
                    dx = (hpts[:, 0] - head.x) * sign
                    # Exclude front bangs (y < head.y - 0.04 in Blender) so lateral ear tips track only the actual ear fin!
                    side_mask = (dx > root_x) & (hpts[:, 2] >= z_floor) & (hpts[:, 2] <= z_cap) & (hpts[:, 1] >= head.y - 0.04)
                    ep = hpts[side_mask]
                    if len(ep) < 20:
                        continue
                    dx_ep = (ep[:, 0] - head.x) * sign
                    # Use true outer tip (max - 8mm) rather than 99th percentile which gets diluted inward by dense hair near root_x
                    x_max = float(dx_ep.max()) - 0.008
                    if x_max - root_x < 0.04:
                        continue
                    xs = np.linspace(root_x, x_max, n_e_pts)
                    pts = []
                    for x_abs in xs:
                        band = ep[np.abs(dx_ep - x_abs) < 0.018]
                        if len(band) >= 4:
                            pts.append((float(head.x + sign * x_abs), float(np.median(band[:, 1])), float(np.median(band[:, 2]))))
                        else:
                            # Nearest vertices along X if thin tip has <4 verts in slice
                            order = np.argsort(np.abs(dx_ep - x_abs))[:6]
                            pts.append((float(head.x + sign * x_abs), float(np.median(ep[order, 1])), float(np.median(ep[order, 2]))))
                    chain(
                        f"Ear_{side}",
                        pts,
                        "head",
                        ear_mod_name,
                        {
                            "orientation": "lateral",
                            "side_sign": sign,
                            "root_x": root_x,
                            "z_floor": z_floor,
                            "z_cap": z_cap,
                            "max_blend": float(ear_cfg.get("weight_blend", 0.94)),
                        },
                    )
                    log(f"lateral ear {side}: x=[{root_x:.3f},{x_max:.3f}] joints={n_e_pts-1} n_verts={len(ep)}")
            else:
                lo = Vector(hpts.min(axis=0).tolist())
                hi = Vector(hpts.max(axis=0).tolist())
                hood_h = max(hi.z - lo.z, 0.20)
                ear_base_frac = float(ear_cfg.get("ear_base_frac", 0.56))
                # Measure actual VRoid Face top Z & half-width so Chibi big heads put ear roots right at the real
                # ear-to-crown junction (never buried in forehead, never pushed up into the ear tip, never colliding with ahoge!).
                face_top_z = float(head.z) + 0.19 * h_scale
                skull_half_x = 0.095 * h_scale
                for _o_sk in bpy.context.scene.objects:
                    if _o_sk.type == "MESH" and _o_sk.name.lower() == "face":
                        _sk_pts = world_coords_np(_o_sk)
                        if len(_sk_pts):
                            face_top_z = float(_sk_pts[:, 2].max())
                            skull_half_x = max(0.075, 0.5 * float(_sk_pts[:, 0].max() - _sk_pts[:, 0].min()))
                ear_x_min = float(ear_cfg.get("x_min_m", max(0.052, 0.42 * skull_half_x)))
                ear_base_z = max(lo.z + hood_h * ear_base_frac, face_top_z - 0.012)
                # Auto-guard against ear_base_z falling inside hair crown when NO center ahoge skews center_strip:
                center_strip = hpts[(np.abs(hpts[:, 0] - head.x) < 0.018) & (hpts[:, 2] < face_top_z + 0.055)]
                if len(center_strip) >= 10:
                    crown_valley_z = float(np.percentile(center_strip[:, 2], 92))
                    if crown_valley_z < hi.z - 0.06:
                        ear_base_z = max(ear_base_z, min(crown_valley_z + 0.004, face_top_z + 0.018))
                ear_base_z_global = ear_base_z
                ear_x_min_global = ear_x_min
                ear_tube_r = float(ear_cfg.get("tube_radius_m", max(0.062, 0.45 * skull_half_x)))
                ear_blend_up = float(ear_cfg.get("weight_blend", 0.78))
                for side, sign in (("L", left_sign), ("R", -left_sign)):
                    # Strictly outboard of ear_x_min so central ahoge NEVER bends ear bones inward!
                    mask = (hpts[:, 2] > ear_base_z) & ((hpts[:, 0] - head.x) * sign > ear_x_min)
                    ep = hpts[mask]
                    if len(ep) > 10:
                        # Measure THIS ear's own tip Z (NEVER global hi.z which may be a taller center ahoge!)
                        ear_top_z = float(np.percentile(ep[:, 2], 98))
                        if ear_top_z - ear_base_z < 0.032:
                            ear_top_z = ear_base_z + 0.055
                        zs = np.linspace(ear_base_z, ear_top_z, 4)
                        pts = []
                        for z_s in zs:
                            band = ep[np.abs(ep[:, 2] - z_s) < 0.024]
                            if len(band) >= 4:
                                pts.append((float(np.median(band[:, 0])), float(np.median(band[:, 1])), float(z_s)))
                            else:
                                pts.append((float(np.median(ep[:, 0])), float(np.median(ep[:, 1])), float(z_s)))
                    else:
                        ear_top_z = hi.z - 0.01
                        width = max(hi.x - lo.x, 0.22)
                        y0 = 0.5 * (lo.y + hi.y)
                        pts = [
                            (head.x + sign * width * 0.26, y0, ear_base_z),
                            (head.x + sign * width * 0.30, y0, ear_base_z + (ear_top_z - ear_base_z) * 0.35),
                            (head.x + sign * width * 0.34, y0, ear_base_z + (ear_top_z - ear_base_z) * 0.70),
                            (head.x + sign * width * 0.36, y0, ear_top_z),
                        ]
                    chain(
                        f"Ear_{side}",
                        pts,
                        "head",
                        ear_mod_name,
                        {
                            "orientation": "upright",
                            "side_sign": sign,
                            "ear_base_z": ear_base_z,
                            "ear_top_z": ear_top_z,
                            "x_min": ear_x_min,
                            "tube_radius_m": ear_tube_r,
                            "max_blend": ear_blend_up,
                        },
                    )
                    log(f"upright ear {side}: z=[{ear_base_z:.3f},{ear_top_z:.3f}] x_min={ear_x_min:.3f} tip=({pts[-1][0]:+.3f},{pts[-1][1]:+.3f},{pts[-1][2]:.3f}) n_verts={len(ep)}")

        # 1B. Twin Side Braids / Lateral Ears / Pigtail Loops (lateral clusters on hair_ears or braid_loops)
        braid_cfg = physics.get("braids", {})
        if braid_cfg.get("enabled", False):
            braid_mod_name = str(braid_cfg.get("module") or ("hair_ears" if "hair_ears" in module_objects else "braid_loops"))
            braid_objs = module_objects.get(braid_mod_name, [])
            if braid_objs:
                bpts = np.vstack([world_coords_np(o) for o in braid_objs])
                root_x = float(braid_cfg.get("root_x_m", 0.095 * h_scale))
                z_cap = float(head.z) + float(braid_cfg["max_z_offset_m"]) * h_scale if "max_z_offset_m" in braid_cfg else float(braid_cfg.get("max_z_m", ear_base_z_global - 0.01 * h_scale))
                z_floor = float(head.z) + float(braid_cfg["min_z_offset_m"]) * h_scale if "min_z_offset_m" in braid_cfg else -1e6
                n_b_pts = int(braid_cfg.get("joints", 3)) + 1
                for side, sign in (("L", left_sign), ("R", -left_sign)):
                    dx = (bpts[:, 0] - head.x) * sign
                    side_mask = (dx > root_x) & (bpts[:, 2] < z_cap) & (bpts[:, 2] > z_floor)
                    bp = bpts[side_mask]
                    if len(bp) < 25:
                        continue
                    x_max = float(np.percentile(dx[side_mask], 95))
                    if x_max - root_x < 0.04:
                        continue
                    xs = np.linspace(root_x, x_max, n_b_pts)
                    pts = []
                    for k_i, x_abs in enumerate(xs):
                        band = bp[np.abs((bp[:, 0] - head.x) * sign - x_abs) < 0.035]
                        if len(band) >= 5:
                            z_pct = 55 if "min_z_offset_m" in braid_cfg else (70 if k_i == 0 else (45 if k_i == 1 else 28))
                            z_val = float(np.percentile(band[:, 2], z_pct))
                            pts.append((float(head.x + sign * x_abs), float(np.median(band[:, 1])), z_val))
                        else:
                            pts.append((float(head.x + sign * x_abs), float(np.median(bp[:, 1])), float(np.median(bp[:, 2]))))
                    chain(f"Braid_{side}", pts, "head", braid_mod_name, {"side_sign": sign, "root_x": root_x, "z_cap": z_cap, "z_floor": z_floor})

        # 1B2. Top Ahoge (slender curved or upright strand above headdress/crown, rooted at head!)
        # Topologically isolated from center crown so upright animal ears at |x|>0.07m are NEVER hijacked by SEC_Ahoge!
        ahoge_cfg = physics.get("ahoge", {})
        if ahoge_cfg.get("enabled", False):
            ah_mod_name = str(ahoge_cfg.get("module") or ("hair_ears" if "hair_ears" in module_objects else "hair_wig"))
            ah_objs = module_objects.get(ah_mod_name, [])
            if ah_objs:
                apts = np.vstack([world_coords_np(o) for o in ah_objs])
                # Anchor ahoge strictly ABOVE the actual VRoid skull top + crown hair dome (immune to huge Chibi heads!)
                skull_top_ah = float(head.z) + 0.19 * h_scale
                for _o_sk in bpy.context.scene.objects:
                    if _o_sk.type == "MESH" and _o_sk.name.lower() in ("face", "body"):
                        _sk_pts = world_coords_np(_o_sk)
                        if len(_sk_pts):
                            skull_top_ah = max(skull_top_ah, float(_sk_pts[:, 2].max()))
                a_z_min = max(
                    float(head.z) + float(ahoge_cfg.get("min_z_offset_m", 0.205)) * h_scale,
                    skull_top_ah + 0.015,
                )
                has_upright_ears = any(c["label"].startswith("Ear_") and c["scope_meta"].get("orientation") == "upright" for c in all_chains)
                ear_x_barrier = float(next((c["scope_meta"].get("x_min", 0.062) for c in all_chains if c["label"].startswith("Ear_")), 0.062))
                ah_seed_x = min(0.062 * h_scale, ear_x_barrier - 0.006) if has_upright_ears else (0.085 * h_scale)
                ah_max_x = max(0.085, ear_x_barrier + 0.015) if has_upright_ears else (0.18 * h_scale)
                a_mask = (apts[:, 2] > a_z_min) & (np.abs(apts[:, 0] - head.x) < ah_seed_x)
                ap = apts[a_mask]
                if len(ap) < 12 or (len(ap) >= 12 and float(np.percentile(ap[:, 2], 98)) - a_z_min < 0.025 * h_scale):
                    top_band = apts[np.abs(apts[:, 0] - head.x) < ah_seed_x]
                    if len(top_band) >= 20:
                        z_top_auto = float(np.percentile(top_band[:, 2], 99.5))
                        a_z_auto = z_top_auto - 0.055 * h_scale
                        if a_z_auto > float(head.z) + 0.16 * h_scale:
                            a_z_min = a_z_auto
                # 0.2mm-welded topological flood-fill strictly above a_z_min - 0.006 from center crown seeds
                ah_target_verts: dict[str, list[int]] = {}
                ap_topo_list = []
                for o_ah in ah_objs:
                    p_ah = world_coords_np(o_ah)
                    if len(p_ah) == 0:
                        continue
                    e_ah = np.empty(len(o_ah.data.edges) * 2, dtype=np.int64)
                    o_ah.data.edges.foreach_get("vertices", e_ah)
                    e_ah = e_ah.reshape(-1, 2)
                    _, w_ah = np.unique(np.rint(p_ah * 5000.0).astype(np.int64), axis=0, return_inverse=True)
                    w_ah = w_ah.reshape(-1)
                    nw_ah = int(w_ah.max()) + 1
                    adj_ah = [[] for _ in range(nw_ah)]
                    for a_i, b_i in e_ah:
                        wa_i, wb_i = int(w_ah[int(a_i)]), int(w_ah[int(b_i)])
                        if wa_i != wb_i:
                            adj_ah[wa_i].append(wb_i)
                            adj_ah[wb_i].append(wa_i)
                    wpos_ah = np.zeros((nw_ah, 3), dtype=np.float64)
                    wpos_ah[w_ah] = p_ah
                    w_to_v_ah = [[] for _ in range(nw_ah)]
                    for vi_a, wi_a in enumerate(w_ah):
                        w_to_v_ah[int(wi_a)].append(vi_a)
                    seeds_ah = [
                        wi for wi in range(nw_ah)
                        if wpos_ah[wi, 2] > a_z_min and abs(wpos_ah[wi, 0] - head.x) < ah_seed_x
                    ]
                    vis_ah = np.zeros(nw_ah, dtype=bool)
                    stk_ah = []
                    for s_i in seeds_ah:
                        if not vis_ah[s_i]:
                            vis_ah[s_i] = True
                            stk_ah.append(s_i)
                    while stk_ah:
                        u = stk_ah.pop()
                        for nb in adj_ah[u]:
                            if vis_ah[nb]:
                                continue
                            if wpos_ah[nb, 2] <= a_z_min - 0.005:
                                continue
                            if abs(wpos_ah[nb, 0] - head.x) > ah_max_x:
                                continue
                            vis_ah[nb] = True
                            stk_ah.append(nb)
                    sel_v = []
                    for wi in np.flatnonzero(vis_ah):
                        if wpos_ah[wi, 2] > a_z_min:
                            sel_v.extend(w_to_v_ah[int(wi)])
                    if sel_v:
                        ah_target_verts[o_ah.name] = sorted(set(sel_v))
                        ap_topo_list.append(p_ah[ah_target_verts[o_ah.name]])
                ap = np.vstack(ap_topo_list) if ap_topo_list else np.empty((0, 3), dtype=np.float64)
                if len(ap) >= 12:
                    z_hi = float(np.percentile(ap[:, 2], 98))
                    if z_hi - a_z_min >= 0.022 * h_scale:
                        # Detect curved/arched ahoge: trace 3-joint 3D arc from crown root -> arch peak -> farthest tip!
                        base_m = (ap[:, 2] <= a_z_min + 0.024 * h_scale) & (np.abs(ap[:, 0] - head.x) < ah_seed_x)
                        if base_m.sum() >= 5:
                            p_root = np.median(ap[base_m], axis=0)
                        else:
                            p_root = np.array([head.x, float(np.median(ap[:, 1])), a_z_min], dtype=np.float64)
                        dists = np.linalg.norm(ap - p_root[None, :], axis=1)
                        far_idx = int(np.argmax(dists))
                        p_tip = ap[far_idx]
                        arc_len = float(dists[far_idx])
                        horiz_span = float(np.linalg.norm((p_tip - p_root)[:2]))
                        if horiz_span > 0.045 * h_scale and arc_len > 0.065 * h_scale:
                            axis = (p_tip - p_root) / max(arc_len, 1e-6)
                            proj = ((ap - p_root[None, :]) @ axis) / max(arc_len, 1e-6)
                            pts = []
                            for t_s in (0.0, 0.34, 0.68, 0.96):
                                if t_s == 0.0:
                                    pts.append((float(p_root[0]), float(p_root[1]), float(p_root[2])))
                                else:
                                    band = ap[(np.abs(proj - t_s) < 0.16) & (ap[:, 2] >= a_z_min + 0.015 * h_scale)]
                                    if len(band) >= 3:
                                        pts.append((float(np.median(band[:, 0])), float(np.median(band[:, 1])), float(np.percentile(band[:, 2], 70))))
                                    else:
                                        q = p_root + (p_tip - p_root) * t_s
                                        pts.append((float(q[0]), float(q[1]), float(q[2])))
                        else:
                            zs = np.linspace(a_z_min, z_hi, 3)
                            pts = []
                            for z_s in zs:
                                band = ap[np.abs(ap[:, 2] - z_s) < 0.022 * h_scale]
                                if len(band) >= 3:
                                    pts.append((float(np.median(band[:, 0])), float(np.median(band[:, 1])), float(z_s)))
                                else:
                                    pts.append((float(np.median(ap[:, 0])), float(np.median(ap[:, 1])), float(z_s)))
                        chain(
                            "Ahoge",
                            pts,
                            "head",
                            ah_mod_name,
                            {
                                "z_min": a_z_min,
                                "max_blend": float(ahoge_cfg.get("weight_blend", 0.94)),
                                "target_verts": ah_target_verts,
                                "tube_radius_m": float(ahoge_cfg.get("tube_radius_m", 0.045)),
                            },
                        )
                        log(f"ahoge chain (topo): z=[{a_z_min:.3f},{z_hi:.3f}] joints={len(pts)-1} arc_len={arc_len:.3f}m n_verts={len(ap)} x_seed={ah_seed_x:.3f}")

        # 1C. Standalone Hairclip Physics Part (3-bone springy badge/charm chain rooted at inner skull pin!)
        clip_cfg = physics.get("hairclip", {})
        clip_objs = module_objects.get("hairclip", [])
        if clip_cfg.get("enabled", False) and clip_objs:
            cpts = np.vstack([world_coords_np(o) for o in clip_objs])
            if len(cpts) >= 12:
                side = str(clip_cfg.get("side", "left")).lower()
                c_sign = left_sign if side == "left" else -left_sign
                # Axis from head center outward/upward through the hairclip ornament
                head_center = np.array([head.x, head.y, head.z + 0.08], dtype=np.float64)
                rel = cpts - head_center[None, :]
                axis = rel.mean(axis=0)
                axis_n = axis / max(float(np.linalg.norm(axis)), 1e-6)
                proj = rel @ axis_n
                p_lo = float(np.percentile(proj, 8))
                p_hi = float(np.percentile(proj, 96))
                span = max(p_hi - p_lo, 0.035)
                # Rigid 1-bone spring-hinge pivot (SEC_Hairclip_1 -> END_Hairclip) so the solid badge+charm
                # bounces together as ONE rigid ornament around its skull pin without shearing across the plaque!
                p_pin = head_center + axis_n * p_lo
                p_tip = head_center + axis_n * p_hi
                pts = [
                    (float(p_pin[0]), float(p_pin[1]), float(p_pin[2])),
                    (float(p_tip[0]), float(p_tip[1]), float(p_tip[2])),
                ]
                chain(
                    "Hairclip",
                    pts,
                    "head",
                    "hairclip",
                    {
                        "side_sign": c_sign,
                        "root_pt": list(pts[0]),
                        "axis": [float(axis_n[0]), float(axis_n[1]), float(axis_n[2])],
                        "span": span,
                    },
                )

        # 1C2. Embedded Headwear Dangling Ornaments (beaded star hairclip chains, hairpin charms, earrings inside hair_ears/hair_wig!)
        ho_cfg = physics.get("hair_ornaments", {})
        if ho_cfg.get("enabled", True):
            ho_mod_name = str(ho_cfg.get("module") or ("hair_ears" if "hair_ears" in module_objects else "hair_wig"))
            ho_objs = module_objects.get(ho_mod_name, [])
            if ho_objs:
                ho_obj = ho_objs[0]
                hp_w = world_coords_np(ho_obj)
                if len(hp_w) >= 100:
                    face_top_ho = float(head.z) + 0.19 * h_scale
                    face_bot_ho = float(head.z) - 0.06 * h_scale
                    for _o_sk in bpy.context.scene.objects:
                        if _o_sk.type == "MESH" and _o_sk.name.lower() == "face":
                            _sk_pts = world_coords_np(_o_sk)
                            if len(_sk_pts):
                                face_top_ho = float(_sk_pts[:, 2].max())
                                face_bot_ho = float(_sk_pts[:, 2].min())
                    e_ho = np.empty(len(ho_obj.data.edges) * 2, dtype=np.int64)
                    ho_obj.data.edges.foreach_get("vertices", e_ho)
                    e_ho = e_ho.reshape(-1, 2)
                    _, w_ho = np.unique(np.rint(hp_w * 3333.3).astype(np.int64), axis=0, return_inverse=True)
                    w_ho = w_ho.reshape(-1)
                    nw_ho = int(w_ho.max()) + 1
                    adj_ho = [[] for _ in range(nw_ho)]
                    for a_i, b_i in e_ho:
                        wa_i, wb_i = int(w_ho[int(a_i)]), int(w_ho[int(b_i)])
                        if wa_i != wb_i:
                            adj_ho[wa_i].append(wb_i)
                            adj_ho[wb_i].append(wa_i)
                    w2v_ho = [[] for _ in range(nw_ho)]
                    for vi_h, wi_h in enumerate(w_ho):
                        w2v_ho[int(wi_h)].append(vi_h)
                    vis_ho = np.zeros(nw_ho, dtype=bool)
                    min_iv = int(ho_cfg.get("min_island_verts", 35))
                    max_iv = int(ho_cfg.get("max_island_verts", 200))
                    small_isls = []
                    for i_w in range(nw_ho):
                        if vis_ho[i_w]:
                            continue
                        stk_h = [i_w]
                        vis_ho[i_w] = True
                        vs_h = []
                        while stk_h:
                            u = stk_h.pop()
                            vs_h.extend(w2v_ho[u])
                            for nb in adj_ho[u]:
                                if not vis_ho[nb]:
                                    vis_ho[nb] = True
                                    stk_h.append(nb)
                        if not (min_iv <= len(vs_h) <= max_iv):
                            continue
                        cp = hp_w[vs_h]
                        x0, x1 = float(cp[:, 0].min()), float(cp[:, 0].max())
                        y0, y1 = float(cp[:, 1].min()), float(cp[:, 1].max())
                        z0, z1 = float(cp[:, 2].min()), float(cp[:, 2].max())
                        xm = 0.5 * (x0 + x1)
                        ym = 0.5 * (y0 + y1)
                        # Strictly temple/earring/hairclip zone (outside face center, below ear-fur zone, front/side of head)
                        if abs(xm - head.x) < 0.085 or ym > head.y + 0.055:
                            continue
                        if z0 > face_top_ho - 0.082 or z1 < face_bot_ho - 0.06:
                            continue
                        if (z1 - z0) > 0.125 or (x1 - x0) > 0.11:
                            continue
                        small_isls.append({
                            "verts": vs_h, "n": len(vs_h),
                            "x0": x0, "x1": x1, "y0": y0, "y1": y1, "z0": z0, "z1": z1,
                            "ctr": [xm, ym, 0.5 * (z0 + z1)],
                        })
                    # Cluster nearby disconnected beads/stars/charms (within 3.8 cm 3D box gap on same side of head)
                    gap_tol = float(ho_cfg.get("cluster_gap_m", 0.038))
                    n_si = len(small_isls)
                    c_vis = [False] * n_si
                    ho_clusters = []
                    for i0 in range(n_si):
                        if c_vis[i0]:
                            continue
                        grp = [i0]
                        c_vis[i0] = True
                        q_idx = [i0]
                        while q_idx:
                            ci = q_idx.pop()
                            a = small_isls[ci]
                            sa = 1 if (a["ctr"][0] - head.x) >= 0 else -1
                            for j in range(n_si):
                                if c_vis[j]:
                                    continue
                                b = small_isls[j]
                                sb = 1 if (b["ctr"][0] - head.x) >= 0 else -1
                                if sa != sb:
                                    continue
                                dx_g = max(0.0, max(a["x0"] - b["x1"], b["x0"] - a["x1"]))
                                dy_g = max(0.0, max(a["y0"] - b["y1"], b["y0"] - a["y1"]))
                                dz_g = max(0.0, max(a["z0"] - b["z1"], b["z0"] - a["z1"]))
                                if math.sqrt(dx_g * dx_g + dy_g * dy_g + dz_g * dz_g) <= gap_tol:
                                    c_vis[j] = True
                                    grp.append(j)
                                    q_idx.append(j)
                        sub_list = [small_isls[k] for k in grp]
                        all_v = [vi for s in sub_list for vi in s["verts"]]
                        cp_all = hp_w[all_v]
                        cz0, cz1 = float(cp_all[:, 2].min()), float(cp_all[:, 2].max())
                        dz_c = cz1 - cz0
                        # Must be a genuine multi-bead/charm jewelry chain (not 2-3 stray thin hair wisps on plain bob hair!)
                        min_subs = int(ho_cfg.get("min_sub_islands", 5))
                        med_aspect = float(np.median([(s["z1"] - s["z0"]) / max(s["x1"] - s["x0"], s["y1"] - s["y0"], 1e-4) for s in sub_list]))
                        if dz_c >= float(ho_cfg.get("min_drop_m", 0.065)) and len(sub_list) >= min_subs and med_aspect <= 2.8:
                            ho_clusters.append({
                                "sub_islands": sub_list,
                                "verts": all_v,
                                "z0": cz0, "z1": cz1, "dz": dz_c,
                                "x_med": float(np.median(cp_all[:, 0])),
                                "y_med": float(np.median(cp_all[:, 1])),
                            })
                    ho_clusters.sort(key=lambda d: (-d["dz"], -len(d["verts"])))
                    ho_clusters = ho_clusters[:int(ho_cfg.get("max_chains", 4))]
                    for h_idx, cl in enumerate(ho_clusters):
                        n_hb = 3 if cl["dz"] >= 0.12 else 2
                        # Start hinge slightly below the upper clip plaque so top pin stays locked to Head
                        z_root = cl["z1"] - min(0.032, 0.22 * cl["dz"])
                        z_tip = cl["z0"]
                        zs_h = np.linspace(z_root, z_tip, n_hb + 1)
                        pts_h = []
                        cp_c = hp_w[cl["verts"]]
                        for z_s in zs_h:
                            sl = cp_c[np.abs(cp_c[:, 2] - z_s) < max(0.025, 0.22 * cl["dz"])]
                            if len(sl) >= 4:
                                pts_h.append((float(np.median(sl[:, 0])), float(np.median(sl[:, 1])), float(z_s)))
                            else:
                                pts_h.append((cl["x_med"], cl["y_med"], float(z_s)))
                        chain(
                            f"HairOrnament_{h_idx}",
                            pts_h,
                            "head",
                            ho_mod_name,
                            {
                                "obj_name": ho_obj.name,
                                "z_top": cl["z1"],
                                "z_root": z_root,
                                "z_bot": z_tip,
                                "sub_islands": [{"verts": s["verts"], "ctr": s["ctr"], "z0": s["z0"], "z1": s["z1"]} for s in cl["sub_islands"]],
                                "max_blend": float(ho_cfg.get("weight_blend", 0.96)),
                            },
                        )
                        log(f"hair_ornament HairOrnament_{h_idx}: sub_islands={len(cl['sub_islands'])} verts={len(cl['verts'])} bones={n_hb} dZ={cl['dz']:.3f}m Z=[{cl['z0']:.3f},{cl['z1']:.3f}] X={cl['x_med']:+.3f}")

        # 1D. Left & Right Face-Framing Sideburns / Front Chest Locks (auto-enabled with bob_hair so back-hair chains NEVER hijack front chest tendrils!)
        sb_cfg = physics.get("sideburns", {})
        sb_auto_enabled = bool(sb_cfg.get("enabled", bool(physics.get("bob_hair", {}).get("enabled", False))))
        if sb_auto_enabled:
            sb_mod_name = str(sb_cfg.get("module") or ("hair_ears" if "hair_ears" in module_objects else "hair_wig"))
            sb_objs = module_objects.get(sb_mod_name, [])
            if sb_objs:
                spts = np.vstack([world_coords_np(o) for o in sb_objs])
                skull_hx_sb = 0.095 * h_scale
                for _o_sk in bpy.context.scene.objects:
                    if _o_sk.type == "MESH" and _o_sk.name.lower() == "face":
                        _sk_pts = world_coords_np(_o_sk)
                        if len(_sk_pts):
                            skull_hx_sb = max(0.075, 0.5 * float(_sk_pts[:, 0].max() - _sk_pts[:, 0].min()))
                root_z = float(head.z) + float(sb_cfg.get("root_z_offset_m", 0.062 * h_scale))
                x_min = float(sb_cfg.get("x_min_m", max(0.044 * h_scale, 0.34 * skull_hx_sb)))
                x_max = float(sb_cfg.get("x_max_m", max(0.095 * h_scale, 1.04 * skull_hx_sb)))
                y_max = float(head.y) + float(sb_cfg.get("y_max_offset_m", -0.004 * h_scale))
                for side, sign in (("L", left_sign), ("R", -left_sign)):
                    dx = (spts[:, 0] - head.x) * sign
                    sm = (dx > x_min) & (dx < x_max) & (spts[:, 1] < y_max) & (spts[:, 2] < root_z)
                    sp = spts[sm]
                    if len(sp) < 35:
                        continue
                    z_tip = float(np.percentile(sp[:, 2], 2))
                    if root_z - z_tip < 0.065 * h_scale:
                        continue
                    n_sb_pts = int(sb_cfg.get("bones_per_chain", 4 if (root_z - z_tip) > 0.22 * h_scale else 3)) + 1
                    zs = np.linspace(root_z, z_tip, n_sb_pts)
                    pts = []
                    for z_s in zs:
                        band = sp[np.abs(sp[:, 2] - z_s) < 0.024 * h_scale]
                        if len(band) >= 4:
                            pts.append((float(np.median(band[:, 0])), float(np.median(band[:, 1])), float(z_s)))
                        else:
                            pts.append((float(np.median(sp[:, 0])), float(np.median(sp[:, 1])), float(z_s)))
                    chain(
                        f"Sideburn_{side}",
                        pts,
                        "head",
                        sb_mod_name,
                        {"side_sign": sign, "root_z": root_z, "x_min": x_min, "x_max": x_max, "y_max": y_max, "lock_left_temple_ornament": bool(sb_cfg.get("lock_left_temple_ornament", False))},
                    )
                    log(f"sideburn chain Sideburn_{side}: x=[{x_min:.3f},{x_max:.3f}] z=[{root_z:.3f}->{z_tip:.3f}] bones={n_sb_pts-1} n_verts={len(sp)}")

        # 1E. Rear & Side Bob / Long Curly Hair Curtain (multi-chain lower hair skirt around back & sides, scalp stays 100% locked!)
        bob_cfg = physics.get("bob_hair", {})
        if bob_cfg.get("enabled", False):
            bob_mod_name = str(bob_cfg.get("module") or ("hair_wig" if "hair_wig" in module_objects else "hair_ears"))
            bob_objs = module_objects.get(bob_mod_name, [])
            if bob_objs:
                bpts = np.vstack([world_coords_np(o) for o in bob_objs])
                root_z = float(head.z) + float(bob_cfg.get("root_z_offset_m", 0.082 * h_scale))
                y_min = float(head.y) + float(bob_cfg.get("y_min_offset_m", -0.012 * h_scale))
                lower_full_wrap_z = float(head.z) + float(bob_cfg.get("lower_full_wrap_z_offset_m", -0.060 * h_scale))
                n_chains = int(bob_cfg.get("chains", 5))
                az_start = float(bob_cfg.get("az_start_deg", 16.0))
                az_end = float(bob_cfg.get("az_end_deg", 164.0))
                low_m = (bpts[:, 2] < root_z) & ((bpts[:, 1] >= y_min) | (bpts[:, 2] < lower_full_wrap_z))
                lp = bpts[low_m]
                if len(lp) >= 60:
                    angles = np.linspace(az_start, az_end, n_chains)
                    # Continuous unwrapped azimuth around +Y (back=90 deg; 0=+X right-side, 180=-X left-side, negative/over-180 = front-lateral!)
                    az_all = np.degrees(np.arctan2(lp[:, 1] - head.y, lp[:, 0] - head.x))
                    # Map (-180, -90) to (180, 270) so front-left connects seamlessly above 180 deg while front-right sits in (-90, 0)
                    az_all = np.where(az_all < -90.0, az_all + 360.0, az_all)
                    half_w = max(20.0, (az_end - az_start) / max(n_chains - 1, 1) * 0.72)
                    bob_blend = float(bob_cfg.get("weight_blend", 0.80))
                    for k_i, ang_deg in enumerate(angles):
                        sec = lp[np.abs(az_all - ang_deg) < half_w]
                        if len(sec) < 20:
                            continue
                        z_tip = float(np.percentile(sec[:, 2], 4))
                        if root_z - z_tip < 0.055 * h_scale:
                            continue
                        n_bob_pts = int(bob_cfg.get("bones_per_chain", 4 if (root_z - z_tip) > 0.35 * h_scale else 3)) + 1
                        zs = np.linspace(root_z, z_tip, n_bob_pts)
                        pts = []
                        for z_s in zs:
                            band = sec[np.abs(sec[:, 2] - z_s) < 0.036 * h_scale]
                            if len(band) >= 4:
                                pts.append((float(np.median(band[:, 0])), float(np.median(band[:, 1])), float(z_s)))
                            else:
                                pts.append((float(np.median(sec[:, 0])), float(np.median(sec[:, 1])), float(z_s)))
                        chain(
                            f"BobHair_{k_i}",
                            pts,
                            "head",
                            bob_mod_name,
                            {
                                "root_z": root_z,
                                "y_min": y_min,
                                "lower_full_wrap_z": lower_full_wrap_z,
                                "z_tip": z_tip,
                                "max_blend": bob_blend,
                                "is_long_hair": (root_z - z_tip) > 0.30 * h_scale,
                            },
                        )

        # 1F. Front Wispy Bangs Tips (subtle high-stiffness micro-flutter strictly on lower front bangs!)
        bangs_cfg = physics.get("bangs", {})
        if bangs_cfg.get("enabled", False):
            bg_mod_name = str(bangs_cfg.get("module") or ("hair_wig" if "hair_wig" in module_objects else "hair_ears"))
            bg_objs = module_objects.get(bg_mod_name, [])
            if bg_objs:
                gpts = np.vstack([world_coords_np(o) for o in bg_objs])
                root_z = float(head.z) + float(bangs_cfg.get("root_z_offset_m", 0.142 * h_scale))
                min_z = float(head.z) + float(bangs_cfg.get("min_z_offset_m", 0.045 * h_scale))
                x_max = float(bangs_cfg.get("x_max_m", 0.052 * h_scale))
                y_max = float(head.y) + float(bangs_cfg.get("y_max_offset_m", -0.072 * h_scale))
                bm = (np.abs(gpts[:, 0] - head.x) < x_max) & (gpts[:, 1] < y_max) & (gpts[:, 2] < root_z) & (gpts[:, 2] > min_z)
                gp = gpts[bm]
                if len(gp) >= 30:
                    bg_blend = float(bangs_cfg.get("weight_blend", 0.45))
                    n_bg_pts = int(bangs_cfg.get("bones_per_chain", 2)) + 1
                    x_span = float(bangs_cfg.get("chain_x_offset_m", 0.034))
                    for tag, x_ctr in (("L", x_span * left_sign), ("C", 0.0), ("R", -x_span * left_sign)):
                        sec = gp[np.abs((gp[:, 0] - head.x) - x_ctr) < 0.026]
                        if len(sec) < 10:
                            continue
                        z_tip = float(np.percentile(sec[:, 2], 5))
                        if root_z - z_tip < 0.035:
                            continue
                        zs = np.linspace(root_z, z_tip, n_bg_pts)
                        pts = []
                        for z_s in zs:
                            band = sec[np.abs(sec[:, 2] - z_s) < 0.022]
                            if len(band) >= 3:
                                pts.append((float(np.median(band[:, 0])), float(np.percentile(band[:, 1], 15)), float(z_s)))
                            else:
                                pts.append((float(head.x + x_ctr), float(np.percentile(sec[:, 1], 15)), float(z_s)))
                        chain(
                            f"Bangs_{tag}",
                            pts,
                            "head",
                            bg_mod_name,
                            {
                                "root_z": root_z,
                                "min_z": min_z,
                                "x_max": x_max,
                                "y_max": y_max,
                                "max_blend": bg_blend,
                            },
                        )

        # 2. Fairy Wings (strictly inside wings module — 3-bone chain for organic tip flex)
        wings = module_objects.get("wings", [])
        if physics.get("wings", {}).get("enabled", True) and wings:
            wpts = np.vstack([world_coords_np(o) for o in wings])
            lo = Vector(wpts.min(axis=0).tolist())
            hi = Vector(wpts.max(axis=0).tolist())
            half_span = max((hi.x - lo.x) * 0.5, 0.14)
            y_mid = 0.5 * (lo.y + hi.y)
            z_mid = lo.z + (hi.z - lo.z) * 0.52
            for side, sign in (("L", left_sign), ("R", -left_sign)):
                side_pts = wpts[(wpts[:, 0] - chest.x) * sign > 0.015]
                if len(side_pts) > 20:
                    xs = np.linspace(float(np.percentile(np.abs(side_pts[:, 0] - chest.x), 6)), half_span * 0.94, 4)
                    pts = []
                    for x_abs in xs:
                        band = side_pts[np.abs(np.abs(side_pts[:, 0] - chest.x) - x_abs) < 0.042]
                        if len(band):
                            pts.append((chest.x + sign * float(x_abs), float(band[:, 1].mean()), float(band[:, 2].mean())))
                        else:
                            pts.append((chest.x + sign * float(x_abs), y_mid, z_mid))
                else:
                    pts = [
                        (chest.x + sign * 0.030, y_mid, z_mid),
                        (chest.x + sign * half_span * 0.36, y_mid + 0.012, z_mid + 0.008),
                        (chest.x + sign * half_span * 0.68, y_mid + 0.028, z_mid + 0.016),
                        (chest.x + sign * half_span * 0.94, y_mid + 0.045, z_mid + 0.022),
                    ]
                chain(f"Wing_{side}", pts, chest_key, "wings", {"side_sign": sign})

        # 3. Radial Skirt Ring (supports both mini-skirts and full calf-length Victorian skirts!)
        outfit = module_objects.get("outfit_body", [])
        skirt_cfg = physics.get("skirt", {})
        if build_skirt_chains:
            # Restrict skirt-hem measurement to actual Hips/skirt-weighted vertices so ruffled ankle socks
            # and hanging furisode sleeves NEVER fool allow_long_skirt into stretching SEC_Skirt to the ankles!
            measured = [(o, skirt_surfaces[o.name]) for o in outfit if o.name in (skirt_surfaces or {})]
            opts_all = np.vstack([world_coords_np(o) for o in outfit])
            opts_sk_list = []
            for o_sk in outfit:
                p_sk = world_coords_np(o_sk)
                h_gi = {g.index for g in o_sk.vertex_groups if "hips" in g.name.lower()}
                a_gi = {g.index for g in o_sk.vertex_groups if classify_group(g.name).startswith("arm_")}
                l_gi = {g.index for g in o_sk.vertex_groups if classify_group(g.name).startswith("leg_")}
                if h_gi:
                    keep_sk = [
                        vi for vi, v in enumerate(o_sk.data.vertices)
                        if sum(g.weight for g in v.groups if g.group in h_gi) >= 0.25
                        and sum(g.weight for g in v.groups if g.group in a_gi) < 0.25
                        and sum(g.weight for g in v.groups if g.group in l_gi) < 0.50
                    ]
                    if keep_sk:
                        opts_sk_list.append(p_sk[keep_sk])
            opts = np.vstack(opts_sk_list) if opts_sk_list and sum(len(a) for a in opts_sk_list) >= 50 else opts_all
            z_waist = hips.z + float(skirt_cfg.get("waist_offset_torso", 0.14)) * torso_len
            allow_long = bool(skirt_cfg.get("allow_long_skirt", True))
            z_scan_floor = (anat["ankle_z"] + 0.12 * anat["shin_len"]) if allow_long else (uleg_z - 0.85 * thigh_len)
            z_hem_est = uleg_z - 0.68 * thigh_len
            band = opts[(opts[:, 2] >= z_scan_floor) & (opts[:, 2] <= z_waist)]
            if len(band) > 50:
                radii = np.hypot(band[:, 0] - hips.x, band[:, 1] - hips.y)
                flared = band[radii > 0.13 * h_scale]
                if len(flared) > 30:
                    z_hem = float(np.percentile(flared[:, 2], 2)) if allow_long else max(float(flared[:, 2].min()), uleg_z - 0.85 * thigh_len)
                else:
                    z_hem = z_hem_est
                radius = float(np.percentile(radii, 92))
            else:
                z_hem, radius = z_hem_est, 0.24 * h_scale
            depth_ratio = 1.0
            chart_centers = None
            if measured:
                depth_ratio = float(np.median([item["depth_ratio"] for _, item in measured]))
                z_waist = max(item["waist"] for _, item in measured)
                z_hem = min(item["hem"] for _, item in measured)
                opts = np.vstack([world_coords_np(o)[item["cloth"]] for o, item in measured])
                band = opts[(opts[:, 2] <= z_waist) & (opts[:, 2] >= z_hem - 0.04 * thigh_len)]
                chart_centers = next((item['chart_centers'] for _, item in measured if item['chart_centers']), None)
                if chart_centers is None:
                    chart_centers = [[z_hem, z_waist], [hips.y, hips.y]]
            log(f"skirt ring scan: skirt_pts={len(opts)} z_waist={z_waist:.3f} z_hem={z_hem:.3f} is_long={(z_waist - z_hem) > 0.35 * h_scale}")
            n_chains = int(skirt_cfg.get("chains", 8))
            is_long_skirt = (z_waist - z_hem) > 0.35 * h_scale
            n_sk_pts = int(skirt_cfg.get("bones_per_chain", 4 if is_long_skirt else 3)) + 1
            outfit_mod_cfg = next((m for m in spec.get("modules", []) if m.get("name") == "outfit_body"), {})
            sk_leg_follow_cfg = float(((outfit_mod_cfg.get("weight_tuning") or {}).get("skirt_leg_follow", 0.0)))
            l_ul_sk = landmark(armature, names, "leftUpperLeg") if "leftUpperLeg" in names else None
            r_ul_sk = landmark(armature, names, "rightUpperLeg") if "rightUpperLeg" in names else None
            # Identify the two front-facing sectors closest to L/R knees (in Blender -Y front: ~285 deg and ~255 deg)
            front_l_sector = None
            front_r_sector = None
            if is_long_skirt and n_chains >= 8 and l_ul_sk is not None and r_ul_sk is not None:
                ang_off0 = 0.5 if (n_chains % 2 == 0) else 0.0
                sec_angs = [(s, math.degrees(math.tau * (s + ang_off0) / n_chains)) for s in range(n_chains)]
                front_l_sector = min(sec_angs, key=lambda it: abs(it[1] - (285.0 if left_sign > 0 else 255.0)))[0]
                front_r_sector = min(sec_angs, key=lambda it: abs(it[1] - (255.0 if left_sign > 0 else 285.0)))[0]
            for sector in range(n_chains):
                # Half-sector offset for even-count long skirts places chains symmetrically around the front centerline
                ang_off = 0.5 if (is_long_skirt and n_chains % 2 == 0) else 0.0
                angle = math.tau * (sector + ang_off) / n_chains
                ca, sa = math.cos(angle), math.sin(angle)
                if measured and len(band) >= n_chains * 4:
                    # Fit each meridian on the actual skirt. Mid-sector stretch
                    # is shared between its two adjacent meridians at skinning.
                    offset = band[:, :2] - np.array(hips)[:2]
                    offset[:, 1] = (band[:, 1] - np.interp(band[:, 2], *chart_centers)) / depth_ratio
                    radial = np.linalg.norm(offset, axis=1)
                    theta = np.arctan2(offset[:, 1], offset[:, 0])
                    angular_distance = np.abs((theta - angle + math.pi) % math.tau - math.pi)
                    root_drop = min(0.26 * (z_waist - z_hem), 0.34 * thigh_len)
                    zs = np.linspace(z_waist - root_drop, z_hem - 0.035 * thigh_len, n_sk_pts)
                    pts = []
                    for z_s in zs:
                        score = angular_distance / (math.tau / n_chains) + np.abs(band[:, 2] - z_s) / max((z_waist - z_hem) / n_sk_pts, 1e-4)
                        local = np.argpartition(score, min(17, len(score) - 1))[:18]
                        r_s = float(np.percentile(radial[local], 68))
                        if pts:
                            previous_y = float(np.interp(pts[-1][2], *chart_centers))
                            previous_r = math.hypot(pts[-1][0] - hips.x, (pts[-1][1] - previous_y) / depth_ratio)
                            r_s = max(r_s, previous_r - 0.24 * (pts[-1][2] - z_s))
                        center_y = float(np.interp(z_s, *chart_centers))
                        pts.append((hips.x + ca * r_s, center_y + sa * r_s * depth_ratio, float(z_s)))
                elif is_long_skirt and len(band) > 80:
                    zs = np.linspace(z_waist - 0.02 * h_scale, z_hem + 0.015 * h_scale, n_sk_pts)
                    pts = []
                    knee_x = None
                    if sector == front_l_sector and l_ul_sk is not None:
                        knee_x = float(l_ul_sk.x)
                    elif sector == front_r_sector and r_ul_sk is not None:
                        knee_x = float(r_ul_sk.x)
                    prev_r = 0.0
                    for k_i, z_s in enumerate(zs):
                        sl = band[np.abs(band[:, 2] - z_s) < 0.045 * h_scale]
                        if knee_x is not None:
                            # Track exact front skirt surface directly in front of the knee meridian (X == upperLeg.x)
                            # so raised knees push the front skirt straight forward (-Y) instead of parting chains sideways!
                            sl_k = sl[(np.abs(sl[:, 0] - knee_x) < 0.055 * h_scale) & (sl[:, 1] < hips.y - 0.06 * h_scale)]
                            if len(sl_k) >= 6:
                                y_f = float(np.percentile(sl_k[:, 1], 15))
                            else:
                                y_f = float(hips.y - (0.14 + 0.10 * k_i / max(n_sk_pts - 1, 1)) * h_scale)
                            # Keep symmetric front knee clearance tightly tracking real cloth (zero bone-vs-cloth air-gap lag!)
                            min_front_y = float(hips.y - (0.114 + 0.052 * k_i / max(n_sk_pts - 1, 1)) * h_scale)
                            y_f = min(y_f, min_front_y)
                            # Keep monotonic outward flare so front knee chain never dips inward into thigh
                            if pts and y_f > pts[-1][1] - 0.005:
                                y_f = pts[-1][1] - 0.012
                            pts.append((float(knee_x), float(y_f), float(z_s)))
                            continue
                        if len(sl) >= 12:
                            proj = (sl[:, 0] - hips.x) * ca + (sl[:, 1] - hips.y) * sa
                            perp = np.abs(-(sl[:, 0] - hips.x) * sa + (sl[:, 1] - hips.y) * ca)
                            sm_s = (proj > 0.08 * h_scale) & (perp < 0.12 * h_scale)
                            r_s = float(np.percentile(proj[sm_s], 80)) if sm_s.sum() >= 6 else (radius * (0.45 + 0.55 * k_i / max(n_sk_pts - 1, 1)))
                        else:
                            r_s = radius * (0.45 + 0.55 * k_i / max(n_sk_pts - 1, 1))
                        r_s = max(r_s, prev_r + (0.006 if k_i > 0 else 0.0))
                        prev_r = r_s
                        pts.append((float(hips.x + ca * r_s), float(hips.y + sa * r_s), float(z_s)))
                else:
                    pts = [
                        (hips.x + ca * radius * 0.44, hips.y + sa * radius * 0.44, z_waist - 0.02),
                        (hips.x + ca * radius * 0.68, hips.y + sa * radius * 0.68, z_waist - (z_waist - z_hem) * 0.36),
                        (hips.x + ca * radius * 0.88, hips.y + sa * radius * 0.88, z_waist - (z_waist - z_hem) * 0.70),
                        (hips.x + ca * radius * 1.00, hips.y + sa * radius * 1.00, z_hem),
                    ]
                parent = "hips"
                if measured and is_long_skirt:
                    # Both thighs contribute across the front and back. The
                    # continuous distribution avoids a left/right split in
                    # the cloth, while the sides still follow the nearest leg.
                    left_mix = 0.5 + 0.5 * ca * left_sign
                    left_mix = left_mix * left_mix * (3.0 - 2.0 * left_mix)
                    strength = 0.91 * (1.0 - 0.32 * max(sa, 0.0))
                    for side, blend in (("left", left_mix), ("right", 1.0 - left_mix)):
                        influence = strength * blend
                        if influence <= 1e-4:
                            continue
                        source = edit[names[side + "UpperLeg"]]
                        driver = edit.new(f"Skirt_Drape_{sector}_{side}")
                        driver.head = source.head
                        driver.tail = source.head + (source.tail - source.head).normalized() * (0.15 * thigh_len)
                        driver.roll = source.roll
                        driver.parent = edit[names["hips"] if parent == "hips" else parent]
                        # The VRM exporter omits nondeforming intermediary bones.
                        driver.use_deform = True
                        skirt_drivers[driver.name] = (source.name, influence)
                        parent = driver.name
                chain(
                    f"Skirt_{sector}",
                    pts,
                    parent,
                    "outfit_body",
                    {
                        "z_waist": z_waist,
                        "z_hem": z_hem,
                        "radius": radius,
                        "is_long_skirt": is_long_skirt,
                        "skirt_leg_follow": sk_leg_follow_cfg,
                        "sector_angle": angle,
                        "depth_ratio": depth_ratio,
                        "chart_centers": chart_centers,
                        "thigh_driven": parent != "hips",
                        "max_blend": float(skirt_cfg.get("weight_blend", 0.95 if (is_long_skirt and sk_leg_follow_cfg <= 0.15) else 0.84)),
                    },
                )

        # 4. Tail (supports both compact bunny puffball tails and long curling cetacean/animal tails!)
        tail_objs = module_objects.get("tail", [])
        tail_cfg = physics.get("tail", {})
        if tail_cfg.get("enabled", True):
            if tail_objs:
                tpts = np.vstack([world_coords_np(o) for o in tail_objs])
                t_lo, t_hi = Vector(tpts.min(axis=0).tolist()), Vector(tpts.max(axis=0).tolist())
                t_span = float((t_hi - t_lo).length)
                if t_span > 0.22 * h_scale:
                    # Curved multi-bone centerline traced from root (nearest rear hips) to fluke/tip!
                    anchor_ref = np.array([hips.x, hips.y + 0.06 * h_scale, hips.z], dtype=np.float64)
                    d_anchor = np.linalg.norm(tpts - anchor_ref[None, :], axis=1)
                    root_cut = np.percentile(d_anchor, 4)
                    p_root = np.median(tpts[d_anchor <= root_cut + 0.025 * h_scale], axis=0)
                    d_root = np.linalg.norm(tpts - p_root[None, :], axis=1)
                    d_max = max(float(np.percentile(d_root, 96)), 0.12 * h_scale)
                    default_t_bones = 5 if t_span > 0.34 * h_scale else 4
                    n_t_bones = int(tail_cfg.get("bones", default_t_bones))
                    fracs = np.linspace(0.04, 0.94, n_t_bones + 1)
                    pts = []
                    for fr in fracs:
                        d_tgt = fr * d_max
                        sl = tpts[np.abs(d_root - d_tgt) < 0.09 * d_max]
                        if len(sl) >= 6:
                            p_s = np.median(sl, axis=0)
                        else:
                            p_s = tpts[int(np.argmin(np.abs(d_root - d_tgt)))]
                        pts.append((float(p_s[0]), float(p_s[1]), float(p_s[2])))
                    # Ensure consecutive segments have non-trivial length (> 2cm)
                    clean_pts = [pts[0]]
                    for p_cur in pts[1:]:
                        if (Vector(p_cur) - Vector(clean_pts[-1])).length >= 0.022 * h_scale:
                            clean_pts.append(p_cur)
                    if len(clean_pts) < 3:
                        tc = (t_lo + t_hi) * 0.5
                        clean_pts = [tuple(p_root.tolist()), tuple(tc), (t_hi.x, t_hi.y, t_hi.z)]
                    chain("Tail", clean_pts, "hips", "tail", {
                        "embedded": False,
                        "curved": True,
                        "p_root": [float(v) for v in p_root],
                        "tail_len": float(d_max),
                        "max_blend": float(tail_cfg.get("weight_blend", 0.88)),
                    })
                    log(f"curved tail chain: {len(clean_pts)-1} bones, span={t_span:.3f}m, root={np.round(p_root, 3).tolist()}")
                else:
                    tc = (t_lo + t_hi) * 0.5
                    pts = [(tc.x, t_lo.y, tc.z), (tc.x, tc.y, tc.z), (tc.x, t_hi.y + 0.02, tc.z - 0.01)]
                    chain("Tail", pts, "hips", "tail", {"embedded": False})
            elif outfit:
                emb = detect_embedded_rear_tail(outfit, hips)
                if emb:
                    cx_t, cy_t, cz_t = emb["center"]
                    pts = [
                        (cx_t, emb["root_y"], cz_t),
                        (cx_t, cy_t, cz_t),
                        (cx_t, emb["tip_y"] + 0.015, cz_t - 0.008),
                    ]
                    chain("Tail", pts, "hips", "outfit_body", {"embedded": True, **emb})
                    log("detected embedded rear bunny tail on outfit_body:", emb)

        # 5B. Back Waist Bow Ribbons (large rear apron bow tails protruding behind waist, rooted at hips!)
        bb_cfg = physics.get("back_bow", {})
        if bb_cfg.get("enabled", False) and outfit and not any(o.name in (skirt_surfaces or {}) for o in outfit):
            opts = np.vstack([world_coords_np(o) for o in outfit])
            bb_z_top = float(hips.z) + float(bb_cfg.get("z_top_offset_m", 0.14)) * h_scale
            bb_z_bot = float(hips.z) + float(bb_cfg.get("z_bot_offset_m", -0.22)) * h_scale
            bb_x_max = float(bb_cfg.get("x_max_m", 0.16)) * h_scale
            # Measure rear waist/skirt surface behind hips to detect protruding bow tails
            bm_zone = (opts[:, 2] >= bb_z_bot) & (opts[:, 2] <= bb_z_top) & (opts[:, 1] > hips.y + 0.06 * h_scale) & (np.abs(opts[:, 0] - hips.x) < bb_x_max)
            bp = opts[bm_zone]
            if len(bp) >= 60:
                y_bow = float(np.percentile(bp[:, 1], 88))
                bow_pts = bp[bp[:, 1] > y_bow - 0.055 * h_scale]
                if len(bow_pts) >= 40:
                    zs = np.linspace(float(np.percentile(bow_pts[:, 2], 88)), float(np.percentile(bow_pts[:, 2], 8)), 3)
                    for side, sign in (("L", left_sign), ("R", -left_sign)):
                        sp = bow_pts[(bow_pts[:, 0] - hips.x) * sign >= 0.005]
                        if len(sp) < 16:
                            continue
                        pts = []
                        for z_s in zs:
                            sl = sp[np.abs(sp[:, 2] - z_s) < 0.05 * h_scale]
                            if len(sl) >= 4:
                                pts.append((float(np.median(sl[:, 0])), float(np.percentile(sl[:, 1], 75)), float(z_s)))
                            else:
                                pts.append((float(hips.x + sign * 0.055 * h_scale), float(np.percentile(sp[:, 1], 75)), float(z_s)))
                        chain(f"BackBow_{side}", pts, "hips", "outfit_body", {
                            "side_sign": sign,
                            "z_top": float(zs[0]),
                            "z_bot": float(zs[-1]),
                            "y_min": float(y_bow - 0.045 * h_scale),
                            "x_max": bb_x_max,
                            "max_blend": float(bb_cfg.get("weight_blend", 0.60)),
                        })

        # 5. Front Collar Bow & Hanging Ribbon Tails (auto-detected protruding front bow on outfit_body)
        if physics.get("bow", {}).get("enabled", True) and outfit:
            neck = landmark(armature, names, "neck") if "neck" in names else None
            bow = detect_front_bow_ribbons(outfit, chest, hips, neck)
            if bow:
                bp = bow["points"]
                z_top = bow["z_top"]
                z_bot = bow["z_bot"]
                zs = np.linspace(z_top, z_bot, 4)
                meta = {
                    "z_top": z_top,
                    "z_bot": z_bot,
                    "flank_profile": bow["flank_profile"],
                }
                if bow["x_span"] >= 0.055:
                    for side, sign in (("L", left_sign), ("R", -left_sign)):
                        side_bp = bp[(bp[:, 0] - chest.x) * sign >= -0.010]
                        if len(side_bp) < 20:
                            continue
                        pts = []
                        for z_s in zs:
                            sl = side_bp[np.abs(side_bp[:, 2] - z_s) < 0.035]
                            if len(sl) >= 3:
                                pts.append((float(np.median(sl[:, 0])), float(np.percentile(sl[:, 1], 25)), float(z_s)))
                            else:
                                pts.append((float(chest.x + sign * 0.025), float(np.percentile(side_bp[:, 1], 25)), float(z_s)))
                        chain(f"Bow_{side}", pts, chest_key, "outfit_body", {**meta, "side_sign": sign})
                else:
                    pts = []
                    for z_s in zs:
                        sl = bp[np.abs(bp[:, 2] - z_s) < 0.035]
                        if len(sl) >= 3:
                            pts.append((float(np.median(sl[:, 0])), float(np.percentile(sl[:, 1], 25)), float(z_s)))
                        else:
                            pts.append((float(chest.x), float(np.percentile(bp[:, 1], 25)), float(z_s)))
                    chain("Bow_C", pts, chest_key, "outfit_body", {**meta, "side_sign": 0.0})
                log("detected front collar bow/ribbons:", {k: v for k, v in bow.items() if k not in {"points", "flank_profile"}})

        # 6. Draped Back Hood (heavy-fleece bounce on rear hood pouch, anchored to UpperChest)
        bh_cfg = physics.get("back_hood", {})
        if bh_cfg.get("enabled", False) and outfit:
            opts = np.vstack([world_coords_np(o) for o in outfit])
            l_sh_p = landmark(armature, names, "leftUpperArm")
            r_sh_p = landmark(armature, names, "rightUpperArm")
            arm_y_ref = 0.5 * (l_sh_p.y + r_sh_p.y)
            y_off = float(bh_cfg.get("y_offset_m", 0.040 * h_scale))
            x_max = float(bh_cfg.get("x_max_m", sh_half_w * 1.25))
            z_min = float(bh_cfg.get("z_min_m", chest.z - 0.14 * torso_len))
            hm = (opts[:, 1] > arm_y_ref + y_off) & (np.abs(opts[:, 0] - chest.x) < x_max) & (opts[:, 2] > z_min)
            hp = opts[hm]
            if len(hp) >= 40:
                z_top = float(np.percentile(hp[:, 2], 90))
                z_bot = float(np.percentile(hp[:, 2], 5))
                if z_top - z_bot >= 0.07 * h_scale:
                    zs = np.linspace(z_top, z_bot, 4)
                    pts = []
                    for z_s in zs:
                        band = hp[np.abs(hp[:, 2] - z_s) < 0.032 * h_scale]
                        y_v = float(np.percentile(band[:, 1], 72)) if len(band) >= 4 else float(np.percentile(hp[:, 1], 72))
                        pts.append((float(chest.x), y_v, float(z_s)))
                    chain(
                        "BackHood",
                        pts,
                        chest_key,
                        "outfit_body",
                        {
                            "root_y": arm_y_ref + y_off,
                            "x_max": x_max,
                            "z_top": z_top,
                            "z_bot": z_bot,
                            "max_blend": float(bh_cfg.get("weight_blend", 0.62)),
                        },
                    )

        # 7. Oversized Hoodie Lower Hem / Kangaroo-Pocket Sway (perimeter chains rooted on Hips with anti-tear bottom taper!)
        hh_cfg = physics.get("hoodie_hem", {})
        if hh_cfg.get("enabled", False) and outfit:
            opts = np.vstack([world_coords_np(o) for o in outfit])
            if "z_waist_m" in hh_cfg:
                z_waist = float(hh_cfg["z_waist_m"])
            elif "z_waist_rel_hips_m" in hh_cfg:
                z_waist = float(hips.z) + float(hh_cfg["z_waist_rel_hips_m"]) * h_scale
            else:
                z_waist = float(hips.z) + 0.30 * torso_len
            if "z_hem_m" in hh_cfg:
                z_hem = float(hh_cfg["z_hem_m"])
            elif "z_hem_rel_uleg_m" in hh_cfg:
                z_hem = float(uleg_z) + float(hh_cfg["z_hem_rel_uleg_m"]) * h_scale
            else:
                z_hem = float(uleg_z) - 0.125 * thigh_len
            if "z_seam_floor_m" in hh_cfg:
                z_seam_floor = float(hh_cfg["z_seam_floor_m"])
            elif "z_seam_floor_rel_uleg_m" in hh_cfg:
                z_seam_floor = float(uleg_z) + float(hh_cfg["z_seam_floor_rel_uleg_m"]) * h_scale
            elif "z_seam_floor_rel_uleg_ratio" in hh_cfg:
                z_seam_floor = float(uleg_z) + float(hh_cfg["z_seam_floor_rel_uleg_ratio"]) * thigh_len
            else:
                z_seam_floor = min(z_hem - 0.012 * h_scale, float(uleg_z) - 0.07 * thigh_len)
            if z_hem <= z_seam_floor:
                z_hem = z_seam_floor + 0.010 * h_scale
            n_chains = int(hh_cfg.get("chains", 4))
            hem_band = opts[(opts[:, 2] >= z_hem - 0.02 * h_scale) & (opts[:, 2] <= z_waist)]
            if len(hem_band) >= 60:
                # Place chains cleanly along cardinal/perimeter angles (0=+X, 90=+Y back, 180=-X, 270=-Y front)
                zs = np.linspace(z_waist, z_hem, 4)
                for sector in range(n_chains):
                    angle = math.tau * sector / n_chains
                    ca, sa = math.cos(angle), math.sin(angle)
                    pts = []
                    for k_i, z_s in enumerate(zs):
                        sl = hem_band[np.abs(hem_band[:, 2] - z_s) < 0.035 * h_scale]
                        if len(sl) >= 12:
                            proj = (sl[:, 0] - hips.x) * ca + (sl[:, 1] - hips.y) * sa
                            perp = np.abs(-(sl[:, 0] - hips.x) * sa + (sl[:, 1] - hips.y) * ca)
                            sec_m = (proj > 0.04 * h_scale) & (perp < 0.10 * h_scale)
                            r_sec = float(np.percentile(proj[sec_m], 85)) if sec_m.sum() >= 6 else (0.12 * h_scale)
                        else:
                            r_sec = 0.12 * h_scale
                        r_use = r_sec * (0.86 if k_i == 0 else 0.98)
                        pts.append((float(hips.x + ca * r_use), float(hips.y + sa * r_use), float(z_s)))
                    chain(
                        f"HoodieHem_{sector}",
                        pts,
                        "hips",
                        "outfit_body",
                        {
                            "z_waist": z_waist,
                            "z_hem": z_hem,
                            "z_seam_floor": z_seam_floor,
                            "max_blend": float(hh_cfg.get("weight_blend", 0.46)),
                        },
                    )

        # 8. Oversized Baggy Sleeve Underside Drape & Furisode Hanging Sleeve Tails
        sd_cfg = physics.get("sleeve_drape", {})
        if sd_cfg.get("enabled", False) and outfit:
            opts_all = np.vstack([world_coords_np(o) for o in outfit])
            l_sh_p = landmark(armature, names, "leftUpperArm")
            r_sh_p = landmark(armature, names, "rightUpperArm")
            l_el_p = landmark(armature, names, "leftLowerArm")
            r_el_p = landmark(armature, names, "rightLowerArm")
            l_ha_p = landmark(armature, names, "leftHand")
            r_ha_p = landmark(armature, names, "rightHand")
            cx_sd = 0.5 * (l_sh_p.x + r_sh_p.x)
            arm_z_sd = 0.5 * (l_ha_p.z + r_ha_p.z)
            arm_y_sd = 0.5 * (l_sh_p.y + r_sh_p.y)
            sh_x_sd = 0.5 * (abs(l_sh_p.x - cx_sd) + abs(r_sh_p.x - cx_sd))
            el_x_sd = 0.5 * (abs(l_el_p.x - cx_sd) + abs(r_el_p.x - cx_sd))
            wr_x_sd = 0.5 * (abs(l_ha_p.x - cx_sd) + abs(r_ha_p.x - cx_sd))
            furisode = bool(sd_cfg.get("furisode_mode", False))
            z_start_drop = float(sd_cfg.get("z_start_drop_m", (0.020 if furisode else 0.025) * h_scale))
            max_drop = float(sd_cfg.get("max_drop_m", (0.58 if furisode else 0.19) * h_scale))
            n_sd_bones = max(2, int(sd_cfg.get("bones", 4 if furisode else 2)))
            sd_blend = float(sd_cfg.get("weight_blend", 0.97 if furisode else 0.50))
            ext_past_wr = float(sd_cfg.get("extend_past_wrist_m", 0.24 * h_scale))
            for side, sign, ua_key, la_key, ha_key in (
                ("L", left_sign, "leftUpperArm", "leftLowerArm", "leftHand"),
                ("R", -left_sign, "rightUpperArm", "rightLowerArm", "rightHand"),
            ):
                # Filter STRICTLY to this side's arm-weighted vertices so flared miniskirt/bow verts NEVER bend
                # SleeveForearm bones inward into the skirt (which makes gravity fling the sleeve outward like a flag!).
                if furisode:
                    side_arm_bones = {names.get(ua_key, ""), names.get(la_key, ""), names.get(ha_key, "")}
                    arm_pts_list = []
                    for o_sd in outfit:
                        p_sd = world_coords_np(o_sd)
                        a_gi = {g.index for g in o_sd.vertex_groups if g.name in side_arm_bones}
                        if a_gi:
                            keep_sd = [
                                vi for vi, v in enumerate(o_sd.data.vertices)
                                if sum(g.weight for g in v.groups if g.group in a_gi) >= 0.45
                            ]
                            if keep_sd:
                                arm_pts_list.append(p_sd[keep_sd])
                    opts = np.vstack(arm_pts_list) if arm_pts_list and sum(len(a) for a in arm_pts_list) >= 25 else opts_all
                else:
                    opts = opts_all
                sx_all = (opts[:, 0] - cx_sd) * sign
                if furisode:
                    # ONE cohesive hanging furisode curtain chain per arm (parented strictly to LowerArm so elbow bends NEVER tear one cloth sheet!)
                    segs = [
                        ("SleeveForearm", la_key, sh_x_sd + 0.12 * arm_len, wr_x_sd + ext_past_wr),
                    ]
                else:
                    segs = [
                        ("SleeveUpper", ua_key, sh_x_sd + 0.13 * arm_len, el_x_sd - 0.012 * h_scale),
                        ("SleeveForearm", la_key, el_x_sd + 0.012 * h_scale, wr_x_sd - 0.022 * h_scale),
                    ]
                for seg_name, p_key, x0, x1 in segs:
                    if x1 - x0 < 0.04 * h_scale:
                        continue
                    sm = (sx_all >= x0) & (sx_all <= x1) & (opts[:, 2] < arm_z_sd - z_start_drop) & (opts[:, 2] > arm_z_sd - max_drop)
                    sp = opts[sm]
                    if len(sp) < 25:
                        continue
                    z_bot = float(np.percentile(sp[:, 2], 4 if furisode else 6))
                    z_top = arm_z_sd - z_start_drop
                    if z_top - z_bot < (0.050 if furisode else 0.035) * h_scale:
                        continue
                    if furisode:
                        # Clean vertical plumb-line axis centered on true arm-owned sleeve vertices (ZERO diagonal tilt -> ZERO flag fling!)
                        x_plumb = float(np.median(sp[:, 0]))
                        y_plumb = float(np.median(sp[:, 1]))
                        z_levels = np.linspace(z_top, z_bot, n_sd_bones + 1)
                        pts = [(x_plumb, y_plumb, float(zl)) for zl in z_levels]
                    else:
                        x_mid = float(cx_sd + sign * 0.5 * (x0 + x1))
                        y_mid = float(np.median(sp[:, 1]))
                        pts = [
                            (x_mid, y_mid, z_top),
                            (x_mid, y_mid, 0.5 * (z_top + z_bot)),
                            (x_mid, y_mid, z_bot),
                        ]
                    chain(
                        f"{seg_name}_{side}",
                        pts,
                        p_key,
                        "outfit_body",
                        {
                            "side_sign": sign,
                            "cx": cx_sd,
                            "x0": x0,
                            "x1": x1,
                            "arm_z": arm_z_sd,
                            "z_start_drop": z_start_drop,
                            "z_bot": z_bot,
                            "max_blend": sd_blend,
                            "furisode_mode": furisode,
                        },
                    )
                    if furisode:
                        log(f"furisode plumb chain {seg_name}_{side}: x={pts[0][0]:+.3f} y={pts[0][1]:+.3f} z=[{z_top:.3f}->{z_bot:.3f}] n_arm_verts={len(sp)}")

        # 9. Hoodie Drawstrings (detached cord islands + free-hanging lower cord tips, ZERO chest/logo distortion!)
        ds_cfg = physics.get("drawstrings", {})
        if ds_cfg.get("enabled", False) and outfit:
            obj_out = outfit[0]
            opts = world_coords_np(obj_out)
            ds_xmin = float(ds_cfg.get("x_min_m", 0.125 * sh_half_w))
            ds_xmax = float(ds_cfg.get("x_max_m", 0.48 * sh_half_w))
            ds_ztop_def = (float(neck_p.z) + 0.02 * torso_len) if neck_p is not None else (float(chest.z) + 0.55 * torso_len)
            ds_ztop = float(ds_cfg.get("z_top_m", ds_ztop_def))
            ds_zbot = float(ds_cfg.get("z_bot_m", float(chest.z) - 0.05 * torso_len))
            ds_blend = float(ds_cfg.get("weight_blend", 0.95))

            # Build 0.5mm welded connectivity on outfit_body to find detached cord islands & exact attachment heights
            me_out = obj_out.data
            E_out = np.empty(len(me_out.edges) * 2, dtype=np.int64)
            me_out.edges.foreach_get("vertices", E_out)
            E_out = E_out.reshape(-1, 2)
            n_out = len(opts)
            wmap = {}
            for vi in range(n_out):
                wk = (int(round(opts[vi, 0] * 2000.0)), int(round(opts[vi, 1] * 2000.0)), int(round(opts[vi, 2] * 2000.0)))
                wmap.setdefault(wk, []).append(vi)
            adj_out = [[] for _ in range(n_out)]
            for a, b in E_out:
                adj_out[int(a)].append(int(b))
                adj_out[int(b)].append(int(a))
            for grp in wmap.values():
                if len(grp) > 1:
                    g0 = grp[0]
                    for g1 in grp[1:]:
                        adj_out[g0].append(g1)
                        adj_out[g1].append(g0)

            visited_ds = np.zeros(n_out, dtype=bool)
            detached_cords = []
            for vi in range(n_out):
                if visited_ds[vi]:
                    continue
                if not (ds_xmin <= abs(opts[vi, 0] - chest.x) <= ds_xmax and opts[vi, 1] < chest.y - 0.025 and ds_zbot <= opts[vi, 2] <= ds_ztop):
                    continue
                comp = []
                stack = [vi]
                visited_ds[vi] = True
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    if len(comp) > 1200:
                        break
                    for nb in adj_out[cur]:
                        if not visited_ds[nb]:
                            visited_ds[nb] = True
                            stack.append(nb)
                if 40 <= len(comp) <= 1000:
                    cp = opts[comp]
                    x_span = float(cp[:, 0].max() - cp[:, 0].min())
                    z_span = float(cp[:, 2].max() - cp[:, 2].min())
                    if x_span < 0.032 and z_span >= 0.075 and float(cp[:, 1].min()) < chest.y - 0.035:
                        detached_cords.append(comp)

            for side, sign in (("L", left_sign), ("R", -left_sign)):
                # Prefer a clean detached cord island on this side
                matched = [
                    comp for comp in detached_cords
                    if (float(np.median(opts[comp, 0])) - chest.x) * sign > ds_xmin * 0.8
                ]
                if matched:
                    comp = max(matched, key=len)
                    cp = opts[comp]
                    z_hi = float(np.percentile(cp[:, 2], 96))
                    z_lo = float(np.percentile(cp[:, 2], 2))
                    zs = np.linspace(z_hi, z_lo, 4)
                    pts = []
                    for z_s in zs:
                        band = cp[np.abs(cp[:, 2] - z_s) < 0.022]
                        if len(band) >= 3:
                            pts.append((float(np.median(band[:, 0])), float(np.median(band[:, 1])), float(z_s)))
                        else:
                            pts.append((float(np.median(cp[:, 0])), float(np.median(cp[:, 1])), float(z_s)))
                    chain(
                        f"Drawstring_{side}",
                        pts,
                        chest_key,
                        "outfit_body",
                        {
                            "target_verts": comp,
                            "z_root": z_hi,
                            "z_tip": z_lo,
                            "detached": True,
                            "max_blend": ds_blend,
                        },
                    )
                    log(f"drawstring {side}: detached island n={len(comp)} z=[{z_lo:.3f},{z_hi:.3f}]")
                else:
                    # Fallback for a cord partially fused to the chest: isolate ONLY its free-hanging protruding lower segment!
                    sx_all = (opts[:, 0] - chest.x) * sign
                    zs_prof = np.linspace(ds_zbot, ds_ztop, 24)
                    ys_prof = []
                    for z0 in zs_prof:
                        nb_m = (((sx_all > 0.006) & (sx_all < ds_xmin + 0.004)) | ((sx_all > ds_xmax - 0.012) & (sx_all < ds_xmax + 0.015))) & (np.abs(opts[:, 2] - z0) < 0.014) & (opts[:, 1] < chest.y - 0.01)
                        ys_prof.append(float(np.percentile(opts[nb_m, 1], 15)) if nb_m.sum() >= 3 else float(chest.y - 0.06))
                    # Find cord centerline X in the lower hanging region
                    cand_m = (sx_all >= ds_xmin) & (sx_all <= ds_xmax) & (opts[:, 2] >= ds_zbot) & (opts[:, 2] <= ds_ztop) & (opts[:, 1] < chest.y - 0.03)
                    cand_idxs = np.flatnonzero(cand_m)
                    if len(cand_idxs) < 25:
                        continue
                    yc_cand = np.interp(opts[cand_idxs, 2], zs_prof, ys_prof)
                    protr = yc_cand - opts[cand_idxs, 1]
                    cord_idxs = cand_idxs[protr > 0.0018]
                    if len(cord_idxs) < 25:
                        continue
                    cord_set = set(int(i) for i in cord_idxs)
                    # Find the lowest Z where cord vertices bridge directly into the chest mesh
                    bridge_zs = []
                    for ci in cord_idxs:
                        for nb in adj_out[int(ci)]:
                            if nb not in cord_set:
                                bridge_zs.append(float(opts[nb, 2]))
                    z_lo = float(np.percentile(opts[cord_idxs, 2], 2))
                    z_attach = min(bridge_zs) if bridge_zs else float(np.percentile(opts[cord_idxs, 2], 95))
                    # Keep ONLY free-hanging vertices strictly below z_attach + 4mm (zero chest/HIEF distortion!)
                    free_verts = [int(i) for i in cord_idxs if opts[i, 2] <= z_attach + 0.004]
                    if len(free_verts) < 20 or (z_attach - z_lo) < 0.045:
                        continue
                    cp = opts[free_verts]
                    zs = np.linspace(z_attach, z_lo, 4)
                    pts = []
                    for z_s in zs:
                        band = cp[np.abs(cp[:, 2] - z_s) < 0.020]
                        if len(band) >= 3:
                            pts.append((float(np.median(band[:, 0])), float(np.median(band[:, 1])), float(z_s)))
                        else:
                            pts.append((float(np.median(cp[:, 0])), float(np.median(cp[:, 1])), float(z_s)))
                    chain(
                        f"Drawstring_{side}",
                        pts,
                        chest_key,
                        "outfit_body",
                        {
                            "target_verts": free_verts,
                            "z_root": z_attach,
                            "z_tip": z_lo,
                            "detached": False,
                            "max_blend": ds_blend,
                        },
                    )
                    log(f"drawstring {side}: free-hanging tip n={len(free_verts)} z=[{z_lo:.3f},{z_attach:.3f}]")

        # 10. Generic Free-Hanging 3D Skirt/Waist Pendants, Bow Ribbon Tails & Tassels (0.3mm welded true 3D islands!)
        sp_cfg = physics.get("skirt_pendants", {})
        if sp_cfg.get("enabled", False) and outfit:
            obj_out = outfit[0]
            opts = world_coords_np(obj_out)
            n_out = len(opts)
            if n_out > 0:
                weld_m = float(sp_cfg.get("weld_dist_m", 0.0003))
                min_verts = int(sp_cfg.get("min_verts", 45))
                max_verts = int(sp_cfg.get("max_verts", 900))
                min_dz = float(sp_cfg.get("min_dz_m", 0.068)) * h_scale
                max_dx = float(sp_cfg.get("max_dx_m", 0.185)) * h_scale
                min_aspect = float(sp_cfg.get("min_aspect", 1.15))
                z_min_lim = float(sp_cfg.get("z_min_m", 0.38)) * h_scale
                z_max_lim = float(sp_cfg.get("z_max_m", 1.12)) * h_scale
                long_dz = float(sp_cfg.get("long_dz_m", 0.12)) * h_scale
                bones_short = int(sp_cfg.get("bones_short", 2))
                bones_long = int(sp_cfg.get("bones_long", 3))
                max_chains = int(sp_cfg.get("max_chains", 8))
                sp_blend = float(sp_cfg.get("weight_blend", 1.0))
                exclude_straps = bool(sp_cfg.get("exclude_bottom_anchored_straps", True))
                clasp_margin = float(sp_cfg.get("clasp_margin_m", 0.015)) * h_scale

                # Positionally weld UV-split edges via exact 0.3mm spatial grid (strictly preserves main skirt shell!)
                me_out = obj_out.data
                E_out = np.empty(len(me_out.edges) * 2, dtype=np.int64)
                me_out.edges.foreach_get("vertices", E_out)
                E_out = E_out.reshape(-1, 2)
                inv_grid = 1.0 / max(weld_m, 1e-5)
                wmap_p: dict[tuple[int, int, int], list[int]] = {}
                for vi in range(n_out):
                    wk = (
                        int(round(float(opts[vi, 0]) * inv_grid)),
                        int(round(float(opts[vi, 1]) * inv_grid)),
                        int(round(float(opts[vi, 2]) * inv_grid)),
                    )
                    wmap_p.setdefault(wk, []).append(vi)
                adj_p = [[] for _ in range(n_out)]
                for a, b in E_out:
                    adj_p[int(a)].append(int(b))
                    adj_p[int(b)].append(int(a))
                for grp in wmap_p.values():
                    if len(grp) > 1:
                        g0 = grp[0]
                        for g1 in grp[1:]:
                            adj_p[g0].append(g1)
                            adj_p[g1].append(g0)

                visited_p = np.zeros(n_out, dtype=bool)
                raw_islands = []
                for vi in range(n_out):
                    if visited_p[vi]:
                        continue
                    comp = []
                    stack = [vi]
                    visited_p[vi] = True
                    while stack:
                        cur = stack.pop()
                        comp.append(cur)
                        for nb in adj_p[cur]:
                            if not visited_p[nb]:
                                visited_p[nb] = True
                                stack.append(nb)
                    if min_verts <= len(comp) <= max_verts:
                        cp = opts[comp]
                        x0, x1 = float(cp[:, 0].min()), float(cp[:, 0].max())
                        y0, y1 = float(cp[:, 1].min()), float(cp[:, 1].max())
                        z0, z1 = float(cp[:, 2].min()), float(cp[:, 2].max())
                        raw_islands.append({
                            "verts": comp,
                            "n": len(comp),
                            "x0": x0, "x1": x1, "dx": x1 - x0,
                            "y0": y0, "y1": y1, "dy": y1 - y0,
                            "z0": z0, "z1": z1, "dz": z1 - z0,
                        })

                # Separate rigid clasp/buckle islands (e.g. hip flower clasps) from dangling pendant candidates
                # Skip any island already owned by arm/furisode weights (sleeve charms stay on LowerArm/SleeveForearm!)
                arm_gidxs_p = {g.index for g in obj_out.vertex_groups if classify_group(g.name).startswith("arm_")}
                clasp_boxes = []
                cand_islands = []
                measured_layout = (skirt_surfaces or {}).get(obj_out.name)
                for isl in raw_islands:
                    if isl["z0"] < z_min_lim or isl["z1"] > z_max_lim:
                        continue
                    if measured_layout is not None:
                        members = isl["verts"]
                        if measured_layout["anatomical"][members].any() or measured_layout["cloth"][members].mean() >= 0.5:
                            continue
                    if arm_gidxs_p:
                        sample_vs = isl["verts"][::max(1, len(isl["verts"]) // 30)]
                        arm_frac = sum(
                            sum(g.weight for g in obj_out.data.vertices[vi_p].groups if g.group in arm_gidxs_p)
                            for vi_p in sample_vs
                        ) / max(len(sample_vs), 1)
                        if arm_frac >= 0.35:
                            continue
                    aspect = isl["dz"] / max(isl["dx"], isl["dy"], 1e-4)
                    if isl["dz"] >= min_dz and isl["dx"] <= max_dx and aspect >= min_aspect:
                        isl["aspect"] = aspect
                        cand_islands.append(isl)
                    elif isl["dx"] <= 0.14 * h_scale and isl["dz"] >= 0.025 * h_scale:
                        clasp_boxes.append(isl)

                # Filter out two-ended taut waist-to-hip chains/straps whose bottom tip terminates inside a rigid clasp!
                kept_islands = []
                for isl in cand_islands:
                    cp = opts[isl["verts"]]
                    bot_m = cp[:, 2] <= isl["z0"] + max(0.012, 0.15 * isl["dz"])
                    p_bot = cp[bot_m].mean(axis=0) if bot_m.any() else cp.mean(axis=0)
                    if exclude_straps and clasp_boxes:
                        anchored_bot = False
                        for cb in clasp_boxes:
                            if (
                                (cb["x0"] - clasp_margin) <= p_bot[0] <= (cb["x1"] + clasp_margin)
                                and (cb["y0"] - clasp_margin) <= p_bot[1] <= (cb["y1"] + clasp_margin)
                                and (cb["z0"] - clasp_margin) <= p_bot[2] <= (cb["z1"] + clasp_margin)
                            ):
                                anchored_bot = True
                                break
                        if anchored_bot:
                            log(f"skirt_pendants skip two-ended strap: verts={isl['n']} dZ={isl['dz']:.3f}m Z=[{isl['z0']:.3f},{isl['z1']:.3f}]")
                            continue
                    isl["score"] = isl["dz"] * math.sqrt(float(isl["n"]))
                    kept_islands.append(isl)

                kept_islands.sort(key=lambda d: (-d["score"], -d["n"], d["x0"]))
                kept_islands = kept_islands[:max_chains]

                # Gather existing SEC_Skirt_* bone world segments so skirt-zone pendants parent directly to their local moving pleat!
                skirt_bone_segs = []
                for sc in all_chains:
                    if not sc["label"].startswith("Skirt_"):
                        continue
                    for bname in sc["bones"]:
                        eb = edit.get(bname)
                        if eb is not None:
                            h_w = armature.matrix_world @ eb.head
                            t_w = armature.matrix_world @ eb.tail
                            skirt_bone_segs.append((bname, h_w, t_w))

                def _pt_seg_dist(pt: Vector, a: Vector, b: Vector) -> float:
                    ab = b - a
                    ab2 = ab.length_squared
                    if ab2 < 1e-10:
                        return (pt - a).length
                    t_s = max(0.0, min(1.0, (pt - a).dot(ab) / ab2))
                    return (pt - (a + ab * t_s)).length

                spine_p = landmark(armature, names, "spine") if "spine" in names else None
                all_pendant_vert_set = sorted({int(vi) for isl in kept_islands for vi in isl["verts"]})

                for p_idx, isl in enumerate(kept_islands):
                    cp = opts[isl["verts"]]
                    z_hi, z_lo, dz_i = isl["z1"], isl["z0"], isl["dz"]
                    top_m = cp[:, 2] >= z_hi - max(0.010, 0.15 * dz_i)
                    bot_m = cp[:, 2] <= z_lo + max(0.010, 0.15 * dz_i)
                    p_top = Vector(cp[top_m].mean(axis=0).tolist()) if top_m.any() else Vector(cp.mean(axis=0).tolist())
                    p_bot = Vector(cp[bot_m].mean(axis=0).tolist()) if bot_m.any() else Vector(cp.mean(axis=0).tolist())

                    n_bones = bones_long if dz_i >= long_dz else bones_short
                    zs_p = np.linspace(float(p_top.z), float(p_bot.z), n_bones + 1)
                    pts_p = []
                    for k_p, z_s in enumerate(zs_p):
                        if k_p == 0:
                            pts_p.append((float(p_top.x), float(p_top.y), float(p_top.z)))
                        elif k_p == len(zs_p) - 1:
                            pts_p.append((float(p_bot.x), float(p_bot.y), float(p_bot.z)))
                        else:
                            band = cp[np.abs(cp[:, 2] - z_s) < max(0.014, 0.25 * dz_i / n_bones)]
                            if len(band) >= 3:
                                pts_p.append((float(np.median(band[:, 0])), float(np.median(band[:, 1])), float(z_s)))
                            else:
                                frac = k_p / float(n_bones)
                                lerp_p = p_top.lerp(p_bot, frac)
                                pts_p.append((float(lerp_p.x), float(lerp_p.y), float(lerp_p.z)))

                    # Natural parent bone: nearest SEC_Skirt_* pleat bone in skirt zone, else spine/hips on corset/waist
                    if float(p_top.z) < float(hips.z) + 0.04 * h_scale and skirt_bone_segs:
                        parent_ref = min(skirt_bone_segs, key=lambda s: _pt_seg_dist(p_top, s[1], s[2]))[0]
                    elif spine_p is not None and float(p_top.z) >= float(spine_p.z) - 0.015 * h_scale:
                        parent_ref = "spine"
                    else:
                        parent_ref = "hips"

                    t_pos_keys = sorted({
                        (int(round(float(opts[int(vi), 0]) * 4000.0)), int(round(float(opts[int(vi), 1]) * 4000.0)), int(round(float(opts[int(vi), 2]) * 4000.0)))
                        for vi in isl["verts"]
                    })
                    chain(
                        f"Pendant_{p_idx}",
                        pts_p,
                        parent_ref,
                        "outfit_body",
                        {
                            "target_verts": [int(vi) for vi in isl["verts"]],
                            "target_pos_keys": t_pos_keys,
                            "all_pendant_verts": all_pendant_vert_set,
                            "z_top": float(z_hi),
                            "z_bot": float(z_lo),
                            "dz": float(dz_i),
                            "max_blend": sp_blend,
                        },
                    )
                    log(
                        f"skirt_pendant Pendant_{p_idx}: verts={isl['n']} bones={n_bones} dZ={dz_i:.3f}m "
                        f"parent={parent_ref} Z=[{z_lo:.3f},{z_hi:.3f}] X=[{isl['x0']:+.3f},{isl['x1']:+.3f}]"
                    )

    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    for driver_name, (source_name, influence) in skirt_drivers.items():
        constraint = armature.pose.bones[driver_name].constraints.new("COPY_ROTATION")
        constraint.name = "Skirt thigh clearance"
        constraint.target = armature
        constraint.subtarget = source_name
        constraint.owner_space = "LOCAL"
        constraint.target_space = "LOCAL"
        constraint.mix_mode = "ADD"
        constraint.influence = influence
    bpy.context.view_layer.update()
    return all_chains


def add_scoped_secondary_weights(module_objects, armature, chains, names, max_blend=0.82, skirt_surfaces=None):
    """Region-scoped smooth Gaussian secondary weights (NEVER hijacks bodice, sleeves, socks, or boots!)."""
    if not chains:
        return 0
    head = landmark(armature, names, "head")
    hips = landmark(armature, names, "hips")
    chest = landmark(armature, names, "upperChest" if "upperChest" in names else "chest")
    changed = 0

    def apply_to_vertex(obj, vertex, sec_weights: dict[str, float], blend_factor: float):
        if blend_factor <= 1e-4 or not sec_weights:
            return False
        existing_groups = [(obj.vertex_groups[g.group], g.weight) for g in vertex.groups]
        combined = {grp.name: w * (1.0 - blend_factor) for grp, w in existing_groups}
        for k, v in sec_weights.items():
            combined[k] = combined.get(k, 0.0) + v * blend_factor
        combined = soft_top4_dict(combined)
        for grp, _w in existing_groups:
            if grp.name not in combined:
                grp.remove([vertex.index])
        for k, v in combined.items():
            grp = obj.vertex_groups.get(k) or obj.vertex_groups.new(name=k)
            grp.add([vertex.index], v, "REPLACE")
        return True

    ear_chains = [c for c in chains if c["label"].startswith("Ear_")]
    braid_chains = [c for c in chains if c["label"].startswith("Braid_")]
    ahoge_chains = [c for c in chains if c["label"] == "Ahoge"]
    hairclip_chains = [c for c in chains if c["label"].startswith("Hairclip")]
    hair_ornament_chains = [c for c in chains if c["label"].startswith("HairOrnament_")]
    sideburn_chains = [c for c in chains if c["label"].startswith("Sideburn_")]
    bob_hair_chains = [c for c in chains if c["label"].startswith("BobHair_")]
    bangs_chains = [c for c in chains if c["label"].startswith("Bangs_")]
    wing_chains = [c for c in chains if c["label"].startswith("Wing_")]
    skirt_chains = [c for c in chains if c["label"].startswith("Skirt_")]
    tail_chains = [c for c in chains if c["label"] == "Tail"]
    bow_chains = [c for c in chains if c["label"].startswith("Bow_")]
    back_bow_chains = [c for c in chains if c["label"].startswith("BackBow_")]
    back_hood_chains = [c for c in chains if c["label"] == "BackHood"]
    hoodie_hem_chains = [c for c in chains if c["label"].startswith("HoodieHem_")]
    sleeve_drape_chains = [c for c in chains if c["label"].startswith("SleeveUpper_") or c["label"].startswith("SleeveForearm_") or c["label"].startswith("SleeveOuter_")]
    drawstring_chains = [c for c in chains if c["label"].startswith("Drawstring_")]
    pendant_chains = [c for c in chains if c["label"].startswith("Pendant_")]

    ear_owned_verts: set[tuple[str, int]] = set()

    def _dist_to_polyline(pt: Vector, poly: list[Vector]) -> float:
        best = 1e9
        for a, b in zip(poly[:-1], poly[1:]):
            ab = b - a
            ab2 = ab.length_squared
            if ab2 < 1e-10:
                d = (pt - a).length
            else:
                t = max(0.0, min(1.0, (pt - a).dot(ab) / ab2))
                d = (pt - (a + ab * t)).length
            if d < best:
                best = d
        return best

    # 1. Ears -> upright ears above ear_base_z (strictly outboard of ear_x_min & inside ear polyline tube!) OR lateral ears outside root_x within [z_floor, z_cap]
    if ear_chains:
        ear_mod = ear_chains[0]["scope_module"]
        if ear_chains[0]["scope_meta"].get("orientation") == "lateral":
            root_x = float(ear_chains[0]["scope_meta"]["root_x"])
            z_floor = float(ear_chains[0]["scope_meta"]["z_floor"])
            z_cap = float(ear_chains[0]["scope_meta"]["z_cap"])
            ear_blend = float(ear_chains[0]["scope_meta"].get("max_blend", max_blend))
            tube_r = float(ear_chains[0]["scope_meta"].get("tube_radius_m", 0.062))

            for obj in module_objects.get(ear_mod, []):
                pts_w = world_coords_np(obj)
                for vi, w_arr in enumerate(pts_w):
                    if float(w_arr[2]) > z_cap or float(w_arr[2]) < z_floor:
                        continue
                    dx_abs = abs(float(w_arr[0]) - head.x)
                    if dx_abs <= root_x:
                        continue
                    w = Vector(w_arr)
                    matching = [c for c in ear_chains if (w.x - head.x) * c["scope_meta"]["side_sign"] > 0]
                    if not matching:
                        continue
                    c = matching[0]
                    poly = [Vector(p) for p in c["points"]]
                    if _dist_to_polyline(w, poly) > tube_r:
                        continue
                    t_x = max(0.0, min(1.0, (dx_abs - root_x) / 0.036))
                    ramp = t_x * t_x * (3.0 - 2.0 * t_x)
                    pts = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
                    sigma = 0.055
                    sw = {b: math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)) for b, p in pts}
                    tot = sum(sw.values())
                    if tot > 1e-8 and apply_to_vertex(obj, obj.data.vertices[vi], {b: val / tot for b, val in sw.items()}, ramp * ear_blend):
                        changed += 1
                        if ramp > 0.25:
                            ear_owned_verts.add((obj.name, vi))
        else:
            ear_base_z = float(ear_chains[0]["scope_meta"]["ear_base_z"])
            ear_x_min = float(ear_chains[0]["scope_meta"].get("x_min", 0.052))
            ear_tube_r = float(ear_chains[0]["scope_meta"].get("tube_radius_m", 0.068))
            ear_blend = float(ear_chains[0]["scope_meta"].get("max_blend", min(0.78, max_blend)))
            for obj in module_objects.get(ear_mod, []):
                pts_w = world_coords_np(obj)
                for vi, w_arr in enumerate(pts_w):
                    if w_arr[2] <= ear_base_z:
                        continue
                    if abs(float(w_arr[0]) - head.x) < ear_x_min:
                        continue
                    w = Vector(w_arr)
                    matching = [c for c in ear_chains if (w.x - head.x) * c["scope_meta"]["side_sign"] > ear_x_min]
                    if not matching:
                        continue
                    c = matching[0]
                    poly = [Vector(p) for p in c["points"]]
                    if _dist_to_polyline(w, poly) > ear_tube_r:
                        continue
                    t_z = min(1.0, (w.z - ear_base_z) / 0.048)
                    ramp = t_z * t_z * (3.0 - 2.0 * t_z)
                    pts = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
                    sigma = 0.055
                    sw = {b: math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)) for b, p in pts}
                    tot = sum(sw.values())
                    if tot > 1e-8 and apply_to_vertex(obj, obj.data.vertices[vi], {b: val / tot for b, val in sw.items()}, ramp * ear_blend):
                        changed += 1
                        ear_owned_verts.add((obj.name, vi))

    # 1B. Twin Side Braids / Lateral Fin Ears -> strictly outside skull root_x and inside [z_floor, z_cap]
    if braid_chains:
        braid_mod = braid_chains[0]["scope_module"]
        root_x = float(braid_chains[0]["scope_meta"]["root_x"])
        z_cap = float(braid_chains[0]["scope_meta"]["z_cap"])
        z_floor = float(braid_chains[0]["scope_meta"].get("z_floor", -1e6))
        for obj in module_objects.get(braid_mod, []):
            pts_w = world_coords_np(obj)
            for vi, w_arr in enumerate(pts_w):
                if float(w_arr[2]) >= z_cap or float(w_arr[2]) <= z_floor:
                    continue
                dx_abs = abs(float(w_arr[0]) - head.x)
                if dx_abs <= root_x:
                    continue
                w = Vector(w_arr)
                ramp = min(1.0, (dx_abs - root_x) / 0.055)
                matching = [c for c in braid_chains if (w.x - head.x) * c["scope_meta"]["side_sign"] > 0]
                if not matching:
                    continue
                c = matching[0]
                pts = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
                sigma = 0.070
                sw = {b: math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)) for b, p in pts}
                tot = sum(sw.values())
                if tot > 1e-8 and apply_to_vertex(obj, obj.data.vertices[vi], {b: val / tot for b, val in sw.items()}, ramp * max_blend):
                    changed += 1

    # 1B2. Top Ahoge -> strictly topologically scoped ahoge strand (NEVER hijacks cat/fox/bunny ear tips!)
    if ahoge_chains:
        c = ahoge_chains[0]
        ah_mod = c["scope_module"]
        z_min = float(c["scope_meta"]["z_min"])
        ah_blend = float(c["scope_meta"].get("max_blend", 0.92))
        ah_tube_r = float(c["scope_meta"].get("tube_radius_m", 0.045))
        ah_tmap = c["scope_meta"].get("target_verts") or {}
        poly_ah = [Vector(p) for p in c["points"]]
        pts = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
        sigma = 0.048
        for obj in module_objects.get(ah_mod, []):
            pts_w = world_coords_np(obj)
            t_set = set(ah_tmap.get(obj.name, [])) if ah_tmap else None
            iter_vis = sorted(t_set) if t_set is not None else range(len(pts_w))
            for vi in iter_vis:
                if (obj.name, vi) in ear_owned_verts:
                    continue
                w_arr = pts_w[vi]
                if float(w_arr[2]) <= z_min:
                    continue
                w = Vector(w_arr)
                if _dist_to_polyline(w, poly_ah) > ah_tube_r:
                    continue
                d_root = (w - pts[0][1]).length
                ramp = max(min(1.0, (w.z - z_min) / 0.024) ** 1.1, min(1.0, d_root / 0.045))
                sw = {b: math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)) for b, p in pts}
                tot = sum(sw.values())
                if tot > 1e-8 and apply_to_vertex(obj, obj.data.vertices[vi], {b: val / tot for b, val in sw.items()}, ramp * ah_blend):
                    changed += 1

    # 1C. Standalone Hairclip -> 100% rigid single-hinge bounce on Hairclip_Physics ONLY (zero plaque shear, zero hair pull!)
    if hairclip_chains and "hairclip" in module_objects:
        c = hairclip_chains[0]
        clip_bone = c["bones"][0]
        for obj in module_objects["hairclip"]:
            obj.vertex_groups.clear()
            vg = obj.vertex_groups.new(name=clip_bone)
            n_v = len(obj.data.vertices)
            vg.add(list(range(n_v)), 1.0, "REPLACE")
            changed += n_v

    # 1C2. Embedded Headwear Dangling Ornaments -> rigid-per-bead/star jewelry weighting (zero bead/star stretch, exclusive from hair!)
    hair_ornament_owned_verts: set[tuple[str, int]] = set()
    if hair_ornament_chains:
        head_bone_name = names.get("head", "J_Bip_C_Head")
        for c in hair_ornament_chains:
            hm = c["scope_meta"]
            ho_mod = c["scope_module"]
            target_obj = next((o for o in module_objects.get(ho_mod, []) if o.name == hm.get("obj_name")), None)
            if target_obj is None:
                continue
            z_root = float(hm["z_root"])
            z_bot = float(hm["z_bot"])
            dz_ho = max(z_root - z_bot, 0.04)
            ho_blend = float(hm.get("max_blend", 0.96))
            pts_ho = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
            sigma_ho = max(0.028, 0.55 * dz_ho / max(len(pts_ho), 1))
            for s_isl in hm.get("sub_islands", []):
                vs_s = s_isl["verts"]
                ctr_s = Vector(s_isl["ctr"])
                # Lock top clip plaque strictly to Head; swing every bead & dangling star below z_root cleanly!
                if ctr_s.z >= z_root + 0.004:
                    combined = {head_bone_name: 1.0}
                else:
                    t_drop = max(0.0, min(1.0, (z_root - ctr_s.z) / max(0.045, 0.30 * dz_ho)))
                    blend_s = (t_drop * t_drop * (3.0 - 2.0 * t_drop)) * ho_blend
                    sw = {b: math.exp(-((ctr_s - p).length ** 2) / (2.0 * sigma_ho * sigma_ho)) for b, p in pts_ho}
                    tot = sum(sw.values())
                    if tot > 1e-8 and blend_s > 0.02:
                        combined = {b: (val / tot) * blend_s for b, val in sw.items()}
                        if (1.0 - blend_s) > 1e-4:
                            combined[head_bone_name] = combined.get(head_bone_name, 0.0) + (1.0 - blend_s)
                        combined = soft_top4_dict(combined)
                    else:
                        combined = {head_bone_name: 1.0}
                for vi_s in vs_s:
                    v_obj = target_obj.data.vertices[int(vi_s)]
                    for g in list(v_obj.groups):
                        g_ref = target_obj.vertex_groups[g.group]
                        if g_ref.name not in combined:
                            g_ref.remove([int(vi_s)])
                    for k_b, v_w in combined.items():
                        vg = target_obj.vertex_groups.get(k_b) or target_obj.vertex_groups.new(name=k_b)
                        vg.add([int(vi_s)], float(v_w), "REPLACE")
                    hair_ornament_owned_verts.add((target_obj.name, int(vi_s)))
                    changed += 1

    # 1D. Face-Framing Sideburns -> strictly front-lateral lower cheek locks (100% exclusive ownership — NEVER hijacked by BobHair!)
    sideburn_owned_verts: set[tuple[str, int]] = set()
    if sideburn_chains:
        sb_mod = sideburn_chains[0]["scope_module"]
        root_z = float(sideburn_chains[0]["scope_meta"]["root_z"])
        x_min = float(sideburn_chains[0]["scope_meta"]["x_min"])
        x_max = float(sideburn_chains[0]["scope_meta"]["x_max"])
        y_max = float(sideburn_chains[0]["scope_meta"]["y_max"])
        sb_blend = min(0.90, max_blend + 0.08)
        sb_counts = {}
        for obj in module_objects.get(sb_mod, []):
            pts_w = world_coords_np(obj)
            for vi, w_arr in enumerate(pts_w):
                if (obj.name, vi) in ear_owned_verts or (obj.name, vi) in hair_ornament_owned_verts:
                    continue
                if float(w_arr[2]) >= root_z or float(w_arr[1]) >= y_max:
                    continue
                # Optional: keep one-sided left-temple decorative ribbon/tassel rigidly locked to J_Bip_C_Head (zero tassel shear!)
                if bool(sideburn_chains[0]["scope_meta"].get("lock_left_temple_ornament", False)) and (float(w_arr[0]) - head.x) > 0.082 and float(w_arr[2]) > (head.z - 0.085) and float(w_arr[1]) < (head.y + 0.025):
                    continue
                w = Vector(w_arr)
                matching = [
                    c for c in sideburn_chains
                    if x_min < (w.x - head.x) * c["scope_meta"]["side_sign"] < x_max
                ]
                if not matching:
                    continue
                c = matching[0]
                ramp = min(1.0, (root_z - w.z) / 0.055) ** 1.25
                pts = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
                sigma = 0.062
                sw = {b: math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)) for b, p in pts}
                tot = sum(sw.values())
                if tot > 1e-8 and apply_to_vertex(obj, obj.data.vertices[vi], {b: val / tot for b, val in sw.items()}, ramp * sb_blend):
                    changed += 1
                    sideburn_owned_verts.add((obj.name, vi))
                    sb_counts[c["label"]] = sb_counts.get(c["label"], 0) + 1
        log(f"sideburn_exclusive_weights: {sb_counts} total={len(sideburn_owned_verts)}")

    # 1E. Rear & Side Bob / Long Curly Hair Curtain -> smooth lower-hair bounce around back & sides (NEVER hijacks front Sideburns!)
    if bob_hair_chains:
        bob_mod = bob_hair_chains[0]["scope_module"]
        bmeta = bob_hair_chains[0]["scope_meta"]
        root_z = float(bmeta["root_z"])
        y_min = float(bmeta["y_min"])
        lower_full_wrap_z = float(bmeta.get("lower_full_wrap_z", head.z - 0.06))
        is_long_hair = bool(bmeta.get("is_long_hair", False))
        bob_blend = float(bmeta.get("max_blend", 0.80))
        all_bob_pts = [(c["bones"][i], Vector(c["points"][i])) for c in bob_hair_chains for i in range(len(c["bones"]))]
        sigma = 0.095 if is_long_hair else 0.072
        z_ramp_len = 0.068 if is_long_hair else 0.088
        for obj in module_objects.get(bob_mod, []):
            pts_w = world_coords_np(obj)
            for vi, w_arr in enumerate(pts_w):
                if (obj.name, vi) in ear_owned_verts or (obj.name, vi) in sideburn_owned_verts or (obj.name, vi) in hair_ornament_owned_verts:
                    continue
                wz = float(w_arr[2])
                wy = float(w_arr[1])
                wx = float(w_arr[0])
                if wz >= root_z:
                    continue
                # Never let back-hair BobHair wrap onto front-of-chest tendril vertices!
                sb_guard_x = max(0.135, float(sideburn_chains[0]["scope_meta"].get("x_max", 0.135))) if sideburn_chains else 0.135
                if sideburn_chains and wy < (head.y - 0.012) and abs(wx - head.x) < sb_guard_x:
                    continue
                t_wrap = min(1.0, max(0.0, (lower_full_wrap_z - wz) / 0.055)) if is_long_hair else 0.0
                if wy < y_min and t_wrap <= 0.01:
                    continue
                t_z = min(1.0, (root_z - wz) / z_ramp_len) ** (1.15 if is_long_hair else 1.35)
                t_y = max(min(1.0, max(0.0, (wy - y_min) / 0.025)), t_wrap)
                blend_f = t_z * t_y * bob_blend
                if blend_f <= 0.02:
                    continue
                w = Vector(w_arr)
                scored = sorted(((math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)), b) for b, p in all_bob_pts), reverse=True)[:4]
                tot = sum(s for s, _ in scored)
                if tot > 1e-8:
                    sw = {b: s / tot for s, b in scored if s > 1e-6}
                    if apply_to_vertex(obj, obj.data.vertices[vi], sw, blend_f):
                        changed += 1


    # 1F. Front Wispy Bangs Tips -> delicate micro-flutter on lower front bangs only (forehead root stays locked!)
    if bangs_chains:
        bg_mod = bangs_chains[0]["scope_module"]
        gmeta = bangs_chains[0]["scope_meta"]
        root_z = float(gmeta["root_z"])
        min_z = float(gmeta["min_z"])
        x_max = float(gmeta["x_max"])
        y_max = float(gmeta["y_max"])
        bg_blend = float(gmeta.get("max_blend", 0.45))
        all_bg_pts = [(c["bones"][i], Vector(c["points"][i])) for c in bangs_chains for i in range(len(c["bones"]))]
        sigma = 0.042
        for obj in module_objects.get(bg_mod, []):
            pts_w = world_coords_np(obj)
            for vi, w_arr in enumerate(pts_w):
                wz = float(w_arr[2])
                wy = float(w_arr[1])
                ax = abs(float(w_arr[0]) - head.x)
                if wz >= root_z or wz <= min_z or wy >= y_max or ax >= x_max:
                    continue
                t_z = min(1.0, (root_z - wz) / 0.055) ** 1.4
                t_x = min(1.0, (x_max - ax) / 0.014)
                t_y = min(1.0, (y_max - wy) / 0.015)
                blend_f = t_z * t_x * t_y * bg_blend
                if blend_f <= 0.02:
                    continue
                w = Vector(w_arr)
                scored = sorted(((math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)), b) for b, p in all_bg_pts), reverse=True)[:3]
                tot = sum(s for s, _ in scored)
                if tot > 1e-8:
                    sw = {b: s / tot for s, b in scored if s > 1e-6}
                    if apply_to_vertex(obj, obj.data.vertices[vi], sw, blend_f):
                        changed += 1


    # 2. Wings -> wings module smoothly anchored at roots with full outer-lobe mobility
    if wing_chains and "wings" in module_objects:
        wing_blend = min(0.95, max_blend + 0.13)
        for obj in module_objects["wings"]:
            pts_w = world_coords_np(obj)
            for vi, w_arr in enumerate(pts_w):
                dx = abs(float(w_arr[0]) - chest.x)
                if dx < 0.018:
                    continue
                w = Vector(w_arr)
                ramp = min(1.0, (dx - 0.018) / 0.052)
                matching = [c for c in wing_chains if (w.x - chest.x) * c["scope_meta"]["side_sign"] >= 0]
                if not matching:
                    continue
                c = matching[0]
                pts = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
                sigma = 0.078
                sw = {b: math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)) for b, p in pts}
                tot = sum(sw.values())
                if tot > 1e-8 and apply_to_vertex(obj, obj.data.vertices[vi], {b: val / tot for b, val in sw.items()}, ramp * wing_blend):
                    changed += 1

    # 3. Skirt -> ONLY flared skirt bell band in outfit_body (never hijacks interior leg/stocking vertices!)
    if skirt_chains and "outfit_body" in module_objects:
        smeta = skirt_chains[0]["scope_meta"]
        z_waist = smeta["z_waist"]
        z_hem = smeta["z_hem"]
        skirt_span = max(z_waist - z_hem, 0.12)
        is_long_sk = bool(smeta.get("is_long_skirt", False))
        sk_leg_follow = float(smeta.get("skirt_leg_follow", 0.0))
        pure_spring_long = is_long_sk and (sk_leg_follow <= 0.15)
        sk_blend_base = float(smeta.get("max_blend", 0.95 if pure_spring_long else (min(0.84, max_blend) if is_long_sk else max_blend)))
        all_skirt_pts = [(c["bones"][i], Vector(c["points"][i])) for c in skirt_chains for i in range(len(c["bones"]))]
        sigma = 0.245 if is_long_sk else 0.11
        r_inner = 0.040 if pure_spring_long else 0.095
        r_ramp = 0.035 if pure_spring_long else 0.060
        for obj in module_objects["outfit_body"]:
            if obj.name in (skirt_surfaces or {}):
                continue  # The measured shell uses a continuous ring chart below.
            pts_w = world_coords_np(obj)
            leg_gidxs = {g.index for g in obj.vertex_groups if classify_group(g.name).startswith("leg_")}
            arm_gidxs = {g.index for g in obj.vertex_groups if classify_group(g.name).startswith("arm_")}
            hips_gidxs = {g.index for g in obj.vertex_groups if "hips" in g.name.lower()}
            for vi, w_arr in enumerate(pts_w):
                z = float(w_arr[2])
                if z > z_waist or z < z_hem - 0.03:
                    continue
                r_xy = math.hypot(float(w_arr[0]) - hips.x, float(w_arr[1]) - hips.y)
                if r_xy < r_inner:
                    continue
                v_grps = obj.data.vertices[vi].groups
                # Strict domain guards: NEVER let SEC_Skirt hijack hanging furisode sleeves OR bare legs/socks!
                if arm_gidxs:
                    w_arm = sum(g.weight for g in v_grps if g.group in arm_gidxs)
                    if w_arm > 0.20:
                        continue
                if leg_gidxs:
                    w_leg = sum(g.weight for g in v_grps if g.group in leg_gidxs)
                    w_hip = sum(g.weight for g in v_grps if g.group in hips_gidxs)
                    if (w_leg > 0.45 and w_hip < 0.30) or (w_leg > 0.88 and w_hip < 0.04 and r_xy < 0.165):
                        continue
                z_ramp_frac = 0.24 if pure_spring_long else (0.38 if is_long_sk else 0.65)
                t_z = max(0.0, min(1.0, (z_waist - z) / (skirt_span * z_ramp_frac)))
                t_r = max(0.0, min(1.0, (r_xy - r_inner) / r_ramp))
                sk_blend_max = sk_blend_base
                # Only reduce front SEC_Skirt blend when legacy skirt_leg_follow > 0.15 is explicitly enabled!
                if is_long_sk and sk_leg_follow > 0.15 and float(w_arr[1]) < hips.y + 0.04:
                    t_front_y = max(0.0, min(1.0, ((hips.y + 0.04) - float(w_arr[1])) / 0.12))
                    sk_blend_max *= (1.0 - 0.94 * t_front_y)
                blend_f = t_z * t_r * sk_blend_max
                if blend_f <= 0.02:
                    continue
                w = Vector(w_arr)
                scored = sorted(((math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)), b) for b, p in all_skirt_pts), reverse=True)[:4]
                tot = sum(s for s, _ in scored)
                if tot > 1e-8:
                    sw = {b: s / tot for s, b in scored if s > 1e-6}
                    if apply_to_vertex(obj, obj.data.vertices[vi], sw, blend_f):
                        changed += 1


    # 4. Tail -> either dedicated tail module (curved smooth root-to-tip ramp or compact) or embedded rear tail bulge
    if tail_chains:
        c = tail_chains[0]
        pts = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
        if not c["scope_meta"].get("embedded") and "tail" in module_objects:
            is_curved = bool(c["scope_meta"].get("curved", False))
            p_root = Vector(c["scope_meta"]["p_root"]) if is_curved else None
            t_len = float(c["scope_meta"].get("tail_len", 0.35))
            t_blend = float(c["scope_meta"].get("max_blend", 0.88))
            sigma_t = max(0.065, t_len * 0.24) if is_curved else 0.05
            for obj in module_objects["tail"]:
                pts_w = world_coords_np(obj)
                for vi, w_arr in enumerate(pts_w):
                    w = Vector(w_arr)
                    if is_curved and p_root is not None:
                        d_r = (w - p_root).length
                        # Lock root cap (first 10% of tail length) cleanly to hips so it NEVER detaches from under bow!
                        ramp = max(0.0, min(1.0, (d_r - 0.08 * t_len) / max(0.24 * t_len, 0.04)))
                        blend_here = ramp * t_blend
                        if blend_here <= 0.02:
                            continue
                    else:
                        blend_here = 0.85
                    sw = {b: math.exp(-((w - p).length ** 2) / (2 * sigma_t * sigma_t)) for b, p in pts}
                    tot = sum(sw.values())
                    if tot > 1e-8 and apply_to_vertex(obj, obj.data.vertices[vi], {b: val / tot for b, val in sw.items()}, blend_here):
                        changed += 1
        elif c["scope_meta"].get("embedded") and "outfit_body" in module_objects:
            tc = Vector(c["scope_meta"]["center"])
            rad = float(c["scope_meta"]["radius"])
            root_y = float(c["scope_meta"]["root_y"])
            for obj in module_objects["outfit_body"]:
                pts_w = world_coords_np(obj)
                for vi, w_arr in enumerate(pts_w):
                    w = Vector(w_arr)
                    if w.y < root_y - 0.005 or (w - tc).length > rad * 1.25:
                        continue
                    ramp = max(0.0, min(1.0, (w.y - root_y) / max(rad * 0.7, 0.025)))
                    sw = {b: math.exp(-((w - p).length ** 2) / (2 * 0.045 * 0.045)) for b, p in pts}
                    tot = sum(sw.values())
                    if tot > 1e-8 and apply_to_vertex(obj, obj.data.vertices[vi], {b: val / tot for b, val in sw.items()}, ramp * 0.85):
                        changed += 1

    # 5B. Back Waist Bow Ribbons -> strictly protruding rear bow tails behind hips
    if back_bow_chains and "outfit_body" in module_objects:
        bmeta = back_bow_chains[0]["scope_meta"]
        z_top = float(bmeta["z_top"])
        z_bot = float(bmeta["z_bot"])
        y_min = float(bmeta["y_min"])
        x_max = float(bmeta["x_max"])
        bb_blend = float(bmeta.get("max_blend", 0.60))
        all_bb_pts = [(c["bones"][i], Vector(c["points"][i])) for c in back_bow_chains for i in range(len(c["bones"]))]
        sigma = 0.065
        for obj in module_objects["outfit_body"]:
            pts_w = world_coords_np(obj)
            for vi, w_arr in enumerate(pts_w):
                wz, wy = float(w_arr[2]), float(w_arr[1])
                ax = abs(float(w_arr[0]) - hips.x)
                if wz > z_top or wz < z_bot - 0.02 or wy < y_min or ax > x_max:
                    continue
                t_z = max(0.0, min(1.0, (z_top - wz) / max((z_top - z_bot) * 0.65, 0.06)))
                t_y = max(0.0, min(1.0, (wy - y_min) / 0.032))
                blend_f = (t_z ** 1.2) * t_y * bb_blend
                if blend_f <= 0.03:
                    continue
                w = Vector(w_arr)
                scored = sorted(((math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)), b) for b, p in all_bb_pts), reverse=True)[:4]
                tot = sum(s for s, _ in scored)
                if tot > 1e-8:
                    sw = {b: s / tot for s, b in scored if s > 1e-6}
                    if apply_to_vertex(obj, obj.data.vertices[vi], sw, blend_f):
                        changed += 1


    # 5. Front Collar Bow & Hanging Ribbon Tails -> strictly protruding front bow vertices on outfit_body
    if bow_chains and "outfit_body" in module_objects:
        bmeta = bow_chains[0]["scope_meta"]
        z_top = float(bmeta["z_top"])
        z_bot = float(bmeta["z_bot"])
        bow_span = max(z_top - z_bot, 0.10)
        prof = sorted(bmeta["flank_profile"], key=lambda item: item[0])
        prof_z = np.array([item[0] for item in prof], dtype=np.float64)
        prof_y = np.array([item[1] for item in prof], dtype=np.float64)
        all_bow_pts = [(c["bones"][i], Vector(c["points"][i])) for c in bow_chains for i in range(len(c["bones"]))]
        sigma = 0.055
        bow_blend = min(0.92, max_blend + 0.10)
        for obj in module_objects["outfit_body"]:
            pts_w = world_coords_np(obj)
            for vi, w_arr in enumerate(pts_w):
                z = float(w_arr[2])
                if z > z_top + 0.012 or z < z_bot - 0.012:
                    continue
                ax = abs(float(w_arr[0]) - chest.x)
                if ax > 0.092:
                    continue
                t_x = max(0.0, min(1.0, (0.092 - ax) / 0.028))
                fy = float(np.interp(z, prof_z, prof_y))
                protrude = (fy - 0.011) - float(w_arr[1])
                if protrude <= 0.0:
                    continue
                t_y = min(1.0, protrude / 0.032)
                # Keep upper collar bow knot anchored; ramp secondary motion smoothly down the hanging tails
                z_frac = (z_top - z) / bow_span
                if z_frac <= 0.22:
                    continue
                t_z = max(0.0, min(1.0, (z_frac - 0.22) / 0.55))
                blend_f = t_x * t_y * (t_z * t_z) * min(0.58, bow_blend)
                if blend_f <= 0.03:
                    continue
                w = Vector(w_arr)
                scored = sorted(((math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)), b) for b, p in all_bow_pts), reverse=True)[:4]
                tot = sum(s for s, _ in scored)
                if tot > 1e-8:
                    sw = {b: s / tot for s, b in scored if s > 1e-6}
                    if apply_to_vertex(obj, obj.data.vertices[vi], sw, blend_f):
                        changed += 1


    # 6. Draped Back Hood -> soft heavy-fleece bounce strictly on rear hood pouch (zero collar or front distortion!)
    if back_hood_chains and "outfit_body" in module_objects:
        c = back_hood_chains[0]
        hmeta = c["scope_meta"]
        root_y = float(hmeta["root_y"])
        x_max = float(hmeta["x_max"])
        z_top = float(hmeta["z_top"])
        z_bot = float(hmeta["z_bot"])
        hood_blend = float(hmeta.get("max_blend", 0.62))
        z_span = max(z_top - z_bot, 0.08)
        pts = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
        sigma = 0.075
        for obj in module_objects["outfit_body"]:
            pts_w = world_coords_np(obj)
            for vi, w_arr in enumerate(pts_w):
                wy = float(w_arr[1])
                wz = float(w_arr[2])
                ax = abs(float(w_arr[0]) - chest.x)
                if wy <= root_y or ax >= x_max or wz < z_bot - 0.025 or wz > z_top + 0.015:
                    continue
                t_y = min(1.0, (wy - root_y) / 0.032)
                t_x = min(1.0, (x_max - ax) / 0.035)
                t_z = min(1.0, max(0.0, (z_top - wz) / (z_span * 0.65)))
                blend_f = t_y * t_x * (t_z ** 1.15) * hood_blend
                if blend_f <= 0.02:
                    continue
                w = Vector(w_arr)
                sw = {b: math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)) for b, p in pts}
                tot = sum(sw.values())
                if tot > 1e-8 and apply_to_vertex(obj, obj.data.vertices[vi], {b: val / tot for b, val in sw.items()}, blend_f):
                    changed += 1

    # 7. Oversized Hoodie Hem -> soft lower-body fleece sway with bottom shorts-seam taper (ZERO hem tear!)
    if hoodie_hem_chains and "outfit_body" in module_objects:
        hmeta = hoodie_hem_chains[0]["scope_meta"]
        z_waist = float(hmeta["z_waist"])
        z_hem = float(hmeta["z_hem"])
        z_seam_floor = float(hmeta["z_seam_floor"])
        hem_blend = float(hmeta.get("max_blend", 0.46))
        all_hem_pts = [(c["bones"][i], Vector(c["points"][i])) for c in hoodie_hem_chains for i in range(len(c["bones"]))]
        sigma = 0.115
        for obj in module_objects["outfit_body"]:
            pts_w = world_coords_np(obj)
            for vi, w_arr in enumerate(pts_w):
                wz = float(w_arr[2])
                if wz > z_waist or wz < z_seam_floor:
                    continue
                r_xy = math.hypot(float(w_arr[0]) - hips.x, float(w_arr[1]) - hips.y)
                if r_xy < 0.065:
                    continue
                t_top = min(1.0, max(0.0, (z_waist - wz) / 0.095))
                t_bot = min(1.0, max(0.0, (wz - z_seam_floor) / 0.035))
                t_r = min(1.0, max(0.0, (r_xy - 0.065) / 0.055))
                blend_f = t_top * t_bot * t_r * hem_blend
                if blend_f <= 0.02:
                    continue
                w = Vector(w_arr)
                scored = sorted(((math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)), b) for b, p in all_hem_pts), reverse=True)[:4]
                tot = sum(s for s, _ in scored)
                if tot > 1e-8:
                    sw = {b: s / tot for s, b in scored if s > 1e-6}
                    if apply_to_vertex(obj, obj.data.vertices[vi], sw, blend_f):
                        changed += 1


    # 8. Oversized Baggy Sleeve Underside Drape -> strictly below arm bone inside each bone segment (top shoulder/elbow/wrist untouched!)
    if sleeve_drape_chains and "outfit_body" in module_objects:
        for obj in module_objects["outfit_body"]:
            pts_w = world_coords_np(obj)
            vg_id_to_name = {g.index: g.name for g in obj.vertex_groups}
            for c in sleeve_drape_chains:
                sm = c["scope_meta"]
                sign = float(sm["side_sign"])
                cx_s = float(sm["cx"])
                x0 = float(sm["x0"])
                x1 = float(sm["x1"])
                arm_z_s = float(sm["arm_z"])
                z_drop = float(sm["z_start_drop"])
                z_bot = float(sm["z_bot"])
                sd_blend = float(sm.get("max_blend", 0.50))
                is_furisode = bool(sm.get("furisode_mode", False))
                side_is_left = c["label"].endswith("_L")
                arm_allowed_bones = {
                    names.get("leftUpperArm" if side_is_left else "rightUpperArm", ""),
                    names.get("leftLowerArm" if side_is_left else "rightLowerArm", ""),
                    names.get("leftHand" if side_is_left else "rightHand", ""),
                }
                z_span = max((arm_z_s - z_drop) - z_bot, 0.04)
                x_span = max(x1 - x0, 0.04)
                pts = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
                sigma = 0.085 if is_furisode else 0.065
                for vi, w_arr in enumerate(pts_w):
                    sx = (float(w_arr[0]) - cx_s) * sign
                    if sx < x0 or sx > x1:
                        continue
                    wz = float(w_arr[2])
                    if wz >= arm_z_s - z_drop or wz < z_bot - (0.24 if is_furisode else 0.025):
                        continue
                    v_obj = obj.data.vertices[vi]
                    if is_furisode:
                        # Strict arm-domain guard: NEVER let furisode SpringBone steal skirt/hips/leg/torso vertices!
                        arm_w = sum(g.weight for g in v_obj.groups if vg_id_to_name.get(g.group, "") in arm_allowed_bones)
                        if arm_w < 0.45:
                            continue
                        # Fast smooth top hinge right under forearm into ONE unified hanging silk curtain (ZERO stiff horizontal flange!)
                        t_z = min(1.0, max(0.0, ((arm_z_s - z_drop) - wz) / 0.044))
                        u_x = (sx - x0) / x_span
                        t_x = max(0.65, min(1.0, u_x / 0.10)) if u_x < 0.10 else 1.0
                        blend_f = t_x * (t_z ** 1.1) * sd_blend
                    else:
                        # Smooth window fading to 0 at segment ends (shoulder/elbow/wrist) & top of arm!
                        u_x = (sx - x0) / x_span
                        t_x = math.sin(math.pi * max(0.0, min(1.0, u_x))) ** 0.85
                        t_z = min(1.0, max(0.0, ((arm_z_s - z_drop) - wz) / (z_span * 0.72)))
                        blend_f = t_x * (t_z ** 1.2) * sd_blend
                    if blend_f <= 0.02:
                        continue
                    w = Vector(w_arr)
                    sw = {b: math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)) for b, p in pts}
                    tot = sum(sw.values())
                    if tot > 1e-8 and apply_to_vertex(obj, v_obj, {b: val / tot for b, val in sw.items()}, blend_f):
                        changed += 1

    # 9. Hoodie Drawstrings -> scoped strictly to verified cord vertices (ZERO chest / logo warping!)
    if drawstring_chains and "outfit_body" in module_objects:
        obj = module_objects["outfit_body"][0]
        pts_w = world_coords_np(obj)
        for c in drawstring_chains:
            dm = c["scope_meta"]
            t_verts = dm.get("target_verts") or []
            z_root = float(dm["z_root"])
            z_tip = float(dm["z_tip"])
            ds_blend = float(dm.get("max_blend", 0.95))
            ramp_len = 0.032 if dm.get("detached") else 0.028
            pts = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
            sigma = 0.042
            for vi in t_verts:
                w_arr = pts_w[vi]
                wz = float(w_arr[2])
                if wz >= z_root:
                    continue
                t_z = min(1.0, (z_root - wz) / ramp_len) ** 1.15
                blend_f = t_z * ds_blend
                if blend_f <= 0.02:
                    continue
                w = Vector(w_arr)
                sw = {b: math.exp(-((w - p).length ** 2) / (2 * sigma * sigma)) for b, p in pts}
                tot = sum(sw.values())
                if tot > 1e-8 and apply_to_vertex(obj, obj.data.vertices[vi], {b: val / tot for b, val in sw.items()}, blend_f):
                    changed += 1

    # 10. Skirt & Waist 3D Pendants -> exclusive smooth weights strictly on disconnected 3D pendant islands!
    #     Re-resolves vertex indices from 0.25mm world-space pos keys so any prior mesh cleanup (e.g. skirt leg-cavity deletion)
    #     NEVER causes stale vertex indices. Top 15% anchors 100% to parent_bone; 15%..35% ramps into 100% SEC_Pendant_*!
    if pendant_chains and "outfit_body" in module_objects:
        obj = module_objects["outfit_body"][0]
        pts_w = world_coords_np(obj)
        pos_to_vis: dict[tuple[int, int, int], list[int]] = {}
        for vi_cur in range(len(pts_w)):
            pk = (
                int(round(float(pts_w[vi_cur, 0]) * 4000.0)),
                int(round(float(pts_w[vi_cur, 1]) * 4000.0)),
                int(round(float(pts_w[vi_cur, 2]) * 4000.0)),
            )
            pos_to_vis.setdefault(pk, []).append(vi_cur)
        resolved_all_pendants: set[int] = set()
        for c in pendant_chains:
            pm = c["scope_meta"]
            pkeys = pm.get("target_pos_keys")
            if pkeys:
                t_verts = sorted({vi_m for pk in pkeys for vi_m in pos_to_vis.get(pk, ())})
                pm["target_verts"] = t_verts
            else:
                t_verts = [int(vi) for vi in (pm.get("target_verts") or []) if 0 <= int(vi) < len(pts_w)]
                pm["target_verts"] = t_verts
            resolved_all_pendants.update(t_verts)
        resolved_all_list = sorted(resolved_all_pendants)
        for c in pendant_chains:
            c["scope_meta"]["all_pendant_verts"] = resolved_all_list
        for c in pendant_chains:
            pm = c["scope_meta"]
            t_verts = pm.get("target_verts") or []
            z_top = float(pm["z_top"])
            z_bot = float(pm["z_bot"])
            dz_p = max(z_top - z_bot, 0.025)
            p_blend = float(pm.get("max_blend", 1.0))
            p_parent_bone = str(c.get("parent_bone") or names.get(str(c.get("parent") or ""), "") or names.get("hips", ""))
            pts = [(c["bones"][i], Vector(c["points"][i])) for i in range(len(c["bones"]))]
            sigma = max(0.024, 0.55 * dz_p / max(len(pts), 1))
            for vi in t_verts:
                v_obj = obj.data.vertices[int(vi)]
                w_arr = pts_w[int(vi)]
                wz = float(w_arr[2])
                t_hang = max(0.0, min(1.0, (z_top - wz) / dz_p))
                if t_hang <= 0.15:
                    s_ramp = 0.0
                elif t_hang >= 0.35:
                    s_ramp = 1.0
                else:
                    u = (t_hang - 0.15) / 0.20
                    s_ramp = u * u * (3.0 - 2.0 * u)
                blend_f = s_ramp * p_blend
                w_vec = Vector(w_arr)
                sw = {b: math.exp(-((w_vec - p).length ** 2) / (2.0 * sigma * sigma)) for b, p in pts}
                tot = sum(sw.values())
                if tot > 1e-8 and blend_f > 1e-4:
                    combined = {b: (val / tot) * blend_f for b, val in sw.items()}
                    if p_parent_bone and (1.0 - blend_f) > 1e-4:
                        combined[p_parent_bone] = combined.get(p_parent_bone, 0.0) + (1.0 - blend_f)
                elif p_parent_bone:
                    combined = {p_parent_bone: 1.0}
                else:
                    continue
                combined = soft_top4_dict(combined)
                for g in list(v_obj.groups):
                    g_ref = obj.vertex_groups[g.group]
                    if g_ref.name not in combined:
                        g_ref.remove([int(vi)])
                for k_b, v_w in combined.items():
                    vg = obj.vertex_groups.get(k_b) or obj.vertex_groups.new(name=k_b)
                    vg.add([int(vi)], float(v_w), "REPLACE")
                changed += 1

    return changed


def smooth_secondary_weights(module_objects, armature, iters: int = 6, hair_iters: int | None = None,
                             head_z_ref: float | None = None, skirt_surfaces=None) -> dict:
    """Post-SpringBone topological weight smoothing + 0.2mm UV-seam unification + Soft-Top-4
    eliminating boundary weight cliffs introduced by region-scoped SpringBone weight assignment
    while preserving strict anatomical isolation (never blends leg_L <-> leg_R or skirt <-> leg).
    Uses gentle smoothing on hair modules so rigid J_Bip_C_Head weight never washes down into lower curls."""
    deform_bones = {b.name for b in armature.data.bones}
    report = {}
    for mname, objs in module_objects.items():
        if mname in {"hairclip", "standup_collar", "hair_scalp_liner"}:
            continue
        is_hair_mod = (mname in {"hair_ears", "hair_wig", "hood_mask"} or mname.startswith("hair_"))
        eff_iters = (int(hair_iters) if hair_iters is not None else min(int(iters), 3)) if is_hair_mod else int(iters)
        for obj in objs:
            if obj.type != "MESH" or not obj.vertex_groups or len(obj.data.vertices) < 10:
                continue
            me = obj.data
            vgs = [g for g in obj.vertex_groups if g.name in deform_bones]
            if len(vgs) <= 1:
                continue
            has_sec = any(g.name.startswith("SEC_") for g in vgs)
            if not has_sec:
                continue
            gnames = [g.name for g in vgs]
            g_to_col = {g.index: ci for ci, g in enumerate(vgs)}
            n_v = len(me.vertices)
            n_c = len(gnames)
            W = np.zeros((n_v, n_c), dtype=np.float32)
            for vi, v in enumerate(me.vertices):
                for g in v.groups:
                    ci = g_to_col.get(g.group)
                    if ci is not None and g.weight > 1e-6:
                        W[vi, ci] = float(g.weight)
            tot0 = W.sum(axis=1, keepdims=True)
            W = np.where(tot0 > 1e-6, W / np.maximum(tot0, 1e-6), W)

            # Classify dominant domain per vertex to protect pure leg_L <-> leg_R and pure leg <-> skirt boundaries
            # (skirt vertices with smooth hips+UpperLeg follow stay in "skirt" so post-smoothing produces ZERO cliffs!)
            def _sec_dom(bn: str) -> str:
                bl = bn.lower()
                if "skirt" in bl:
                    return "skirt"
                if "ear_" in bl:
                    return "ear"
                if "ahoge" in bl:
                    return "ahoge"
                if "sleeve" in bl:
                    return "sleeve"
                if "hairornament" in bl:
                    return "ornament"
                if "sideburn" in bl:
                    return "sideburn"
                return "sec"
            col_doms = [classify_group(bn) if not bn.startswith("SEC_") else _sec_dom(bn) for bn in gnames]
            hips_cols = [ci for ci, bn in enumerate(gnames) if "hips" in bn.lower() or "skirt" in bn.lower()]
            v_dom = []
            for vi in range(n_v):
                w_hs = float(W[vi, hips_cols].sum()) if hips_cols else 0.0
                ci_max = int(np.argmax(W[vi]))
                d0 = col_doms[ci_max]
                if d0.startswith("leg_") and w_hs > 0.08:
                    v_dom.append("skirt")
                else:
                    v_dom.append(d0)

            if obj.name in (skirt_surfaces or {}):
                original_anatomy = W[skirt_surfaces[obj.name]['anatomical']].copy()

            E = np.empty(len(me.edges) * 2, dtype=np.int64)
            me.edges.foreach_get("vertices", E)
            E = E.reshape(-1, 2)
            if len(E) == 0:
                continue
            blocked_pairs = [
                {"leg_L", "leg_R"}, {"leg_L", "skirt"}, {"leg_R", "skirt"},
                {"arm_L", "arm_R"}, {"ear", "ahoge"},
                {"skirt", "sleeve"}, {"skirt", "arm_L"}, {"skirt", "arm_R"},
                {"ornament", "sec"}, {"ornament", "sideburn"}, {"ornament", "head"}, {"ornament", "ear"},
                {"sideburn", "sec"},
            ]
            ok_e = np.array([{v_dom[int(a)], v_dom[int(b)]} not in blocked_pairs for a, b in E], dtype=bool)
            Es = E[ok_e]
            if len(Es) == 0:
                continue

            P = world_coords_np(obj)
            w_keys: dict[tuple[int, int, int], list[int]] = {}
            for vi in range(n_v):
                k = (int(round(P[vi, 0] * 5000.0)), int(round(P[vi, 1] * 5000.0)), int(round(P[vi, 2] * 5000.0)))
                w_keys.setdefault(k, []).append(vi)
            seam_groups = [idxs for idxs in w_keys.values() if len(idxs) > 1]

            deg = np.zeros(n_v, dtype=np.float32)
            np.add.at(deg, Es[:, 0], 1.0)
            np.add.at(deg, Es[:, 1], 1.0)

            for _ in range(max(eff_iters, 1)):
                for idxs in seam_groups:
                    # Only unify coincident vertices that aren't across a blocked domain pair
                    doms_s = {v_dom[i] for i in idxs}
                    if not any(bp.issubset(doms_s) for bp in blocked_pairs):
                        W[idxs] = W[idxs].mean(axis=0)
                acc = np.zeros_like(W)
                np.add.at(acc, Es[:, 0], W[Es[:, 1]])
                np.add.at(acc, Es[:, 1], W[Es[:, 0]])
                avg = acc / np.maximum(deg, 1.0)[:, None]
                W = np.where(deg[:, None] > 0, 0.50 * W + 0.50 * avg, W)

            # For long hair modules (extending below chin/shoulders), ensure rigid Head weight decays cleanly below chin height (never freezes lower curls!)
            if is_hair_mod and head_z_ref is not None and float(P[:, 2].min()) < float(head_z_ref) - 0.22:
                hd_cols = [ci for ci, bn in enumerate(gnames) if "head" in bn.lower() and not bn.startswith("SEC_")]
                sec_cols = [ci for ci, bn in enumerate(gnames) if bn.startswith("SEC_")]
                if hd_cols and sec_cols:
                    hc = hd_cols[0]
                    z_cut_hi = float(head_z_ref) - 0.06
                    z_cut_lo = float(head_z_ref) - 0.14
                    t_decay = np.clip((z_cut_hi - P[:, 2]) / max(z_cut_hi - z_cut_lo, 0.04), 0.0, 1.0)
                    max_hd = 1.0 - 0.96 * (t_decay * t_decay * (3.0 - 2.0 * t_decay))
                    sec_sum = W[:, sec_cols].sum(axis=1)
                    excess = np.where((t_decay > 0.01) & (sec_sum > 0.15), np.maximum(W[:, hc] - max_hd, 0.0), 0.0)
                    if excess.any():
                        W[:, hc] -= excess
                        ratio = (sec_sum + excess) / np.maximum(sec_sum, 1e-6)
                        for sc in sec_cols:
                            W[:, sc] = np.where(excess > 0.0, W[:, sc] * ratio, W[:, sc])

            for idxs in seam_groups:
                doms_s = {v_dom[i] for i in idxs}
                if not any(bp.issubset(doms_s) for bp in blocked_pairs):
                    W[idxs] = W[idxs].mean(axis=0)

            if obj.name in (skirt_surfaces or {}):
                anatomy = skirt_surfaces[obj.name]['anatomical']
                W[anatomy] = original_anatomy

            # Clean Direct Top-4 normalization (NEVER subtract 5th weight — subtracting 5th weight wipes out
            # distributed multi-bone SEC_Skirt chains against single rigid J_Bip_C_Hips and creates neutral_bone=1.0 holes!)
            if n_c > 4:
                sk_cols_n = [ci for ci, bn in enumerate(gnames) if "SEC_Skirt" in bn]
                bob_cols_n = [ci for ci, bn in enumerate(gnames) if "SEC_BobHair" in bn]
                sk_sum_pre = W[:, sk_cols_n].sum(axis=1) if sk_cols_n else None
                bob_sum_pre = W[:, bob_cols_n].sum(axis=1) if bob_cols_n else None
                top4_idx = np.argpartition(W, -4, axis=1)[:, -4:]
                W_top4 = np.zeros_like(W)
                rows = np.arange(n_v)[:, None]
                W_top4[rows, top4_idx] = W[rows, top4_idx]
                # Preserve exact total multi-chain (SEC_Skirt / SEC_BobHair) vs rigid parent ratio so Top-4 NEVER creates cliffs!
                for grp_cols, grp_sum_pre in ((sk_cols_n, sk_sum_pre), (bob_cols_n, bob_sum_pre)):
                    if grp_cols and grp_sum_pre is not None:
                        grp_mask_col = np.zeros(n_c, dtype=bool)
                        grp_mask_col[grp_cols] = True
                        grp_sum_post = W_top4[:, grp_mask_col].sum(axis=1)
                        non_sum_post = W_top4[:, ~grp_mask_col].sum(axis=1)
                        non_sum_pre = np.maximum(0.0, 1.0 - grp_sum_pre)
                        adj = (grp_sum_pre > 0.10) & (grp_sum_post > 1e-5)
                        if np.any(adj):
                            grp_scale = np.where(adj, grp_sum_pre / np.maximum(grp_sum_post, 1e-6), 1.0)
                            non_scale = np.where(adj & (non_sum_post > 1e-5), non_sum_pre / np.maximum(non_sum_post, 1e-6), 1.0)
                            W_top4[:, grp_mask_col] *= grp_scale[:, None]
                            W_top4[:, ~grp_mask_col] *= non_scale[:, None]
                W = W_top4
            W[W < 0.004] = 0.0
            tot = W.sum(axis=1, keepdims=True)
            # Guarantee ZERO unweighted (neutral_bone) vertices!
            zero_rows = (tot[:, 0] <= 1e-8)
            if np.any(zero_rows):
                best_col = np.argmax(W[zero_rows], axis=1)
                W[zero_rows, best_col] = 1.0
                tot = W.sum(axis=1, keepdims=True)
            W = W / np.maximum(tot, 1e-8)

            obj.vertex_groups.clear()
            used = 0
            for ci, bn in enumerate(gnames):
                col = W[:, ci]
                nz = np.nonzero(col)[0]
                if len(nz) == 0:
                    continue
                used += 1
                vg = obj.vertex_groups.new(name=bn)
                for vi in nz:
                    vg.add([int(vi)], float(col[vi]), "REPLACE")
            report[obj.name] = {"iters": eff_iters, "groups": used, "edges": len(Es)}
    log("post-springbone weight smoothing:", report)
    return report


def skin_measured_skirts(module_objects, chains, names, armature, skirt_surfaces):
    """Assign a periodic angle/height field with at most four weights throughout.

    Each cell shares its edge weights with its neighbors. Evaluating the same
    field on pleats, lining and UV duplicates avoids hard nearest-joint changes.
    A common Hips row above the first spring joint anchors the waistband.
    """
    ring = [c for c in chains if c["label"].startswith("Skirt_")]
    if not ring or not skirt_surfaces:
        return 0
    hips = landmark(armature, names, "hips")
    meta = ring[0]["scope_meta"]
    rows = np.array([meta["z_waist"], *[p[2] for p in ring[0]["points"][:-1]]])
    pitch = math.tau / len(ring)
    angle0 = meta["sector_angle"]
    hip_width = (landmark(armature, names, 'leftUpperLeg') - landmark(armature, names, 'rightUpperLeg')).length
    painted = 0
    for obj in module_objects.get("outfit_body", []):
        layout = skirt_surfaces.get(obj.name)
        if layout is None:
            continue
        candidates = np.flatnonzero(layout["cloth"])
        points = world_coords_np(obj)
        center_ys = np.interp(points[:, 2], *meta['chart_centers']) if meta['chart_centers'] else np.full(len(points), hips.y)
        indices = {g.index: g.name for g in obj.vertex_groups}
        for vi in candidates:
            v = obj.data.vertices[int(vi)]
            # A rear appendage can extend through the skirt's depth range.
            if any(indices[g.group].startswith("SEC_Tail_") and g.weight > 0.25 for g in v.groups):
                continue
            x, y, z = points[vi]
            if z >= rows[0]:
                continue
            dx = x - hips.x
            dy = (y - center_ys[vi]) / meta['depth_ratio']
            # The skirt chart has a singularity at its center. Keep the
            # narrow interior waist lining on a common Hips field there.
            depth = math.hypot(x - hips.x, y - hips.y)
            radius_fade = float(np.clip((depth / hip_width - 0.28) / 0.92, 0.0, 1.0))
            radius_fade = radius_fade * radius_fade * (3.0 - 2.0 * radius_fade)
            # Limit the radial fade to the near-waist lining. Lower drapery
            # must move as a sheet, even where a pleat rolls toward the axis.
            below_waist = float(np.clip(((rows[0] - z) / hip_width - 0.50) / 1.15, 0.0, 1.0))
            below_waist = below_waist * below_waist * (3.0 - 2.0 * below_waist)
            z = rows[0] + (z - rows[0]) * (radius_fade + below_waist * (1.0 - radius_fade))
            u = ((math.atan2(dy, dx) - angle0) / pitch) % len(ring)
            sector = int(u) % len(ring)
            fu = u - int(u)
            row = int(np.clip(np.searchsorted(-rows, -z, side="right") - 1, 0, len(rows) - 2))
            fv = float(np.clip((rows[row] - z) / (rows[row] - rows[row + 1]), 0.0, 1.0))
            if row == 0:
                fv = fv * fv * (3.0 - 2.0 * fv)
            weights = {}
            for col, w_col in ((sector, 1.0 - fu), ((sector + 1) % len(ring), fu)):
                for r, w_row in ((row, 1.0 - fv), (row + 1, fv)):
                    bone = names["hips"] if r == 0 else ring[col]["bones"][r - 1]
                    weights[bone] = weights.get(bone, 0.0) + w_col * w_row
            # Keep zero-weight influences out of the exported glTF skin.
            for group in list(v.groups):
                obj.vertex_groups[group.group].remove([int(vi)])
            for bone, weight in weights.items():
                if weight > 1e-6:
                    vg = obj.vertex_groups.get(bone) or obj.vertex_groups.new(name=bone)
                    vg.add([int(vi)], weight, "REPLACE")
            painted += 1
    return painted


def add_sphere_collider(armature, bone_name, world_position, radius) -> str:
    """Create a VRM 1.0 Sphere collider and return its stable UUID string (never a volatile RNA pointer)."""
    sb = armature.data.vrm_addon_extension.spring_bone1
    bpy.ops.vrm.add_spring_bone1_collider(armature_object_name=armature.name)
    collider = sb.colliders[-1]
    collider.uuid = collider.uuid or uuid.uuid4().hex
    cid = str(collider.uuid)
    collider.node.bone_name = bone_name
    collider.shape_type = "Sphere"
    collider.shape.sphere.radius = float(radius)
    bpy.context.view_layer.update()
    if collider.bpy_object:
        matrix = collider.bpy_object.matrix_world.copy()
        matrix.translation = Vector(world_position)
        collider.bpy_object.matrix_world = matrix
        bpy.context.view_layer.update()
    return cid


def add_collider_group(armature, name, collider_uuids: list[str]) -> tuple[str, str]:
    """Create a VRM 1.0 collider group and return (uuid, vrm_name) strings (safe across reallocations)."""
    sb = armature.data.vrm_addon_extension.spring_bone1
    bpy.ops.vrm.add_spring_bone1_collider_group(armature_object_name=armature.name)
    group_index = len(sb.collider_groups) - 1
    group = sb.collider_groups[group_index]
    group.vrm_name = name
    gid = str(group.uuid)
    for cid in collider_uuids:
        bpy.ops.vrm.add_spring_bone1_collider_group_collider(armature_object_name=armature.name, collider_group_index=group_index)
        sb.collider_groups[group_index].colliders[-1].collider_uuid = cid
    return gid, str(name)


def author_long_skirt_physics(armature, names, *, margin: float) -> None:
    """Apply the shared plan to Blender bone constraints and VRM Add-on properties."""
    sb = armature.data.vrm_addon_extension.spring_bone1
    if any(group.vrm_name == skirt_physics.COLLIDER_GROUP for group in sb.collider_groups):
        raise ValueError("The base rig already has SkirtLegCapsules. Replace its springs before fitting a new skirt.")

    bones = list(armature.data.bones)
    bone_indices = {bone.name: index for index, bone in enumerate(bones)}
    humanoid = {key: {"node": bone_indices[names[key]]} for key in skirt_physics.HUMANOID_KEYS}
    # Blender world (x, y, z) becomes glTF world (x, z, -y). The add-on
    # writes the collider properties directly in each bone's local axes.
    to_gltf = np.array(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)), dtype=np.float64)
    armature_world = to_gltf @ np.asarray(armature.matrix_world, dtype=np.float64)
    rest_worlds = [armature_world @ np.asarray(bone.matrix_local, dtype=np.float64) for bone in bones]
    nodes = []
    for index, bone in enumerate(bones):
        local = rest_worlds[index]
        if bone.parent is not None:
            local = np.linalg.solve(rest_worlds[bone_indices[bone.parent.name]], local)
            local[3] = (0.0, 0.0, 0.0, 1.0)
        node = {
            "name": bone.name,
            "matrix": local.flatten(order="F").tolist(),
            "children": [bone_indices[child.name] for child in bone.children],
        }
        pose_bone = armature.pose.bones[bone.name]
        constraint = pose_bone.constraints.get("Skirt thigh clearance")
        if constraint is not None:
            node["extensions"] = {"VRMC_node_constraint": {"constraint": {"rotation": {
                "source": bone_indices[constraint.subtarget], "weight": float(constraint.influence),
            }}}}
        nodes.append(node)
    spring_rows = [{"name": spring.vrm_name, "joints": [
        {"node": bone_indices[joint.node.bone_name], "hitRadius": float(joint.hit_radius)}
        for joint in spring.joints
    ]} for spring in sb.springs]
    document = {"nodes": nodes, "extensions": {
        "VRMC_vrm": {"specVersion": "1.0", "humanoid": {"humanBones": humanoid}},
        "VRMC_springBone": {"specVersion": "1.0", "springs": spring_rows},
    }}
    # Leave room for Blender's float32 bone transforms and shape fields.
    plan = skirt_physics.plan_long_skirt(document, margin=margin + 1e-5)
    for index, drape in plan.drapes.items():
        bone = bones[index]
        pose_bone = armature.pose.bones[bone.name]
        # The VRM Add-on marks both Bone and PoseBone for version-independent extras export.
        bone[skirt_physics.DRAPE_BASE_KEY] = drape.baseline
        pose_bone[skirt_physics.DRAPE_BASE_KEY] = drape.baseline
        pose_bone.constraints["Skirt thigh clearance"].influence = drape.weight

    collider_ids = []
    for row in plan.colliders:
        result = bpy.ops.vrm.add_spring_bone1_collider(armature_object_name=armature.name)
        if "FINISHED" not in result:
            raise RuntimeError(f"VRM Add-on failed to create a {skirt_physics.COLLIDER_GROUP} collider")
        collider = sb.colliders[-1]
        collider.node.bone_name = bones[row["node"]].name
        kind, geometry = next(iter(row["shape"].items()))
        collider.shape_type = "Capsule" if kind == "capsule" else "Sphere"
        shape = getattr(collider.shape, kind)
        shape.radius = geometry["radius"]
        shape.offset = geometry["offset"]
        if kind == "capsule":
            shape.tail = geometry["tail"]
        collider_ids.append(str(collider.uuid))
    group_id, _ = add_collider_group(armature, skirt_physics.COLLIDER_GROUP, collider_ids)
    for index, row in plan.springs.items():
        spring = sb.springs[index]
        spring.center.bone_name = bones[plan.hips].name
        spring.collider_groups.add().collider_group_uuid = group_id
        for joint, source in zip(spring.joints, row["joints"], strict=True):
            joint.stiffness = source["stiffness"]
            joint.drag_force = source["dragForce"]
            joint.gravity_power = source["gravityPower"]
            joint.hit_radius = source["hitRadius"]
    bpy.context.view_layer.update()


def add_spring(armature, name, chain, group_refs: list[tuple[str, str]], physics) -> dict:
    sb = armature.data.vrm_addon_extension.spring_bone1
    bpy.ops.vrm.add_spring_bone1_spring(armature_object_name=armature.name)
    spring_index = len(sb.springs) - 1
    spring = sb.springs[spring_index]
    spring.vrm_name = name
    # Leave center empty (world space per VRM 1.0 spec) so walking, hopping, and turning impart real inertia!
    spring.center.bone_name = ""
    stiffness = float(physics.get("stiffness", 0.55))
    stiffness_tip = float(physics["stiffness_tip"]) if "stiffness_tip" in physics else None
    drag = float(physics.get("drag", 0.32))
    gravity = float(physics.get("gravity_power", 0.12))
    raw_dir = tuple(float(value) for value in physics.get("gravity_dir", [0.0, 0.0, -1.0]))
    # Guardrail: Blender VRM Add-on joint.gravity_dir is Blender Z-up (0, 0, -1) -> exports to glTF Y-up (0, -1, 0).
    # Catch the classic glTF Y-down copy-paste mistake [0, -1, 0] which makes hair fly horizontally forward!
    if (
        abs(raw_dir[0]) < 1e-4
        and abs(raw_dir[1] + 1.0) < 1e-3
        and abs(raw_dir[2]) < 1e-4
        and str(physics.get("gravity_dir_space", "")).lower() != "blender_raw"
    ):
        log(f"GUARDRAIL [{name}]: converted glTF-space gravity_dir=[0,-1,0] -> Blender Z-down (0, 0, -1)!")
        direction = (0.0, 0.0, -1.0)
    else:
        direction = raw_dir
    bone_list = [*chain["bones"], chain["terminal"]]
    n_j = max(len(bone_list) - 1, 1)
    for index, bone_name in enumerate(bone_list):
        bpy.ops.vrm.add_spring_bone1_spring_joint(armature_object_name=armature.name, spring_index=spring_index)
        joint = sb.springs[spring_index].joints[-1]
        joint.node.bone_name = bone_name
        if stiffness_tip is not None:
            t_j = index / n_j
            j_stiff = stiffness + (stiffness_tip - stiffness) * t_j
        else:
            j_stiff = stiffness * (1.0 - min(index, 3) * 0.04)
        joint.stiffness = max(0.0, min(1.0, j_stiff))
        joint.drag_force = max(0.0, min(1.0, drag))
        joint.gravity_power = max(0.0, gravity)
        joint.gravity_dir = direction
        joint.hit_radius = float(physics.get("hit_radius", 0.008))
    spring = sb.springs[spring_index]
    for gid, _gname in group_refs:
        spring.collider_groups.add().collider_group_uuid = gid
    return {"name": str(name), "bones": bone_list, "collider_groups": [gname for _gid, gname in group_refs]}


def clear_collider_groups(
    armature,
    chain,
    group_refs: list[tuple[str, str]],
    hit_radius,
    min_clearance_m: float = 0.005,
) -> list[tuple[str, str]]:
    """Reject any collider group that overlaps OR pinches (< min_clearance_m) ANY joint in the chain,
    explicitly checking BOTH bone.head_local (TRUE VRM 1.0 joint node origin, including root *_1!) and tail_local."""
    sb = armature.data.vrm_addon_extension.spring_bone1
    protected = []
    for bone_name in [*chain["bones"], chain["terminal"]]:
        bone = armature.data.bones.get(bone_name)
        if bone:
            protected.append(armature.matrix_world @ bone.head_local)
            protected.append(armature.matrix_world @ bone.tail_local)
    if not protected:
        return []
    group_map = {str(g.uuid): {str(item.collider_uuid) for item in g.colliders} for g in sb.collider_groups}
    collider_map = {
        str(c.uuid): (Vector(c.bpy_object.matrix_world.translation), float(c.shape.sphere.radius))
        for c in sb.colliders
        if c.bpy_object and c.shape_type == "Sphere"
    }
    kept = []
    for gid, gname in group_refs:
        cids = group_map.get(gid, set())
        if any(
            (jp - pos).length < rad + float(hit_radius) + float(min_clearance_m)
            for jp in protected
            for cid in cids
            if cid in collider_map
            for pos, rad in [collider_map[cid]]
        ):
            continue
        kept.append((gid, gname))
    return kept


def _build_chain_backing_bvh(chain_item: dict, module_objects: dict, base_meshes: list) -> BVHTree | None:
    """Build a world-space BVH of the actual body + garment backing surface behind a dangling chain,
    strictly excluding the chain's own weighted vertices/module and hidden base faces."""
    scope_mod = str(chain_item.get("scope_module") or "")
    label = str(chain_item.get("label") or "")
    chain_bones = set(chain_item.get("bones") or [])
    is_hair_chain = (
        scope_mod in {"hair_wig", "hair_ears", "hairclip", "hood_mask"}
        or scope_mod.startswith("hair_")
        or label.startswith(("Bangs", "Sideburn", "BobHair", "Braid", "Ear", "Hairclip"))
    )
    explicit_targets = set(int(i) for i in (chain_item.get("scope_meta", {}).get("target_verts") or []))
    all_pendant_targets = set(int(i) for i in (chain_item.get("scope_meta", {}).get("all_pendant_verts") or []))
    if all_pendant_targets:
        explicit_targets.update(all_pendant_targets)

    # Candidate backing objects: always include visible Face + Body + outfit modules (excluding hair module for hair chains)
    backing_objs = []
    for bobj in base_meshes:
        if bobj.type != "MESH" or not len(bobj.data.vertices):
            continue
        low = bobj.name.lower()
        if "hair" in low:
            continue
        backing_objs.append((bobj, False))
    non_backing = {"hair_wig", "hair_ears", "hairclip", "wings", "tail", "hood_mask"}
    for mname, objs in module_objects.items():
        if mname in non_backing or mname.startswith("hair_"):
            continue
        for o in objs:
            if o.type == "MESH" and len(o.data.vertices):
                is_same_mod = (not is_hair_chain) and (mname == scope_mod)
                backing_objs.append((o, is_same_mod))

    verts: list[Vector] = []
    tris: list[tuple[int, int, int]] = []
    v_offset = 0
    # For hair chains, exclude T-pose outstretched arms/sleeves & rear bows/flared hem from the
    # UpperChest backing BVH so T-pose sleeves NEVER spawn ghost collider shelves in mid-air!
    hair_core_x_max = 0.145 if is_hair_chain else None
    hair_core_y_max = 0.105 if is_hair_chain else None
    for obj, filter_chain_verts in backing_objs:
        me = obj.data
        me.calc_loop_triangles()
        mw = obj.matrix_world
        hidden_mat_idxs = {
            mi for mi, m in enumerate(me.materials)
            if m is not None and (m.name == HIDDEN_BASE_MATERIAL_NAME or m.get("stage2_translucent_skip_occ"))
        }
        excluded_v: set[int] = set()
        if is_hair_chain and hair_core_x_max is not None:
            for vi, v in enumerate(me.vertices):
                wco = mw @ v.co
                # Above waist: exclude T-pose sleeves (|X|>0.145) & oversized rear bows (Y>0.125) so T-pose sleeves
                # NEVER spawn ghost collider shelves in mid-air!
                # Below waist: allow rear A-line skirt surface (Y<=0.24, |X|<=0.24) so long hair tips glide over the skirt!
                is_lower_skirt_zone = float(wco.z) < 0.96
                x_lim = 0.24 if is_lower_skirt_zone else 0.145
                y_lim = 0.24 if is_lower_skirt_zone else 0.125
                if abs(float(wco.x)) > x_lim or float(wco.y) > y_lim:
                    excluded_v.add(vi)
        if filter_chain_verts:
            if explicit_targets:
                excluded_v.update(explicit_targets)
            chain_gidxs = {g.index for g in obj.vertex_groups if g.name in chain_bones}
            if chain_gidxs:
                for vi, v in enumerate(me.vertices):
                    w_chain = sum(float(g.weight) for g in v.groups if g.group in chain_gidxs)
                    if w_chain > 0.15:
                        excluded_v.add(vi)

        for v in me.vertices:
            verts.append(mw @ v.co)
        for t in me.loop_triangles:
            if hidden_mat_idxs and t.material_index in hidden_mat_idxs:
                continue
            v0, v1, v2 = t.vertices[0], t.vertices[1], t.vertices[2]
            if excluded_v and (v0 in excluded_v or v1 in excluded_v or v2 in excluded_v):
                continue
            tris.append((v0 + v_offset, v1 + v_offset, v2 + v_offset))
        v_offset += len(me.vertices)

    if not tris:
        return None
    return BVHTree.FromPolygons(verts, tris, all_triangles=True)


def build_surface_adaptive_colliders(
    armature,
    names: dict,
    chain_item: dict,
    module_objects: dict,
    base_meshes: list,
    hit_radius: float,
    anatomy_scale: float,
    clearance_m: float = 0.002,
    cfg: dict | None = None,
) -> tuple[tuple[str, str] | None, dict]:
    """Sample actual garment/body backing surface behind each joint of a close-fitting dangling
    secondary chain (BVH backward ray + closest-point fallback) and place flush backing spheres
    (`surface + clearance_m` behind the surface) guaranteed to maintain rest_overlap == 0.0."""
    cfg = cfg or {}
    label = str(chain_item["label"])
    parent_key = str(chain_item.get("parent") or "chest")
    head_p = landmark(armature, names, "head") if "head" in names else None
    chest_p = landmark(armature, names, "upperChest" if "upperChest" in names else "chest") if ("upperChest" in names or "chest" in names) else None
    hips_p = landmark(armature, names, "hips") if "hips" in names else None

    protected_pts = []
    joint_sample_pts = []
    for bname in [*chain_item["bones"], chain_item["terminal"]]:
        bone = armature.data.bones.get(bname)
        if bone is None:
            continue
        head_w = armature.matrix_world @ bone.head_local
        tail_w = armature.matrix_world @ bone.tail_local
        protected_pts.append(head_w)
        protected_pts.append(tail_w)
        if bname in chain_item["bones"]:
            joint_sample_pts.append(tail_w)
    if not joint_sample_pts or not protected_pts:
        return None, {"label": label, "placed": 0, "reason": "no_joints"}

    bvh = _build_chain_backing_bvh(chain_item, module_objects, base_meshes)
    if bvh is None:
        return None, {"label": label, "placed": 0, "reason": "no_backing_bvh"}

    is_head_chain = parent_key == "head" or label.startswith(("Bangs", "Sideburn", "BobHair", "Braid"))
    if label.startswith(("Bangs", "Sideburn")):
        r_base = float(cfg.get("adaptive_collider_radius_m", 0.028 * anatomy_scale))
    elif label.startswith(("BobHair", "Braid")):
        r_base = float(cfg.get("adaptive_collider_radius_m", 0.038 * anatomy_scale))
    elif label.startswith("Pendant"):
        r_base = float(cfg.get("adaptive_collider_radius_m", 0.026 * anatomy_scale))
    else:
        r_base = float(cfg.get("adaptive_collider_radius_m", 0.036 * anatomy_scale))
    max_search = 0.14 * (anatomy_scale / 1.54)
    min_merge_dist = 0.016 * (anatomy_scale / 1.54)

    def _centerline_for(pt: Vector) -> Vector:
        if is_head_chain and head_p is not None and pt.z >= head_p.z - 0.02 * (anatomy_scale / 1.54):
            return Vector((head_p.x, head_p.y, pt.z))
        if chest_p is not None and hips_p is not None:
            t_z = max(0.0, min(1.0, (pt.z - hips_p.z) / max(chest_p.z - hips_p.z, 0.10)))
            cx_l = hips_p.x + (chest_p.x - hips_p.x) * t_z
            cy_l = hips_p.y + (chest_p.y - hips_p.y) * t_z
            return Vector((cx_l, cy_l, pt.z))
        ref = chest_p or hips_p or head_p or Vector((0.0, 0.0, pt.z))
        return Vector((ref.x, ref.y, pt.z))

    def _attach_bone_for(pt: Vector) -> str:
        if label.startswith("Pendant"):
            p_bn = str(chain_item.get("parent_bone") or "")
            if p_bn and p_bn in armature.data.bones:
                return p_bn
            return names.get("hips", names.get("chest", ""))
        if is_head_chain and "head" in names:
            if hips_p is not None and pt.z < (hips_p.z + 0.06 * (anatomy_scale / 1.54)):
                return names.get("hips", names.get("chest", names["head"]))
            if chest_p is not None and pt.z < (head_p.z - 0.04 * (anatomy_scale / 1.54)):
                return names.get("upperChest", names.get("chest", names["head"]))
            return names["head"]
        if chest_p is not None and hips_p is not None:
            mid_z = 0.5 * (chest_p.z + hips_p.z)
            if pt.z >= chest_p.z - 0.02 * (anatomy_scale / 1.54):
                return names.get("upperChest", names.get("chest", names.get("hips", "")))
            if pt.z >= mid_z:
                return names.get("chest", names.get("upperChest", names.get("hips", "")))
            return names.get("hips", names.get("chest", ""))
        return names.get(parent_key, names.get("chest", names.get("hips", "")))

    placed_specs: list[tuple[str, Vector, float]] = []
    for jp in joint_sample_pts:
        ctr = _centerline_for(jp)
        to_ctr = ctr - jp
        to_ctr_dir = to_ctr.normalized() if to_ctr.length > 1e-5 else Vector((0.0, 1.0, 0.0))

        # 1. Backward ray toward anatomical centerline directly behind joint
        surf_pt = None
        surf_nrm = None
        hit_loc, hit_nrm, _fi, hit_dist = bvh.ray_cast(jp + to_ctr_dir * 0.0005, to_ctr_dir, max_search)
        if hit_loc is not None and hit_dist <= max_search:
            surf_pt = hit_loc
            surf_nrm = hit_nrm
        else:
            # 2. BVH closest-point fallback
            n_loc, n_nrm, _nfi, n_dist = bvh.find_nearest(jp, max_search)
            if n_loc is not None and n_dist <= max_search:
                surf_pt = n_loc
                surf_nrm = n_nrm

        if surf_pt is None:
            continue

        out_vec = jp - surf_pt
        gap = out_vec.length
        if gap > 1e-4:
            out_n = out_vec / gap
        elif surf_nrm is not None and surf_nrm.length > 1e-5:
            out_n = surf_nrm.normalized()
            if out_n.dot(-to_ctr_dir) < 0.0:
                out_n = -out_n
        else:
            out_n = -to_ctr_dir

        # Place sphere flush behind surface (`surface + clearance_m`), guaranteeing zero rest overlap with every joint
        recess = max(float(clearance_m), float(hit_radius) - gap + float(clearance_m))
        r_col = r_base
        center = surf_pt - out_n * (r_col + recess)

        for _ in range(8):
            worst_pen = 0.0
            for jp_other in protected_pts:
                pen = (r_col + float(hit_radius) + float(clearance_m)) - (jp_other - center).length
                if pen > worst_pen:
                    worst_pen = pen
            if worst_pen <= 1e-5:
                break
            center = center - out_n * (worst_pen + 0.0005)

        if any((jp_other - center).length < r_col + float(hit_radius) + 0.0005 for jp_other in protected_pts):
            continue

        b_attach = _attach_bone_for(surf_pt)
        if not b_attach or b_attach not in armature.data.bones:
            continue
        if any(prev_b == b_attach and (prev_c - center).length < min_merge_dist for prev_b, prev_c, _ in placed_specs):
            continue
        placed_specs.append((b_attach, center, r_col))

    if not placed_specs:
        return None, {"label": label, "placed": 0, "reason": "no_surface_hits"}

    cids = [add_sphere_collider(armature, b_att, ctr_w, r_c) for b_att, ctr_w, r_c in placed_specs]
    grp_ref = add_collider_group(armature, f"Adaptive_{label}", cids)
    return grp_ref, {
        "label": label,
        "group": grp_ref[1],
        "placed": len(cids),
        "radius_m": round(r_base, 4),
        "clearance_mm": round(clearance_m * 1000.0, 2),
    }


def filter_safe_motion_path_groups(
    armature,
    names: dict,
    chain_item: dict,
    group_refs: list[tuple[str, str]],
    hit_radius: float,
    standing_arm_deg: float = 68.0,
) -> list[tuple[str, str]]:
    """Analytically reject anatomical collider groups whose spheres cross a chain's joints in a
    natural 68-degree lowered-arm standing pose (prevents oversized limb/torso spheres from
    violently deflecting soft cloth chains attached to torso/limbs!)."""
    if not group_refs:
        return []
    l_ua_name = names.get("leftUpperArm")
    r_ua_name = names.get("rightUpperArm")
    if not l_ua_name or not r_ua_name:
        return list(group_refs)

    l_sh = landmark(armature, names, "leftUpperArm")
    r_sh = landmark(armature, names, "rightUpperArm")
    cx = 0.5 * (l_sh.x + r_sh.x)
    left_sign = 1.0 if l_sh.x >= cx else -1.0
    # Lowering left arm (+X -> -Z) is +Y rotation when left_sign > 0; right arm is opposite
    l_rot = Matrix.Translation(l_sh) @ Matrix.Rotation(math.radians(standing_arm_deg * left_sign), 4, "Y") @ Matrix.Translation(-l_sh)
    r_rot = Matrix.Translation(r_sh) @ Matrix.Rotation(math.radians(-standing_arm_deg * left_sign), 4, "Y") @ Matrix.Translation(-r_sh)

    arm_bones_l = {names.get(k) for k in ("leftUpperArm", "leftLowerArm", "leftHand") if names.get(k)}
    arm_bones_r = {names.get(k) for k in ("rightUpperArm", "rightLowerArm", "rightHand") if names.get(k)}

    def _pose_pt(pt: Vector, bone_name: str) -> Vector:
        if bone_name in arm_bones_l:
            return l_rot @ pt
        if bone_name in arm_bones_r:
            return r_rot @ pt
        return pt

    parent_bone = names.get(str(chain_item.get("parent") or ""), "")
    posed_joints = []
    for bname in [*chain_item["bones"], chain_item["terminal"]]:
        bone = armature.data.bones.get(bname)
        if bone is not None:
            posed_joints.append(_pose_pt(armature.matrix_world @ bone.head_local, parent_bone))
            posed_joints.append(_pose_pt(armature.matrix_world @ bone.tail_local, parent_bone))
    if not posed_joints:
        return list(group_refs)

    sb = armature.data.vrm_addon_extension.spring_bone1
    group_map = {str(g.uuid): {str(item.collider_uuid) for item in g.colliders} for g in sb.collider_groups}
    collider_map = {
        str(c.uuid): (
            _pose_pt(Vector(c.bpy_object.matrix_world.translation), str(c.node.bone_name)),
            float(c.shape.sphere.radius),
        )
        for c in sb.colliders
        if c.bpy_object and c.shape_type == "Sphere"
    }

    safe = []
    for gid, gname in group_refs:
        if (
            gname.startswith("Adaptive_")
            or gname.startswith("HairTorsoCore")
            or gname.startswith("HairBackTorsoCore")
            or gname.startswith("HairFrontTorsoCore")
            or gname.startswith("HairSkirtCore")
            or gname.startswith("HairUpperArm_")
            or gname.startswith("HairForearmHand_")
            or gname.startswith("HairWall_")
            or gname == "Stage2 far-field clearance"
        ):
            safe.append((gid, gname))
            continue
        cids = group_map.get(gid, set())
        crosses = any(
            (jp - cpos).length < rad + float(hit_radius)
            for jp in posed_joints
            for cid in cids
            if cid in collider_map
            for cpos, rad in [collider_map[cid]]
        )
        if not crosses:
            safe.append((gid, gname))
    return safe


def spring_overlap_report(document: dict) -> dict:
    """Check serialized spheres and capsules with the Stage 3 head/tip convention."""
    spring_bone = document.get("extensions", {}).get("VRMC_springBone", {})
    worlds, parents = node_world_matrices(document)
    colliders = spring_bone.get("colliders", [])
    overlaps = []
    minimum = float("inf")
    for spring in spring_bone.get("springs", []):
        points, radii = spring_rest_samples(spring, worlds, parents)
        for collider_id in sorted(spring_collider_indices(spring, spring_bone)):
            clearances = collider_signed_clearance(points, radii, colliders[collider_id], worlds)
            minimum = min(minimum, float(clearances.min()))
            for index in np.flatnonzero(clearances < -1e-6):
                joint = spring["joints"][index // 2 + index % 2]
                overlaps.append({
                    "spring": spring.get("name", ""),
                    "bone": document["nodes"][joint["node"]].get("name", str(joint["node"])),
                    "end": "tail" if index % 2 else "head",
                    "collider": collider_id,
                    "overlap_m": float(-clearances[index]),
                })
    overlaps.sort(key=lambda row: row["overlap_m"], reverse=True)
    return {
        "rest_overlap": overlaps[0]["overlap_m"] if overlaps else 0.0,
        "min_clearance_m": minimum if math.isfinite(minimum) else None,
        "overlaps": overlaps[:32],
    }


def downscale_oversized_images(max_px: int = 2048) -> int:
    """Resize >2K images IN MEMORY ONLY before VRM export (source Stage 1 GLBs stay untouched)."""
    resized = 0
    for img in bpy.data.images:
        w, h = img.size[0], img.size[1]
        if w <= max_px and h <= max_px or w <= 0 or h <= 0:
            continue
        scale = max_px / float(max(w, h))
        nw = max(64, int(round(w * scale)))
        nh = max(64, int(round(h * scale)))
        try:
            img.scale(nw, nh)
            img.pack()
            resized += 1
        except Exception as exc:
            log("image scale skipped", img.name, exc)
    return resized


def grade_material_images(objects, cfg: dict) -> dict:
    """Declarative albedo grade for generated outfit textures (Tripo delights/lightens albedo).

    Applies a luminance-preserving saturation scale plus gain/offset to the sRGB base-color
    textures of module meshes only; normal/roughness/AO and skin materials are never touched.
    """
    if not cfg or not cfg.get("enabled", False):
        return {"images_graded": 0, "skipped": True}
    gain = float(cfg.get("gain", 1.0))
    offset = float(cfg.get("offset", 0.0))
    saturation = float(cfg.get("saturation", 1.0))
    skip_tokens = tuple(str(t).lower() for t in cfg.get("skip_name_contains", ["skin", "body", "normal", "rough", "metal", "ao"]))
    images = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        for mat in obj.data.materials:
            if not mat or not mat.use_nodes or not mat.node_tree:
                continue
            if any(t and t in mat.name.lower() for t in skip_tokens):
                continue
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image and node.image not in images:
                    if any(t and t in node.image.name.lower() for t in skip_tokens):
                        continue
                    images.append(node.image)
    graded = []
    for img in images:
        try:
            if img.size[0] <= 0 or img.size[1] <= 0:
                continue
            if img.colorspace_settings.name not in {"sRGB", "sRGB EOTF"}:
                continue
            buf = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)
            rgb = buf[:, :3]
            lum = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
            rgb = lum[:, None] + (rgb - lum[:, None]) * saturation
            rgb = rgb * gain + offset
            buf[:, :3] = np.clip(rgb, 0.0, 1.0)
            img.pixels[:] = buf.ravel()
            img.pack()
            graded.append(img.name)
        except Exception as exc:
            log("material grade skipped", img.name, exc)
    log(f"graded {len(graded)} textures gain={gain} offset={offset} sat={saturation}")
    return {"images_graded": len(graded), "images": graded, "gain": gain, "offset": offset, "saturation": saturation}


def _save_and_pack_rgba(name: str, rgba_hw4: np.ndarray, tex_dir: Path, colorspace: str = "sRGB"):
    h, w, _ = rgba_hw4.shape
    tex_dir.mkdir(parents=True, exist_ok=True)
    img = bpy.data.images.new(name, width=w, height=h, alpha=True)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.clip(rgba_hw4, 0.0, 1.0).astype(np.float32).ravel())
    img.filepath_raw = str(tex_dir / f"{name}.png")
    img.file_format = "PNG"
    img.save()
    img.pack()
    return img


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def generate_anime_matcap(kind: str, tex_dir: Path, size: int = 512):
    """Procedurally generate high-contrast additive VRM 1.0 MToon1 anime MatCap PNGs.

    Because VRM 1.0 MToon1 adds matcapTexture * matcapFactor on top of lit/shade color,
    shadow bands stay near-zero while specular slashes & Fresnel rims gleam cleanly.
    """
    lin = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    nx, ny = np.meshgrid(lin, lin)  # Blender image row 0 is bottom (-1), top is +1
    r2 = nx * nx + ny * ny
    nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(r2, 1.0)))
    inside = (r2 <= 1.02).astype(np.float32)

    rgb = np.zeros((size, size, 3), dtype=np.float32)
    if kind == "gold":
        # High-contrast anime metallic gold reflection (crisp platinum-white slash + warm amber counter-band + deep dark equator!)
        d = -0.45 * nx + 0.89 * ny
        # 1. Razor-sharp primary platinum-white cel specular slash (narrow & crisp like side_left/side_right!)
        spec1 = np.exp(-((d - 0.52) / 0.085) ** 2) * _smoothstep(0.22, 0.45, nz)
        spec1_sharp = _smoothstep(0.40, 0.72, spec1)
        # 2. Compact warm honey-gold rim right next to primary specular
        band_gold = np.exp(-((d - 0.28) / 0.15) ** 2) * _smoothstep(0.14, 0.38, nz)
        # 3. Crisp lower warm golden-amber counter-reflection
        band_low = np.exp(-((d + 0.48) / 0.14) ** 2) * _smoothstep(0.18, 0.48, nz)
        # 4. Tight grazing metallic gold Fresnel glint
        fresnel = ((1.0 - nz) ** 3.2) * _smoothstep(-0.30, 0.65, ny)
        rgb += spec1_sharp[:, :, None] * np.array([1.00, 0.98, 0.88], dtype=np.float32) * 1.00
        rgb += band_gold[:, :, None] * np.array([0.92, 0.58, 0.08], dtype=np.float32) * 0.28
        rgb += band_low[:, :, None] * np.array([0.82, 0.44, 0.06], dtype=np.float32) * 0.36
        rgb += fresnel[:, :, None] * np.array([0.96, 0.68, 0.16], dtype=np.float32) * 0.38
        # Deep dark equator so roasted-bronze cel shadows stay super deep & jewel-like in Warudo!
        equator_cut = 1.0 - 0.94 * np.exp(-((d + 0.10) / 0.18) ** 2)
        rgb *= equator_cut[:, :, None]
    elif kind == "silver":
        d = -0.42 * nx + 0.91 * ny
        spec1 = _smoothstep(0.35, 0.75, np.exp(-((d - 0.48) / 0.12) ** 2) * _smoothstep(0.18, 0.45, nz))
        band2 = np.exp(-((d + 0.42) / 0.18) ** 2) * _smoothstep(0.15, 0.45, nz)
        fresnel = (1.0 - nz) ** 3.0
        rgb += spec1[:, :, None] * np.array([0.96, 0.98, 1.00], dtype=np.float32) * 0.92
        rgb += band2[:, :, None] * np.array([0.45, 0.52, 0.65], dtype=np.float32) * 0.35
        rgb += fresnel[:, :, None] * np.array([0.75, 0.82, 0.95], dtype=np.float32) * 0.42
    else:  # "hair" silky anime angel-ring highlight
        ring = np.exp(-((ny - 0.34) / 0.14) ** 2) * np.exp(-((nx) / 0.78) ** 2) * _smoothstep(0.22, 0.55, nz)
        rim = ((1.0 - nz) ** 3.2) * _smoothstep(-0.20, 0.70, ny)
        rgb += ring[:, :, None] * np.array([0.92, 0.92, 0.98], dtype=np.float32) * 0.72
        rgb += rim[:, :, None] * np.array([0.85, 0.86, 0.96], dtype=np.float32) * 0.26

    rgb *= inside[:, :, None]
    rgba = np.concatenate([np.clip(rgb, 0.0, 1.0), np.ones((size, size, 1), dtype=np.float32)], axis=2)
    return _save_and_pack_rgba(f"MatCap_Anime_{kind.capitalize()}", rgba, tex_dir, colorspace="sRGB")


def _find_material_images(mat) -> tuple:
    """Return (base_color_image, normal_image) from a Principled/glTF material node tree."""
    if not mat or not mat.use_nodes or not mat.node_tree:
        return None, None
    base_img = None
    norm_img = None
    for nd in mat.node_tree.nodes:
        if nd.type != "TEX_IMAGE" or not nd.image:
            continue
        lname = nd.image.name.lower()
        if "normal" in lname:
            norm_img = nd.image
        elif not any(t in lname for t in ("rough", "metal", "ao", "orm", "emissive")):
            if base_img is None or nd.image.colorspace_settings.name in ("sRGB", "sRGB EOTF"):
                base_img = nd.image
    return base_img, norm_img


def _save_and_reload_packed_image(img, out_path: Path):
    """Save modified Blender image to PNG and return a fresh packed bpy.types.Image
    (avoids Blender 5.3 keeping stale pre-edit packed_file bytes during glTF/VRM export!)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if getattr(img, "packed_file", None) is not None:
        try:
            img.unpack(method="REMOVE")
        except Exception:
            pass
    img.filepath_raw = str(out_path)
    img.file_format = "PNG"
    img.save()
    fresh = bpy.data.images.load(str(out_path), check_existing=False)
    fresh.name = f"{out_path.stem}"
    try:
        fresh.colorspace_settings.name = "sRGB"
    except Exception:
        pass
    fresh.pack()
    return fresh


def despill_and_purify_albedo(img, mode: str, tex_dir: Path, cfg: dict | None = None):
    """Eliminate cyan/teal/greenish color spill and purify anime hair/gold/cloth palette in place."""
    if img is None or img.size[0] <= 0 or img.size[1] <= 0:
        return {"skipped": True}
    cfg = cfg or {}
    w, h = img.size[0], img.size[1]
    buf = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    rgb = buf[:, :, :3].copy()
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)

    cyan_ex = 0.5 * (g + b) - r
    green_ex = g - np.maximum(r, b)
    despilled_px = 0
    gold_px = 0

    if mode == "hair_ears":
        # 1. Aggressive cyan/teal/blue-green despill (cleans cyan mannequin bleed & cool crevices!)
        blue_ex = b - np.maximum(r, g)
        spill_w = np.maximum(
            np.clip((cyan_ex - 0.012) / 0.045, 0.0, 1.0),
            np.maximum(
                np.clip((green_ex - 0.006) / 0.032, 0.0, 1.0),
                np.clip((blue_ex - 0.045) / 0.080, 0.0, 1.0) * (lum > 0.22),
            ),
        )
        # Neutral silvery-white with delicate cool-lavender balance (never mint/teal!)
        neutral = np.stack([lum * 0.995, lum * 0.985, lum * 1.015], axis=-1)
        rgb = rgb * (1.0 - spill_w[:, :, None]) + neutral * spill_w[:, :, None]
        despilled_px = int((spill_w > 0.05).sum())

        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b

        # 2. Identify soft blush-pink inner rabbit ears so we NEVER shift them toward gold
        is_pink = (r > g + 0.025) & (r > b + 0.015) & (b >= g * 0.85) & (lum > 0.45)

        # 3. Purify golden hair streaks, braid ribbons & clip gold -> vivid warm amber/honey gold (ZERO yellow-green!)
        gold_ex = np.minimum(r, g) - b
        gold_w = np.clip((gold_ex - 0.070) / 0.10, 0.0, 1.0) * np.clip((r - 0.28) / 0.20, 0.0, 1.0) * (~is_pink)
        if (gold_w > 0.05).any():
            gold_px = int((gold_w > 0.05).sum())
            # Pull greenish-yellow warmly into rich honey-amber gold (#FFBA24..#FFD654)
            r_g = np.clip(r * 1.08 + 0.02, 0.0, 1.0)
            g_g = np.minimum(g * 0.94, r_g * 0.75)
            b_g = np.minimum(b * 0.62, r_g * 0.22)
            gold_rgb = np.stack([r_g, g_g, b_g], axis=-1)
            glum = (0.299 * r_g + 0.587 * g_g + 0.114 * b_g)[:, :, None]
            gold_rgb = np.clip(glum + (gold_rgb - glum) * 1.32, 0.0, 1.0)
            rgb = rgb * (1.0 - gold_w[:, :, None]) + gold_rgb * gold_w[:, :, None]

        # 4. Soften & purify blush-pink inner ear fur (remove any grey-green shadow tint)
        if is_pink.any():
            rgb[is_pink, 0] = np.clip(rgb[is_pink, 0] * 1.02, 0.0, 1.0)
            rgb[is_pink, 1] = np.minimum(rgb[is_pink, 1], rgb[is_pink, 0] * 0.90)
            rgb[is_pink, 2] = np.clip(rgb[is_pink, 2] * 1.01, 0.0, 1.0)

        # 5. Bright crisp silver-white hair & pure deep black hairclip
        r2, g2, b2 = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        lum2 = 0.299 * r2 + 0.587 * g2 + 0.114 * b2
        sat2 = (np.maximum(np.maximum(r2, g2), b2) - np.minimum(np.minimum(r2, g2), b2)) / np.maximum(np.maximum(np.maximum(r2, g2), b2), 1e-4)
        pure_white = (lum2 > 0.52) & (sat2 < 0.16) & (gold_w < 0.05) & (~is_pink)
        if pure_white.any():
            # Preserve sculpted braid/lock contrast & prevent Warudo highlight blowout (cap white hair <= 0.87)
            l_src = lum2[pure_white]
            l_pw = np.clip(0.46 + (l_src - 0.52) * 0.86, 0.44, 0.87)
            rgb[pure_white, 0] = rgb[pure_white, 0] * 0.25 + (l_pw * 0.990) * 0.75
            rgb[pure_white, 1] = rgb[pure_white, 1] * 0.25 + (l_pw * 0.985) * 0.75
            rgb[pure_white, 2] = rgb[pure_white, 2] * 0.25 + (np.clip(l_pw * 1.025, 0.0, 0.90)) * 0.75
        pure_black = (lum2 < 0.17) & (sat2 < 0.25)
        if pure_black.any():
            l_pb = lum2[pure_black] * 0.85
            rgb[pure_black, 0] = l_pb * 0.96
            rgb[pure_black, 1] = l_pb * 0.96
            rgb[pure_black, 2] = l_pb * 1.02

    elif mode == "outfit_body":
        # 1. Eliminate cyan/teal/greenish spill across jacket, cream shirt, white shorts & seams
        spill_w = np.maximum(
            np.clip((cyan_ex - 0.010) / 0.040, 0.0, 1.0),
            np.clip((green_ex - 0.006) / 0.028, 0.0, 1.0),
        )
        neutral = np.stack([lum * 1.00, lum * 0.99, lum * 1.005], axis=-1)
        rgb = rgb * (1.0 - spill_w[:, :, None]) + neutral * spill_w[:, :, None]
        despilled_px = int((spill_w > 0.05).sum())

        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        sat = (cmax - cmin) / np.maximum(cmax, 1e-4)

        # 2. Purify gold metal armor texels -> high-contrast lustrous imperial gold + deep bronze crevices
        #    (keeps albedo rich & mid-dark so additive MToon1 Gold MatCap specular slashes POP dramatically!)
        gold_ex = np.minimum(r, g) - b
        gold_w = (
            np.clip((gold_ex - 0.11) / 0.10, 0.0, 1.0)
            * np.clip((r - 0.28) / 0.18, 0.0, 1.0)
            * np.clip((0.64 - b / np.maximum(r, 1e-4)) / 0.14, 0.0, 1.0)
        )
        if (gold_w > 0.05).any():
            gold_px = int((gold_w > 0.05).sum())
            # S-curve contrast on gold luminance so sculpted pauldron/greave grooves deepen into rich bronze
            # while lit armor stays lustrous champagne-gold (never heavy orange)!
            l_norm = np.clip((lum - 0.20) / 0.65, 0.0, 1.0)
            l_scurve = np.clip(0.20 + 0.74 * (l_norm ** 1.35), 0.16, 0.94)
            scale_l = l_scurve / np.maximum(lum, 1e-4)
            r_g = np.clip(r * scale_l * 1.05, 0.0, 0.96)
            g_g = np.clip(np.minimum(g * scale_l * 1.00, r_g * 0.81), 0.0, 0.84)
            b_g = np.clip(np.minimum(b * scale_l * 0.70, r_g * 0.30), 0.0, 0.36)
            gold_rgb = np.stack([r_g, g_g, b_g], axis=-1)
            glum = (0.299 * r_g + 0.587 * g_g + 0.114 * b_g)[:, :, None]
            gold_rgb = np.clip(glum + (gold_rgb - glum) * 1.18, 0.0, 1.0)
            rgb = rgb * (1.0 - gold_w[:, :, None]) + gold_rgb * gold_w[:, :, None]

        # 3. Clean deep techwear charcoal-black (neutral, rich, never muddy green-grey or flat void)
        dark_cloth = (lum < 0.22) & (sat < 0.26) & (gold_w < 0.05)
        if dark_cloth.any():
            l_dc = np.clip(lum[dark_cloth] * 0.90, 0.025, 0.20)
            rgb[dark_cloth, 0] = rgb[dark_cloth, 0] * 0.25 + (l_dc * 0.96) * 0.75
            rgb[dark_cloth, 1] = rgb[dark_cloth, 1] * 0.25 + (l_dc * 0.96) * 0.75
            rgb[dark_cloth, 2] = rgb[dark_cloth, 2] * 0.25 + (l_dc * 1.04) * 0.75

        # 4. Crisp clean cream inner shirt & pure white shorts (cap brights <= 0.88; protect bare warm-peach leg skin!)
        is_peach_skin = (rgb[:, :, 0] > rgb[:, :, 1] + 0.028) & (rgb[:, :, 1] >= rgb[:, :, 2] + 0.008) & (lum > 0.54) & (sat < 0.32) & (gold_w < 0.05)
        if is_peach_skin.any():
            # Keep bare legs warm cream-peach matching VRoid Face/Body (#ECC7B6) cleanly
            l_sk = np.clip(lum[is_peach_skin] * 0.98, 0.56, 0.89)
            rgb[is_peach_skin, 0] = np.clip(l_sk * 1.06, 0.0, 0.94)
            rgb[is_peach_skin, 1] = np.clip(l_sk * 0.92, 0.0, 0.82)
            rgb[is_peach_skin, 2] = np.clip(l_sk * 0.85, 0.0, 0.76)

        bright_cloth = (lum > 0.60) & (sat < 0.22) & (gold_w < 0.05) & (~is_peach_skin)
        if bright_cloth.any():
            # Preserve warm cream vs neutral white while eliminating green/blue mud
            warm_cream = bright_cloth & ((rgb[:, :, 0] - rgb[:, :, 2]) > 0.045)
            pure_w = bright_cloth & (~warm_cream)
            if warm_cream.any():
                l_wc = np.clip(0.54 + (lum[warm_cream] - 0.60) * 0.82, 0.52, 0.86)
                rgb[warm_cream, 0] = np.clip(l_wc * 1.02, 0.0, 0.89)
                rgb[warm_cream, 1] = np.clip(l_wc * 0.975, 0.0, 0.86)
                rgb[warm_cream, 2] = np.clip(l_wc * 0.89, 0.0, 0.80)
            if pure_w.any():
                l_pw = np.clip(0.54 + (lum[pure_w] - 0.60) * 0.84, 0.52, 0.88)
                rgb[pure_w, 0] = l_pw * 0.99
                rgb[pure_w, 1] = l_pw * 0.99
                rgb[pure_w, 2] = np.clip(l_pw * 1.015, 0.0, 0.90)

    buf[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    img.pixels.foreach_set(buf.ravel())
    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in img.name)[:60]
    fresh_img = _save_and_reload_packed_image(img, tex_dir / f"{safe_stem}_v43clean.png")
    return fresh_img, {"image": fresh_img.name, "mode": mode, "despilled_px": despilled_px, "gold_purified_px": gold_px}


def bake_3d_cavity_ao_to_albedo(obj, img, mode: str, tex_dir: Path, cfg: dict | None = None):
    """Bake real 3D geometric ambient occlusion + Laplacian concavity directly into albedo crevices
    (braid twists, hair lock valleys, ear hollows, white cloth folds) so bright anime white surfaces
    retain crisp sculpted readability under strong real-time studio lighting (Warudo/Unity)."""
    cfg = cfg or {}
    strength = float(cfg.get("cavity_ao_strength", 0.90 if mode == "hair_ears" else 0.55))
    if strength <= 1e-4 or obj is None or img is None or not obj.data.uv_layers.active:
        return img, {"skipped": True}

    me = obj.data
    nv = len(me.vertices)
    if nv < 10 or len(me.polygons) < 10:
        return img, {"skipped": True}

    mat_w = obj.matrix_world
    rot3 = mat_w.to_3x3()
    P = np.array([(mat_w @ v.co) for v in me.vertices], dtype=np.float64)
    Nrm = np.array([(rot3 @ v.normal).normalized() for v in me.vertices], dtype=np.float64)

    # 1. Multi-ring Laplacian concavity (captures sculpted braid twists, hair lock crevices & fold valleys)
    E = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    S = P.copy()
    if len(E) > 0:
        deg = np.zeros(nv, dtype=np.float64)
        np.add.at(deg, E[:, 0], 1.0)
        np.add.at(deg, E[:, 1], 1.0)
        inv_deg = 1.0 / np.maximum(deg, 1.0)
        for _ in range(3):
            acc = np.zeros_like(S)
            np.add.at(acc, E[:, 0], S[E[:, 1]])
            np.add.at(acc, E[:, 1], S[E[:, 0]])
            S = np.where(deg[:, None] > 0, 0.30 * S + 0.70 * (acc * inv_deg[:, None]), S)
    conc = np.sum((S - P) * Nrm, axis=1)
    cav_v = np.clip(conc / (0.0038 if mode == "hair_ears" else 0.0045), 0.0, 1.0)

    # 2. Fast 12-ray hemisphere BVH Ambient Occlusion
    me.calc_loop_triangles()
    bvh_verts = [Vector(p) for p in P]
    bvh_tris = [tuple(t.vertices) for t in me.loop_triangles]
    tree = BVHTree.FromPolygons(bvh_verts, bvh_tris, all_triangles=True)
    n_rays = 12
    phi = math.pi * (3.0 - math.sqrt(5.0))
    hemi_dirs = []
    for k in range(n_rays):
        z = 0.20 + 0.76 * (k + 0.5) / n_rays
        r_xy = math.sqrt(max(0.0, 1.0 - z * z))
        th = phi * k
        hemi_dirs.append((r_xy * math.cos(th), r_xy * math.sin(th), z))

    max_dist = 0.055 if mode == "hair_ears" else 0.065
    ao_v = np.zeros(nv, dtype=np.float32)
    for i in range(nv):
        n = Vector(Nrm[i])
        if n.length_squared < 1e-8:
            continue
        up = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        t1 = up.cross(n).normalized()
        t2 = n.cross(t1)
        orig = bvh_verts[i] + n * 0.0012
        hit_acc = 0.0
        for dx, dy, dz in hemi_dirs:
            dvec = t1 * dx + t2 * dy + n * dz
            hit = tree.ray_cast(orig, dvec, max_dist)
            if hit[0] is not None:
                hit_acc += (1.0 - float(hit[3]) / max_dist) ** 0.75
        ao_v[i] = hit_acc / n_rays

    occ_v = np.clip(0.62 * ao_v + 0.45 * cav_v, 0.0, 1.0).astype(np.float32)

    # 3. Pure-NumPy vectorized UV splat + dilation + separable Gaussian blur (zero PIL dependency!)
    uv_data = me.uv_layers.active.data
    n_lt = len(me.loop_triangles)
    t_uv = np.empty((n_lt, 3, 2), dtype=np.float32)
    t_occ = np.empty((n_lt, 3), dtype=np.float32)
    for ti, lt in enumerate(me.loop_triangles):
        for j in range(3):
            uv = uv_data[lt.loops[j]].uv
            t_uv[ti, j, 0] = uv[0] % 1.0
            t_uv[ti, j, 1] = uv[1] % 1.0
            t_occ[ti, j] = occ_v[lt.vertices[j]]

    map_res = 512
    acc_sum = np.zeros((map_res, map_res), dtype=np.float32)
    acc_cnt = np.zeros((map_res, map_res), dtype=np.float32)
    # 10 barycentric sub-samples per triangle for dense smooth UV coverage
    bary_pts = (
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
        (0.3333, 0.3333, 0.3334),
        (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6),
    )
    for b0, b1, b2 in bary_pts:
        us = b0 * t_uv[:, 0, 0] + b1 * t_uv[:, 1, 0] + b2 * t_uv[:, 2, 0]
        vs = b0 * t_uv[:, 0, 1] + b1 * t_uv[:, 1, 1] + b2 * t_uv[:, 2, 1]
        os_ = b0 * t_occ[:, 0] + b1 * t_occ[:, 1] + b2 * t_occ[:, 2]
        ix = np.clip((us * (map_res - 1)).astype(np.int32), 0, map_res - 1)
        iy = np.clip((vs * (map_res - 1)).astype(np.int32), 0, map_res - 1)
        np.add.at(acc_sum, (iy, ix), os_)
        np.add.at(acc_cnt, (iy, ix), 1.0)

    valid = acc_cnt > 0.0
    grid = np.where(valid, acc_sum / np.maximum(acc_cnt, 1.0), 0.0)
    # 5 passes of weighted neighbor fill (fills tiny interior gaps + pads UV seam margins cleanly!)
    for _ in range(5):
        v_f = valid.astype(np.float32)
        p_g = np.pad(grid * v_f, 1, mode="edge")
        p_v = np.pad(v_f, 1, mode="edge")
        ns = (
            p_g[:-2, :-2] + p_g[:-2, 1:-1] + p_g[:-2, 2:]
            + p_g[1:-1, :-2] + p_g[1:-1, 2:]
            + p_g[2:, :-2] + p_g[2:, 1:-1] + p_g[2:, 2:]
        )
        nv_n = (
            p_v[:-2, :-2] + p_v[:-2, 1:-1] + p_v[:-2, 2:]
            + p_v[1:-1, :-2] + p_v[1:-1, 2:]
            + p_v[2:, :-2] + p_v[2:, 1:-1] + p_v[2:, 2:]
        )
        fill = (~valid) & (nv_n > 0.0)
        if not fill.any():
            break
        grid = np.where(fill, ns / np.maximum(nv_n, 1.0), grid)
        valid = valid | fill

    # 2 passes of separable Gaussian blur for silky anti-aliased anime crevice shading
    for _ in range(2):
        px_g = np.pad(grid, ((0, 0), (1, 1)), mode="edge")
        grid = 0.25 * px_g[:, :-2] + 0.50 * px_g[:, 1:-1] + 0.25 * px_g[:, 2:]
        py_g = np.pad(grid, ((1, 1), (0, 0)), mode="edge")
        grid = 0.25 * py_g[:-2, :] + 0.50 * py_g[1:-1, :] + 0.25 * py_g[2:, :]

    # Pure-NumPy bilinear upscale from (map_res, map_res) -> (h, w)
    w, h = img.size[0], img.size[1]
    ys = np.linspace(0.0, map_res - 1.0, h, dtype=np.float32)
    xs = np.linspace(0.0, map_res - 1.0, w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, map_res - 1)
    x1 = np.minimum(x0 + 1, map_res - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    occ_arr = (
        grid[y0[:, None], x0[None, :]] * (1.0 - wy) * (1.0 - wx)
        + grid[y0[:, None], x1[None, :]] * (1.0 - wy) * wx
        + grid[y1[:, None], x0[None, :]] * wy * (1.0 - wx)
        + grid[y1[:, None], x1[None, :]] * wy * wx
    )

    buf = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    rgb = buf[:, :, :3]
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    if mode == "hair_ears":
        mask = np.clip((lum - 0.16) / 0.25, 0.0, 1.0)
        drop = (occ_arr * mask * strength)[:, :, None] * np.array([0.46, 0.44, 0.30], dtype=np.float32)
        rgb = rgb * np.clip(1.0 - drop, 0.42, 1.0)
    else:
        # Subtle sculptural crevice shading on bright white/cream cloth & gold armor grooves (keep warm peach skin soft!)
        is_skin_ao = (rgb[:, :, 0] > rgb[:, :, 1] + 0.028) & (rgb[:, :, 1] >= rgb[:, :, 2] + 0.008) & (lum > 0.50)
        mask = np.clip((lum - 0.24) / 0.25, 0.0, 1.0) * np.where(is_skin_ao, 0.22, 1.0)
        drop = (occ_arr * mask * strength)[:, :, None] * np.array([0.36, 0.36, 0.30], dtype=np.float32)
        rgb = rgb * np.clip(1.0 - drop, 0.52, 1.0)

    buf[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    img.pixels.foreach_set(buf.ravel())
    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in img.name)[:56]
    fresh_img = _save_and_reload_packed_image(img, tex_dir / f"{safe_stem}_v45ao.png")
    return fresh_img, {
        "image": fresh_img.name,
        "mode": mode,
        "strength": strength,
        "occ_mean": round(float(occ_v.mean()), 4),
        "occ_p90": round(float(np.percentile(occ_v, 90)), 4),
    }


def delight_under_sleeve_ao(obj, img, tex_dir: Path, cfg: dict | None = None):
    """Remove Tripo-baked dark brownish-gray AO shadow pockets on the hollow downward-facing undersides
    of puffy sleeves (|X| in [0.135, 0.46], Z in [1.10, 1.36], wn.z < -0.15) while strictly preserving
    saturated gold/orange embroidery, trim, and subtle natural cloth fold shading."""
    cfg = cfg or {}
    if not bool(cfg.get("delight_under_sleeve_ao", False)) or img is None or obj.type != "MESH":
        return img, {"skipped": True}
    me = obj.data
    if not me.uv_layers.active or not len(me.polygons):
        return img, {"skipped": True, "reason": "no_uv"}

    me.calc_loop_triangles()
    w, h = int(img.size[0]), int(img.size[1])
    if w < 16 or h < 16:
        return img, {"skipped": True, "reason": "tiny_image"}

    mw = obj.matrix_world
    nmat = mw.to_3x3().inverted_safe().transposed()
    uv_data = me.uv_layers.active.data
    verts_w = [mw @ v.co for v in me.vertices]

    # 1. Rasterize downward-facing puffy-sleeve underside UV triangles onto a 512x512 mask grid
    res = 512
    m_grid = np.zeros((res, res), dtype=np.float32)
    sel_tris = 0
    for tri in me.loop_triangles:
        v0, v1, v2 = verts_w[tri.vertices[0]], verts_w[tri.vertices[1]], verts_w[tri.vertices[2]]
        cen = (v0 + v1 + v2) / 3.0
        ax = abs(float(cen.x))
        cz = float(cen.z)
        if ax < 0.132 or ax > 0.465 or cz < 1.08 or cz > 1.37:
            continue
        wn = (nmat @ tri.normal).normalized()
        wnz = float(wn.z)
        # Strong weight on downward-facing underside + gentle armpit-hollow wrap
        if wnz < -0.10:
            wt = float(np.clip((-0.10 - wnz) / 0.16, 0.55, 1.0))
        elif ax < 0.34 and cz < 1.32 and wnz < 0.10:
            wt = float(np.clip((0.10 - wnz) / 0.22, 0.0, 0.85))
        else:
            continue
        sel_tris += 1
        uvs = [uv_data[li].uv for li in tri.loops]
        xs = [float(uv.x % 1.0) * (res - 1) for uv in uvs]
        ys = [float(uv.y % 1.0) * (res - 1) for uv in uvs]
        x_lo = max(0, int(math.floor(min(xs))))
        x_hi = min(res - 1, int(math.ceil(max(xs))))
        y_lo = max(0, int(math.floor(min(ys))))
        y_hi = min(res - 1, int(math.ceil(max(ys))))
        if x_hi < x_lo or y_hi < y_lo or (x_hi - x_lo) > 120 or (y_hi - y_lo) > 120:
            continue
        gx = np.arange(x_lo, x_hi + 1, dtype=np.float32)[None, :]
        gy = np.arange(y_lo, y_hi + 1, dtype=np.float32)[:, None]
        x0, y0 = xs[0], ys[0]
        x1, y1 = xs[1], ys[1]
        x2, y2 = xs[2], ys[2]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            m_grid[y_lo : y_hi + 1, x_lo : x_hi + 1] = np.maximum(m_grid[y_lo : y_hi + 1, x_lo : x_hi + 1], wt)
            continue
        a = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        b = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        c = 1.0 - a - b
        inside = (a >= -0.06) & (b >= -0.06) & (c >= -0.06)
        sub = m_grid[y_lo : y_hi + 1, x_lo : x_hi + 1]
        sub[inside] = np.maximum(sub[inside], wt)

    if sel_tris == 0:
        return img, {"skipped": True, "reason": "no_under_sleeve_tris"}

    # 2. Dilate 4px (eliminates UV island seam dark borders) + separable smooth feather (zero hard edges!)
    for _ in range(4):
        p = np.pad(m_grid, 1, mode="edge")
        m_grid = np.maximum.reduce([
            p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
            p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
            p[2:, :-2], p[2:, 1:-1], p[2:, 2:],
        ])
    for _ in range(6):
        px = np.pad(m_grid, ((0, 0), (1, 1)), mode="edge")
        m_grid = 0.25 * px[:, :-2] + 0.50 * px[:, 1:-1] + 0.25 * px[:, 2:]
        py = np.pad(m_grid, ((1, 1), (0, 0)), mode="edge")
        m_grid = 0.25 * py[:-2, :] + 0.50 * py[1:-1, :] + 0.25 * py[2:, :]

    # Bilinear upsample 512x512 mask -> (h, w)
    ys_u = np.linspace(0.0, res - 1.0001, h, dtype=np.float32)
    xs_u = np.linspace(0.0, res - 1.0001, w, dtype=np.float32)
    yu0 = np.floor(ys_u).astype(np.int32)
    xu0 = np.floor(xs_u).astype(np.int32)
    yu1 = np.minimum(yu0 + 1, res - 1)
    xu1 = np.minimum(xu0 + 1, res - 1)
    wy = (ys_u - yu0)[:, None]
    wx = (xs_u - xu0)[None, :]
    mask_hw = (
        m_grid[yu0[:, None], xu0[None, :]] * (1.0 - wy) * (1.0 - wx)
        + m_grid[yu0[:, None], xu1[None, :]] * (1.0 - wy) * wx
        + m_grid[yu1[:, None], xu0[None, :]] * wy * (1.0 - wx)
        + m_grid[yu1[:, None], xu1[None, :]] * wy * wx
    )

    buf = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    rgb = buf[:, :, :3].copy()
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    cmax = np.max(rgb, axis=2)
    cmin = np.min(rgb, axis=2)
    chroma = cmax - cmin

    core = mask_hw > 0.35
    before_p10 = float(np.percentile(lum[core], 10)) if np.any(core) else 0.0
    before_min = float(lum[core].min()) if np.any(core) else 0.0
    before_med = float(np.median(lum[core])) if np.any(core) else 0.0

    # Protect bright warm orange/gold embroidery while lifting dark gray/brown baked AO shadow pockets!
    is_embro = np.clip((chroma - 0.19) / 0.09, 0.0, 1.0) * np.clip((rgb[:, :, 0] - 0.52) / 0.14, 0.0, 1.0)
    cloth_core = core & (is_embro < 0.25)
    before_p10 = float(np.percentile(lum[cloth_core], 10)) if np.any(cloth_core) else 0.0
    before_min = float(lum[cloth_core].min()) if np.any(cloth_core) else 0.0
    before_med = float(np.median(lum[cloth_core])) if np.any(cloth_core) else 0.0

    shadow_need = np.clip((0.80 - lum) / 0.38, 0.0, 1.0)
    target_ivory = np.array(cfg.get("under_sleeve_target_rgb", [0.87, 0.83, 0.79]), dtype=np.float32)
    # Retain ~16% subtle fold shading so sleeves remain sculpted crisp ivory cloth (not flat plastic!)
    fold_shade = (0.86 + 0.14 * np.clip(lum / 0.78, 0.0, 1.0))[:, :, None]
    lifted_rgb = target_ivory[None, None, :] * fold_shade
    blend = (np.clip(mask_hw * 1.25, 0.0, 1.0) * (1.0 - is_embro) * np.clip(0.96 * np.power(shadow_need, 0.55), 0.0, 0.97))[:, :, None]
    out_rgb = rgb * (1.0 - blend) + lifted_rgb * blend
    # Never darken already-bright ivory pixels inside the mask
    rgb_new = np.where((mask_hw > 0.01)[:, :, None], np.maximum(rgb, out_rgb), rgb)

    lum_after = 0.299 * rgb_new[:, :, 0] + 0.587 * rgb_new[:, :, 1] + 0.114 * rgb_new[:, :, 2]
    after_p10 = float(np.percentile(lum_after[cloth_core], 10)) if np.any(cloth_core) else 0.0
    after_min = float(lum_after[cloth_core].min()) if np.any(cloth_core) else 0.0
    after_med = float(np.median(lum_after[cloth_core])) if np.any(cloth_core) else 0.0

    buf[:, :, :3] = np.clip(rgb_new, 0.0, 1.0)
    img.pixels.foreach_set(buf.ravel())
    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in img.name)[:52]
    fresh_img = _save_and_reload_packed_image(img, tex_dir / f"{safe_stem}_delight.png")
    info = {
        "image": fresh_img.name,
        "under_sleeve_tris": sel_tris,
        "core_pixels": int(core.sum()),
        "before_p10_luma": round(before_p10, 4),
        "before_min_luma": round(before_min, 4),
        "before_med_luma": round(before_med, 4),
        "after_p10_luma": round(after_p10, 4),
        "after_min_luma": round(after_min, 4),
        "after_med_luma": round(after_med, 4),
    }
    log("delight_under_sleeve_ao:", info)
    return fresh_img, info


def build_mtoon1_material(
    name: str,
    base_img=None,
    normal_img=None,
    matcap_img=None,
    *,
    base_color=(1.0, 1.0, 1.0, 1.0),
    shade_color=(0.76, 0.75, 0.80),
    shading_toony: float = 0.62,
    shading_shift: float = -0.08,
    gi_equalization: float = 0.78,
    matcap_factor=(0.0, 0.0, 0.0),
    rim_color=(0.25, 0.26, 0.30),
    rim_fresnel_power: float = 3.2,
    rim_lift: float = 0.08,
    rim_lighting_mix: float = 0.55,
    normal_scale: float = 0.75,
    emissive_factor=(0.0, 0.0, 0.0),
    double_sided: bool = False,
):
    """Create a VRM 1.0 MToon1 material cleanly compatible with Blender VRM Add-on & Unity/Warudo."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = not bool(double_sided)
    m1 = mat.vrm_addon_extension.mtoon1
    m1.enabled = True
    m1.alpha_mode = "OPAQUE"
    m1.double_sided = bool(double_sided)
    m1.pbr_metallic_roughness.base_color_factor = tuple(float(c) for c in base_color)
    if base_img is not None:
        m1.pbr_metallic_roughness.base_color_texture.index.source = base_img
    if normal_img is not None:
        try:
            normal_img.colorspace_settings.name = "Non-Color"
            m1.normal_texture.index.source = normal_img
            m1.normal_texture.scale = float(normal_scale)
        except Exception:
            pass
    if any(float(c) > 1e-4 for c in emissive_factor):
        m1.emissive_factor = tuple(float(c) for c in emissive_factor)

    ext = m1.extensions.vrmc_materials_mtoon
    ext.shade_color_factor = tuple(float(c) for c in shade_color)
    if base_img is not None:
        ext.shade_multiply_texture.index.source = base_img
    ext.shading_toony_factor = float(shading_toony)
    ext.shading_shift_factor = float(shading_shift)
    ext.gi_equalization_factor = float(gi_equalization)
    if matcap_img is not None and any(float(c) > 1e-4 for c in matcap_factor):
        ext.matcap_texture.index.source = matcap_img
        ext.matcap_factor = tuple(float(c) for c in matcap_factor)
    ext.parametric_rim_color_factor = tuple(float(c) for c in rim_color)
    ext.parametric_rim_fresnel_power_factor = float(rim_fresnel_power)
    ext.parametric_rim_lift_factor = float(rim_lift)
    ext.rim_lighting_mix_factor = float(rim_lighting_mix)
    ext.outline_width_mode = "none"
    mat["stage2_preserve_mtoon1"] = True
    return mat


def split_gold_metal_faces(
    obj,
    base_img,
    gold_mat,
    *,
    source_slot: int = 0,
    gold_ex_thresh: float = 0.145,
    min_r: float = 0.34,
    max_b_over_r: float = 0.56,
    spatial_filter=None,
) -> int:
    """Split gold-metallic polygons on source_slot onto gold_mat using cleaned UV chroma + 1-ring island cleanup."""
    if obj is None or obj.type != "MESH" or base_img is None or not obj.data.uv_layers.active:
        return 0
    me = obj.data
    w, h = base_img.size[0], base_img.size[1]
    if w <= 0 or h <= 0:
        return 0
    px = np.array(base_img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3]
    uv_data = me.uv_layers.active.data
    verts_w = world_coords_np(obj)
    n_polys = len(me.polygons)

    cand = np.zeros(n_polys, dtype=bool)
    for pi, p in enumerate(me.polygons):
        if p.material_index != source_slot:
            continue
        if spatial_filter is not None:
            ctr = verts_w[list(p.vertices)].mean(axis=0)
            if not spatial_filter(ctr):
                continue
        # Sample centroid + loop UVs for robust gold detection on thin trim & buckles
        us = [uv_data[li].uv[0] % 1.0 for li in p.loop_indices]
        vs = [uv_data[li].uv[1] % 1.0 for li in p.loop_indices]
        pts_uv = [(float(np.mean(us)), float(np.mean(vs)))] + list(zip(us, vs))
        cols = np.array(
            [px[int(np.clip(v * (h - 1), 0, h - 1)), int(np.clip(u * (w - 1), 0, w - 1))] for u, v in pts_uv],
            dtype=np.float32,
        )
        rgb = np.median(cols, axis=0)
        r_v, g_v, b_v = float(rgb[0]), float(rgb[1]), float(rgb[2])
        gold_ex = min(r_v, g_v) - b_v
        if r_v >= min_r and gold_ex >= gold_ex_thresh and (b_v / max(r_v, 1e-4)) <= max_b_over_r:
            cand[pi] = True

    if not cand.any():
        return 0

    # Positional 0.5mm welded face adjacency for clean island filtering & 1-face hole fill
    w_keys: dict[tuple[int, int, int], int] = {}
    v_canon = np.zeros(len(me.vertices), dtype=np.int64)
    for vi in range(len(me.vertices)):
        k = (int(round(verts_w[vi, 0] * 2000.0)), int(round(verts_w[vi, 1] * 2000.0)), int(round(verts_w[vi, 2] * 2000.0)))
        cid = w_keys.get(k)
        if cid is None:
            cid = len(w_keys)
            w_keys[k] = cid
        v_canon[vi] = cid
    v2f: list[list[int]] = [[] for _ in range(len(w_keys))]
    for pi, p in enumerate(me.polygons):
        if p.material_index != source_slot:
            continue
        seen_c = set()
        for vi in p.vertices:
            cid = int(v_canon[vi])
            if cid not in seen_c:
                seen_c.add(cid)
                v2f[cid].append(pi)

    # Fill 1-face interior holes surrounded by gold (keeps gold armor surfaces smooth and unbroken)
    add_fill = []
    for pi in range(n_polys):
        if cand[pi] or me.polygons[pi].material_index != source_slot:
            continue
        if spatial_filter is not None and not spatial_filter(verts_w[list(me.polygons[pi].vertices)].mean(axis=0)):
            continue
        nbrs = {nf for vi in me.polygons[pi].vertices for nf in v2f[int(v_canon[vi])] if nf != pi}
        if len(nbrs) >= 3 and sum(1 for nf in nbrs if cand[nf]) >= max(3, int(0.66 * len(nbrs))):
            add_fill.append(pi)
    if add_fill:
        cand[add_fill] = True

    # Drop tiny < 4-face isolated specks
    seen = set()
    final_faces = []
    for f0 in np.flatnonzero(cand):
        f0 = int(f0)
        if f0 in seen:
            continue
        comp, stk = [], [f0]
        seen.add(f0)
        while stk:
            cf = stk.pop()
            comp.append(cf)
            for vi in me.polygons[cf].vertices:
                for nf in v2f[int(v_canon[vi])]:
                    if cand[nf] and nf not in seen:
                        seen.add(nf)
                        stk.append(nf)
        if len(comp) >= 4:
            final_faces.extend(comp)

    if not final_faces:
        return 0
    me.materials.append(gold_mat)
    gold_idx = len(me.materials) - 1
    for pi in final_faces:
        me.polygons[pi].material_index = gold_idx
        me.polygons[pi].use_smooth = True
    me.update()
    return len(final_faces)


def _srgb_to_linear_np(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb_np(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def _sample_material_skin_linear(mat) -> tuple[np.ndarray | None, tuple[float, float, float, float]]:
    """Sample representative effective linear skin RGB (texture_lin * baseColorFactor) from a VRoid MToon1 skin material."""
    bc = (1.0, 1.0, 1.0, 1.0)
    img = None
    try:
        m1 = mat.vrm_addon_extension.mtoon1
        if m1.enabled:
            bc = tuple(float(c) for c in m1.pbr_metallic_roughness.base_color_factor)
            img = m1.pbr_metallic_roughness.base_color_texture.index.source
    except Exception:
        pass
    if img is None:
        img, _ = _find_material_images(mat)
    if img is None or img.size[0] <= 0 or img.size[1] <= 0:
        return np.array(bc[:3], dtype=np.float64), bc
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    buf = buf.reshape(h, w, 4)
    # Subsample up to ~64k pixels for fast deterministic median
    step = max(1, int(math.sqrt((w * h) / 65536.0)))
    sub = buf[::step, ::step, :]
    rgb = sub[:, :, :3].reshape(-1, 3)
    alpha = sub[:, :, 3].reshape(-1)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    mask = (alpha > 0.5) & (lum > 0.20) & (lum < 0.97) & (rgb[:, 0] >= rgb[:, 2] - 0.02)
    if mask.sum() < 16:
        mask = (alpha > 0.5) & (lum > 0.10)
    if mask.sum() < 8:
        return np.array(bc[:3], dtype=np.float64), bc
    med_srgb = np.median(rgb[mask], axis=0).astype(np.float64)
    eff_lin = _srgb_to_linear_np(med_srgb) * np.array(bc[:3], dtype=np.float64)
    return eff_lin, bc


def _compute_cloth_highlight_headroom(
    obj,
    base_img,
    *,
    cloth_slot: int = 0,
    target_lin: float = 0.78,
    min_scale: float = 0.75,
) -> dict:
    """Measure p95 linear-space luminance on actual cloth UV loops and compute a safe linear
    baseColorFactor scale that preserves 15-25% highlight headroom ONLY for bright/light garments
    (dark and medium garments always stay at scale == 1.0)."""
    if obj is None or obj.type != "MESH" or base_img is None or not obj.data.uv_layers.active:
        return {"applied": False, "scale": 1.0, "reason": "no_uv_or_image"}
    w, h = base_img.size[0], base_img.size[1]
    if w <= 0 or h <= 0:
        return {"applied": False, "scale": 1.0, "reason": "empty_image"}
    me = obj.data
    uv_data = me.uv_layers.active.data
    loop_idxs = [li for poly in me.polygons if poly.material_index == cloth_slot for li in poly.loop_indices]
    if len(loop_idxs) < 12:
        return {"applied": False, "scale": 1.0, "reason": "few_cloth_loops"}

    buf = np.empty(w * h * 4, dtype=np.float32)
    base_img.pixels.foreach_get(buf)
    px = buf.reshape(h, w, 4)[:, :, :3]

    uv_all = np.empty(len(me.loops) * 2, dtype=np.float64)
    uv_data.foreach_get("uv", uv_all)
    uv_all = uv_all.reshape(-1, 2)
    uv_c = uv_all[np.asarray(loop_idxs, dtype=np.int64)]
    iu = np.clip((np.mod(uv_c[:, 0], 1.0) * w).astype(np.int64), 0, w - 1)
    iv = np.clip((np.mod(uv_c[:, 1], 1.0) * h).astype(np.int64), 0, h - 1)
    srgb = px[iv, iu].astype(np.float64)

    lin = _srgb_to_linear_np(srgb)
    lum_lin = 0.2126 * lin[:, 0] + 0.7152 * lin[:, 1] + 0.0722 * lin[:, 2]
    max_lin = lin.max(axis=1)
    p95_lum_lin = float(np.percentile(lum_lin, 95))
    p95_max_lin = float(np.percentile(max_lin, 95))
    p95_srgb = float(np.percentile(0.299 * srgb[:, 0] + 0.587 * srgb[:, 1] + 0.114 * srgb[:, 2], 95))
    hi_lin = max(p95_lum_lin, 0.92 * p95_max_lin)

    if hi_lin > target_lin:
        scale = float(np.clip(target_lin / max(hi_lin, 1e-4), min_scale, 1.0))
        applied = scale < 0.999
    else:
        scale = 1.0
        applied = False

    return {
        "applied": bool(applied),
        "scale": round(scale, 4),
        "p95_lum_lin": round(p95_lum_lin, 4),
        "p95_max_lin": round(p95_max_lin, 4),
        "p95_srgb": round(p95_srgb, 4),
        "hi_lin": round(hi_lin, 4),
        "target_lin": round(target_lin, 4),
        "headroom_pct": round((1.0 - hi_lin * scale) * 100.0, 2),
        "sampled_loops": int(len(loop_idxs)),
    }


def _split_exposed_skin_faces(
    obj,
    base_img,
    skin_mat,
    body_bvh,
    ref_skin_lin: np.ndarray,
    anat: dict,
    *,
    source_slot: int = 0,
    skin_h: dict | None = None,
) -> tuple[int, list[float] | None]:
    """Detect and split ANY unstripped bare skin regions (legs, thighs, shoulders, collarbone,
    back, midriff/waist, arms) on an attached outfit module onto a clean normal-free Skin material,
    calibrating its linear baseColorFactor to match VRoid Face_00_SKIN / Body_00_SKIN."""
    skin_h = skin_h or {}
    if obj is None or obj.type != "MESH" or base_img is None or not obj.data.uv_layers.active:
        return 0, None
    me = obj.data
    w, h = base_img.size[0], base_img.size[1]
    if w <= 0 or h <= 0 or len(me.polygons) == 0:
        return 0, None

    h_scale = float(anat["h_scale"])
    ankle_z = float(anat["ankle_z"])
    neck_z = float(anat["neck_z"])
    neck_to_head = float(anat["neck_to_head"])

    # Universal full-body anatomical Z range by default, while honoring explicit leg_z_lo_m/leg_z_hi_m unless all_body_zones=True!
    use_legacy_leg_only = (
        ("leg_z_lo_m" in skin_h or "leg_z_hi_m" in skin_h)
        and not bool(skin_h.get("all_body_zones", False))
    )
    if use_legacy_leg_only:
        z_lo = float(skin_h.get("leg_z_lo_m", ankle_z + 0.35 * anat["shin_len"]))
        z_hi = float(skin_h.get("leg_z_hi_m", anat["uleg_z"] - 0.15 * anat["thigh_len"]))
    else:
        z_lo = float(skin_h.get("skin_z_lo_m", ankle_z - 0.015 * h_scale))
        z_hi = float(skin_h.get("skin_z_hi_m", neck_z + 0.65 * neck_to_head))

    max_d = float(skin_h.get("skin_max_body_dist_m", 0.020 * h_scale))
    max_s = float(skin_h.get("skin_max_body_sdist_m", 0.015 * h_scale))
    # Stylized anime/Chibi bare legs can sit 1.5–4.5cm slimmer (negative sd) than VRoid's hidden Body thighs;
    # NEVER clip bare skin at -1.2cm (which carves a sharp two-tone Cloth-vs-Skin patch down the front of thighs!).
    min_s = float(skin_h.get("skin_min_body_sdist_m", -0.048 * h_scale))
    bvh_search_r = max(max_d, abs(min_s) + 0.005)
    tol_gr = float(skin_h.get("skin_tol_gr", 0.13))
    tol_br = float(skin_h.get("skin_tol_br", 0.17))
    tol_rgb = float(skin_h.get("skin_tol_rgb", 0.28))

    ref_srgb = _linear_to_srgb_np(ref_skin_lin)
    ref_r, ref_g, ref_b = float(ref_srgb[0]), float(ref_srgb[1]), float(ref_srgb[2])
    ref_gr = ref_g / max(ref_r, 1e-4)
    ref_br = ref_b / max(ref_r, 1e-4)
    ref_lum = 0.299 * ref_r + 0.587 * ref_g + 0.114 * ref_b
    ref_warmth = ref_r - ref_b
    ref_sat = (max(ref_r, ref_g, ref_b) - min(ref_r, ref_g, ref_b)) / max(ref_r, ref_g, ref_b, 1e-4)

    buf = np.empty(w * h * 4, dtype=np.float32)
    base_img.pixels.foreach_get(buf)
    px = buf.reshape(h, w, 4)[:, :, :3]
    uv_data = me.uv_layers.active.data
    verts_w = world_coords_np(obj)
    n_polys = len(me.polygons)

    cand = np.zeros(n_polys, dtype=bool)
    poly_sdist = np.full(n_polys, 1.0, dtype=np.float64)
    poly_rgb = np.zeros((n_polys, 3), dtype=np.float64)

    for pi, p in enumerate(me.polygons):
        if p.material_index != source_slot:
            continue
        ctr_arr = verts_w[list(p.vertices)].mean(axis=0)
        cz = float(ctr_arr[2])
        if not (z_lo <= cz <= z_hi):
            continue
        if body_bvh is not None:
            ctr_v = Vector((float(ctr_arr[0]), float(ctr_arr[1]), cz))
            loc, nrm, _, dist = body_bvh.find_nearest(ctr_v, bvh_search_r)
            if loc is None:
                continue
            sd = float((ctr_v - loc).dot(nrm))
            if sd > 0.0 and dist > max_d:
                continue
            if not (min_s <= sd <= max_s):
                continue
            poly_sdist[pi] = sd
        else:
            poly_sdist[pi] = 0.0

        us = [uv_data[li].uv[0] % 1.0 for li in p.loop_indices]
        vs = [uv_data[li].uv[1] % 1.0 for li in p.loop_indices]
        pts_uv = [(float(np.mean(us)), float(np.mean(vs)))] + list(zip(us, vs))
        cols = np.array(
            [px[int(np.clip(v * (h - 1), 0, h - 1)), int(np.clip(u * (w - 1), 0, w - 1))] for u, v in pts_uv],
            dtype=np.float64,
        )
        rgb = np.median(cols, axis=0)
        r_v, g_v, b_v = float(rgb[0]), float(rgb[1]), float(rgb[2])
        lum_p = 0.299 * r_v + 0.587 * g_v + 0.114 * b_v
        if lum_p < max(0.24, ref_lum * 0.55):
            continue
        # Reject cool/neutral white/grey/warm-beige fleece cloth and metallic gold trim
        if b_v > r_v + 0.015:
            continue
        if ref_warmth > 0.04 and (r_v - b_v) < max(0.050, 0.45 * ref_warmth):
            continue
        sat_p = (max(r_v, g_v, b_v) - min(r_v, g_v, b_v)) / max(r_v, g_v, b_v, 1e-4)
        if ref_sat > 0.08 and sat_p < max(0.085, 0.50 * ref_sat):
            continue
        if (min(r_v, g_v) - b_v) >= 0.15 and (b_v / max(r_v, 1e-4)) <= 0.54:
            continue
        gr = g_v / max(r_v, 1e-4)
        br = b_v / max(r_v, 1e-4)
        if abs(gr - ref_gr) < tol_gr and abs(br - ref_br) < tol_br and float(np.linalg.norm(rgb - ref_srgb)) < tol_rgb:
            cand[pi] = True
            poly_rgb[pi] = rgb

    if not cand.any():
        return 0, None

    # Positional 0.5mm welded face adjacency for 1-face hole fill + connected-island integrity filter
    w_keys: dict[tuple[int, int, int], int] = {}
    v_canon = np.zeros(len(me.vertices), dtype=np.int64)
    for vi in range(len(me.vertices)):
        k = (int(round(verts_w[vi, 0] * 2000.0)), int(round(verts_w[vi, 1] * 2000.0)), int(round(verts_w[vi, 2] * 2000.0)))
        cid = w_keys.get(k)
        if cid is None:
            cid = len(w_keys)
            w_keys[k] = cid
        v_canon[vi] = cid
    v2f: list[list[int]] = [[] for _ in range(len(w_keys))]
    for pi, p in enumerate(me.polygons):
        if p.material_index != source_slot:
            continue
        seen_c = set()
        for vi in p.vertices:
            cid = int(v_canon[vi])
            if cid not in seen_c:
                seen_c.add(cid)
                v2f[cid].append(pi)

    add_fill = []
    for pi in range(n_polys):
        if cand[pi] or me.polygons[pi].material_index != source_slot:
            continue
        if body_bvh is not None and poly_sdist[pi] > max_s:
            continue
        nbrs = {nf for vi in me.polygons[pi].vertices for nf in v2f[int(v_canon[vi])] if nf != pi}
        if len(nbrs) >= 3 and sum(1 for nf in nbrs if cand[nf]) >= max(3, int(0.66 * len(nbrs))):
            add_fill.append(pi)
    if add_fill:
        cand[add_fill] = True

    min_island_faces = int(skin_h.get("skin_min_island_faces", 16))
    max_island_med_s = float(skin_h.get("skin_island_max_med_sdist_m", 0.0115 * h_scale))
    seen: set[int] = set()
    final_faces: list[int] = []
    for f0 in np.flatnonzero(cand):
        f0 = int(f0)
        if f0 in seen:
            continue
        comp, stk = [], [f0]
        seen.add(f0)
        while stk:
            cf = stk.pop()
            comp.append(cf)
            for vi in me.polygons[cf].vertices:
                for nf in v2f[int(v_canon[vi])]:
                    if cand[nf] and nf not in seen:
                        seen.add(nf)
                        stk.append(nf)
        if len(comp) >= min_island_faces:
            if body_bvh is None or float(np.median(poly_sdist[comp])) <= max_island_med_s:
                final_faces.extend(comp)

    if not final_faces:
        return 0, None

    # Calibrate linear baseColorFactor so exposed outfit skin matches Face_00_SKIN / Body_00_SKIN
    explicit_bc = skin_h.get("outfit_skin_base_color") or skin_h.get("leg_base_color")
    if explicit_bc is not None:
        cal_bc = [float(c) for c in explicit_bc]
    else:
        valid_rgb = poly_rgb[final_faces]
        valid_rgb = valid_rgb[valid_rgb.sum(axis=1) > 1e-4]
        if len(valid_rgb) >= 4:
            outfit_skin_lin = _srgb_to_linear_np(np.median(valid_rgb, axis=0))
            cal_rgb = np.clip(ref_skin_lin / np.maximum(outfit_skin_lin, 1e-4), 0.72, 1.28)
            cal_bc = [round(float(cal_rgb[0]), 4), round(float(cal_rgb[1]), 4), round(float(cal_rgb[2]), 4), 1.0]
        else:
            cal_bc = [1.0, 1.0, 1.0, 1.0]
    skin_mat.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_factor = tuple(cal_bc)

    me.materials.append(skin_mat)
    skin_slot = len(me.materials) - 1
    for pi in final_faces:
        me.polygons[pi].material_index = skin_slot
        me.polygons[pi].use_smooth = True
    me.update()
    return len(final_faces), cal_bc


def apply_material_stylization(
    module_objects: dict,
    base_meshes: list,
    armature,
    names: dict,
    spec: dict,
    workdir: Path,
    body_bvh=None,
) -> dict:
    """VRM 1.0 MToon1 anime material stylization: texture despill, cel-shaded MatCap gold/silver metal,
    cross-material exposed skin consistency, linear-space cloth highlight headroom protection,
    and unified anime cloth/hair shading that eliminates Warudo PBR cool-skybox color pollution."""
    cfg = spec.get("material_stylization")
    if not cfg or not cfg.get("enabled", False):
        return {"enabled": False, "skipped": True}

    tex_dir = workdir / "stage2_textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"enabled": True, "despill": [], "materials": {}}

    mc_gold = generate_anime_matcap("gold", tex_dir)
    mc_silver = generate_anime_matcap("silver", tex_dir)
    mc_hair = generate_anime_matcap("hair", tex_dir)

    gold_cfg = dict(cfg.get("gold_metal") or {})
    cloth_cfg = dict(cfg.get("cloth") or {})
    hair_cfg = dict(cfg.get("hair") or {})
    skin_h = dict(cfg.get("skin_harmonize") or {})
    skin_h_enabled = bool(skin_h.get("enabled", True))

    body_ref = base_body(base_meshes) if base_meshes else None
    anat = anatomy_metrics(armature, names, body_ref)
    if body_bvh is None and body_ref is not None and len(body_ref.data.vertices):
        body_ref.data.calc_loop_triangles()
        b_verts = [body_ref.matrix_world @ v.co for v in body_ref.data.vertices]
        b_tris = [tuple(t.vertices) for t in body_ref.data.loop_triangles]
        if b_tris:
            body_bvh = BVHTree.FromPolygons(b_verts, b_tris, all_triangles=True)

    # 0. Cross-Material Skin Harmonization (extract & unify Face_00_SKIN / Body_00_SKIN MToon1 lighting curve FIRST
    #    so any unstripped bare skin on attached outfit modules inherits the exact same curve & calibrated albedo!)
    ref_skin_lin = _srgb_to_linear_np(np.array([0.94, 0.82, 0.75], dtype=np.float64))
    skin_curve = {
        "shade_color": tuple(float(c) for c in skin_h.get("shade_color", [0.78, 0.56, 0.54])),
        "face_gi": float(skin_h.get("face_gi", skin_h.get("gi_equalization", 0.72))),
        "body_gi": float(skin_h.get("body_gi", skin_h.get("gi_equalization", 0.72))),
        "face_shift": float(skin_h.get("face_shift", skin_h.get("shading_shift", 0.20))),
        "body_shift": float(skin_h.get("body_shift", skin_h.get("shading_shift", 0.20))),
        "face_toony": float(skin_h.get("face_toony", skin_h.get("shading_toony", 0.85))),
        "body_toony": float(skin_h.get("body_toony", skin_h.get("shading_toony", 0.85))),
    }
    if skin_h_enabled:
        face_skin_mats = []
        body_skin_mats = []
        for bobj in base_meshes:
            if bobj.type != "MESH":
                continue
            for mat in bobj.data.materials:
                if not mat:
                    continue
                m1 = mat.vrm_addon_extension.mtoon1
                if not m1.enabled:
                    continue
                mname = mat.name
                if ("Face_00_SKIN" in mname) or ("FaceSkin" in mname):
                    if mat not in face_skin_mats:
                        face_skin_mats.append(mat)
                elif ("Body_00_SKIN" in mname) or ("BodySkin" in mname):
                    if mat not in body_skin_mats:
                        body_skin_mats.append(mat)

        ref_mat = face_skin_mats[0] if face_skin_mats else (body_skin_mats[0] if body_skin_mats else None)
        if ref_mat is not None:
            ref_ext = ref_mat.vrm_addon_extension.mtoon1.extensions.vrmc_materials_mtoon
            base_gi = float(skin_h.get("gi_equalization", skin_h.get("body_gi", ref_ext.gi_equalization_factor)))
            base_shift = float(skin_h.get("shading_shift", skin_h.get("body_shift", ref_ext.shading_shift_factor)))
            base_toony = float(skin_h.get("shading_toony", skin_h.get("body_toony", ref_ext.shading_toony_factor)))
            base_shade = (
                tuple(float(c) for c in skin_h["shade_color"])
                if "shade_color" in skin_h
                else tuple(float(c) for c in ref_ext.shade_color_factor[:3])
            )
            skin_curve = {
                "shade_color": base_shade,
                "face_gi": float(skin_h.get("face_gi", base_gi)),
                "body_gi": float(skin_h.get("body_gi", base_gi)),
                "face_shift": float(skin_h.get("face_shift", base_shift)),
                "body_shift": float(skin_h.get("body_shift", base_shift)),
                "face_toony": float(skin_h.get("face_toony", base_toony)),
                "body_toony": float(skin_h.get("body_toony", base_toony)),
            }

        explicit_vroid_bc = (
            tuple(float(c) for c in skin_h["vroid_skin_base_color"])
            if "vroid_skin_base_color" in skin_h
            else None
        )
        harmonized_mats = []
        for mat in face_skin_mats:
            m1 = mat.vrm_addon_extension.mtoon1
            if explicit_vroid_bc is not None:
                m1.pbr_metallic_roughness.base_color_factor = explicit_vroid_bc
            ext = m1.extensions.vrmc_materials_mtoon
            ext.shade_color_factor = skin_curve["shade_color"]
            ext.gi_equalization_factor = skin_curve["face_gi"]
            ext.shading_shift_factor = skin_curve["face_shift"]
            ext.shading_toony_factor = skin_curve["face_toony"]
            harmonized_mats.append(mat.name)

        if ref_mat is not None:
            sampled_lin, _ = _sample_material_skin_linear(ref_mat)
            if sampled_lin is not None:
                ref_skin_lin = sampled_lin

        for mat in body_skin_mats:
            m1 = mat.vrm_addon_extension.mtoon1
            if explicit_vroid_bc is not None:
                m1.pbr_metallic_roughness.base_color_factor = explicit_vroid_bc
            elif face_skin_mats:
                body_lin, body_bc = _sample_material_skin_linear(mat)
                if body_lin is not None and float(np.max(np.abs(body_lin - ref_skin_lin))) > 0.02:
                    ratio = np.clip(ref_skin_lin / np.maximum(body_lin, 1e-4), 0.85, 1.15)
                    new_bc = (
                        float(np.clip(body_bc[0] * ratio[0], 0.0, 1.5)),
                        float(np.clip(body_bc[1] * ratio[1], 0.0, 1.5)),
                        float(np.clip(body_bc[2] * ratio[2], 0.0, 1.5)),
                        float(body_bc[3]),
                    )
                    m1.pbr_metallic_roughness.base_color_factor = new_bc
            ext = m1.extensions.vrmc_materials_mtoon
            ext.shade_color_factor = skin_curve["shade_color"]
            ext.gi_equalization_factor = skin_curve["body_gi"]
            ext.shading_shift_factor = skin_curve["body_shift"]
            ext.shading_toony_factor = skin_curve["body_toony"]
            harmonized_mats.append(mat.name)

        report["materials"]["skin_harmonized"] = harmonized_mats
        report["materials"]["skin_curve"] = {
            "gi_equalization": round(skin_curve["body_gi"], 4),
            "shading_shift": round(skin_curve["body_shift"], 4),
            "shading_toony": round(skin_curve["body_toony"], 4),
            "shade_color": [round(float(c), 4) for c in skin_curve["shade_color"]],
            "ref_skin_srgb": [round(float(c), 4) for c in _linear_to_srgb_np(ref_skin_lin)],
        }

    # 1. Hair / Wig modules (match hair_ears, hair_wig, or any hair* module; MToon1 anime hair + cavity AO)
    hair_mod_entries = [
        (mod_name, obj)
        for mod_name, objs in module_objects.items()
        if (mod_name == "hair_ears" or mod_name == "hair_wig" or mod_name.startswith("hair_")) and mod_name != "hair_scalp_liner"
        for obj in objs
    ]
    for hair_mod_name, obj in hair_mod_entries:
        if obj.type != "MESH" or not obj.data.materials:
            continue
        orig_mat = obj.data.materials[0]
        base_img, norm_img = _find_material_images(orig_mat)
        if base_img is not None:
            if hair_cfg.get("despill", True):
                base_img, r_dp = despill_and_purify_albedo(base_img, "hair_ears", tex_dir, hair_cfg)
                report["despill"].append(r_dp)
            else:
                # Re-save modified (chroma_green despilled) image cleanly so Blender 5.3 exports updated pixels!
                safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in base_img.name)[:56]
                base_img = _save_and_reload_packed_image(base_img, tex_dir / f"{safe_stem}_hairclean.png")
                report["despill"].append({"image": base_img.name, "mode": hair_mod_name, "skipped_white_despill": True})
            base_img, r_ao = bake_3d_cavity_ao_to_albedo(obj, base_img, "hair_ears", tex_dir, hair_cfg)
            report["despill"].append(r_ao)
        hair_mat = build_mtoon1_material(
            "Hair_Anime_MToon",
            base_img=base_img,
            normal_img=norm_img,
            matcap_img=mc_hair,
            base_color=hair_cfg.get("base_color", [1.0, 1.0, 1.0, 1.0]),
            shade_color=hair_cfg.get("shade_color", [0.80, 0.79, 0.87]),
            shading_toony=float(hair_cfg.get("shading_toony", 0.62)),
            shading_shift=float(hair_cfg.get("shading_shift", -0.10)),
            gi_equalization=float(hair_cfg.get("gi_equalization", 0.82)),
            matcap_factor=hair_cfg.get("matcap_factor", [0.22, 0.21, 0.26]),
            rim_color=hair_cfg.get("rim_color", [0.30, 0.30, 0.36]),
            rim_fresnel_power=float(hair_cfg.get("rim_fresnel_power", 3.6)),
            rim_lift=float(hair_cfg.get("rim_lift", 0.08)),
            rim_lighting_mix=float(hair_cfg.get("rim_lighting_mix", 0.55)),
            normal_scale=float(hair_cfg.get("normal_scale", 0.55)),
            double_sided=bool(hair_cfg.get("double_sided", False)),
        )
        obj.data.materials[0] = hair_mat

        # Optional metallic gold split strictly on the bunny hairclip near the ear root
        clip_gold_faces = 0
        if hair_cfg.get("split_clip_gold", hair_mod_name == "hair_ears") and base_img is not None:
            head_p = landmark(armature, names, "head")
            l_sh = landmark(armature, names, "leftUpperArm")
            r_sh = landmark(armature, names, "rightUpperArm")
            cx = 0.5 * (l_sh.x + r_sh.x)
            left_sign = 1.0 if l_sh.x >= cx else -1.0
            clip_side = str(hair_cfg.get("clip_side", "left")).lower()
            c_sign = left_sign if clip_side == "left" else -left_sign
            clip_mat = build_mtoon1_material(
                "Hair_Clip_Gold_Metal",
                base_img=base_img,
                normal_img=norm_img,
                matcap_img=mc_gold,
                base_color=gold_cfg.get("base_color", [1.05, 0.96, 0.80, 1.0]),
                shade_color=gold_cfg.get("shade_color", [0.56, 0.34, 0.12]),
                shading_toony=float(gold_cfg.get("shading_toony", 0.80)),
                shading_shift=float(gold_cfg.get("shading_shift", -0.04)),
                gi_equalization=float(gold_cfg.get("gi_equalization", 0.72)),
                matcap_factor=gold_cfg.get("matcap_factor", [0.95, 0.80, 0.44]),
                rim_color=gold_cfg.get("rim_color", [0.95, 0.78, 0.34]),
                rim_fresnel_power=float(gold_cfg.get("rim_fresnel_power", 2.6)),
                rim_lift=float(gold_cfg.get("rim_lift", 0.12)),
                rim_lighting_mix=float(gold_cfg.get("rim_lighting_mix", 0.45)),
                normal_scale=float(gold_cfg.get("normal_scale", 0.85)),
            )
            clip_gold_faces = split_gold_metal_faces(
                obj,
                base_img,
                clip_mat,
                source_slot=0,
                gold_ex_thresh=float(hair_cfg.get("clip_gold_thresh", 0.18)),
                spatial_filter=lambda ctr: ((ctr[0] - cx) * c_sign > 0.045 * anat["h_scale"]) and (ctr[2] > float(head_p.z) + 0.065 * anat["h_scale"]) and (ctr[2] < float(head_p.z) + 0.24 * anat["h_scale"]),
            )
        report["materials"][hair_mod_name] = {"base": hair_mat.name, "clip_gold_faces": clip_gold_faces}

        # Apply the exact same despilled Hair_Anime_MToon + Hair_Clip_Gold_Metal materials to standalone Hairclip_Physics!
        for clip_obj in module_objects.get("hairclip", []):
            if clip_obj.type != "MESH":
                continue
            clip_obj.data.materials.clear()
            clip_obj.data.materials.append(hair_mat)
            c_gold = 0
            if hair_cfg.get("split_clip_gold", True) and base_img is not None:
                c_gold = split_gold_metal_faces(
                    clip_obj,
                    base_img,
                    clip_mat,
                    source_slot=0,
                    gold_ex_thresh=float(hair_cfg.get("clip_gold_thresh", 0.16)),
                )
            report["materials"]["hairclip"] = {"base": hair_mat.name, "gold_faces": c_gold}

    # 2. Attached Outfit Modules (outfit_body + any modular clothing parts: MToon1 Cloth + Gold Metal
    #    + Cross-Material Exposed Skin Split + Linear-Space Highlight Headroom Protection!)
    non_outfit_mods = {"hair_ears", "hair_wig", "hairclip", "wings", "tail", "standup_collar", "hood_mask"}
    outfit_mod_entries = [
        (mod_name, obj)
        for mod_name, objs in module_objects.items()
        if mod_name not in non_outfit_mods and not mod_name.startswith("hair_")
        for obj in objs
    ]
    for outfit_mod_name, obj in outfit_mod_entries:
        if obj.type != "MESH" or not obj.data.materials:
            continue
        orig_mat = obj.data.materials[0]
        base_img, norm_img = _find_material_images(orig_mat)
        if base_img is not None:
            if cloth_cfg.get("despill", True):
                base_img, r_dp = despill_and_purify_albedo(base_img, "outfit_body", tex_dir, cloth_cfg)
                report["despill"].append(r_dp)
            else:
                report["despill"].append({"image": base_img.name, "mode": outfit_mod_name, "skipped": True})
            base_img, r_ao = bake_3d_cavity_ao_to_albedo(obj, base_img, "outfit_body", tex_dir, cloth_cfg)
            report["despill"].append(r_ao)
            if outfit_mod_name == "outfit_body" and cloth_cfg.get("delight_under_sleeve_ao", False):
                base_img, r_dl = delight_under_sleeve_ao(obj, base_img, tex_dir, cloth_cfg)
                report["despill"].append(r_dl)

        cfg_cloth_bc = [float(c) for c in cloth_cfg.get("base_color", [1.0, 1.0, 1.0, 1.0])]
        cfg_cloth_sc = [float(c) for c in cloth_cfg.get("shade_color", [0.75, 0.74, 0.79])]
        cloth_mat_name = "Outfit_Anime_Cloth" if outfit_mod_name == "outfit_body" else f"Outfit_Anime_Cloth_{outfit_mod_name}"
        cloth_mat = build_mtoon1_material(
            cloth_mat_name,
            base_img=base_img,
            normal_img=norm_img,
            matcap_img=None,
            base_color=cfg_cloth_bc,
            shade_color=cfg_cloth_sc,
            shading_toony=float(cloth_cfg.get("shading_toony", 0.60)),
            shading_shift=float(cloth_cfg.get("shading_shift", -0.08)),
            gi_equalization=float(cloth_cfg.get("gi_equalization", 0.80)),
            rim_color=cloth_cfg.get("rim_color", [0.24, 0.26, 0.32]),
            rim_fresnel_power=float(cloth_cfg.get("rim_fresnel_power", 3.6)),
            rim_lift=float(cloth_cfg.get("rim_lift", 0.06)),
            rim_lighting_mix=float(cloth_cfg.get("rim_lighting_mix", 0.60)),
            normal_scale=float(cloth_cfg.get("normal_scale", 0.75)),
            double_sided=bool(cloth_cfg.get("double_sided", False)),
        )
        obj.data.materials[0] = cloth_mat

        gold_faces = 0
        if gold_cfg.get("enabled", True) and base_img is not None:
            gold_mat = build_mtoon1_material(
                "Outfit_Anime_Gold_Metal" if outfit_mod_name == "outfit_body" else f"Outfit_Anime_Gold_{outfit_mod_name}",
                base_img=base_img,
                normal_img=norm_img,
                matcap_img=mc_gold,
                base_color=gold_cfg.get("base_color", [1.06, 0.96, 0.78, 1.0]),
                shade_color=gold_cfg.get("shade_color", [0.55, 0.33, 0.11]),
                shading_toony=float(gold_cfg.get("shading_toony", 0.80)),
                shading_shift=float(gold_cfg.get("shading_shift", -0.04)),
                gi_equalization=float(gold_cfg.get("gi_equalization", 0.72)),
                matcap_factor=gold_cfg.get("matcap_factor", [0.96, 0.80, 0.44]),
                rim_color=gold_cfg.get("rim_color", [0.96, 0.78, 0.32]),
                rim_fresnel_power=float(gold_cfg.get("rim_fresnel_power", 2.5)),
                rim_lift=float(gold_cfg.get("rim_lift", 0.14)),
                rim_lighting_mix=float(gold_cfg.get("rim_lighting_mix", 0.42)),
                normal_scale=float(gold_cfg.get("normal_scale", 0.90)),
            )
            gold_faces = split_gold_metal_faces(
                obj,
                base_img,
                gold_mat,
                source_slot=0,
                gold_ex_thresh=float(gold_cfg.get("gold_ex_thresh", 0.145)),
                min_r=float(gold_cfg.get("min_r", 0.34)),
                max_b_over_r=float(gold_cfg.get("max_b_over_r", 0.56)),
            )

        # 2B. Generalized Cross-Material Exposed Skin Split (legs, shoulders, back, waist, midriff, collarbone, arms)
        exposed_skin_faces = 0
        skin_cal_bc = None
        if (
            skin_h_enabled
            and bool(skin_h.get("split_outfit_skin", skin_h.get("split_outfit_leg_skin", True)))
            and base_img is not None
        ):
            skin_mat_name = "Outfit_Anime_ExposedSkin" if outfit_mod_name == "outfit_body" else f"Outfit_Anime_ExposedSkin_{outfit_mod_name}"
            exposed_skin_mat = build_mtoon1_material(
                skin_mat_name,
                base_img=base_img,
                normal_img=None,
                matcap_img=None,
                base_color=(1.0, 1.0, 1.0, 1.0),
                shade_color=skin_curve["shade_color"],
                shading_toony=skin_curve["body_toony"],
                shading_shift=skin_curve["body_shift"],
                gi_equalization=skin_curve["body_gi"],
                rim_color=skin_h.get("rim_color", [0.0, 0.0, 0.0]),
                rim_fresnel_power=4.0,
                rim_lift=0.0,
                rim_lighting_mix=0.0,
                normal_scale=0.0,
                double_sided=bool(cloth_cfg.get("double_sided", False)),
            )
            exposed_skin_faces, skin_cal_bc = _split_exposed_skin_faces(
                obj,
                base_img,
                exposed_skin_mat,
                body_bvh,
                ref_skin_lin,
                anat,
                source_slot=0,
                skin_h=skin_h,
            )
            if exposed_skin_faces == 0:
                bpy.data.materials.remove(exposed_skin_mat, do_unlink=True)

        # 2C. Linear-Space Highlight Headroom Protection (ONLY for bright/light cloth when base_color is near-white!)
        headroom_info = {"applied": False, "scale": 1.0}
        is_near_white_bc = min(cfg_cloth_bc[:3]) >= 0.96 and max(cfg_cloth_bc[:3]) <= 1.02
        if bool(cloth_cfg.get("auto_highlight_headroom", True)) and is_near_white_bc and base_img is not None:
            target_lin = float(cloth_cfg.get("highlight_headroom_target_lin", 0.78))
            min_scale = float(cloth_cfg.get("highlight_headroom_min_scale", 0.75))
            headroom_info = _compute_cloth_highlight_headroom(
                obj,
                base_img,
                cloth_slot=0,
                target_lin=target_lin,
                min_scale=min_scale,
            )
            if headroom_info.get("applied", False):
                hs = float(headroom_info["scale"])
                m1_c = cloth_mat.vrm_addon_extension.mtoon1
                m1_c.pbr_metallic_roughness.base_color_factor = (
                    cfg_cloth_bc[0] * hs,
                    cfg_cloth_bc[1] * hs,
                    cfg_cloth_bc[2] * hs,
                    cfg_cloth_bc[3],
                )
                m1_c.extensions.vrmc_materials_mtoon.shade_color_factor = (
                    cfg_cloth_sc[0] * hs,
                    cfg_cloth_sc[1] * hs,
                    cfg_cloth_sc[2] * hs,
                )
                headroom_info["effective_base_color"] = [round(c, 4) for c in m1_c.pbr_metallic_roughness.base_color_factor]

        report["materials"][outfit_mod_name] = {
            "cloth": cloth_mat.name,
            "gold_metal_faces": gold_faces,
            "exposed_skin_faces": exposed_skin_faces,
            "leg_skin_faces": exposed_skin_faces,
            "exposed_skin_base_color": skin_cal_bc,
            "highlight_headroom": headroom_info,
        }

    # 2.5. Tail module (MToon1 anime tail harmonized with outfit palette!)
    tail_styl_cfg = dict(cfg.get("tail") or {})
    if module_objects.get("tail") and tail_styl_cfg.get("enabled", True):
        for tobj in module_objects["tail"]:
            if tobj.type != "MESH" or not tobj.data.materials:
                continue
            orig_tmat = tobj.data.materials[0]
            t_base_img, t_norm_img = _find_material_images(orig_tmat)
            if t_base_img is not None:
                # Optional dorsal-tint darkening / harmonization while preserving pale ventral underside!
                t_grade = tail_styl_cfg.get("albedo_grade")
                if isinstance(t_grade, dict) and t_grade.get("enabled", False):
                    w_t, h_t = t_base_img.size[0], t_base_img.size[1]
                    if w_t > 0 and h_t > 0:
                        tbuf = np.array(t_base_img.pixels[:], dtype=np.float32).reshape(h_t, w_t, 4)
                        trgb = tbuf[:, :, :3]
                        tlum = 0.299 * trgb[:, :, 0] + 0.587 * trgb[:, :, 1] + 0.114 * trgb[:, :, 2]
                        sat_t = float(t_grade.get("saturation", 1.0))
                        gain_rgb = np.array(t_grade.get("gain_rgb", [1.0, 1.0, 1.0]), dtype=np.float32)
                        gamma_t = float(t_grade.get("gamma", 1.0))
                        trgb = tlum[:, :, None] + (trgb - tlum[:, :, None]) * sat_t
                        trgb = np.power(np.clip(trgb, 0.0, 1.0), gamma_t) * gain_rgb[None, None, :]
                        tbuf[:, :, :3] = np.clip(trgb, 0.0, 1.0)
                        t_base_img.pixels.foreach_set(tbuf.ravel())
                        safe_t = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in t_base_img.name)[:52]
                        t_base_img = _save_and_reload_packed_image(t_base_img, tex_dir / f"{safe_t}_tailgrade.png")
                t_base_img, r_tao = bake_3d_cavity_ao_to_albedo(tobj, t_base_img, "outfit_body", tex_dir, tail_styl_cfg)
                report["despill"].append(r_tao)
            tail_mat = build_mtoon1_material(
                "Tail_Anime_MToon",
                base_img=t_base_img,
                normal_img=t_norm_img,
                matcap_img=None,
                base_color=tail_styl_cfg.get("base_color", cloth_cfg.get("base_color", [0.66, 0.66, 0.68, 1.0])),
                shade_color=tail_styl_cfg.get("shade_color", cloth_cfg.get("shade_color", [0.46, 0.47, 0.54])),
                shading_toony=float(tail_styl_cfg.get("shading_toony", cloth_cfg.get("shading_toony", 0.48))),
                shading_shift=float(tail_styl_cfg.get("shading_shift", cloth_cfg.get("shading_shift", -0.10))),
                gi_equalization=float(tail_styl_cfg.get("gi_equalization", cloth_cfg.get("gi_equalization", 0.30))),
                rim_color=tail_styl_cfg.get("rim_color", [0.05, 0.07, 0.12]),
                rim_fresnel_power=float(tail_styl_cfg.get("rim_fresnel_power", 4.0)),
                rim_lift=float(tail_styl_cfg.get("rim_lift", 0.01)),
                rim_lighting_mix=float(tail_styl_cfg.get("rim_lighting_mix", 0.45)),
                normal_scale=float(tail_styl_cfg.get("normal_scale", 0.85)),
                double_sided=bool(tail_styl_cfg.get("double_sided", True)),
            )
            tobj.data.materials[0] = tail_mat
            report["materials"]["tail"] = {"base": tail_mat.name}

    # 3. Gloved Armored Hand(s) on Body (split charcoal leather MToon1 vs gleaming gold knuckle/plate MToon1!)
    for bobj in base_meshes:
        if bobj.type != "MESH":
            continue
        me = bobj.data
        for slot_i, mat in enumerate(list(me.materials)):
            if not mat or not mat.name.startswith("Glove_") or not mat.name.endswith("_Armor"):
                continue
            g_img, _ = _find_material_images(mat)
            if g_img is not None:
                g_img, r_dp = despill_and_purify_albedo(g_img, "outfit_body", tex_dir, gold_cfg)
                report["despill"].append(r_dp)
            leather_mat = build_mtoon1_material(
                f"{mat.name}_Leather",
                base_img=g_img,
                matcap_img=mc_silver,
                base_color=(1.0, 1.0, 1.0, 1.0),
                shade_color=(0.68, 0.67, 0.72),
                shading_toony=0.66,
                shading_shift=-0.06,
                gi_equalization=0.78,
                matcap_factor=(0.20, 0.19, 0.18),
                rim_color=(0.45, 0.40, 0.28),
                rim_fresnel_power=3.0,
                rim_lift=0.08,
                rim_lighting_mix=0.50,
            )
            me.materials[slot_i] = leather_mat
            glove_gold_mat = build_mtoon1_material(
                f"{mat.name}_Gold",
                base_img=g_img,
                matcap_img=mc_gold,
                base_color=gold_cfg.get("base_color", [1.06, 0.96, 0.78, 1.0]),
                shade_color=gold_cfg.get("shade_color", [0.55, 0.33, 0.11]),
                shading_toony=float(gold_cfg.get("shading_toony", 0.80)),
                shading_shift=float(gold_cfg.get("shading_shift", -0.04)),
                gi_equalization=float(gold_cfg.get("gi_equalization", 0.72)),
                matcap_factor=gold_cfg.get("matcap_factor", [0.96, 0.80, 0.44]),
                rim_color=gold_cfg.get("rim_color", [0.96, 0.78, 0.32]),
                rim_fresnel_power=2.5,
                rim_lift=0.14,
                rim_lighting_mix=0.42,
            )
            g_gold_faces = split_gold_metal_faces(
                bobj,
                g_img,
                glove_gold_mat,
                source_slot=slot_i,
                gold_ex_thresh=0.10,
                min_r=0.30,
                max_b_over_r=0.62,
            )
            report["materials"][mat.name] = {"leather": leather_mat.name, "gold_faces": g_gold_faces}

    # 4. Stand-Up Collar Cloth & Silver Snap Studs (matching MToon1 style!)
    for cobj in module_objects.get("standup_collar", []):
        if cobj.type != "MESH":
            continue
        for si, cmat in enumerate(list(cobj.data.materials)):
            if not cmat:
                continue
            if "cloth" in cmat.name.lower():
                cobj.data.materials[si] = build_mtoon1_material(
                    "Standup_Collar_Cloth_MToon",
                    base_color=(0.065, 0.066, 0.074, 1.0),
                    shade_color=(0.032, 0.033, 0.040),
                    shading_toony=0.62,
                    shading_shift=-0.08,
                    gi_equalization=0.80,
                    rim_color=(0.24, 0.26, 0.32),
                    rim_fresnel_power=3.5,
                    rim_lift=0.06,
                )
            elif "stud" in cmat.name.lower():
                cobj.data.materials[si] = build_mtoon1_material(
                    "Standup_Collar_Studs_MToon",
                    matcap_img=mc_silver,
                    base_color=(0.82, 0.84, 0.88, 1.0),
                    shade_color=(0.38, 0.42, 0.50),
                    shading_toony=0.82,
                    shading_shift=-0.04,
                    gi_equalization=0.72,
                    matcap_factor=(0.90, 0.94, 1.00),
                    rim_color=(0.85, 0.90, 1.00),
                    rim_fresnel_power=2.6,
                    rim_lift=0.12,
                )

    log("material stylization:", report)
    return report


def _parse_rgb_01(val) -> tuple[float, float, float] | None:
    """Parse '#RRGGBB' hex string or [r, g, b] (0..1 or 0..255) into linear-safe sRGB float tuple [0..1]."""
    if isinstance(val, str):
        s = val.strip().lstrip("#")
        if len(s) == 6:
            return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
        return None
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        arr = [float(val[0]), float(val[1]), float(val[2])]
        if max(arr) > 1.0:
            arr = [c / 255.0 for c in arr]
        return (max(0.0, min(1.0, arr[0])), max(0.0, min(1.0, arr[1])), max(0.0, min(1.0, arr[2])))
    return None


def _derive_jewel_palette(target_rgb: tuple[float, float, float], sat_boost: float = 1.15, val_boost: float = 1.05):
    """Derive a luminous 4-stop anime jewel iris palette (top shade, vivid mid, glowing lower crescent, dark-tinted pupil)
    from ANY sampled 2D reference eye RGB so even shaded 2D samples render crystal-bright and never muddy!"""
    tr, tg, tb = [float(c) for c in target_rgb]
    cmax = max(tr, tg, tb, 1e-4)
    cmin = min(tr, tg, tb)
    # Normalize hue/chroma to vivid jewel midtone (v ~ 0.94, rich saturation!)
    scale_v = min(0.95 / cmax, 2.4)
    mr, mg, mb = min(1.0, tr * scale_v * val_boost), min(1.0, tg * scale_v * val_boost), min(1.0, tb * scale_v * val_boost)
    ml = 0.2126 * mr + 0.7152 * mg + 0.0722 * mb
    if abs(sat_boost - 1.0) > 1e-3:
        mr = max(0.0, min(1.0, ml + (mr - ml) * sat_boost))
        mg = max(0.0, min(1.0, ml + (mg - ml) * sat_boost))
        mb = max(0.0, min(1.0, ml + (mb - ml) * sat_boost))
    mid_rgb = (mr, mg, mb)
    top_rgb = (mr * 0.50, mg * 0.40, mb * 0.50)
    glow_rgb = (min(1.0, mr * 0.55 + 0.45), min(1.0, mg * 0.55 + 0.45), min(1.0, mb * 0.50 + 0.42))
    pupil_rgb = (mr * 0.26, mg * 0.18, mb * 0.24)
    return top_rgb, mid_rgb, glow_rgb, pupil_rgb


def _paint_jewel_iris_half_np(rgba: np.ndarray, target_rgb: tuple[float, float, float], sat_boost: float = 1.15, val_boost: float = 1.05) -> np.ndarray:
    """Paint a bright, luminous cel-shaded anime jewel iris with crisp dual white catchlights
    strictly inside the existing VRoid iris alpha silhouette (100% UV-locked, never muddy/dark!)."""
    out = rgba.copy()
    h, w, _ = out.shape
    a = out[:, :, 3]
    mask = a > 0.05
    if int(mask.sum()) < 20:
        return out
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    cy = 0.5 * (y0 + y1)
    cx_i = 0.5 * (x0 + x1)
    ry = max(0.5 * (y1 - y0), 4.0)
    rx = max(0.5 * (x1 - x0), 4.0)
    top_rgb, mid_rgb, glow_rgb, pupil_rgb = _derive_jewel_palette(target_rgb, sat_boost=sat_boost, val_boost=val_boost)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - cx_i) / rx
    ny = (yy - cy) / ry  # +1 = top of iris, -1 = bottom of iris
    rad = np.sqrt(nx * nx + ny * ny)

    t_top = np.clip((ny + 0.10) / 0.85, 0.0, 1.0)
    t_bot = np.clip((-ny - 0.05) / 0.78, 0.0, 1.0)
    base_c = np.zeros((h, w, 3), dtype=np.float32)
    crescent = np.clip(t_bot * (1.0 - np.clip((rad - 0.88) / 0.14, 0.0, 1.0)), 0.0, 1.0) ** 0.85
    for c in range(3):
        col = mid_rgb[c] * (1.0 - 0.65 * t_top) + top_rgb[c] * (0.65 * t_top)
        col = col * (1.0 - 0.78 * crescent) + glow_rgb[c] * (0.78 * crescent)
        base_c[:, :, c] = col

    ring = np.clip((rad - 0.82) / 0.18, 0.0, 1.0)
    p_rad = np.sqrt((nx / 0.34) ** 2 + ((ny - 0.04) / 0.40) ** 2)
    pupil_w = np.clip((1.05 - p_rad) / 0.22, 0.0, 1.0)
    for c in range(3):
        base_c[:, :, c] = base_c[:, :, c] * (1.0 - 0.52 * ring) + pupil_rgb[c] * (0.52 * ring)
        base_c[:, :, c] = base_c[:, :, c] * (1.0 - 0.88 * pupil_w) + pupil_rgb[c] * (0.88 * pupil_w)

    # Crisp anime catchlights (large upper-left oval + cute lower-right sparkle + subtle bottom rim dot)
    hl1 = np.clip((1.0 - np.sqrt(((nx + 0.34) / 0.26) ** 2 + ((ny - 0.36) / 0.22) ** 2)) / 0.28, 0.0, 1.0)
    hl2 = np.clip((1.0 - np.sqrt(((nx - 0.32) / 0.13) ** 2 + ((ny + 0.34) / 0.13) ** 2)) / 0.30, 0.0, 1.0)
    hl3 = np.clip((1.0 - np.sqrt(((nx + 0.05) / 0.11) ** 2 + ((ny + 0.50) / 0.08) ** 2)) / 0.35, 0.0, 1.0) * 0.65
    hl = np.clip(hl1 + hl2 + hl3, 0.0, 1.0)
    for c in range(3):
        base_c[:, :, c] = base_c[:, :, c] * (1.0 - hl) + 1.0 * hl

    out[:, :, :3] = np.where(mask[:, :, None], np.clip(base_c, 0.0, 1.0), out[:, :, :3])
    return out


def _recolor_iris_half_np(rgba: np.ndarray, target_rgb: tuple[float, float, float], sat_boost: float = 1.12, val_boost: float = 1.04) -> np.ndarray:
    """Luminance-preserving hue/chroma transfer for one half of VRoid EyeIris texture.
    Preserves dark pupils, soft gradients, and crisp white specular highlights cleanly!"""
    out = rgba.copy()
    r = out[:, :, 0]
    g = out[:, :, 1]
    b = out[:, :, 2]
    a = out[:, :, 3]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    chroma = cmax - cmin

    tr, tg, tb = target_rgb
    t_luma = max(0.2126 * tr + 0.7152 * tg + 0.0722 * tb, 0.08)
    # Normalize target tint to unit-ish brightness so source iris luminance drives shading/pupil/highlights
    nr, ng, nb = tr / t_luma, tg / t_luma, tb / t_luma
    # Protect pure white highlights (high luma + low chroma) and pitch-black pupils (very low luma)
    highlight_keep = np.clip((luma - 0.84) / 0.14, 0.0, 1.0) * np.clip(1.0 - chroma / 0.20, 0.0, 1.0)
    pupil_keep = np.clip((0.12 - luma) / 0.10, 0.0, 1.0)
    tint_mask = (1.0 - highlight_keep) * (1.0 - 0.55 * pupil_keep) * (a > 0.02)

    tinted_r = np.clip(luma * nr * val_boost, 0.0, 1.0)
    tinted_g = np.clip(luma * ng * val_boost, 0.0, 1.0)
    tinted_b = np.clip(luma * nb * val_boost, 0.0, 1.0)
    if abs(sat_boost - 1.0) > 1e-3:
        tl = 0.2126 * tinted_r + 0.7152 * tinted_g + 0.0722 * tinted_b
        tinted_r = np.clip(tl + (tinted_r - tl) * sat_boost, 0.0, 1.0)
        tinted_g = np.clip(tl + (tinted_g - tl) * sat_boost, 0.0, 1.0)
        tinted_b = np.clip(tl + (tinted_b - tl) * sat_boost, 0.0, 1.0)

    out[:, :, 0] = r * (1.0 - tint_mask) + tinted_r * tint_mask
    out[:, :, 1] = g * (1.0 - tint_mask) + tinted_g * tint_mask
    out[:, :, 2] = b * (1.0 - tint_mask) + tinted_b * tint_mask
    return out


def apply_custom_face_textures(base_meshes: list, spec: dict, armature=None, names: dict | None = None) -> dict:
    """Replace VRoid Face material textures (EyeIris, FaceEyeline, EyeHighlight, FaceBrow, etc.)
    with custom UV-locked RGBA PNGs, and optionally apply declarative anatomical Left/Right heterochromia
    directly on VRoid's native EyeIris UV halves while preserving MToon1 shaders, BlendShapes & lookAt."""
    cfg = spec.get("custom_face_textures")
    if not isinstance(cfg, dict) or not cfg:
        return {"applied": False}
    replaced = []
    hetero_report = None

    # 1. File-based custom texture overrides (skip reserved 'heterochromia' dict key)
    for obj in base_meshes:
        if obj.type != "MESH" or "face" not in obj.name.lower():
            continue
        for mat in obj.data.materials:
            if mat is None:
                continue
            for token, raw_path in cfg.items():
                if token.lower() == "heterochromia" or not isinstance(raw_path, str):
                    continue
                if not raw_path or token.lower() not in mat.name.lower():
                    continue
                img_path = Path(raw_path)
                if not img_path.is_file():
                    log(f"custom_face_textures: missing file for '{token}': {img_path}")
                    continue
                fresh = bpy.data.images.load(str(img_path), check_existing=False)
                fresh.name = f"Custom_{token}_{img_path.stem}"
                try:
                    fresh.colorspace_settings.name = "sRGB"
                except Exception:
                    pass
                fresh.pack()
                m1 = mat.vrm_addon_extension.mtoon1
                if m1 and m1.enabled:
                    m1.pbr_metallic_roughness.base_color_texture.index.source = fresh
                    m1.pbr_metallic_roughness.base_color_factor = (1.0, 1.0, 1.0, 1.0)
                    ext = m1.extensions.vrmc_materials_mtoon
                    ext.shade_multiply_texture.index.source = fresh
                    if "eyeline" in token.lower():
                        m1.alpha_mode = "BLEND"
                        ext.shade_color_factor = (0.78, 0.72, 0.72)
                    elif "iris" in token.lower():
                        m1.alpha_mode = "BLEND"
                        ext.shade_color_factor = (0.88, 0.88, 0.94)
                        ext.shading_shift_factor = 0.25
                        ext.gi_equalization_factor = 0.75
                    elif "highlight" in token.lower():
                        m1.alpha_mode = "BLEND"
                    mat["stage2_preserve_mtoon1"] = True
                replaced.append({"material": mat.name, "token": token, "file": str(img_path)})
                log(f"custom face texture [{token}] -> {mat.name} ({img_path.name})")

    # 2. Native Heterochromia & Anime Jewel Eyes (anatomical Left Eye vs Right Eye on VRoid EyeIris U<0.5 / U>=0.5)
    hcfg = cfg.get("heterochromia")
    jcfg = cfg.get("jewel_eyes")
    eye_paint_cfg = None
    if isinstance(hcfg, dict) and bool(hcfg.get("enabled", False)):
        eye_paint_cfg = hcfg
    elif isinstance(jcfg, dict) and bool(jcfg.get("enabled", False)):
        eye_paint_cfg = {
            "enabled": True,
            "left_hex": jcfg.get("hex") or jcfg.get("left_hex"),
            "right_hex": jcfg.get("hex") or jcfg.get("right_hex"),
            "left_rgb": jcfg.get("rgb") or jcfg.get("left_rgb"),
            "right_rgb": jcfg.get("rgb") or jcfg.get("right_rgb"),
            "style": jcfg.get("style", "jewel"),
            "saturation": jcfg.get("saturation", 1.15),
            "brightness": jcfg.get("brightness", 1.05),
        }
    if eye_paint_cfg is not None:
        left_rgb = _parse_rgb_01(eye_paint_cfg.get("left_hex") or eye_paint_cfg.get("left_rgb"))
        right_rgb = _parse_rgb_01(eye_paint_cfg.get("right_hex") or eye_paint_cfg.get("right_rgb"))
        sat_boost = float(eye_paint_cfg.get("saturation", 1.15))
        val_boost = float(eye_paint_cfg.get("brightness", 1.05))
        iris_style = str(eye_paint_cfg.get("style", "jewel")).lower()
        paint_fn = _paint_jewel_iris_half_np if iris_style == "jewel" else _recolor_iris_half_np
        # Determine anatomical left sign (+1 or -1 in world X) from armature bones
        left_sign = 1.0
        cx_face = 0.0
        if armature is not None and names and "leftUpperArm" in names and "rightUpperArm" in names:
            lu = landmark(armature, names, "leftUpperArm")
            ru = landmark(armature, names, "rightUpperArm")
            cx_face = 0.5 * (float(lu.x) + float(ru.x))
            left_sign = 1.0 if float(lu.x) >= float(ru.x) else -1.0

        for obj in base_meshes:
            if obj.type != "MESH" or "face" not in obj.name.lower():
                continue
            me = obj.data
            uv_layer = me.uv_layers.active
            pts_w = world_coords_np(obj)
            for mi, mat in enumerate(me.materials):
                if mat is None or "iris" not in mat.name.lower():
                    continue
                m1 = mat.vrm_addon_extension.mtoon1
                src_img = None
                if m1 and m1.enabled and m1.pbr_metallic_roughness.base_color_texture.index.source is not None:
                    src_img = m1.pbr_metallic_roughness.base_color_texture.index.source
                if src_img is None:
                    continue
                u_low_xs, u_hi_xs = [], []
                if uv_layer is not None:
                    uv_data = uv_layer.data
                    for poly in me.polygons:
                        if poly.material_index != mi:
                            continue
                        us = [float(uv_data[li].uv.x) for li in poly.loop_indices]
                        xs = [float(pts_w[me.loops[li].vertex_index, 0]) for li in poly.loop_indices]
                        mean_u = sum(us) / max(len(us), 1)
                        mean_x = sum(xs) / max(len(xs), 1)
                        if mean_u < 0.5:
                            u_low_xs.append(mean_x)
                        else:
                            u_hi_xs.append(mean_x)
                u_low_is_left = True
                if u_low_xs and u_hi_xs:
                    u_low_side = (float(np.mean(u_low_xs)) - cx_face) * left_sign
                    u_hi_side = (float(np.mean(u_hi_xs)) - cx_face) * left_sign
                    u_low_is_left = u_low_side > u_hi_side

                w_img, h_img = src_img.size[0], src_img.size[1]
                if w_img < 4 or h_img < 4:
                    continue
                arr = np.array(src_img.pixels[:], dtype=np.float32).reshape(h_img, w_img, 4)
                mid_x = w_img // 2
                left_slice = (slice(None), slice(0, mid_x)) if u_low_is_left else (slice(None), slice(mid_x, w_img))
                right_slice = (slice(None), slice(mid_x, w_img)) if u_low_is_left else (slice(None), slice(0, mid_x))
                if left_rgb is not None:
                    arr[left_slice] = paint_fn(arr[left_slice], left_rgb, sat_boost=sat_boost, val_boost=val_boost)
                if right_rgb is not None:
                    arr[right_slice] = paint_fn(arr[right_slice], right_rgb, sat_boost=sat_boost, val_boost=val_boost)

                het_img = bpy.data.images.new(f"JewelIris_{mat.name}", width=w_img, height=h_img, alpha=True)
                try:
                    het_img.colorspace_settings.name = "sRGB"
                except Exception:
                    pass
                het_img.pixels.foreach_set(arr.ravel().tolist())
                het_img.pack()
                if m1 and m1.enabled:
                    m1.pbr_metallic_roughness.base_color_texture.index.source = het_img
                    m1.pbr_metallic_roughness.base_color_factor = (1.0, 1.0, 1.0, 1.0)
                    ext = m1.extensions.vrmc_materials_mtoon
                    ext.shade_multiply_texture.index.source = het_img
                    m1.alpha_mode = "BLEND"
                    if iris_style == "jewel":
                        ext.shade_color_factor = (0.96, 0.94, 0.98)
                        ext.shading_shift_factor = -0.50
                        ext.gi_equalization_factor = 0.90
                    else:
                        ext.shade_color_factor = (0.88, 0.88, 0.94)
                        ext.shading_shift_factor = 0.25
                        ext.gi_equalization_factor = 0.75
                    mat["stage2_preserve_mtoon1"] = True
                hetero_report = {
                    "applied": True,
                    "style": iris_style,
                    "material": mat.name,
                    "u_low_is_anatomical_left": bool(u_low_is_left),
                    "left_rgb": [round(c, 3) for c in left_rgb] if left_rgb else None,
                    "right_rgb": [round(c, 3) for c in right_rgb] if right_rgb else None,
                }
                log(f"iris [{iris_style}] applied -> {mat.name} (u_low_is_left={u_low_is_left})")
                break

    # 3. Soft warm anime eyeline & peachy face shadow when chibi_face_sculpt or soft_anime_face is active
    if bool(cfg.get("soft_anime_face", False)) or bool((spec.get("chibi_face_sculpt") or {}).get("enabled", False)):
        for obj in base_meshes:
            if obj.type != "MESH" or "face" not in obj.name.lower():
                continue
            for mat in obj.data.materials:
                if mat is None:
                    continue
                low = mat.name.lower()
                m1 = mat.vrm_addon_extension.mtoon1
                if not (m1 and m1.enabled):
                    continue
                if "eyeline" in low or "eyelash" in low:
                    m1.pbr_metallic_roughness.base_color_factor = (0.28, 0.16, 0.24, 1.0)
                    m1.extensions.vrmc_materials_mtoon.shade_color_factor = (0.22, 0.12, 0.20)
                elif "face_00_skin" in low or "faceskin" in low:
                    ext = m1.extensions.vrmc_materials_mtoon
                    ext.shade_color_factor = (0.96, 0.80, 0.78)
                    ext.shading_shift_factor = -0.18
                    ext.gi_equalization_factor = 0.85
                    ext.outline_width_factor = 0.0008
                    ext.outline_color_factor = (0.72, 0.52, 0.48)

    return {"applied": bool(replaced) or bool(hetero_report), "replaced": replaced, "heterochromia": hetero_report}


def apply_vrm_expressions_and_lookat(armature, base_meshes: list, spec: dict) -> dict:
    """Declaratively register VRM 1.0 custom expressions (from native Face BlendShapes)
    and tune VRMC_vrm.lookAt bone eye-tracking range maps."""
    expr_cfg = spec.get("vrm_expressions")
    lookat_cfg = spec.get("vrm_look_at")
    if not expr_cfg and not lookat_cfg:
        return {"skipped": True}

    v1 = armature.data.vrm_addon_extension.vrm1
    report: dict = {"custom_expressions": [], "look_at": None}

    if isinstance(expr_cfg, dict) and expr_cfg.get("enabled", True):
        face_obj = next((o for o in base_meshes if o.type == "MESH" and "face" in o.name.lower()), None)
        if face_obj is not None and face_obj.data.shape_keys is not None:
            # Optional subtle anatomical jaw-chin hinge drop on open-mouth BlendShapes (collar-safe <= 3.5mm!)
            jaw_drop_mm = float(expr_cfg.get("jaw_drop_mm", 3.0))
            if jaw_drop_mm > 1e-3:
                basis = face_obj.data.shape_keys.key_blocks[0]
                mat_w = face_obj.matrix_world
                inv_rot = mat_w.to_3x3().inverted()
                pts_w = np.array([(mat_w @ v.co) for v in basis.data], dtype=np.float64)
                chin_z = float(pts_w[:, 2].min())
                cx_f = float(np.median(pts_w[:, 0]))
                # Find front-most chin vertex Y to anchor the mandible hinge arc
                chin_mask = pts_w[:, 2] < chin_z + 0.012
                chin_y = float(np.percentile(pts_w[chin_mask, 1], 25)) if chin_mask.any() else float(pts_w[:, 1].min())
                mouth_z = chin_z + 0.036
                y_hinge = chin_y + 0.055
                t_z = np.clip((mouth_z - pts_w[:, 2]) / 0.032, 0.0, 1.0) ** 0.75
                t_x = np.clip(1.0 - (np.abs(pts_w[:, 0] - cx_f) / 0.060) ** 2, 0.0, 1.0)
                t_y = np.clip((y_hinge - pts_w[:, 1]) / 0.055, 0.0, 1.0)
                jaw_w = t_z * t_x * t_y
                jaw_scales = {
                    "Fcl_MTH_A": 1.00,
                    "Fcl_MTH_Joy": 0.92,
                    "Fcl_ALL_Joy": 0.92,
                    "Fcl_MTH_O": 0.80,
                    "Fcl_MTH_Surprised": 0.78,
                    "Fcl_ALL_Surprised": 0.78,
                    "Fcl_MTH_Fun": 0.65,
                    "Fcl_ALL_Fun": 0.65,
                    "Fcl_MTH_E": 0.55,
                }
                jaw_keys_updated = []
                for sk_n, scale_j in jaw_scales.items():
                    kb = face_obj.data.shape_keys.key_blocks.get(sk_n)
                    if kb is None:
                        continue
                    drop_m = (jaw_drop_mm * 0.001) * scale_j
                    for vi in np.flatnonzero(jaw_w > 1e-4):
                        w_j = float(jaw_w[int(vi)])
                        # Anatomical mandible hinge: drops down (-Z) and swings slightly back (+Y)
                        d_world = Vector((0.0, 0.24 * drop_m * w_j, -drop_m * w_j))
                        kb.data[int(vi)].co += inv_rot @ d_world
                    jaw_keys_updated.append(sk_n)
                report["jaw_drop"] = {"jaw_drop_mm": jaw_drop_mm, "keys": jaw_keys_updated}
                log(f"added subtle anatomical jaw drop ({jaw_drop_mm:.1f}mm) to {len(jaw_keys_updated)} open-mouth shape keys")

            valid_keys = {kb.name for kb in face_obj.data.shape_keys.key_blocks}
            custom_defs = expr_cfg.get("custom") or {}
            # Remove any duplicate existing custom expressions with same names before adding
            existing = v1.expressions.custom
            for name, edef in custom_defs.items():
                # Reuse existing entry if present, otherwise add new
                item = next((c for c in existing if c.custom_name == name), None)
                if item is None:
                    item = existing.add()
                    item.custom_name = str(name)
                item.morph_target_binds.clear()
                item.is_binary = bool(edef.get("is_binary", False))
                for attr, key in (
                    ("override_blink", "override_blink"),
                    ("override_look_at", "override_look_at"),
                    ("override_mouth", "override_mouth"),
                ):
                    val = edef.get(key)
                    if val is not None and hasattr(item, attr):
                        try:
                            setattr(item, attr, str(val))
                        except Exception:
                            pass
                binds_added = []
                for sk_name, weight in (edef.get("binds") or {}).items():
                    if sk_name not in valid_keys:
                        log(f"expression '{name}': skipping missing shape key '{sk_name}'")
                        continue
                    b = item.morph_target_binds.add()
                    b.node.mesh_object_name = face_obj.name
                    b.index = str(sk_name)
                    b.weight = float(np.clip(float(weight), 0.0, 1.0))
                    binds_added.append((sk_name, round(b.weight, 3)))
                report["custom_expressions"].append({"name": name, "binds": binds_added, "override_blink": getattr(item, "override_blink", "none")})
            try:
                v1.expressions.fill_missing_expression_names()
            except Exception:
                pass

    if isinstance(lookat_cfg, dict) and lookat_cfg.get("enabled", True):
        la = v1.look_at
        if "offset_from_head_bone" in lookat_cfg:
            off = lookat_cfg["offset_from_head_bone"]
            la.offset_from_head_bone = (float(off[0]), float(off[1]), float(off[2]))
        if "horizontal_inner_deg" in lookat_cfg:
            la.range_map_horizontal_inner.output_scale = float(lookat_cfg["horizontal_inner_deg"])
        if "horizontal_outer_deg" in lookat_cfg:
            la.range_map_horizontal_outer.output_scale = float(lookat_cfg["horizontal_outer_deg"])
        if "vertical_down_deg" in lookat_cfg:
            la.range_map_vertical_down.output_scale = float(lookat_cfg["vertical_down_deg"])
        if "vertical_up_deg" in lookat_cfg:
            la.range_map_vertical_up.output_scale = float(lookat_cfg["vertical_up_deg"])
        report["look_at"] = {
            "type": str(la.type),
            "offset_from_head_bone": [round(float(x), 4) for x in la.offset_from_head_bone],
            "horizontal_inner_deg": round(float(la.range_map_horizontal_inner.output_scale), 2),
            "horizontal_outer_deg": round(float(la.range_map_horizontal_outer.output_scale), 2),
            "vertical_down_deg": round(float(la.range_map_vertical_down.output_scale), 2),
            "vertical_up_deg": round(float(la.range_map_vertical_up.output_scale), 2),
        }

    log("vrm expressions & lookAt:", report)
    return report


def normalize_material(material):
    if material is None:
        return
    if material.get("stage2_preserve_mtoon1"):
        return
    extension = getattr(material, "vrm_addon_extension", None)
    if extension is not None and hasattr(extension, "mtoon1"):
        try:
            extension.mtoon1.enabled = False
        except Exception:
            pass
    if material.get("stage2_standard_pbr"):
        return
    if material.use_nodes and material.node_tree:
        bsdf = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        out = next((n for n in material.node_tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if bsdf and out:
            material["stage2_standard_pbr"] = True
            return
    images = [node.image for node in material.node_tree.nodes if node.type == "TEX_IMAGE" and node.image] if material.use_nodes and material.node_tree else []
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    is_skin = "skin" in material.name.lower() or "body" in material.name.lower()
    bsdf.inputs["Roughness"].default_value = 0.72 if is_skin else 0.55
    tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    base = next((img for img in images if not any(t in img.name.lower() for t in ("normal", "rough", "metal", "ao"))), images[0] if images else None)
    normal = next((img for img in images if "normal" in img.name.lower()), None)
    if base:
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = base
        tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if normal:
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = normal
        tex.image.colorspace_settings.name = "Non-Color"
        normal_node = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(tex.outputs["Color"], normal_node.inputs["Color"])
        tree.links.new(normal_node.outputs["Normal"], bsdf.inputs["Normal"])
    material["stage2_standard_pbr"] = True


def normalize_materials(objects):
    seen = set()
    for obj in objects:
        if obj.type != "MESH":
            continue
        for mat in obj.data.materials:
            if mat and mat.name not in seen:
                normalize_material(mat)
                seen.add(mat.name)
    return len(seen)



def normalize_vrm1_skeleton_identity(glb: GLB) -> dict:
    """Normalize all VRM 1.0 skeleton node local rotations/scales to identity [0,0,0,1] / [1,1,1].

    Why: Blender bones orient local +Y along head->tail, so downward SpringBone chains (hair, skirt)
    export with ~180 deg X rotations and humanoid spine/hips export with non-identity rotations.
    Warudo detects any non-identity HumanBodyBone rotation on load and runs UniVRM 1.0's
    BoneNormalizer + Vrm10GeometryBackup, whose Vrm10SpringBoneJointBackup erroneously calls
    TransformDirection(m_gravityDir) as if gravityDir were local-space — flipping world-down
    (0, -1, 0) into world-UP (0, +1, 0) on every 180 deg-rotated hair/skirt bone!

    Pre-normalizing the exported GLB skeleton to identity rotations (matching official VRoid Studio
    VRM 1.0 exports) preserves exact world joint positions, exact bind-pose skinning
    (M_new @ IBM_new == M_old @ IBM_old), and exact world collider positions while eliminating
    runtime normalization and keeping gravityDir = [0, -1, 0] pointing strictly downward everywhere.
    """
    if glb.bin_payload is None:
        raise ValueError("Stage 2 VRM requires embedded BIN data")
    gltf = glb.document
    bin_buf = bytearray(glb.bin_payload)
    nodes = gltf["nodes"]
    world_old, parent_map = node_world_matrices(gltf)

    # Collect skeleton nodes (joints, humanBones, springBone joints/colliders, and their ancestors)
    skel_nodes: set[int] = set()
    for sk in gltf.get("skins", []):
        for ji in sk.get("joints", []):
            skel_nodes.add(int(ji))
        if sk.get("skeleton") is not None:
            skel_nodes.add(int(sk["skeleton"]))
    vrm_ext = gltf.get("extensions", {}).get("VRMC_vrm", {})
    for hb in (vrm_ext.get("humanoid", {}).get("humanBones", {}) or {}).values():
        if isinstance(hb, dict) and "node" in hb:
            skel_nodes.add(int(hb["node"]))
    sb_ext = gltf.get("extensions", {}).get("VRMC_springBone", {})
    for sp in sb_ext.get("springs", []):
        if sp.get("center") is not None:
            skel_nodes.add(int(sp["center"]))
        for jt in sp.get("joints", []):
            if "node" in jt:
                skel_nodes.add(int(jt["node"]))
    for col in sb_ext.get("colliders", []):
        if "node" in col:
            skel_nodes.add(int(col["node"]))

    # Include all ancestors of skeleton nodes
    for ni in list(skel_nodes):
        cur = parent_map.get(ni)
        while cur is not None:
            skel_nodes.add(cur)
            cur = parent_map.get(cur)

    # Safety: exclude any node with mesh/camera or nodes that have a non-skeleton mesh descendant
    excluded: set[int] = set()
    for ni, nd in enumerate(nodes):
        # VRM rotation constraints transfer local rotation deltas between
        # normalized skeleton nodes. They do not pin a coordinate frame or
        # exclude the ancestry of a constrained bone from normalization.
        other_extensions = nd.get("extensions", {}).keys() - {"VRMC_node_constraint"}
        if "mesh" in nd or "camera" in nd or other_extensions:
            cur = ni
            while cur is not None:
                excluded.add(cur)
                cur = parent_map.get(cur)
    norm_nodes = sorted(skel_nodes - excluded)
    norm_set = set(norm_nodes)
    if not norm_nodes:
        return {"normalized": False, "reason": "no_skeleton_nodes"}

    # Clearing a local basis leaves the basis of a retained ancestor intact.
    # Use that actual new basis for local translations and collider offsets.
    basis_nodes = [{"children": node.get("children", [])} if i in norm_set else node
                   for i, node in enumerate(nodes)]
    new_bases, _ = node_world_matrices({"nodes": basis_nodes})
    for ni in norm_nodes:
        node = nodes[ni]
        p_world = world_old[ni, :3, 3]
        parent = parent_map.get(ni)
        if parent is None:
            t_local = p_world
        else:
            parent_world = new_bases[parent].copy()
            parent_world[:3, 3] = world_old[parent, :3, 3]
            t_local = world_to_local(parent_world, p_world)
        node.pop("matrix", None)
        node["translation"] = t_local.tolist()
        node["rotation"] = [0.0, 0.0, 0.0, 1.0]
        node.pop("scale", None)
    world_new, _ = node_world_matrices(gltf)

    # Update inverseBindMatrices for all skins so M_world_new @ IBM_new == M_world_old @ IBM_old
    accessors = gltf.get("accessors", [])
    bviews = gltf.get("bufferViews", [])
    ibm_updated = 0
    max_bind_err = 0.0
    updated_accessors = {}
    for skin in gltf.get("skins", []):
        ibm_idx = skin.get("inverseBindMatrices")
        if ibm_idx is None:
            continue
        joints = tuple(skin["joints"])
        if ibm_idx in updated_accessors:
            if updated_accessors[ibm_idx] != joints:
                raise ValueError(f"inverseBindMatrices accessor {ibm_idx} is shared across different joint lists")
            continue
        updated_accessors[ibm_idx] = joints
        acc = accessors[require_index(ibm_idx, len(accessors), "inverseBindMatrices")]
        if acc["type"] != "MAT4" or acc["componentType"] != 5126:
            raise ValueError(f"inverseBindMatrices accessor {ibm_idx} must contain float MAT4 values")
        matrices = read_accessor(glb, ibm_idx)
        if len(matrices) < len(joints):
            raise ValueError(f"inverseBindMatrices accessor {ibm_idx} has too few matrices")
        view = bviews[acc["bufferView"]]
        base_off = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride", 64)
        for k, ji in enumerate(joints):
            if ji not in norm_set:
                continue
            product = world_old[ji] @ matrices[k].astype(np.float64)
            new_m = np.linalg.solve(world_new[ji], product).astype("<f4")
            max_bind_err = max(max_bind_err, float(np.max(np.abs(world_new[ji] @ new_m - product))))
            off = base_off + k * stride
            bin_buf[off:off + 64] = new_m.tobytes(order="F")
            ibm_updated += 1

    # Preserve the world-space endpoints after changing the local axes.
    colliders_updated = 0
    for collider in sb_ext.get("colliders", []):
        ni = collider["node"]
        if ni not in norm_set:
            continue
        kind, geometry = next(iter(collider["shape"].items()))
        fields = ("offset", "tail") if kind == "capsule" else ("offset",)
        for field in fields:
            point = transform_points(world_old[ni], geometry.get(field, (0.0, 0.0, 0.0)))
            geometry[field] = world_to_local(world_new[ni], point).tolist()
        colliders_updated += 1

    # Rotate lookAt offsetFromHeadBone if present
    look_at = vrm_ext.get("lookAt")
    head_hb = (vrm_ext.get("humanoid", {}).get("humanBones", {}) or {}).get("head")
    if isinstance(look_at, dict) and "offsetFromHeadBone" in look_at and isinstance(head_hb, dict) and "node" in head_hb:
        hi = int(head_hb["node"])
        if hi in norm_set:
            point = transform_points(world_old[hi], look_at["offsetFromHeadBone"])
            look_at["offsetFromHeadBone"] = world_to_local(world_new[hi], point).tolist()

    glb.bin_payload = bytes(bin_buf)

    return {
        "normalized": True,
        "nodes_normalized": len(norm_nodes),
        "ibm_updated": ibm_updated,
        "colliders_updated": colliders_updated,
        "max_bind_err": round(max_bind_err, 8),
    }


def apply_export_lookdev(glb: GLB, staged_vrm: Path, cel_options, leg_options, report: dict) -> GLB:
    """Apply optional lookdev to a normalized export without publishing an intermediate."""
    scripts = Path(SCRIPT_DIR)
    image_config = scripts.parent / "config" / "env.json"
    has_pillow = find_spec("PIL") is not None
    if cel_options is not None:
        if cel_options["thin_wall_outline"] == "auto" and not has_pillow:
            write_glb(staged_vrm, glb)
            args = ["--in-vrm", str(staged_vrm), "--out-vrm", str(staged_vrm),
                    "--outline-scale", str(cel_options["outline_scale"]), "--thin-wall-outline", "auto"]
            for flag, key in (("--thin-wall-material", "thin_wall_materials"), ("--authored-material", "authored_materials")):
                args.extend(f"{flag}={name}" for name in cel_options[key])
            report["cel_shader"] = underskirt_leg_textures.run_with_image_python(
                image_config, scripts / "apply_cel_shader.py", args)
            glb = read_glb(staged_vrm)
        else:
            report["cel_shader"] = apply_cel_shader.apply_cel(glb, **cel_options)
    if leg_options is not None:
        if has_pillow or leg_options.get("expect_bare_skin") is False:
            report["clean_underskirt_legs"] = underskirt_leg_textures.clean_underskirt_leg_textures(glb, leg_options)
        else:
            write_glb(staged_vrm, glb)
            args = ["--in-vrm", str(staged_vrm), "--out-vrm", str(staged_vrm), "--options-json", json.dumps(leg_options)]
            report["clean_underskirt_legs"] = underskirt_leg_textures.run_with_image_python(
                image_config, scripts / "underskirt_leg_textures.py", args)
            if report["clean_underskirt_legs"]["passed"]:
                glb = read_glb(staged_vrm)
        if not report["clean_underskirt_legs"]["passed"]:
            raise ValueError("under-skirt texture repair failed its post-edit audit")
    return glb


def main():
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    spec = read_json(args.spec)
    leg_options = underskirt_leg_textures.cleanup_from_spec(spec)
    cel_options = apply_cel_shader.cel_options(spec.get("lookdev", {}).get("cel_shader"))
    skirt_cfg = (spec.get("physics_spec") or {}).get("skirt", {})
    skirt_physics_enabled = skirt_cfg.get("enabled", True)
    if type(skirt_physics_enabled) is not bool:
        raise ValueError("physics_spec.skirt.enabled must be boolean")
    requested_skirt_profile = skirt_cfg.get("physics_profile", "auto")
    if requested_skirt_profile not in {"auto", "legacy", skirt_physics.PROFILE}:
        raise ValueError(f"physics_spec.skirt.physics_profile is invalid: {requested_skirt_profile!r}")
    if requested_skirt_profile == skirt_physics.PROFILE and not skirt_physics_enabled:
        raise ValueError("physics_spec.skirt.enabled must be true for long_v5")
    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    base_vrm = Path(spec.get("base_vrm") or workdir / f"{spec['slug']}_base.vrm").resolve()
    if not base_vrm.is_file():
        raise FileNotFoundError(base_vrm)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    enable_vrm()
    imported = bpy.ops.import_scene.vrm(filepath=str(base_vrm))
    if "FINISHED" not in imported:
        raise RuntimeError(f"base VRM import failed: {imported}")

    base_objects = list(bpy.context.scene.objects)
    base_meshes = mesh_objects(base_objects)
    armature = next((obj for obj in base_objects if obj.type == "ARMATURE"), None)
    if armature is None:
        raise RuntimeError("base VRM has no armature")
    names = humanoid_names(base_vrm, armature)
    body = base_body(base_objects)
    # Disable VRoid MToon outline geo-nodes modifiers on Body so PBR look stays clean
    for m in list(body.modifiers):
        if m.type == "NODES" and "outline" in m.name.lower():
            m.show_render = m.show_viewport = False

    # Optional Chibi / Q-version Rest-Pose Reproportioning (runs BEFORE landmarks, weight source & module fitting!)
    chibi_report = apply_chibi_reproportion(armature, base_meshes, names, spec)

    base_lo, base_hi = bounds(base_meshes)
    neck_p = landmark(armature, names, "neck")
    head_p = landmark(armature, names, "head")
    hips_p = landmark(armature, names, "hips")
    chest_p = landmark(armature, names, "upperChest" if "upperChest" in names else "chest")
    shoulder_z = 0.5 * (landmark(armature, names, "leftUpperArm").z + landmark(armature, names, "rightUpperArm").z)

    # Build weight source BEFORE occluding/deleting deep base faces so outfit transfer uses full VRoid surface!
    src_weight_cache = build_body_weight_source(body, armature, names)
    module_objects: dict[str, list] = {}
    skirt_surfaces = {}
    build_skirt_chains = False
    module_reports = {"chibi_reproportion": chibi_report}
    log(f"base ready in {time.perf_counter() - t0:.1f}s")

    # Ensure outfit_body is fitted first so collar_z & rear_bodice_y are measured from the actual fitted outfit
    ordered_modules = sorted(spec.get("modules", []), key=lambda m: 0 if m["name"] == "outfit_body" else 1)
    outfit_pts_cache = None

    for module in ordered_modules:
        name = module["name"]
        fit = dict(module.get("fit_overrides", {}))
        fit.update(spec.get("fit_overrides", {}).get(name, {}))
        weight_cfg = dict(module.get("weight_tuning") or {})
        weight_cfg.update(fit.get("weight_tuning") or {})
        garment_type = outfit_garment_type(module, weight_cfg) if name == "outfit_body" else None
        detect_closed_skirt = skirt_physics_enabled and garment_type in {"auto", "skirt"}

        path = resolve_module_asset(module, workdir)
        if not path:
            module_reports[name] = {"status": "missing", "path": None}
            continue

        objects = import_asset(path, join_meshes=True)
        log("imported", name, "verts=", sum(len(o.data.vertices) for o in objects))
        if not objects:
            module_reports[name] = {"status": "empty", "path": str(path)}
            continue
        obj = objects[0]
        obj.name = f"{name}__{obj.name}"
        module_objects[name] = [obj]

        default_anchor = "head_wig" if (name in ("hair_ears", "hair_wig", "hair") or str(module.get("turnaround_mode", "")) == "pixel_locked_head") else None
        elif_is_wig = fit.get("anchor_mode", module.get("anchor_mode", default_anchor)) == "head_wig"
        if name == "outfit_body":
            face_obj = next((o for o in base_meshes if "face" in o.name.lower()), None)
            fit_stats = fit_outfit_body(obj, body, armature, names, module, fit)
            if garment_type == "skirt" and not skirt_physics_enabled:
                bridge_stats = {"cut_faces": 0, "reason": "static_skirt"}
            else:
                bridge_stats = cut_interleg_bridges(obj, armature, names, module, detect_closed_skirt=detect_closed_skirt)
            glove_stats = apply_gloved_hands(body, obj, armature, names, spec.get("fit_overrides", {}), workdir=workdir)
            strip_stats = strip_generated_skin(obj, body, armature, names, module)
            if not bool(spec.get("fit_overrides", {}).get("hide_base_head", False)):
                strip_stats["collar_clamp"] = clamp_outfit_collar_below_chin(obj, face_obj, armature, names, module, body_obj=body)
            strip_stats["skirt_waist_seal"] = seal_skirt_waist_gap(obj, armature, names, module)
            strip_stats["cull_back_solidity"] = ensure_outfit_cull_back_solidity(obj, armature, names, module)
            strip_stats["translucent_sleeves"] = apply_translucent_sleeves(
                obj, armature, names, spec.get("fit_overrides", {}).get("translucent_sleeves"), workdir=workdir
            )
            strip_stats["interleg_bridges"] = bridge_stats
            strip_stats["gloved_hands"] = glove_stats
            # Subdivide overly long vertical skirt edges (>4.4 cm) before weight transfer so pleated Victorian skirts
            # bend smoothly with zero weight-cliff edges (eliminates half_l1_jump > 0.50 across 11+ cm edges!)
            if detect_closed_skirt and bool(module.get("subdivide_long_skirt_edges", True)) and skirt_cfg.get("enabled", False):
                max_edge_m = float(module.get("skirt_max_edge_m", 0.044))
                bm_sk = bmesh.new()
                bm_sk.from_mesh(obj.data)
                mw_sk = obj.matrix_world
                sub_passes = 0
                sub_edges_total = 0
                for _sp in range(2):
                    long_e = [
                        e for e in bm_sk.edges
                        if (mw_sk @ e.verts[0].co).z < (hips_p.z + 0.05)
                        and (mw_sk @ e.verts[1].co).z < (hips_p.z + 0.05)
                        and ((mw_sk @ e.verts[0].co) - (mw_sk @ e.verts[1].co)).length > max_edge_m
                    ]
                    if not long_e:
                        break
                    sub_edges_total += len(long_e)
                    bmesh.ops.subdivide_edges(bm_sk, edges=long_e, cuts=2, use_grid_fill=False)
                    sub_passes += 1
                if sub_edges_total > 0:
                    bmesh.ops.triangulate(bm_sk, faces=[f for f in bm_sk.faces if len(f.verts) > 3])
                    bm_sk.normal_update()
                    bm_sk.to_mesh(obj.data)
                    obj.data.update()
                    log(f"subdivide_long_skirt_edges: passes={sub_passes} edges_split={sub_edges_total} new_verts={len(obj.data.vertices)}")
                bm_sk.free()
                strip_stats["skirt_subdivide"] = {"passes": sub_passes, "edges_split": sub_edges_total, "new_verts": len(obj.data.vertices)}
            outfit_pts_cache = world_coords_np(obj)
        elif elif_is_wig:
            face_obj = next((o for o in base_meshes if "face" in o.name.lower()), None)
            outfit_ref = (module_objects.get("outfit_body") or [None])[0]
            if chibi_report.get("applied", False):
                fit.setdefault("_chibi_face_active", True)
            fit_stats = fit_head_wig(obj, face_obj, armature, names, module, fit, outfit_obj=outfit_ref)
            strip_stats = strip_mannequin_face(obj, face_obj, armature, names, module)
            strip_stats["cull_back_solidity"] = ensure_cull_back_solidity(obj, face_obj, armature, names, module)
        else:
            rot_deg = fit.get("rotation_deg", module.get("rotation_deg", [0.0, 0.0, -90.0]))
            P = world_coords_np(obj)
            rot_mat = np.array(Euler(tuple(math.radians(float(v)) for v in rot_deg), "XYZ").to_matrix(), dtype=np.float64)
            c0 = 0.5 * (P.min(axis=0) + P.max(axis=0))
            P = (P - c0) @ rot_mat.T + c0
            lo, hi = P.min(axis=0), P.max(axis=0)
            ext = np.maximum(hi - lo, 1e-5)

            scale = float(fit.get("scale", module.get("scale", 1.0)))
            if fit.get("fit_by_span", module.get("fit_by_span")):
                scale *= float(fit.get("fit_by_span", module.get("fit_by_span"))) / float(ext[0])
            elif fit.get("fit_by_height", module.get("fit_by_height")):
                scale *= float(fit.get("fit_by_height", module.get("fit_by_height"))) / float(ext[2])

            if name == "hood_mask":
                # Measure actual collar height from fitted outfit_body if available
                collar_z = neck_p.z - 0.010
                if outfit_pts_cache is not None and len(outfit_pts_cache):
                    top = outfit_pts_cache[(np.abs(outfit_pts_cache[:, 0] - head_p.x) < 0.065) & (outfit_pts_cache[:, 2] > shoulder_z - 0.02)]
                    if len(top) > 10:
                        collar_z = float(np.percentile(top[:, 2], 90))
                src_piv = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]])
                tgt_piv = np.array([head_p.x, head_p.y - 0.008, collar_z - 0.012])
            elif name == "wings":
                # Measure actual rear bodice surface from fitted outfit_body so wings kiss back flush
                rear_y = chest_p.y + 0.085
                if outfit_pts_cache is not None and len(outfit_pts_cache):
                    torso = outfit_pts_cache[
                        (np.abs(outfit_pts_cache[:, 0] - chest_p.x) < 0.12)
                        & (outfit_pts_cache[:, 2] > shoulder_z - 0.12)
                        & (outfit_pts_cache[:, 2] < shoulder_z + 0.02)
                    ]
                    if len(torso) > 20:
                        rear_y = float(np.percentile(torso[:, 1], 94))
                src_piv = np.array([0.5 * (lo[0] + hi[0]), lo[1], 0.5 * (lo[2] + hi[2])])
                tgt_piv = np.array([chest_p.x, rear_y - 0.006, shoulder_z - 0.040])
            elif name == "tail":
                # Measure actual rear skirt/hips surface from fitted outfit_body so cat/fox/animal tails attach flush!
                rear_y_t = hips_p.y + 0.085
                if outfit_pts_cache is not None and len(outfit_pts_cache):
                    hip_sl = outfit_pts_cache[
                        (np.abs(outfit_pts_cache[:, 0] - hips_p.x) < 0.08)
                        & (outfit_pts_cache[:, 2] > hips_p.z - 0.10)
                        & (outfit_pts_cache[:, 2] < hips_p.z + 0.06)
                    ]
                    if len(hip_sl) > 15:
                        rear_y_t = float(np.percentile(hip_sl[:, 1], 92))
                # Anchor the frontmost root of the tail (lo[1], upper-root Z) flush onto rear hips/skirt
                root_pts = P[P[:, 1] <= lo[1] + 0.18 * (hi[1] - lo[1])]
                root_x = float(np.median(root_pts[:, 0])) if len(root_pts) >= 4 else 0.5 * (lo[0] + hi[0])
                root_z = float(np.median(root_pts[:, 2])) if len(root_pts) >= 4 else (lo[2] + 0.65 * (hi[2] - lo[2]))
                src_piv = np.array([root_x, lo[1], root_z])
                tgt_piv = np.array([hips_p.x, rear_y_t - 0.014, hips_p.z - 0.025])
            else:
                src_piv = 0.5 * (lo + hi)
                anchor = str(module.get("anchor", "hips"))
                tgt_piv = np.array(tuple(landmark(armature, names, anchor) if anchor in names else hips_p))

            trans = np.array([float(v) for v in fit.get("translation", module.get("translation", [0.0, 0.0, 0.0]))], dtype=np.float64)
            P = (P - src_piv) * scale + tgt_piv + trans
            write_coords_np(obj, P)
            mirror_stats = None
            clean_side = fit.get("mirror_clean_face", module.get("mirror_clean_face"))
            if clean_side:
                mirror_stats = mirror_clean_face(obj, str(clean_side))
                log("mirror_clean_face", name, mirror_stats)
            sweep_deg = float(fit.get("wing_sweep_deg", module.get("wing_sweep_deg", 0.0)))
            if abs(sweep_deg) > 1e-4:
                Pw = world_coords_np(obj)
                cx_w = float(chest_p.x)
                Pw[:, 1] += math.tan(math.radians(sweep_deg)) * np.maximum(0.0, np.abs(Pw[:, 0] - cx_w) - 0.03)
                write_coords_np(obj, Pw)
            fit_stats = {
                "scale": round(scale, 4),
                "rotation_deg": list(rot_deg),
                "target_pivot": [round(float(v), 4) for v in tgt_piv],
                "mirror_clean_face": mirror_stats,
                "wing_sweep_deg": sweep_deg,
            }
            strip_stats = {"stripped_faces": 0, "skipped": True}

        domain = module.get(
            "weight_domain",
            "body"
            if name == "outfit_body"
            else (
                "head"
                if (name == "hood_mask" or elif_is_wig)
                else ("wings" if name == "wings" else ("tail" if name == "tail" else "auto"))
            ),
        )
        if name == "outfit_body" and bool((spec.get("physics_spec") or {}).get("sleeve_drape", {}).get("furisode_mode", False)):
            weight_cfg.setdefault("furisode_mode", True)
        skirt_surface = None
        if detect_closed_skirt:
            skirt_surface = prepare_skirt_surfaces(obj, armature, names, skirt_cfg)
            if skirt_surface is not None:
                skirt_surfaces[obj.name] = skirt_surface
                evidence = {k: v for k, v in skirt_surface.items() if k not in {"anatomical", "cloth", "chart_centers"}}
                evidence.update(anatomical_vertices=int(skirt_surface["anatomical"].sum()),
                                cloth_vertices=int(skirt_surface["cloth"].sum()))
                strip_stats["skirt_surface"] = evidence
                log("skirt surface", evidence)
                outfit_pts_cache = world_coords_np(obj)
        if name == "outfit_body":
            if garment_type == "auto":
                garment_type = "skirt" if skirt_surface is not None else "fitted"
            elif garment_type == "skirt" and not skirt_physics_enabled:
                garment_type = "static_skirt"
            build_skirt_chains = garment_type == "skirt"
            strip_stats["garment_type"] = garment_type
        weight_stats = transfer_weights(obj, body, armature, names, domain, src_weight_cache, weight_cfg=weight_cfg,
                                        skirt_surface=skirt_surface, garment_type=garment_type)
        m_lo, m_hi = bounds([obj])
        module_reports[name] = {
            "status": "imported",
            "path": str(path),
            "objects": [obj.name],
            "fit": fit_stats,
            "strip": strip_stats,
            "weights": weight_stats,
            "world_bbox": {"min": [round(x, 4) for x in m_lo], "max": [round(x, 4) for x in m_hi]},
        }
        log(f"module {name} done in {time.perf_counter() - t0:.1f}s")

    # Optional subtle dark-hair inner scalp liner behind VRoid Face so parted back-hair locks never expose hollow skull/mouth!
    liner_cfg = spec.get("hair_scalp_liner")
    if isinstance(liner_cfg, dict) and liner_cfg.get("enabled", False):
        face_obj_l = next((o for o in base_meshes if "face" in o.name.lower()), None)
        if face_obj_l is not None:
            Fl = world_coords_np(face_obj_l)
            f_lo_l, f_hi_l = Fl.min(axis=0), Fl.max(axis=0)
            cx_l = 0.5 * (f_lo_l[0] + f_hi_l[0])
            cy_l = 0.5 * (f_lo_l[1] + f_hi_l[1]) + float(liner_cfg.get("y_offset_m", 0.014))
            cz_l = f_lo_l[2] + (f_hi_l[2] - f_lo_l[2]) * float(liner_cfg.get("z_frac", 0.48))
            rad_l = float(liner_cfg.get("radius_m", 0.068))
            bm_l = bmesh.new()
            bmesh.ops.create_uvsphere(bm_l, u_segments=20, v_segments=12, radius=rad_l)
            # Keep strictly posterior hemisphere so front face/eyes/ears are NEVER touched!
            sx_l = float(liner_cfg.get("x_scale", 0.92))
            sy_l = float(liner_cfg.get("y_scale", 0.88))
            sz_l = float(liner_cfg.get("z_scale", 0.96))
            front_cut_l = float(liner_cfg.get("front_cut_y_offset_m", -0.012))
            for v in bm_l.verts:
                v.co.x *= sx_l
                v.co.y *= sy_l
                v.co.z *= sz_l
                v.co += Vector((cx_l, cy_l, cz_l))
            front_del = [f for f in bm_l.faces if f.calc_center_median().y < (cy_l + front_cut_l)]
            if front_del:
                bmesh.ops.delete(bm_l, geom=front_del, context="FACES")
                bmesh.ops.delete(bm_l, geom=[v for v in bm_l.verts if not v.link_faces], context="VERTS")
            bmesh.ops.recalc_face_normals(bm_l, faces=list(bm_l.faces))
            me_l = bpy.data.meshes.new("Hair_Scalp_Liner")
            bm_l.to_mesh(me_l)
            bm_l.free()
            for p in me_l.polygons:
                p.use_smooth = True
            col_l = liner_cfg.get("base_color", [0.16, 0.24, 0.46, 1.0])
            shd_l = liner_cfg.get("shade_color", [0.10, 0.16, 0.34])
            mat_l = build_mtoon1_material(
                "Hair_Scalp_Liner_MToon",
                base_color=col_l,
                shade_color=shd_l,
                shading_toony=0.55,
                shading_shift=-0.10,
                gi_equalization=0.35,
                rim_color=(0.0, 0.0, 0.0),
                double_sided=True,
            )
            me_l.materials.append(mat_l)
            obj_l = bpy.data.objects.new("Hair_Scalp_Liner", me_l)
            bpy.context.scene.collection.objects.link(obj_l)
            hd_bn = names.get("head", "J_Bip_C_Head")
            vg_l = obj_l.vertex_groups.new(name=hd_bn)
            vg_l.add(list(range(len(me_l.vertices))), 1.0, "REPLACE")
            _bind_armature(obj_l, armature)
            module_objects["hair_scalp_liner"] = [obj_l]
            log(f"hair scalp liner built: center=({cx_l:.3f},{cy_l:.3f},{cz_l:.3f}), r={rad_l:.3f}, faces={len(me_l.polygons)}")

    # Optional declarative stand-up techwear collar (when design has a tall turtleneck/stand-up collar)
    collar_cfg = spec.get("standup_collar")
    if collar_cfg and collar_cfg.get("enabled", False):
        collar_objs = build_standup_collar(armature, names, body, face_obj, collar_cfg)
        module_objects["standup_collar"] = collar_objs
        module_reports["standup_collar"] = {"status": "procedural", "objects": [o.name for o in collar_objs]}

    # Optional declarative procedural bunny tail (only if enabled in spec)
    tail_cfg = spec.get("procedural_tail")
    if tail_cfg and tail_cfg.get("enabled", False):
        tail_objs = build_procedural_bunny_tail(armature, names, module_objects.get("outfit_body", []), tail_cfg)
        module_objects["tail"] = tail_objs
        for o in tail_objs:
            transfer_weights(o, body, armature, names, "tail", src_weight_cache)
        module_reports["tail"] = {"status": "procedural", "objects": [o.name for o in tail_objs]}

    # Surface-based base body occlusion + cuff-ring sinking (after outfit stripping!)
    # Include head wig modules (hair_ears) in covering so Body's bald cranium dome is cleanly occluded inside the wig!
    covering = [
        *module_objects.get("outfit_body", []),
        *[o for mname, objs in module_objects.items() if mname != "outfit_body" and mname != "wings" for o in objs],
    ]
    hood_objs = module_objects.get("hood_mask", [])
    fit_ovr = spec.get("fit_overrides", {})
    hide_head = bool(fit_ovr.get("hide_base_head", bool(hood_objs)))
    outfit_cfg_occ = next((m for m in spec.get("modules", []) if m.get("name") == "outfit_body"), {})
    skin_strip_occ = outfit_cfg_occ.get("skin_strip") or {}
    full_sleeves = not bool(skin_strip_occ.get("strip_forearm", True))
    full_tights = not bool(skin_strip_occ.get("strip_bare_legs", False))
    raw_occlude_hands = fit_ovr.get("occlude_hand_sides")
    effective_occlude_hands = list(raw_occlude_hands) if raw_occlude_hands else None
    if effective_occlude_hands and bool(outfit_cfg_occ.get("strip_skin", True)) and bool(skin_strip_occ.get("strip_arms", True)):
        stripped_arm_sides = {str(s).lower() for s in (skin_strip_occ.get("strip_arm_sides") or ["left", "right"])}
        blocked_sides = [s for s in effective_occlude_hands if str(s).lower() in stripped_arm_sides]
        if blocked_sides:
            effective_occlude_hands = [s for s in effective_occlude_hands if str(s).lower() not in stripped_arm_sides]
            log(
                f"GUARDRAIL: ignored conflicting fit_overrides.occlude_hand_sides={blocked_sides} because "
                f"outfit_body.skin_strip.strip_arms=True already stripped generated hands on {sorted(stripped_arm_sides)} "
                f"(occluding base hands too would leave the avatar handless!)"
            )
    main_anat = anatomy_metrics(armature, names, body)
    module_reports["base_occlusion"] = hide_and_sink_base_surface(
        base_meshes,
        covering,
        hood_objs,
        names,
        armature,
        hide_head=hide_head,
        clearance=float(fit_ovr.get("base_clearance_m", 0.008)),
        full_sleeves=full_sleeves,
        full_tights=full_tights,
        full_sleeve_sides=fit_ovr.get("full_sleeve_sides"),
        occlude_hand_sides=effective_occlude_hands,
        gloved_hand_sides=fit_ovr.get("gloved_hand_sides"),
        translucent_sleeves=fit_ovr.get("translucent_sleeves"),
        neck_keep_below_m=float(fit_ovr["neck_keep_below_m"]) if "neck_keep_below_m" in fit_ovr else (0.56 * main_anat["neck_to_head"]),
        neck_keep_radius_m=float(fit_ovr["neck_keep_radius_m"]) if "neck_keep_radius_m" in fit_ovr else None,
        occlude_full_torso=bool(fit_ovr.get("occlude_full_torso", False)),
        midriff_exposed=outfit_cfg_occ.get("midriff_exposed", fit_ovr.get("midriff_exposed", False)),
        preserve_hidden_base=bool(fit_ovr.get("preserve_hidden_base", True)),
        skirt_leg_cuffs={side: z for layout in skirt_surfaces.values() for side, z in layout["fallback_cuffs"].items()},
    )

    # Optional standalone hairclip physics separation (before secondary chains so SEC_Hairclip scopes cleanly!)
    module_reports["hairclip_split"] = split_hairclip_physics_part(module_objects, armature, names, spec)

    # Secondary chains & region-scoped Gaussian Soft-Top-4 weights
    chains = make_secondary_chains(armature, names, module_objects, spec, skirt_surfaces,
                                   build_skirt_chains=build_skirt_chains)
    skirt_chains = [chain for chain in chains if chain["label"].startswith("Skirt_")]
    measured_long = bool(skirt_surfaces and any(chain["scope_meta"]["is_long_skirt"] for chain in skirt_chains))
    long_skirt_v5 = requested_skirt_profile == skirt_physics.PROFILE or (
        requested_skirt_profile == "auto" and skirt_cfg.get("allow_long_skirt", True) and measured_long
    )
    if long_skirt_v5 and not skirt_chains:
        raise ValueError("long_v5 requires a skirt route with generated SEC_Skirt chains")
    skirt_margin = nonnegative_number(skirt_cfg.get("min_rest_clearance_m", skirt_physics.DEFAULT_MARGIN),
                                      "physics_spec.skirt.min_rest_clearance_m")
    secondary_vertices = add_scoped_secondary_weights(
        module_objects,
        armature,
        chains,
        names,
        float(spec.get("physics_spec", {}).get("weight_blend", 0.82)),
        skirt_surfaces,
    )
    sec_smooth_iters = int(spec.get("physics_spec", {}).get("post_smooth_iters", 6))
    hair_smooth_iters = spec.get("physics_spec", {}).get("hair_post_smooth_iters")
    if sec_smooth_iters > 0:
        module_reports["secondary_weight_smooth"] = smooth_secondary_weights(
            module_objects,
            armature,
            iters=sec_smooth_iters,
            hair_iters=int(hair_smooth_iters) if hair_smooth_iters is not None else min(sec_smooth_iters, 5),
            head_z_ref=float(head_p.z),
            skirt_surfaces=skirt_surfaces,
        )

    secondary_vertices += skin_measured_skirts(module_objects, chains, names, armature, skirt_surfaces)

    # VRM 1.0 SpringBones & Anatomical Colliders
    physics = spec.get("physics_spec", {})
    sb = armature.data.vrm_addon_extension.spring_bone1
    if physics.get("replace_existing", True):
        sb.springs.clear()
        sb.collider_groups.clear()
        sb.colliders.clear()
    else:
        # Sanitize inherited reoutfit springs whose legacy gravity_dir was accidentally stored in glTF [0,-1,0] (Blender Y-axis)!
        sanitized_grav = 0
        for sp_ex in sb.springs:
            for jt_ex in sp_ex.joints:
                gd_ex = tuple(float(v) for v in jt_ex.gravity_dir)
                if abs(gd_ex[2]) < 0.35 and abs(gd_ex[1]) > 0.75:
                    jt_ex.gravity_dir = (0.0, 0.0, -1.0)
                    sanitized_grav += 1
        if sanitized_grav:
            log(f"sanitized {sanitized_grav} inherited spring joints from legacy horizontal gravity -> Blender Z-down (0,0,-1)")

    anatomy_scale = max(base_hi.z - base_lo.z, 0.1)
    outfit_spec = next((m for m in spec.get("modules", []) if m.get("name") == "outfit_body"), {})
    long_sleeves = not bool((outfit_spec.get("skin_strip") or {}).get("strip_forearm", True))
    forearm_rad = (0.064 if long_sleeves else 0.042) * anatomy_scale
    hand_rad = 0.056 * anatomy_scale

    collider_groups = {}
    collider_defs = []
    for key, radius in (("head", 0.095), ("chest", 0.105), ("hips", 0.074)):
        if key in names:
            collider_defs.append((key, key, landmark(armature, names, key), radius * anatomy_scale))

    # Multi-sphere LowerLeg colliders (kneecap -> upper/mid/lower shin) tapered so long A-line skirts deflect cleanly over bent knees!
    for key in ("leftLowerLeg", "rightLowerLeg"):
        if key in names:
            bone = armature.data.bones[names[key]]
            for idx, (factor, rad_f) in enumerate(((0.04, 0.074), (0.34, 0.064), (0.65, 0.056), (0.90, 0.050)), 1):
                collider_defs.append((f"{key}_{idx}", key, armature.matrix_world @ bone.head_local.lerp(bone.tail_local, factor), rad_f * anatomy_scale))

    # Multi-sphere Hands (wrist/palm + fingers) & Forearms (mid + distal forearm, wider for lantern sleeves)
    for side_key in ("left", "right"):
        h_key = f"{side_key}Hand"
        fa_key = f"{side_key}LowerArm"
        if h_key in names:
            h_bone = armature.data.bones[names[h_key]]
            for idx, factor in enumerate((0.20, 0.72), 1):
                collider_defs.append((f"{h_key}_{idx}", h_key, armature.matrix_world @ h_bone.head_local.lerp(h_bone.tail_local, factor), hand_rad))
        if fa_key in names:
            fa_bone = armature.data.bones[names[fa_key]]
            for idx, factor in enumerate((0.38, 0.78), 1):
                collider_defs.append((f"{fa_key}_{idx}", fa_key, armature.matrix_world @ fa_bone.head_local.lerp(fa_bone.tail_local, factor), forearm_rad))
        # Slim anatomical arm/sleeve-core + shoulder-cape colliders specifically sized to keep long hair & sidelocks from clipping arms/capelet!
        sh_key = f"{side_key}Shoulder"
        ua_key = f"{side_key}UpperArm"
        arm_tag = "HairArm_L" if side_key == "left" else "HairArm_R"
        if sh_key in names:
            sh_bone = armature.data.bones[names[sh_key]]
            collider_defs.append((f"{arm_tag}_sh_1", sh_key, armature.matrix_world @ sh_bone.tail_local, 0.026 * anatomy_scale))
        if ua_key in names:
            ua_bone = armature.data.bones[names[ua_key]]
            for idx, (factor, rad_f) in enumerate(((0.16, 0.024), (0.48, 0.024), (0.82, 0.025)), 1):
                collider_defs.append((f"{arm_tag}_ua_{idx}", ua_key, armature.matrix_world @ ua_bone.head_local.lerp(ua_bone.tail_local, factor), rad_f * anatomy_scale))
        if fa_key in names:
            fa_bone = armature.data.bones[names[fa_key]]
            for idx, (factor, rad_f) in enumerate(((0.35, 0.026), (0.78, 0.024)), 1):
                collider_defs.append((f"{arm_tag}_fa_{idx}", fa_key, armature.matrix_world @ fa_bone.head_local.lerp(fa_bone.tail_local, factor), rad_f * anatomy_scale))

    # Tapered UpperLeg colliders split into UpperThighs (hip/upper) and LowerThighs (mid-thigh/kneecap)
    # so narrow hip skirt roots never cause lower-thigh & kneecap colliders to be pruned!
    for key in ("leftUpperLeg", "rightUpperLeg"):
        if key in names:
            bone = armature.data.bones[names[key]]
            for idx, (factor, rad_f) in enumerate(((0.30, 0.040), (0.54, 0.058), (0.77, 0.076), (0.98, 0.088)), 1):
                tag = f"{key}_up_{idx}" if idx <= 2 else f"{key}_lo_{idx}"
                collider_defs.append((tag, key, armature.matrix_world @ bone.head_local.lerp(bone.tail_local, factor), rad_f * anatomy_scale))

    for group_name in ("Head", "Chest", "Hips", "Hands", "Forearms", "HairArm_L", "HairArm_R", "LowerLeg", "UpperThighs", "LowerThighs", "Thighs"):
        defs = [
            item for item in collider_defs
            if (group_name == "Head" and item[0] == "head")
            or (group_name == "Chest" and item[0] == "chest")
            or (group_name == "Hips" and item[0] == "hips")
            or (group_name == "Hands" and "Hand" in item[0])
            or (group_name == "Forearms" and "LowerArm" in item[0])
            or (group_name == "HairArm_L" and item[0].startswith("HairArm_L_"))
            or (group_name == "HairArm_R" and item[0].startswith("HairArm_R_"))
            or (group_name == "LowerLeg" and "LowerLeg" in item[0])
            or (group_name == "UpperThighs" and "UpperLeg_up_" in item[0])
            or (group_name == "LowerThighs" and "UpperLeg_lo_" in item[0])
            or (group_name == "Thighs" and "UpperLeg" in item[0])
        ]
        colliders = [add_sphere_collider(armature, names[item[1]], item[2], item[3]) for item in defs]
        if colliders:
            collider_groups[group_name] = add_collider_group(armature, group_name, colliders)

    root_bone = "Root" if "Root" in armature.data.bones else names.get("hips")
    fallback_point = hips_p + Vector((0.0, 0.0, 10.0 * anatomy_scale))
    fallback_collider = add_sphere_collider(armature, root_bone, fallback_point, 0.001 * anatomy_scale)
    collider_groups["Stage2 far-field clearance"] = add_collider_group(armature, "Stage2 far-field clearance", [fallback_collider])

    # =========================================================================
    # Shared, Gap-Free, Per-Sphere Rest-Clamped Hair Collider Architecture:
    # HairTorsoCore + HairSkirtCore + HairUpperArm_L/R + HairForearmHand_L/R
    # Every individual sphere is auto-clamped against ALL bound hair rest joints
    # (clearance >= +6mm -> rest_overlap == 0.0), so NO collider group is EVER pruned!
    # =========================================================================
    def _collect_chain_joints(chain_list, hit_r_map):
        pts_hr = []
        for ci in chain_list:
            hr_c = float(hit_r_map(ci["label"]))
            for bname in [*ci["bones"], ci["terminal"]]:
                bn = armature.data.bones.get(bname)
                if bn is not None:
                    pts_hr.append((armature.matrix_world @ bn.head_local, hr_c))
                    pts_hr.append((armature.matrix_world @ bn.tail_local, hr_c))
        return pts_hr

    def _add_clamped_sphere_group(gname: str, sphere_specs: list[tuple[str, Vector, float]], protected_pts_hr: list[tuple[Vector, float]], min_clear_m: float = 0.006, min_rad_m: float = 0.014):
        cids = []
        shrunk_cnt = 0
        skipped_cnt = 0
        for bkey_or_name, wpos, tgt_r in sphere_specs:
            bname = names.get(bkey_or_name, bkey_or_name)
            if bname not in armature.data.bones:
                continue
            wp = Vector(wpos)
            max_safe = float(tgt_r)
            for jp, jhr in protected_pts_hr:
                d_lim = (jp - wp).length - float(jhr) - float(min_clear_m)
                if d_lim < max_safe:
                    max_safe = d_lim
            if max_safe < min_rad_m:
                skipped_cnt += 1
                continue
            if max_safe < float(tgt_r) - 1e-4:
                shrunk_cnt += 1
            cids.append(add_sphere_collider(armature, bname, wp, max_safe))
        if cids:
            collider_groups[gname] = add_collider_group(armature, gname, cids)
            log(f"clamped_hair_group {gname}: spheres={len(cids)} shrunk={shrunk_cnt} skipped={skipped_cnt}")
        else:
            log(f"clamped_hair_group {gname}: EMPTY (skipped={skipped_cnt})")

    hair_bob_chains = [c for c in chains if c["label"].startswith("BobHair")]
    hair_sb_chains = [c for c in chains if c["label"].startswith("Sideburn")]
    hair_all_body_chains = [*hair_bob_chains, *hair_sb_chains]
    if hair_all_body_chains:
        bob_hr_cfg = float((physics.get("bob_hair") or {}).get("hit_radius", 0.018))
        sb_hr_cfg = float((physics.get("sideburns") or {}).get("hit_radius", 0.014))
        _hr_fn = lambda lbl: (bob_hr_cfg if lbl.startswith("BobHair") else sb_hr_cfg)
        all_hair_jpts = _collect_chain_joints(hair_all_body_chains, _hr_fn)
        bob_hair_jpts = _collect_chain_joints(hair_bob_chains, _hr_fn)
        sb_hair_jpts = _collect_chain_joints(hair_sb_chains, _hr_fn)

        # 1A. HairBackTorsoCore (bound to ALL BobHair_0..9 ONLY — NEVER shrunk by front Sideburns -> FULL solid torso/bust/waist wall!)
        cx_t = float(chest_p.x)
        back_torso_specs: list[tuple[str, Vector, float]] = []
        front_torso_specs: list[tuple[str, Vector, float]] = []
        if "neck" in names:
            np_pos = landmark(armature, names, "neck")
            back_torso_specs.append(("neck", np_pos + Vector((0.0, -0.004, 0.010)), 0.062 * anatomy_scale))
            back_torso_specs.append(("neck", np_pos + Vector((0.0, -0.002, -0.024)), 0.076 * anatomy_scale))
            front_torso_specs.append(("neck", np_pos + Vector((0.0, 0.022, -0.018)), 0.060 * anatomy_scale))
        uc_key = "upperChest" if "upperChest" in names else "chest"
        if uc_key in names:
            uc_p = landmark(armature, names, uc_key)
            # Back-hair blocker: shifted slightly anterior (-Y) so HUGE 10-12cm spheres fill the entire chest & front-shoulders without touching back hair!
            back_torso_specs.extend([
                (uc_key, Vector((cx_t, uc_p.y - 0.015, uc_p.z + 0.025)), 0.105 * anatomy_scale),
                (uc_key, Vector((cx_t, uc_p.y - 0.025, uc_p.z - 0.025)), 0.115 * anatomy_scale),
                (uc_key, Vector((cx_t, uc_p.y + 0.018, uc_p.z - 0.010)), 0.098 * anatomy_scale),
                (uc_key, Vector((cx_t + 0.068, uc_p.y - 0.012, uc_p.z + 0.015)), 0.086 * anatomy_scale),
                (uc_key, Vector((cx_t - 0.068, uc_p.y - 0.012, uc_p.z + 0.015)), 0.086 * anatomy_scale),
                # Rear shoulder-blade shields -> keep combed back hair strictly behind shoulder blades on head-back & spins!
                (uc_key, Vector((cx_t + 0.072, uc_p.y + 0.028, uc_p.z + 0.008)), 0.082 * anatomy_scale),
                (uc_key, Vector((cx_t - 0.072, uc_p.y + 0.028, uc_p.z + 0.008)), 0.082 * anatomy_scale),
                (uc_key, Vector((cx_t + 0.078, uc_p.y - 0.004, uc_p.z - 0.032)), 0.090 * anatomy_scale),
                (uc_key, Vector((cx_t - 0.078, uc_p.y - 0.004, uc_p.z - 0.032)), 0.090 * anatomy_scale),
            ])
            # Front-tendril blocker: shifted slightly posterior (+Y) so HUGE 8-10cm spheres sit flush behind the front bodice without getting shrunk by Sideburns!
            front_torso_specs.extend([
                (uc_key, Vector((cx_t, uc_p.y + 0.022, uc_p.z + 0.015)), 0.085 * anatomy_scale),
                (uc_key, Vector((cx_t, uc_p.y + 0.020, uc_p.z - 0.030)), 0.090 * anatomy_scale),
                (uc_key, Vector((cx_t + 0.062, uc_p.y + 0.022, uc_p.z + 0.008)), 0.072 * anatomy_scale),
                (uc_key, Vector((cx_t - 0.062, uc_p.y + 0.022, uc_p.z + 0.008)), 0.072 * anatomy_scale),
                (uc_key, Vector((cx_t + 0.068, uc_p.y + 0.020, uc_p.z - 0.035)), 0.074 * anatomy_scale),
                (uc_key, Vector((cx_t - 0.068, uc_p.y + 0.020, uc_p.z - 0.035)), 0.074 * anatomy_scale),
            ])
        if "chest" in names:
            back_torso_specs.extend([
                ("chest", Vector((cx_t, chest_p.y - 0.024, chest_p.z + 0.015)), 0.120 * anatomy_scale),
                ("chest", Vector((cx_t, chest_p.y - 0.010, chest_p.z - 0.020)), 0.118 * anatomy_scale),
                ("chest", Vector((cx_t + 0.074, chest_p.y - 0.014, chest_p.z)), 0.092 * anatomy_scale),
                ("chest", Vector((cx_t - 0.074, chest_p.y - 0.014, chest_p.z)), 0.092 * anatomy_scale),
            ])
            front_torso_specs.extend([
                ("chest", Vector((cx_t, chest_p.y + 0.024, chest_p.z + 0.010)), 0.096 * anatomy_scale),
                ("chest", Vector((cx_t, chest_p.y + 0.024, chest_p.z - 0.025)), 0.096 * anatomy_scale),
                ("chest", Vector((cx_t + 0.064, chest_p.y + 0.022, chest_p.z)), 0.076 * anatomy_scale),
                ("chest", Vector((cx_t - 0.064, chest_p.y + 0.022, chest_p.z)), 0.076 * anatomy_scale),
            ])
        if "spine" in names:
            sp_p = landmark(armature, names, "spine")
            back_torso_specs.extend([
                ("spine", Vector((cx_t, sp_p.y - 0.022, sp_p.z + 0.025)), 0.118 * anatomy_scale),
                ("spine", Vector((cx_t, sp_p.y - 0.016, sp_p.z - 0.025)), 0.120 * anatomy_scale),
                ("spine", Vector((cx_t + 0.068, sp_p.y - 0.012, sp_p.z)), 0.092 * anatomy_scale),
                ("spine", Vector((cx_t - 0.068, sp_p.y - 0.012, sp_p.z)), 0.092 * anatomy_scale),
            ])
            front_torso_specs.extend([
                ("spine", Vector((cx_t, sp_p.y + 0.026, sp_p.z + 0.020)), 0.095 * anatomy_scale),
                ("spine", Vector((cx_t, sp_p.y + 0.026, sp_p.z - 0.025)), 0.096 * anatomy_scale),
                ("spine", Vector((cx_t + 0.060, sp_p.y + 0.022, sp_p.z)), 0.074 * anatomy_scale),
                ("spine", Vector((cx_t - 0.060, sp_p.y + 0.022, sp_p.z)), 0.074 * anatomy_scale),
            ])
        if bob_hair_jpts:
            _add_clamped_sphere_group("HairBackTorsoCore", back_torso_specs, bob_hair_jpts, min_clear_m=0.006, min_rad_m=0.018)
        if sb_hair_jpts:
            _add_clamped_sphere_group("HairFrontTorsoCore", front_torso_specs, sb_hair_jpts, min_clear_m=0.006, min_rad_m=0.018)

        # 2. HairSkirtCore (Hips-parented continuous waist-to-mid-skirt solid cone -> blocks hair ghosting through hips/front/back skirt!)
        if "hips" in names and bob_hair_jpts:
            skirt_specs: list[tuple[str, Vector, float]] = []
            opts_sk = world_coords_np(module_objects["outfit_body"][0]) if module_objects.get("outfit_body") else np.empty((0, 3))
            for z_ring, r_default in (
                (float(hips_p.z) + 0.09, 0.112),
                (float(hips_p.z) + 0.03, 0.122),
                (float(hips_p.z) - 0.05, 0.138),
                (float(hips_p.z) - 0.13, 0.156),
                (float(hips_p.z) - 0.22, 0.178),
                (float(hips_p.z) - 0.31, 0.198),
            ):
                cy_r = float(hips_p.y) + 0.005
                r_cone = r_default * anatomy_scale
                dx_lobe = 0.068 * anatomy_scale
                y_back_lobe = cy_r + 0.042
                if len(opts_sk):
                    band_sk = opts_sk[(np.abs(opts_sk[:, 2] - z_ring) < 0.032) & (np.abs(opts_sk[:, 0] - cx_t) < 0.36)]
                    if len(band_sk) >= 24:
                        y_lo_r = float(np.percentile(band_sk[:, 1], 8))
                        y_hi_r = float(np.percentile(band_sk[:, 1], 92))
                        x_span_r = 0.5 * (float(np.percentile(band_sk[:, 0], 92)) - float(np.percentile(band_sk[:, 0], 8)))
                        cy_r = 0.5 * (y_lo_r + y_hi_r)
                        r_cone = max(0.092, min(0.22, min(0.5 * (y_hi_r - y_lo_r), x_span_r) - 0.004))
                        dx_lobe = max(0.055, min(0.125, x_span_r * 0.48))
                        y_back_lobe = y_hi_r - min(0.075, r_cone * 0.58)
                skirt_specs.append(("hips", Vector((cx_t, cy_r - 0.012, z_ring)), r_cone))
                skirt_specs.append(("hips", Vector((cx_t + dx_lobe, cy_r - 0.004, z_ring)), max(0.078, r_cone * 0.78)))
                skirt_specs.append(("hips", Vector((cx_t - dx_lobe, cy_r - 0.004, z_ring)), max(0.078, r_cone * 0.78)))
                skirt_specs.append(("hips", Vector((cx_t + 0.050, y_back_lobe, z_ring)), max(0.066, r_cone * 0.60)))
                skirt_specs.append(("hips", Vector((cx_t - 0.050, y_back_lobe, z_ring)), max(0.066, r_cone * 0.60)))
            _add_clamped_sphere_group("HairSkirtCore", skirt_specs, bob_hair_jpts, min_clear_m=0.006, min_rad_m=0.018)

        # 3. HairUpperArm_L/R & HairForearmHand_L/R (rest-clamped per-sphere so BOTH L & R arms stay bound to 100% of hair chains!)
        for side_key, tag_s in (("left", "L"), ("right", "R")):
            ua_specs: list[tuple[str, Vector, float]] = []
            fa_specs: list[tuple[str, Vector, float]] = []
            sh_k = f"{side_key}Shoulder"
            ua_k = f"{side_key}UpperArm"
            la_k = f"{side_key}LowerArm"
            ha_k = f"{side_key}Hand"
            if sh_k in names:
                sh_b = armature.data.bones[names[sh_k]]
                ua_specs.append((sh_k, armature.matrix_world @ sh_b.tail_local, 0.040 * anatomy_scale))
            if ua_k in names:
                ua_b = armature.data.bones[names[ua_k]]
                for fac, rf in ((0.14, 0.038), (0.38, 0.042), (0.64, 0.042), (0.88, 0.040)):
                    ua_specs.append((ua_k, armature.matrix_world @ ua_b.head_local.lerp(ua_b.tail_local, fac), rf * anatomy_scale))
            if la_k in names:
                la_b = armature.data.bones[names[la_k]]
                for fac, rf in ((0.08, 0.038), (0.36, 0.042), (0.66, 0.040), (0.92, 0.038)):
                    fa_specs.append((la_k, armature.matrix_world @ la_b.head_local.lerp(la_b.tail_local, fac), rf * anatomy_scale))
            if ha_k in names:
                ha_b = armature.data.bones[names[ha_k]]
                for fac, rf in ((0.25, 0.036), (0.72, 0.034)):
                    fa_specs.append((ha_k, armature.matrix_world @ ha_b.head_local.lerp(ha_b.tail_local, fac), rf * anatomy_scale))
            _add_clamped_sphere_group(f"HairUpperArm_{tag_s}", ua_specs, all_hair_jpts, min_clear_m=0.006, min_rad_m=0.015)
            _add_clamped_sphere_group(f"HairForearmHand_{tag_s}", fa_specs, all_hair_jpts, min_clear_m=0.006, min_rad_m=0.015)

    global_surface_adaptive = bool(physics.get("surface_adaptive_colliders", True))
    adaptive_collider_reports = []
    # Legacy drawstring chest fallback ONLY when surface_adaptive_colliders is explicitly disabled
    if (not global_surface_adaptive) and any(c["label"].startswith("Drawstring") for c in chains) and "chest" in names and module_objects.get("outfit_body"):
        ds_cids = []
        uc_bone = names.get("upperChest", names["chest"])
        ch_bone = names["chest"]
        opts_ds = world_coords_np(module_objects["outfit_body"][0])
        ds_chains_only = [c for c in chains if c["label"].startswith("Drawstring")]
        ds_z_lo = min(float(c["scope_meta"]["z_tip"]) for c in ds_chains_only)
        ds_z_hi = max(float(c["scope_meta"]["z_root"]) for c in ds_chains_only)
        r_ds = 0.048 * anatomy_scale
        for frac, b_attach in ((0.12, ch_bone), (0.42, ch_bone), (0.72, uc_bone)):
            z_s = ds_z_lo + (ds_z_hi - ds_z_lo) * frac
            ch_m = (np.abs(opts_ds[:, 0] - chest_p.x) < 0.022 * main_anat["h_scale"]) & (np.abs(opts_ds[:, 2] - z_s) < 0.016 * main_anat["h_scale"]) & (opts_ds[:, 1] < chest_p.y)
            if ch_m.sum() >= 3:
                ch_front_y = float(np.percentile(opts_ds[ch_m, 1], 10))
                ds_cids.append(add_sphere_collider(armature, b_attach, Vector((chest_p.x, ch_front_y + r_ds + 0.002, z_s)), r_ds))
        if ds_cids:
            collider_groups["DrawstringChest"] = add_collider_group(armature, "DrawstringChest", ds_cids)

    close_fitting_prefixes = (
        "Drawstring", "Bow", "Ribbon", "Tie", "Necklace",
        "Bangs", "Sideburn", "BobHair", "Braid", "BackHood", "Cape",
    )

    spring_reports = []
    for chain_item in chains:
        label = chain_item["label"]
        wants_adaptive = False
        if label.startswith("Ear"):
            physics_cfg = dict(physics.get("ears", {}))
            if chain_item.get("scope_meta", {}).get("orientation") == "lateral":
                wants_adaptive = bool(physics_cfg.get("surface_adaptive_colliders", global_surface_adaptive))
                groups = [] if wants_adaptive else [collider_groups[g] for g in ("Head",) if g in collider_groups]
            else:
                groups = [collider_groups[g] for g in ("Head",) if g in collider_groups]
        elif label == "Ahoge":
            physics_cfg = dict(physics.get("ahoge", {}))
            physics_cfg.setdefault("stiffness", 0.50)
            physics_cfg.setdefault("drag", 0.36)
            physics_cfg.setdefault("gravity_power", 0.08)
            physics_cfg.setdefault("hit_radius", 0.008)
            groups = [collider_groups[g] for g in ("Head",) if g in collider_groups]
        elif label.startswith("BackBow"):
            physics_cfg = dict(physics.get("back_bow", {}))
            physics_cfg.setdefault("stiffness", 0.55)
            physics_cfg.setdefault("drag", 0.44)
            physics_cfg.setdefault("gravity_power", 0.20)
            physics_cfg.setdefault("hit_radius", 0.010)
            wants_adaptive = bool(physics_cfg.get("surface_adaptive_colliders", global_surface_adaptive))
            groups = [] if wants_adaptive else [collider_groups[g] for g in ("Hips",) if g in collider_groups]
        elif label.startswith("Braid"):
            physics_cfg = dict(physics.get("braids", {}))
            physics_cfg.setdefault("stiffness", 0.40)
            physics_cfg.setdefault("drag", 0.24)
            physics_cfg.setdefault("gravity_power", 0.14)
            physics_cfg.setdefault("hit_radius", 0.014)
            wants_adaptive = bool(physics_cfg.get("surface_adaptive_colliders", global_surface_adaptive))
            groups = [] if wants_adaptive else [collider_groups[g] for g in ("Head", "Chest") if g in collider_groups]
        elif label.startswith("Hairclip"):
            physics_cfg = dict(physics.get("hairclip", {}))
            physics_cfg.setdefault("stiffness", 0.56)
            physics_cfg.setdefault("drag", 0.22)
            physics_cfg.setdefault("gravity_power", 0.08)
            physics_cfg.setdefault("hit_radius", 0.012)
            groups = [collider_groups[g] for g in ("Head",) if g in collider_groups]
        elif label.startswith("Sideburn"):
            physics_cfg = dict(physics.get("sideburns", {}))
            physics_cfg.setdefault("stiffness", 0.42)
            physics_cfg.setdefault("stiffness_tip", 0.26)
            physics_cfg.setdefault("drag", 0.52)
            physics_cfg.setdefault("gravity_power", 0.34)
            physics_cfg.setdefault("hit_radius", 0.012)
            wants_adaptive = bool(physics_cfg.get("surface_adaptive_colliders", global_surface_adaptive))
            # Bind ONLY HairFrontTorsoCore (NEVER ForearmHand/UpperArm spheres which sandwich & violently pop front chest tendrils when hands fold!)
            hair_core_grps = [
                collider_groups[g]
                for g in ("HairFrontTorsoCore",)
                if g in collider_groups
            ]
            groups = hair_core_grps if hair_core_grps else [collider_groups[g] for g in ("Head", "Chest") if g in collider_groups]
        elif label.startswith("BobHair"):
            physics_cfg = dict(physics.get("bob_hair", {}))
            physics_cfg.setdefault("stiffness", 0.28)
            physics_cfg.setdefault("drag", 0.34)
            physics_cfg.setdefault("gravity_power", 0.50)
            physics_cfg.setdefault("hit_radius", 0.018)
            wants_adaptive = bool(physics_cfg.get("surface_adaptive_colliders", global_surface_adaptive))
            # Bind ALL BobHair chains to the full gap-free HairBackTorsoCore + HairSkirtCore + BOTH L/R UpperArm & ForearmHand colliders!
            hair_core_grps = [
                collider_groups[g]
                for g in ("HairBackTorsoCore", "HairSkirtCore", "HairUpperArm_L", "HairUpperArm_R", "HairForearmHand_L", "HairForearmHand_R")
                if g in collider_groups
            ]
            groups = hair_core_grps if hair_core_grps else [collider_groups[g] for g in ("Head", "Chest", "HairArm_L", "HairArm_R") if g in collider_groups]
        elif label.startswith("Bangs"):
            physics_cfg = dict(physics.get("bangs", {}))
            physics_cfg.setdefault("stiffness", 0.56)
            physics_cfg.setdefault("drag", 0.40)
            physics_cfg.setdefault("gravity_power", 0.06)
            physics_cfg.setdefault("hit_radius", 0.008)
            wants_adaptive = bool(physics_cfg.get("surface_adaptive_colliders", global_surface_adaptive))
            groups = [] if wants_adaptive else [collider_groups[g] for g in ("Head",) if g in collider_groups]
        elif label.startswith("Wing"):
            physics_cfg = dict(physics.get("wings", {}))
            groups = [collider_groups[g] for g in ("Chest",) if g in collider_groups]
        elif label.startswith("Skirt_"):
            physics_cfg = dict(skirt_cfg)
            physics_cfg.setdefault("hit_radius", 0.024)
            if chain_item["scope_meta"].get("thigh_driven"):
                # Driven cloth follows the limb before the spring step. Keep
                # enough return force to stop gravity folding it through the
                # knee when the skirt is rotated nearly horizontal.
                physics_cfg["stiffness"] = max(0.63, float(physics_cfg.get("stiffness", 0.55)))
                physics_cfg["stiffness_tip"] = max(0.56, float(physics_cfg.get("stiffness_tip", 0.45)))
                physics_cfg["gravity_power"] = min(0.09, float(physics_cfg.get("gravity_power", 0.09)))
            # Soft cloth A-line skirt binds UpperThighs + LowerThighs (knee) + LowerLeg (+ compact Hips if root-clear)
            groups = [collider_groups[g] for g in ("UpperThighs", "LowerThighs", "LowerLeg", "Hips") if g in collider_groups]
        elif label.startswith("Bow"):
            physics_cfg = dict(physics.get("bow", {}))
            physics_cfg.setdefault("stiffness", 0.58)
            physics_cfg.setdefault("drag", 0.30)
            physics_cfg.setdefault("gravity_power", 0.14)
            physics_cfg.setdefault("hit_radius", 0.012)
            wants_adaptive = bool(physics_cfg.get("surface_adaptive_colliders", global_surface_adaptive))
            groups = [collider_groups[g] for g in ("Hips",) if g in collider_groups] if wants_adaptive else [collider_groups[g] for g in ("Chest", "Hips") if g in collider_groups]
        elif label == "BackHood" or label.startswith("Cape"):
            physics_cfg = dict(physics.get("back_hood", {}))
            physics_cfg.setdefault("stiffness", 0.62)
            physics_cfg.setdefault("drag", 0.42)
            physics_cfg.setdefault("gravity_power", 0.14)
            physics_cfg.setdefault("hit_radius", 0.012)
            wants_adaptive = bool(physics_cfg.get("surface_adaptive_colliders", global_surface_adaptive))
            groups = [collider_groups[g] for g in ("Head",) if g in collider_groups] if wants_adaptive else [collider_groups[g] for g in ("Head", "Chest") if g in collider_groups]
        elif label.startswith("HoodieHem"):
            physics_cfg = dict(physics.get("hoodie_hem", {}))
            physics_cfg.setdefault("stiffness", 0.64)
            physics_cfg.setdefault("drag", 0.44)
            physics_cfg.setdefault("gravity_power", 0.14)
            physics_cfg.setdefault("hit_radius", 0.014)
            # Use Hips/Thighs only (never giant Hands/Forearms spheres that cave in a solid pullover hem!)
            groups = [collider_groups[g] for g in ("Hips", "Thighs") if g in collider_groups]
        elif label.startswith("SleeveUpper") or label.startswith("SleeveForearm") or label.startswith("SleeveOuter"):
            physics_cfg = dict(physics.get("sleeve_drape", {}))
            if bool(physics_cfg.get("furisode_mode", False)):
                physics_cfg.setdefault("stiffness", 0.08)
                physics_cfg.setdefault("stiffness_tip", 0.04)
                physics_cfg.setdefault("drag", 0.48)
                physics_cfg.setdefault("gravity_power", 0.90)
                physics_cfg.setdefault("hit_radius", 0.014)
                # Keep cohesive furisode curtain free of tight hip/thigh collider pinching (prevents origami crumpling!)
                groups = []
            else:
                physics_cfg.setdefault("stiffness", 0.64)
                physics_cfg.setdefault("drag", 0.48)
                physics_cfg.setdefault("gravity_power", 0.14)
                physics_cfg.setdefault("hit_radius", 0.012)
                # Keep sleeves free of oversized Chest/Hips spheres so arms resting at sides never get pushed outward!
                groups = []
        elif label.startswith("Drawstring"):
            physics_cfg = dict(physics.get("drawstrings", {}))
            physics_cfg.setdefault("stiffness", 0.28)
            physics_cfg.setdefault("drag", 0.22)
            physics_cfg.setdefault("gravity_power", 0.28)
            physics_cfg.setdefault("hit_radius", 0.006)
            wants_adaptive = bool(physics_cfg.get("surface_adaptive_colliders", global_surface_adaptive))
            groups = [] if wants_adaptive else [collider_groups[g] for g in ("DrawstringChest",) if g in collider_groups]
        elif label.startswith("HairOrnament"):
            physics_cfg = dict(physics.get("hair_ornaments", {}))
            physics_cfg.setdefault("stiffness", 0.22)
            physics_cfg.setdefault("stiffness_tip", 0.10)
            physics_cfg.setdefault("drag", 0.26)
            physics_cfg.setdefault("gravity_power", 0.52)
            physics_cfg.setdefault("hit_radius", 0.008)
            groups = [collider_groups[g] for g in ("Head",) if g in collider_groups]
        elif label.startswith("Pendant"):
            physics_cfg = dict(physics.get("skirt_pendants", {}))
            physics_cfg.setdefault("stiffness", 0.34)
            physics_cfg.setdefault("stiffness_tip", 0.18)
            physics_cfg.setdefault("drag", 0.28)
            physics_cfg.setdefault("gravity_power", 0.42)
            physics_cfg.setdefault("hit_radius", 0.010)
            physics_cfg.setdefault("surface_clearance_m", 0.006)
            physics_cfg.setdefault("min_rest_clearance_m", 0.006)
            physics_cfg.setdefault("adaptive_collider_radius_m", 0.026 * anatomy_scale)
            wants_adaptive = bool(physics_cfg.get("surface_adaptive_colliders", global_surface_adaptive))
            groups = []
        else:
            physics_cfg = dict(physics.get("tail", {}))
            wants_adaptive = bool(physics_cfg.get("surface_adaptive_colliders", global_surface_adaptive))
            if bool(chain_item.get("scope_meta", {}).get("curved", False)):
                physics_cfg.setdefault("stiffness", 0.36)
                physics_cfg.setdefault("stiffness_tip", 0.18)
                physics_cfg.setdefault("drag", 0.32)
                physics_cfg.setdefault("gravity_power", 0.18)
                physics_cfg.setdefault("hit_radius", 0.020)
                groups = [
                    collider_groups[g]
                    for g in ("HairSkirtCore", "UpperThighs", "LowerThighs", "Hips")
                    if g in collider_groups
                ]
            else:
                groups = [collider_groups[g] for g in ("Hips",) if g in collider_groups]

        hit_r = float(physics_cfg.get("hit_radius", 0.008))
        if wants_adaptive:
            adapt_grp, adapt_info = build_surface_adaptive_colliders(
                armature,
                names,
                chain_item,
                module_objects,
                base_meshes,
                hit_r,
                anatomy_scale,
                clearance_m=float(physics_cfg.get("surface_clearance_m", 0.002)),
                cfg=physics_cfg,
            )
            adaptive_collider_reports.append(adapt_info)
            if adapt_grp is not None:
                collider_groups[adapt_grp[1]] = adapt_grp
                groups = [adapt_grp, *groups]
            elif label.startswith("Drawstring") and "Chest" in collider_groups:
                groups = [collider_groups["Chest"], *groups]

        physics_cfg.setdefault("gravity_dir", physics.get("gravity_dir", [0.0, 0.0, -1.0]))
        if long_skirt_v5 and label.startswith("Skirt_"):
            # The long-skirt solver supplies one shared group after all chains exist.
            groups = []
        else:
            groups = filter_safe_motion_path_groups(armature, names, chain_item, groups, hit_r, standing_arm_deg=68.0)
            groups = clear_collider_groups(armature, chain_item, groups, hit_r, min_clearance_m=float(physics_cfg.get("min_rest_clearance_m", 0.005)))
            if not groups:
                groups = [collider_groups["Stage2 far-field clearance"]]
        spring_info = add_spring(armature, f"SEC_{label}", chain_item, groups, physics_cfg)
        spring_reports.append(spring_info)

    # Shared neighbor HairBackWall: let each SEC_BobHair_i also bind to rest-safe spheres from neighbors i-1 and i+1
    # so sideways swing hits a continuous back-hair wall instead of slipping between sparse columns!
    bob_springs = [s for s in sb.springs if s.vrm_name.startswith("SEC_BobHair_")]
    if len(bob_springs) >= 2:
        adapt_bob_by_idx = {}
        for g in sb.collider_groups:
            if g.vrm_name.startswith("Adaptive_BobHair_"):
                try:
                    idx_b = int(g.vrm_name.split("_")[-1])
                    adapt_bob_by_idx[idx_b] = [str(item.collider_uuid) for item in g.colliders]
                except Exception:
                    pass
        col_pos_map = {
            str(c.uuid): (Vector(c.bpy_object.matrix_world.translation), float(c.shape.sphere.radius))
            for c in sb.colliders
            if c.bpy_object and c.shape_type == "Sphere"
        }
        for s_idx, sp in enumerate(sb.springs):
            if not sp.vrm_name.startswith("SEC_BobHair_"):
                continue
            try:
                b_i = int(sp.vrm_name.split("_")[-1])
            except Exception:
                continue
            nbr_cids = []
            for nb in (b_i - 1, b_i + 1):
                nbr_cids.extend(adapt_bob_by_idx.get(nb, []))
            if not nbr_cids:
                continue
            sp_joints = []
            for j in sp.joints:
                bn = armature.data.bones.get(j.node.bone_name)
                if bn is not None:
                    hr_j = float(j.hit_radius)
                    sp_joints.append((armature.matrix_world @ bn.head_local, hr_j))
                    sp_joints.append((armature.matrix_world @ bn.tail_local, hr_j))
            safe_nbr = []
            for cid in nbr_cids:
                if cid not in col_pos_map:
                    continue
                cpos, crad = col_pos_map[cid]
                if all((jp - cpos).length >= crad + jhr + 0.005 for jp, jhr in sp_joints):
                    safe_nbr.append(cid)
            if safe_nbr:
                wall_gid, wall_name = add_collider_group(armature, f"HairWall_BobHair_{b_i}", safe_nbr)
                collider_groups[wall_name] = (wall_gid, wall_name)
                sb.springs[s_idx].collider_groups.add().collider_group_uuid = wall_gid
                for sr in spring_reports:
                    if sr["name"] == sp.vrm_name:
                        sr["collider_groups"].append(wall_name)
                        break

    # Downscale oversized 4K/8K textures first so despill & gold-metal face classification run cleanly on 2K textures
    resized_imgs = downscale_oversized_images(int(spec.get("export_texture_max_px", 2048)))
    stylize_report = apply_material_stylization(
        module_objects,
        base_meshes,
        armature,
        names,
        spec,
        workdir,
        body_bvh=src_weight_cache.get("full_bvh"),
    )
    face_tex_report = apply_custom_face_textures(base_meshes, spec, armature=armature, names=names)
    # When real VRoid Face is visible (hide_head=False), preserve VRoid's native MToon1 Face/Body alpha & eye shaders!
    norm_targets = (
        [o for objs in module_objects.values() for o in objs]
        if not hide_head
        else [*base_objects, *[o for objs in module_objects.values() for o in objs]]
    )
    material_count = normalize_materials(norm_targets)
    grade_report = grade_material_images([o for objs in module_objects.values() for o in objs], spec.get("material_grade", {}))
    expr_report = apply_vrm_expressions_and_lookat(armature, base_meshes, spec)
    if long_skirt_v5:
        author_long_skirt_physics(armature, names, margin=skirt_margin)
        for entry in spring_reports:
            if entry["name"].startswith("SEC_Skirt_"):
                entry["collider_groups"] = [skirt_physics.COLLIDER_GROUP]

    try:
        armature.data.vrm_addon_extension.vrm1.meta.vrm_name = spec.get("title", spec["slug"])
    except Exception:
        pass

    bpy.ops.file.pack_all()
    blend_path = workdir / f"{spec['slug']}_rigged.blend"
    vrm_path = workdir / f"{spec['slug']}.vrm"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = armature
    armature.select_set(True)
    # Export to an isolated file so a failed optional pass cannot publish a partial result.
    with NamedTemporaryFile(dir=workdir, prefix=".stage2-export-", suffix=".vrm", delete=False) as stream:
        staged_vrm = Path(stream.name)
    export_result = {"CANCELLED"}
    exported = False
    skel_norm_report = {"normalized": False}
    overlap = {"rest_overlap": None, "min_clearance_m": None, "overlaps": []}
    active_skirt_profile = "legacy" if skirt_chains else "disabled"
    if long_skirt_v5:
        active_skirt_profile = skirt_physics.PROFILE
    skirt_physics_report = {"profile": active_skirt_profile, "passed": False}
    lookdev_report = {"cel_shader": {"status": "disabled" if cel_options is None else "pending"},
                      "clean_underskirt_legs": {"status": "disabled" if leg_options is None else "pending"}}
    vrm_sha256 = None
    export_error = None
    try:
        export_result = bpy.ops.export_scene.vrm(filepath=str(staged_vrm), armature_object_name=armature.name, ignore_warning=True)
        exported = "FINISHED" in export_result
        if exported:
            glb = read_glb(staged_vrm)
            skel_norm_report = normalize_vrm1_skeleton_identity(glb)
            if not skel_norm_report["normalized"]:
                raise ValueError(f"VRM skeleton normalization failed: {skel_norm_report}")
            overlap = spring_overlap_report(glb.document)
            if long_skirt_v5:
                skirt_physics_report = skirt_physics.inspect_long_skirt(glb.document, margin=skirt_margin)
            else:
                skirt_physics_report["passed"] = overlap["rest_overlap"] <= 1e-6
            if overlap["rest_overlap"] > 1e-6 or not skirt_physics_report["passed"]:
                raise ValueError("serialized spring clearance or long-skirt profile failed validation")
            glb = apply_export_lookdev(glb, staged_vrm, cel_options, leg_options, lookdev_report)
            write_glb(staged_vrm, glb)
            with staged_vrm.open("rb") as stream:
                candidate_hash = file_digest(stream, "sha256").hexdigest()
            staged_vrm.replace(vrm_path)
            vrm_sha256 = candidate_hash
    except (OSError, ValueError, KeyError, ImportError, np.linalg.LinAlgError) as exc:
        export_error = str(exc)
    finally:
        staged_vrm.unlink(missing_ok=True)
    log(f"VRM1_SKELETON_NORMALIZE: {skel_norm_report}")
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "passed": vrm_sha256 is not None,
        "floor_not_visual_approval": True,
        "duration_seconds": elapsed,
        "base_vrm": str(base_vrm),
        "blend": str(blend_path),
        "vrm": str(vrm_path),
        "humanoid_bones": len(names),
        "modules": module_reports,
        "secondary_chains": [c["label"] for c in chains],
        "secondary_weighted_vertices": secondary_vertices,
        "springbones": spring_reports,
        "adaptive_colliders": adaptive_collider_reports,
        "colliders": len(sb.colliders),
        "springs": len(sb.springs),
        "materials_normalized": material_count,
        "material_stylization": stylize_report,
        "images_downscaled": resized_imgs,
        "material_grade": grade_report,
        "vrm_expressions": expr_report,
        "rest_overlap": overlap,
        "skeleton_normalization": skel_norm_report,
        "export_result": str(export_result),
    }
    report["skirt_physics"] = skirt_physics_report
    report["lookdev"] = lookdev_report
    report["vrm_sha256"] = vrm_sha256
    if export_error is not None:
        report["export_validation_error"] = export_error
    (workdir / "stage2_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n",
        encoding="utf-8",
    )
    log(f"STAGE2_DONE in {elapsed}s passed={report['passed']} springs={report['springs']} colliders={report['colliders']} resized_imgs={resized_imgs}")
    if not report["passed"]:
        detail = export_error or {"overlap": overlap, "skirt_physics": skirt_physics_report}
        raise RuntimeError(f"Stage 2 fit/rig/export failed structural checks: {detail}")


if __name__ == "__main__":
    main()
