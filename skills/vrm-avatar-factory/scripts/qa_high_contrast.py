"""High-Contrast Semantic Flat-Color & Red/Blue Clipping Diff QA Diagnostics.

Generates two unmistakable, lighting-free diagnostic contact sheets + quantitative JSON
for any VRM 1.0 avatar (standalone or invoked from stage3_qa.py):

  1. qa_semantic_flatcolor.png  ("智能 UV 纯色分区图" mode)
     Pure flat unlit RGB by anatomical/clothing/hair region across 6 critical poses
     (Stand 72° Front/Side-L/Side-R/Back, Twist+Wave, High Knee 75°).

  2. qa_clipping_diff_map.png   ("捏人红蓝差分图" mode)
     Signed clearance heatmap in deformed poses:
       RED    (< 0 mm)      = Clipping / Penetration (穿模)
       YELLOW (0..8 mm)     = Grazing Danger Zone (贴边高危)
       GRAY   (8..45 mm)    = Ideal Snug Fit (自然贴合)
       BLUE   (> 45..110mm) = Excessive Gap / Floating (悬浮过大)

  3. qa_high_contrast_report.json
     Per-pose numeric breakdown of clipping by body part (arms/torso/skirt/face),
     grazing ratio, floating ratio, and arm-skewering alarm.

Standalone usage:
  blender --background --factory-startup --python qa_high_contrast.py -- \
      --vrm model.vrm --outdir qa_hc_dir [--env-python python.exe]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import stage3_qa as s3


# ---------------------------------------------------------------------------
# High-Contrast Semantic Palette (sRGB 0..1)
# ---------------------------------------------------------------------------
PALETTE_SEMANTIC = {
    "base_skin":      (1.00, 0.00, 0.78),  # Hot Magenta (#FF00C8) - skin poke radar
    "hair_back":      (0.00, 0.90, 1.00),  # Electric Cyan (#00E6FF) - back/main hair
    "hair_front":     (1.00, 0.90, 0.00),  # Bright Yellow (#FFE600) - bangs/sideburns
    "outfit_arms":    (0.12, 0.47, 1.00),  # Electric Blue (#1E78FF) - sleeves/arms
    "outfit_torso":   (0.48, 0.17, 1.00),  # Deep Violet (#7B2CFF) - bodice/corset
    "outfit_skirt":   (1.00, 0.43, 0.00),  # Vivid Orange (#FF6E00) - skirt/lower/boots
    "outfit_pendant": (0.20, 1.00, 0.25),  # Neon Lime (#33FF40) - independent physics pendants/tassels
    "outfit_head":    (0.95, 0.95, 0.95),  # Pure White (#F2F2F2) - head accessories
}

DIFF_BODY_BASE = (0.20, 0.21, 0.25)       # Neutral dark slate for reference body/outfit
DIFF_BG_COLOR  = (0.09, 0.10, 0.13, 1.0)  # Dark studio backdrop for max contrast


def _srgb_to_linear_scalar(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _srgb_rgb_to_linear(rgb: tuple[float, float, float]) -> tuple[float, float, float, float]:
    return (
        _srgb_to_linear_scalar(max(0.0, min(1.0, rgb[0]))),
        _srgb_to_linear_scalar(max(0.0, min(1.0, rgb[1]))),
        _srgb_to_linear_scalar(max(0.0, min(1.0, rgb[2]))),
        1.0,
    )


def _classify_bone_region(bone_name: str) -> str:
    n = bone_name.lower()
    if any(k in n for k in ("sideburn", "bang", "front_hair", "fronthair", "fringe", "ahoge")):
        return "hair_front"
    if any(k in n for k in ("bobhair", "backhair", "back_hair", "hair", "ponytail", "twintail")):
        return "hair_back"
    if any(k in n for k in (
        "shoulder", "upperarm", "upper_arm", "lowerarm", "lower_arm",
        "forearm", "hand", "wrist", "thumb", "index", "middle", "ring", "little",
        "arm_l", "arm_r", "sleeve",
    )):
        return "outfit_arms"
    if any(k in n for k in ("pendant", "tassel", "lanyard", "charm", "backbow", "frontbow")):
        return "outfit_pendant"
    if any(k in n for k in (
        "skirt", "upperleg", "upper_leg", "lowerleg", "lower_leg",
        "thigh", "shin", "calf", "foot", "toe", "leg", "hips", "pelvis", "butt",
    )):
        return "outfit_skirt"
    if any(k in n for k in ("head", "eye", "jaw", "ear")):
        return "outfit_head"
    if any(k in n for k in ("spine", "chest", "neck", "bust", "collar", "ribbon")):
        return "outfit_torso"
    return "outfit_torso"


def _dominant_vertex_group_name(obj, v_idx: int, vg_names: dict[int, str]) -> tuple[str, float]:
    best_name = ""
    best_w = -1.0
    for g in obj.data.vertices[v_idx].groups:
        if g.weight > best_w:
            best_w = g.weight
            best_name = vg_names.get(g.group, "")
    return best_name, best_w


def _classify_mesh_vertices_semantic(
    obj,
    armature,
    pb: dict,
    glb_mat_map: dict,
) -> list[str]:
    """Return a semantic region tag for every vertex in `obj`."""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    if s3.is_base_body_mesh(obj) or s3.is_face_mesh(obj):
        return ["base_skin"] * n_verts

    vg_names = {vg.index: vg.name for vg in obj.vertex_groups}
    head_pb = pb.get("head")
    neck_pb = pb.get("neck")
    head_pos = (armature.matrix_world @ head_pb.head) if head_pb is not None else Vector((0, 0, 1.45))
    neck_z = (armature.matrix_world @ neck_pb.head).z if neck_pb is not None else (head_pos.z - 0.08)

    # Determine forward axis sign from Face or Head-to-Nose (-Y is forward in Blender VRM import)
    is_hair = s3.is_hair_mesh(obj)
    world_mat = obj.matrix_world
    tags = []

    for i, v in enumerate(mesh.vertices):
        dom_name, _ = _dominant_vertex_group_name(obj, i, vg_names)
        if is_hair:
            # Check total front-hair weight (sideburn/bang) before falling back to back-hair
            front_w = 0.0
            back_w = 0.0
            for g in v.groups:
                gname = vg_names.get(g.group, "").lower()
                if any(k in gname for k in ("sideburn", "bang", "front_hair", "fronthair", "fringe", "ahoge")):
                    front_w += g.weight
                elif any(k in gname for k in ("bobhair", "backhair", "back_hair", "ponytail", "twintail")):
                    back_w += g.weight
            if front_w >= 0.20 and front_w >= back_w:
                tags.append("hair_front")
            elif back_w >= 0.20:
                tags.append("hair_back")
            else:
                # Head-weighted hair vertices: split bangs/front vs crown/back by ear plane
                wp = world_mat @ v.co
                if wp.y < head_pos.y - 0.015 and wp.z > neck_z - 0.06:
                    tags.append("hair_front")
                else:
                    tags.append("hair_back")
        else:
            reg = _classify_bone_region(dom_name)
            if reg in ("hair_front", "hair_back"):
                reg = "outfit_head"
            tags.append(reg)
    return tags


def _ensure_flat_emission_materials(objects, glb_mat_map: dict, attr_name: str = "QA_HC_Color"):
    """Replace each object's materials with flat unlit Emission materials reading `attr_name`.

    Hidden/alpha-masked materials keep transparent (0 alpha) so masked base-body regions
    never create false skin-poke artifacts. Returns a backup dict to restore later.
    """
    backup = {}

    def make_flat_mat(name: str, double_sided: bool, hidden: bool):
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        mat.use_backface_culling = not double_sided
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        if hidden:
            transp = nt.nodes.new("ShaderNodeBsdfTransparent")
            nt.links.new(transp.outputs["BSDF"], out.inputs["Surface"])
            try:
                mat.blend_method = "CLIP"
            except Exception:
                pass
            return mat
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = attr_name
        emis = nt.nodes.new("ShaderNodeEmission")
        emis.inputs["Strength"].default_value = 1.0
        nt.links.new(attr.outputs["Color"], emis.inputs["Color"])
        nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        return mat

    mat_flat_1s = make_flat_mat("QA_HC_Flat_1S", double_sided=False, hidden=False)
    mat_flat_2s = make_flat_mat("QA_HC_Flat_2S", double_sided=True, hidden=False)
    mat_hidden = make_flat_mat("QA_HC_Hidden", double_sided=True, hidden=True)

    for obj in objects:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        backup[obj.name] = [m for m in mesh.materials]
        if attr_name not in mesh.color_attributes:
            mesh.color_attributes.new(name=attr_name, type="FLOAT_COLOR", domain="POINT")
        if len(mesh.materials) == 0:
            mesh.materials.append(mat_flat_2s if s3.is_hair_mesh(obj) else mat_flat_1s)
        else:
            for idx, orig_mat in enumerate(list(mesh.materials)):
                if s3.is_hidden_material(orig_mat, glb_mat_map):
                    mesh.materials[idx] = mat_hidden
                elif s3.is_hair_mesh(obj) or s3.is_double_sided_material(orig_mat, glb_mat_map):
                    mesh.materials[idx] = mat_flat_2s
                else:
                    mesh.materials[idx] = mat_flat_1s
    return backup


def _restore_materials(objects, backup: dict):
    for obj in objects:
        if obj.type == "MESH" and obj.name in backup:
            mesh = obj.data
            mesh.materials.clear()
            for m in backup[obj.name]:
                mesh.materials.append(m)


def _write_vertex_colors_srgb(obj, colors_srgb: list[tuple[float, float, float]], attr_name: str = "QA_HC_Color"):
    mesh = obj.data
    ca = mesh.color_attributes.get(attr_name)
    if ca is None or ca.domain != "POINT":
        if ca is not None:
            mesh.color_attributes.remove(ca)
        ca = mesh.color_attributes.new(name=attr_name, type="FLOAT_COLOR", domain="POINT")
    arr = np.asarray(colors_srgb, dtype=np.float32)
    # Vectorized sRGB -> Linear conversion for exact unlit Standard-view output
    lin = np.where(arr <= 0.04045, arr / 12.92, np.power((arr + 0.055) / 1.055, 2.4))
    rgba = np.ones((len(colors_srgb), 4), dtype=np.float32)
    rgba[:, :3] = np.clip(lin, 0.0, 1.0)
    ca.data.foreach_set("color", rgba.ravel())
    mesh.update()


def _configure_flat_render(scene):
    """Save current render settings and switch to fast unlit EEVEE with exact sRGB passthrough."""
    prev = {
        "engine": scene.render.engine,
        "exposure": scene.view_settings.exposure,
        "view_transform": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
        "world_color": None,
        "world_strength": None,
        "samples": getattr(scene.eevee, "taa_render_samples", 16),
    }
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except Exception:
        scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    try:
        scene.eevee.taa_render_samples = 4
    except Exception:
        pass
    if scene.world and scene.world.use_nodes and "Background" in scene.world.node_tree.nodes:
        bg = scene.world.node_tree.nodes["Background"]
        prev["world_color"] = tuple(bg.inputs[0].default_value)
        prev["world_strength"] = float(bg.inputs[1].default_value)
        bg.inputs[0].default_value = _srgb_rgb_to_linear(DIFF_BG_COLOR[:3])
        bg.inputs[1].default_value = 1.0
    return prev


def _restore_render(scene, prev: dict):
    scene.render.engine = prev["engine"]
    scene.view_settings.view_transform = prev["view_transform"]
    scene.view_settings.look = prev["look"]
    scene.view_settings.exposure = prev["exposure"]
    try:
        scene.eevee.taa_render_samples = prev["samples"]
    except Exception:
        pass
    if prev["world_color"] is not None and scene.world and scene.world.use_nodes and "Background" in scene.world.node_tree.nodes:
        bg = scene.world.node_tree.nodes["Background"]
        bg.inputs[0].default_value = prev["world_color"]
        bg.inputs[1].default_value = prev["world_strength"]


def _render_flat_tile(scene, camera, target: Vector, direction, scale: float, out_path: Path):
    direction = Vector(direction).normalized()
    camera.data.ortho_scale = float(scale)
    camera.location = target + direction * max(scale * 6.0, 4.0)
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------------------
# Poses (including strict 72° Natural Standing + Twist/Wave + High Knee)
# ---------------------------------------------------------------------------
def _apply_stand_72_pose(armature, pb: dict, settle_frames: int = 24):
    s3.reset_pose(armature)
    sgn = s3.arm_lower_sign(armature, pb)
    s3.rotate_world(armature, pb.get("lua"), "Y", 72.0 * sgn)
    s3.rotate_world(armature, pb.get("rua"), "Y", -72.0 * sgn)
    if pb.get("lla") is not None:
        s3.rotate_world(armature, pb.get("lla"), "Z", -8.0 * sgn)
    if pb.get("rla") is not None:
        s3.rotate_world(armature, pb.get("rla"), "Z", 8.0 * sgn)
    bpy.context.view_layer.update()
    if settle_frames > 0:
        sb = armature.data.vrm_addon_extension.spring_bone1
        if not sb.enable_animation:
            sb.enable_animation = True
        try:
            bpy.ops.vrm.reset_spring_bone1_animation_state(armature_object_name=armature.name)
        except Exception:
            pass
        s3.simulate_spring(armature, settle_frames)


def _apply_twist_wave_pose(armature, pb: dict, settle_frames: int = 18):
    s3.apply_dynamic_twist_raised_pose(armature, pb, settle_frames=settle_frames)


def _apply_high_knee_75_pose(armature, pb: dict, settle_frames: int = 14):
    s3.reset_pose(armature)
    sgn = s3.arm_lower_sign(armature, pb)
    s3.rotate_world(armature, pb.get("lua"), "Y", 62.0 * sgn)
    s3.rotate_world(armature, pb.get("rua"), "Y", -62.0 * sgn)
    s3.rotate_world(armature, pb.get("lul"), "X", -75.0)
    s3.rotate_world(armature, pb.get("lll"), "X", 75.0)
    bpy.context.view_layer.update()
    if settle_frames > 0:
        sb = armature.data.vrm_addon_extension.spring_bone1
        if not sb.enable_animation:
            sb.enable_animation = True
        try:
            bpy.ops.vrm.reset_spring_bone1_animation_state(armature_object_name=armature.name)
        except Exception:
            pass
        s3.simulate_spring(armature, settle_frames)


# ---------------------------------------------------------------------------
# Exact Deformed BVH & Red/Blue Signed-Clearance Engine
# ---------------------------------------------------------------------------
def _build_region_bvhs_evaluated(
    objects,
    semantic_tags: dict[str, list[str]],
    glb_mat_map: dict,
) -> dict[str, BVHTree]:
    """Build world-space evaluated BVHTrees per non-hair collision region in the current pose."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    buckets: dict[str, tuple[list[Vector], list[tuple[int, int, int]]]] = {
        "arms": ([], []),
        "torso": ([], []),
        "skirt": ([], []),
        "face": ([], []),
        "base_body": ([], []),
        "all_body_outfit": ([], []),
    }

    def add_tri(bucket_key: str, p0: Vector, p1: Vector, p2: Vector):
        verts, tris = buckets[bucket_key]
        base = len(verts)
        verts.extend((p0, p1, p2))
        tris.append((base, base + 1, base + 2))

    # Measure skull Z floor dynamically from evaluated Face mesh (works at ANY height: 0.9m Chibi to 1.9m tall!)
    skull_z_floor = None
    for obj in objects:
        if obj.type == "MESH" and s3.is_face_mesh(obj):
            eval_f = obj.evaluated_get(depsgraph)
            fm = eval_f.to_mesh()
            try:
                if len(fm.vertices) > 0:
                    wmf = eval_f.matrix_world
                    fzs = [(wmf @ v.co).z for v in fm.vertices]
                    skull_z_floor = min(fzs) - 0.04
            finally:
                eval_f.to_mesh_clear()
            break
    if skull_z_floor is None:
        all_zs = [
            (o.matrix_world @ Vector(c)).z
            for o in objects if o.type == "MESH"
            for c in o.bound_box
        ]
        skull_z_floor = (min(all_zs) + 0.78 * (max(all_zs) - min(all_zs))) if all_zs else 1.00

    for obj in objects:
        if obj.type != "MESH" or s3.is_hair_mesh(obj):
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        try:
            eval_mesh.calc_loop_triangles()
            wm = eval_obj.matrix_world
            tags = semantic_tags.get(obj.name, [])
            is_face = s3.is_face_mesh(obj)
            is_base = s3.is_base_body_mesh(obj)
            hidden_slots = {
                idx for idx, m in enumerate(obj.data.materials)
                if s3.is_hidden_material(m, glb_mat_map)
            }
            wverts = [wm @ v.co for v in eval_mesh.vertices]
            for tri in eval_mesh.loop_triangles:
                i0, i1, i2 = tri.vertices
                p0, p1, p2 = wverts[i0], wverts[i1], wverts[i2]
                if is_face:
                    add_tri("face", p0, p1, p2)
                    continue
                if is_base:
                    # Include full head skull in "face" (head-shell) even if scalp material is hidden
                    # so back-of-head hair measures true clearance to the skull at any height (Chibi or tall)!
                    if (p0.z + p1.z + p2.z) / 3.0 >= skull_z_floor:
                        add_tri("face", p0, p1, p2)
                    if tri.material_index in hidden_slots:
                        continue
                    add_tri("base_body", p0, p1, p2)
                    add_tri("all_body_outfit", p0, p1, p2)
                    continue
                if tri.material_index in hidden_slots:
                    continue
                # Outer garment: route by dominant tag of triangle's 3 vertices
                t0 = tags[i0] if i0 < len(tags) else "outfit_torso"
                t1 = tags[i1] if i1 < len(tags) else "outfit_torso"
                t2 = tags[i2] if i2 < len(tags) else "outfit_torso"
                if "outfit_arms" in (t0, t1, t2):
                    add_tri("arms", p0, p1, p2)
                elif "outfit_skirt" in (t0, t1, t2):
                    add_tri("skirt", p0, p1, p2)
                else:
                    add_tri("torso", p0, p1, p2)
                add_tri("all_body_outfit", p0, p1, p2)
        finally:
            eval_obj.to_mesh_clear()

    trees = {}
    for k, (verts, tris) in buckets.items():
        if tris:
            trees[k] = BVHTree.FromPolygons(verts, tris)
    return trees


_RAY_DIRS = (
    Vector((1.0, 0.0, 0.0)),
    Vector((-1.0, 0.0, 0.0)),
    Vector((0.0, 1.0, 0.0)),
    Vector((0.0, -1.0, 0.0)),
    Vector((0.0, 0.0, 1.0)),
    Vector((0.0, 0.0, -1.0)),
)


def _signed_distance_to_bvh(point: Vector, bvh: BVHTree, max_check_dist: float = 0.055) -> float:
    """Compute signed distance (meters): < 0 means inside/penetrating, > 0 means outside/clear."""
    loc, normal, _idx, dist = bvh.find_nearest(point)
    if loc is None:
        return 1.0
    delta = point - loc
    dot_n = delta.dot(normal) if normal.length_squared > 1e-12 else 1.0
    if dist > max_check_dist:
        # Far from shell: check 4 horizontal rays for deep enclosure inside torso/skirt
        enclosed_votes = 0
        for d in _RAY_DIRS[:4]:
            hit_loc, hit_norm, _, _ = bvh.ray_cast(point, d)
            if hit_loc is not None and hit_norm.dot(d) > 0.0:
                enclosed_votes += 1
        return -dist if enclosed_votes >= 3 else dist

    # Near shell: combine normal dot + raycast backface vote so thin sleeves/bodices are accurate
    if dot_n < 0.0:
        return -dist
    # Even if nearest triangle normal faces outward (e.g. inside a 2-sided sleeve edge),
    # check if 4+ of 6 cardinal rays hit interior backfaces first
    inside_votes = 0
    for d in _RAY_DIRS:
        hit_loc, hit_norm, _, hit_dist = bvh.ray_cast(point + d * 1e-4, d, 0.25)
        if hit_loc is not None and hit_norm.dot(d) > 0.0:
            inside_votes += 1
    if inside_votes >= 4:
        return -dist
    return dist


def _clearance_to_red_blue_srgb(sd_m: float, float_start_m: float = 0.045, float_full_m: float = 0.110) -> tuple[float, float, float]:
    """Map signed clearance (meters) to Sculpt-style Red/Blue Diff sRGB color."""
    if sd_m < 0.0:
        # Clipping / Penetration: bright red -> deep crimson
        t = min(1.0, abs(sd_m) / 0.025)
        return (1.0, 0.18 * (1.0 - t), 0.10 * (1.0 - t))
    if sd_m < 0.008:
        # Grazing danger zone (0..8 mm): Orange-Yellow
        t = sd_m / 0.008
        return (1.0, 0.55 + 0.40 * t, 0.05)
    if sd_m <= float_start_m:
        # Ideal snug zone (8..45 mm): clean light neutral gray/white
        return (0.84, 0.85, 0.88)
    # Floating / excessive gap (> 45 mm): soft sky blue -> deep cobalt blue
    t = min(1.0, (sd_m - float_start_m) / max(float_full_m - float_start_m, 1e-4))
    return (0.72 * (1.0 - t) + 0.04 * t, 0.82 * (1.0 - t) + 0.34 * t, 0.95 + 0.05 * t)


def _paint_clipping_diff_current_pose(
    objects,
    armature,
    pb: dict,
    semantic_tags: dict[str, list[str]],
    glb_mat_map: dict,
    attr_name: str = "QA_HC_Color",
) -> dict:
    """Compute exact Red/Blue signed clearance for the current deformed pose and paint vertex colors."""
    bvhs = _build_region_bvhs_evaluated(objects, semantic_tags, glb_mat_map)
    depsgraph = bpy.context.evaluated_depsgraph_get()

    head_pb = pb.get("head")
    neck_pb = pb.get("neck")
    neck_z = (armature.matrix_world @ neck_pb.head).z if neck_pb is not None else 1.38
    chin_z = neck_z + 0.02

    metrics = {
        "hair_total_verts": 0,
        "hair_below_chin_verts": 0,
        "hair_clip_verts": 0,
        "hair_clip_pct": 0.0,
        "hair_max_penetration_mm": 0.0,
        "clip_arms_verts": 0,
        "clip_torso_verts": 0,
        "clip_skirt_verts": 0,
        "clip_face_verts": 0,
        "hair_grazing_verts": 0,
        "hair_grazing_pct": 0.0,
        "hair_floating_verts": 0,
        "hair_floating_pct": 0.0,
        "arm_skewer_alert": False,
    }

    body_bvh = bvhs.get("all_body_outfit")
    arms_bvh = bvhs.get("arms")
    torso_bvh = bvhs.get("torso")
    skirt_bvh = bvhs.get("skirt")
    face_bvh = bvhs.get("face")

    for obj in objects:
        if obj.type != "MESH":
            continue
        n_verts = len(obj.data.vertices)
        if not s3.is_hair_mesh(obj):
            # Body/outfit rendered in dark neutral slate so red/blue hair pops unmistakably
            _write_vertex_colors_srgb(obj, [DIFF_BODY_BASE] * n_verts, attr_name)
            continue

        eval_obj = obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        try:
            wm = eval_obj.matrix_world
            colors = []
            max_pen = 0.0
            for v in eval_mesh.vertices:
                wp = wm @ v.co
                metrics["hair_total_verts"] += 1
                if wp.z > chin_z:
                    # Head/scalp/bangs zone: measure against full head+face shell
                    if face_bvh is not None:
                        sd = _signed_distance_to_bvh(wp, face_bvh, max_check_dist=0.04)
                        if sd < 0.0:
                            metrics["clip_face_verts"] += 1
                            metrics["hair_clip_verts"] += 1
                            max_pen = max(max_pen, -sd)
                        elif sd < 0.008:
                            metrics["hair_grazing_verts"] += 1
                        elif sd > 0.065:
                            metrics["hair_floating_verts"] += 1
                        colors.append(_clearance_to_red_blue_srgb(sd, float_start_m=0.065, float_full_m=0.130))
                    else:
                        colors.append((0.84, 0.85, 0.88))
                    continue

                metrics["hair_below_chin_verts"] += 1
                # Measure separately against arms, torso, skirt so we get exact per-part clipping attribution!
                part_sds = []
                if arms_bvh is not None:
                    part_sds.append(("arms", _signed_distance_to_bvh(wp, arms_bvh)))
                if torso_bvh is not None:
                    part_sds.append(("torso", _signed_distance_to_bvh(wp, torso_bvh)))
                if skirt_bvh is not None:
                    part_sds.append(("skirt", _signed_distance_to_bvh(wp, skirt_bvh)))
                if not part_sds and body_bvh is not None:
                    part_sds.append(("torso", _signed_distance_to_bvh(wp, body_bvh)))

                if not part_sds:
                    colors.append((0.84, 0.85, 0.88))
                    continue

                part_name, sd = min(part_sds, key=lambda item: item[1])
                if sd < 0.0:
                    metrics["hair_clip_verts"] += 1
                    max_pen = max(max_pen, -sd)
                    if part_name == "arms":
                        metrics["clip_arms_verts"] += 1
                    elif part_name == "torso":
                        metrics["clip_torso_verts"] += 1
                    elif part_name == "skirt":
                        metrics["clip_skirt_verts"] += 1
                elif sd < 0.008:
                    metrics["hair_grazing_verts"] += 1
                elif sd > 0.085:
                    metrics["hair_floating_verts"] += 1

                colors.append(_clearance_to_red_blue_srgb(sd, float_start_m=0.065, float_full_m=0.145))

            metrics["hair_max_penetration_mm"] = round(max_pen * 1000.0, 2)
            _write_vertex_colors_srgb(obj, colors, attr_name)
        finally:
            eval_obj.to_mesh_clear()

    denom = max(metrics["hair_below_chin_verts"], 1)
    metrics["hair_clip_pct"] = round(100.0 * metrics["hair_clip_verts"] / max(metrics["hair_total_verts"], 1), 2)
    metrics["hair_grazing_pct"] = round(100.0 * metrics["hair_grazing_verts"] / denom, 2)
    metrics["hair_floating_pct"] = round(100.0 * metrics["hair_floating_verts"] / denom, 2)
    metrics["arm_skewer_alert"] = bool(metrics["clip_arms_verts"] >= 40)
    return metrics


def _stitch_with_legend(
    out_path: Path,
    tiles: list[Path],
    labels: list[str],
    columns: int,
    title: str,
    legend_items: list[tuple[str, tuple[int, int, int]]],
    env_python: Path | None,
):
    """Stitch tiles into a crisp contact sheet with a top legend bar using Pillow."""
    py_exe = str(env_python) if (env_python and Path(env_python).exists()) else sys.executable
    payload = {
        "output": str(out_path),
        "tiles": [str(p) for p in tiles],
        "labels": labels,
        "columns": columns,
        "title": title,
        "legend": [[txt, list(rgb)] for txt, rgb in legend_items],
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    helper = r'''
import json, math, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

m = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
imgs = [Image.open(p).convert("RGB") for p in m["tiles"]]
w, h = imgs[0].size
cols = int(m["columns"])
rows = math.ceil(len(imgs) / cols)
header_h = 84
label_h = 30
canvas = Image.new("RGB", (w * cols, header_h + (h + label_h) * rows), (18, 20, 26))
draw = ImageDraw.Draw(canvas)

def load_font(sz):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, sz)
        except Exception:
            pass
    return ImageFont.load_default()

font_title = load_font(22)
font_leg = load_font(16)
font_lbl = load_font(18)

draw.text((16, 10), m["title"], fill=(240, 244, 250), font=font_title)

x = 16
y = 46
for txt, rgb in m["legend"]:
    draw.rectangle([x, y, x + 22, y + 22], fill=tuple(rgb), outline=(220, 224, 230), width=1)
    draw.text((x + 28, y + 1), txt, fill=(225, 230, 238), font=font_leg)
    x += 34 + max(len(txt) * 10, 90)

for idx, (im, lbl) in enumerate(zip(imgs, m["labels"])):
    r, c = divmod(idx, cols)
    ox = c * w
    oy = header_h + r * (h + label_h)
    canvas.paste(im, (ox, oy))
    draw.rectangle([ox, oy + h, ox + w, oy + h + label_h], fill=(28, 31, 39))
    draw.text((ox + 12, oy + h + 5), lbl, fill=(235, 238, 245), font=font_lbl)

canvas.save(m["output"])
'''
    candidates = []
    if env_python and Path(env_python).is_file():
        candidates.append(str(env_python))
    candidates.extend([
        str(TOOLS_DIR.parent / ".venv" / "Scripts" / "python.exe"),
        r"D:\Environments\AI\mediapipe-venv\Scripts\python.exe",
        r"D:\Environments\AI\kimodo-venv\Scripts\python.exe",
        r"D:\Environments\AI\ocr-rapid\Scripts\python.exe",
        r"D:\Environments\Python\bin\python.exe",
        sys.executable,
        "python",
    ])
    last_err = ""
    for py_exe in candidates:
        if py_exe != "python" and not Path(py_exe).is_file():
            continue
        try:
            res = subprocess.run([py_exe, "-c", helper, str(manifest_path)], capture_output=True, text=True)
            if res.returncode == 0:
                return
            last_err = f"{py_exe}: {res.stderr.strip()}"
        except OSError as exc:
            last_err = f"{py_exe}: {exc}"
    raise RuntimeError(f"Legend stitch failed across all Python candidates. Last error: {last_err}")


def run_high_contrast_qa(
    scene,
    camera,
    center: Vector,
    height: float,
    armature,
    objects,
    pb: dict,
    glb_mat_map: dict,
    outdir: Path,
    env_python: Path | None = None,
) -> dict:
    """Run BOTH High-Contrast Semantic Flat-Color & Red/Blue Clipping Diff diagnostics."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tiles_dir = outdir / "_hc_tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    # Pre-compute semantic tags in T-pose (rest pose)
    s3.reset_pose(armature)
    semantic_tags = {
        obj.name: _classify_mesh_vertices_semantic(obj, armature, pb, glb_mat_map)
        for obj in objects if obj.type == "MESH"
    }

    mat_backup = _ensure_flat_emission_materials(objects, glb_mat_map)
    render_backup = _configure_flat_render(scene)
    report: dict = {"poses": {}, "alerts": []}

    try:
        # =====================================================================
        # BOARD 1: High-Contrast Semantic Flat-Color Map ("智能 UV 纯色分区图")
        # =====================================================================
        for obj in objects:
            if obj.type != "MESH":
                continue
            tags = semantic_tags[obj.name]
            cols = [PALETTE_SEMANTIC.get(t, PALETTE_SEMANTIC["outfit_torso"]) for t in tags]
            _write_vertex_colors_srgb(obj, cols)

        sem_tiles, sem_labels = [], []

        # Poses 1-4: Stand 72° Front / Side-L / Side-R / Back
        _apply_stand_72_pose(armature, pb, settle_frames=24)
        lo, hi = s3.evaluated_mesh_bounds(objects)
        c72, h72 = (lo + hi) * 0.5, max(hi.z - lo.z, height, 0.1)
        for fname, lbl, direction in (
            ("sem_stand_front.png", "Stand 72° Front", (0, -1, 0)),
            ("sem_stand_sidel.png", "Stand 72° Side-L (Arm/Hair Check)", (-1, 0, 0)),
            ("sem_stand_sider.png", "Stand 72° Side-R (Arm/Hair Check)", (1, 0, 0)),
            ("sem_stand_back.png",  "Stand 72° Back",  (0, 1, 0)),
        ):
            p = tiles_dir / fname
            _render_flat_tile(scene, camera, c72, direction, h72 * 1.14, p)
            sem_tiles.append(p)
            sem_labels.append(lbl)

        # Pose 5: Twist + Wave
        _apply_twist_wave_pose(armature, pb, settle_frames=18)
        lo, hi = s3.evaluated_mesh_bounds(objects)
        ctw, htw = (lo + hi) * 0.5, max(hi.z - lo.z, height, 0.1)
        p = tiles_dir / "sem_twist_wave.png"
        _render_flat_tile(scene, camera, ctw, (0.28, -1, 0.06), htw * 1.16, p)
        sem_tiles.append(p)
        sem_labels.append("Dynamic Twist + Wave")

        # Pose 6: High Knee 75°
        _apply_high_knee_75_pose(armature, pb, settle_frames=14)
        lo, hi = s3.evaluated_mesh_bounds(objects)
        chk, hhk = (lo + hi) * 0.5, max(hi.z - lo.z, height, 0.1)
        p = tiles_dir / "sem_high_knee.png"
        _render_flat_tile(scene, camera, chk, (0.35, -1, 0.05), hhk * 1.16, p)
        sem_tiles.append(p)
        sem_labels.append("High Knee 75° (Skin Poke Check)")

        sem_sheet = outdir / "qa_semantic_flatcolor.png"
        _stitch_with_legend(
            sem_sheet,
            sem_tiles,
            sem_labels,
            columns=3,
            title="QA SEMANTIC FLAT-COLOR MAP (Unlit High-Contrast Region Check)",
            legend_items=[
                ("Base Skin (Poke Radar)", (255, 0, 200)),
                ("Back Hair", (0, 230, 255)),
                ("Front Bangs/Sideburn", (255, 230, 0)),
                ("Arms/Sleeves", (30, 120, 255)),
                ("Torso/Bodice", (123, 44, 255)),
                ("Skirt/Lower", (255, 110, 0)),
                ("Pendants/Tassels", (51, 255, 64)),
            ],
            env_python=env_python,
        )

        # =====================================================================
        # BOARD 2: Red/Blue Clipping & Clearance Diff Map ("捏人红蓝差分图")
        # =====================================================================
        diff_tiles, diff_labels = [], []

        # 1. T-Pose Rest
        s3.reset_pose(armature)
        m_tpose = _paint_clipping_diff_current_pose(objects, armature, pb, semantic_tags, glb_mat_map)
        report["poses"]["tpose"] = m_tpose
        p = tiles_dir / "diff_tpose_front.png"
        _render_flat_tile(scene, camera, center, (0, -1, 0), height * 1.14, p)
        diff_tiles.append(p)
        diff_labels.append(
            f"T-Pose Rest | Clip:{m_tpose['hair_clip_verts']} (Arm:{m_tpose['clip_arms_verts']} Torso:{m_tpose['clip_torso_verts']} Skirt:{m_tpose['clip_skirt_verts']})"
        )

        # 2-5. Stand 72° Front / Side-L / Side-R / Back
        _apply_stand_72_pose(armature, pb, settle_frames=24)
        lo, hi = s3.evaluated_mesh_bounds(objects)
        c72, h72 = (lo + hi) * 0.5, max(hi.z - lo.z, height, 0.1)
        m_stand = _paint_clipping_diff_current_pose(objects, armature, pb, semantic_tags, glb_mat_map)
        report["poses"]["stand_72"] = m_stand
        for fname, lbl, direction in (
            ("diff_stand_front.png", f"Stand 72° Front | Clip:{m_stand['hair_clip_verts']} Max:{m_stand['hair_max_penetration_mm']}mm", (0, -1, 0)),
            ("diff_stand_sidel.png", f"Stand 72° Side-L | ArmClip:{m_stand['clip_arms_verts']} Torso:{m_stand['clip_torso_verts']}", (-1, 0, 0)),
            ("diff_stand_sider.png", f"Stand 72° Side-R | Skirt:{m_stand['clip_skirt_verts']} Float:{m_stand['hair_floating_pct']}%", (1, 0, 0)),
            ("diff_stand_back.png",  f"Stand 72° Back  | Graz:{m_stand['hair_grazing_pct']}%", (0, 1, 0)),
        ):
            p = tiles_dir / fname
            _render_flat_tile(scene, camera, c72, direction, h72 * 1.14, p)
            diff_tiles.append(p)
            diff_labels.append(lbl)

        # 6. Dynamic Twist + Wave
        _apply_twist_wave_pose(armature, pb, settle_frames=18)
        lo, hi = s3.evaluated_mesh_bounds(objects)
        ctw, htw = (lo + hi) * 0.5, max(hi.z - lo.z, height, 0.1)
        m_twist = _paint_clipping_diff_current_pose(objects, armature, pb, semantic_tags, glb_mat_map)
        report["poses"]["twist_wave"] = m_twist
        p = tiles_dir / "diff_twist_wave.png"
        _render_flat_tile(scene, camera, ctw, (0.28, -1, 0.06), htw * 1.16, p)
        diff_tiles.append(p)
        diff_labels.append(
            f"Twist+Wave | Clip:{m_twist['hair_clip_verts']} (Arm:{m_twist['clip_arms_verts']} Torso:{m_twist['clip_torso_verts']} Max:{m_twist['hair_max_penetration_mm']}mm)"
        )

        diff_sheet = outdir / "qa_clipping_diff_map.png"
        _stitch_with_legend(
            diff_sheet,
            diff_tiles,
            diff_labels,
            columns=3,
            title="QA RED/BLUE CLIPPING & CLEARANCE DIFF MAP (Signed Distance Heatmap)",
            legend_items=[
                ("RED: Clipping (<0mm)", (255, 25, 15)),
                ("YELLOW: Danger (0-8mm)", (255, 200, 15)),
                ("GRAY: Ideal Fit (8-65mm)", (214, 217, 224)),
                ("BLUE: Floating (>65mm)", (30, 110, 255)),
                ("SLATE: Body/Outfit Ref", (51, 54, 64)),
            ],
            env_python=env_python,
        )

        # =====================================================================
        # BOARD 3: Face Orientation Audit (BLUE=Front | RED=Back | GREEN=Hole)
        # =====================================================================
        s3.reset_pose(armature)
        def _make_fo_mat(name: str, hidden: bool = False):
            mat = bpy.data.materials.new(name=name)
            mat.use_nodes = True
            mat.use_backface_culling = False
            nt = mat.node_tree
            nt.nodes.clear()
            out_n = nt.nodes.new("ShaderNodeOutputMaterial")
            if hidden:
                tr = nt.nodes.new("ShaderNodeBsdfTransparent")
                nt.links.new(tr.outputs["BSDF"], out_n.inputs["Surface"])
                try:
                    mat.blend_method = "CLIP"
                except Exception:
                    pass
                return mat
            geom = nt.nodes.new("ShaderNodeNewGeometry")
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.inputs["A"].default_value = (0.012, 0.20, 1.0, 1.0)   # Front = Vivid Blue
            mix.inputs["B"].default_value = (1.0, 0.010, 0.010, 1.0)  # Back  = Vivid Red
            nt.links.new(geom.outputs["Backfacing"], mix.inputs["Factor"])
            emis = nt.nodes.new("ShaderNodeEmission")
            emis.inputs["Strength"].default_value = 1.0
            nt.links.new(mix.outputs["Result"], emis.inputs["Color"])
            nt.links.new(emis.outputs["Emission"], out_n.inputs["Surface"])
            return mat

        mat_fo = _make_fo_mat("QA_HC_FaceOrient_BR", hidden=False)
        mat_fo_hid = _make_fo_mat("QA_HC_FaceOrient_Hidden", hidden=True)
        for obj in objects:
            if obj.type != "MESH":
                continue
            orig_mats = mat_backup.get(obj.name, [])
            me = obj.data
            for idx in range(len(me.materials)):
                orig_m = orig_mats[idx] if idx < len(orig_mats) else None
                me.materials[idx] = mat_fo_hid if s3.is_hidden_material(orig_m, glb_mat_map) else mat_fo
        if scene.world and scene.world.use_nodes and "Background" in scene.world.node_tree.nodes:
            bg = scene.world.node_tree.nodes["Background"]
            bg.inputs[0].default_value = (0.0, 0.95, 0.08, 1.0)  # Neon green hole detector
            bg.inputs[1].default_value = 1.0

        neck_pb = pb.get("neck")
        collar_z = ((armature.matrix_world @ neck_pb.head).z - 0.08) if neck_pb is not None else (center.z + height * 0.30)
        collar_tgt = Vector((center.x, center.y, collar_z))
        fo_tiles, fo_labels = [], []
        for fname, lbl, tgt, direction, sc in (
            ("fo_full_front.png",   "Full Front (Blue=Front, Red=Back)", center, (0, -1, 0), height * 1.14),
            ("fo_full_back.png",    "Full Back", center, (0, 1, 0), height * 1.14),
            ("fo_collar_front.png", "Macro Collarbone & Chest Front", collar_tgt, (0, -1, 0.04), height * 0.24),
            ("fo_collar_3ql.png",   "Macro Collarbone 3/4-L", collar_tgt, (-0.52, -1, 0.08), height * 0.24),
        ):
            p = tiles_dir / fname
            _render_flat_tile(scene, camera, tgt, direction, sc, p)
            fo_tiles.append(p)
            fo_labels.append(lbl)

        hidden_hairs = []
        for obj in objects:
            if obj.type == "MESH" and s3.is_hair_mesh(obj) and not obj.hide_render:
                obj.hide_render = True
                hidden_hairs.append(obj)
        try:
            for fname, lbl, tgt, direction, sc in (
                ("fo_nohair_collar_front.png", "NO-HAIR Collarbone Front (Outfit+Body)", collar_tgt, (0, -1, 0.04), height * 0.24),
                ("fo_nohair_collar_3ql.png",   "NO-HAIR Collarbone 3/4-L (Outfit+Body)", collar_tgt, (-0.52, -1, 0.12), height * 0.24),
            ):
                p = tiles_dir / fname
                _render_flat_tile(scene, camera, tgt, direction, sc, p)
                fo_tiles.append(p)
                fo_labels.append(lbl)
        finally:
            for obj in hidden_hairs:
                obj.hide_render = False

        fo_sheet = outdir / "qa_face_orientation.png"
        _stitch_with_legend(
            fo_sheet,
            fo_tiles,
            fo_labels,
            columns=3,
            title="QA FACE ORIENTATION AUDIT (BLUE = Front | RED = Backface | GREEN = See-Through Hole)",
            legend_items=[
                ("BLUE: Front Face (Normal Out)", (20, 120, 255)),
                ("RED: Back Face (Inverted / Interior)", (255, 24, 24)),
                ("GREEN: Background / See-Through Hole", (0, 245, 70)),
            ],
            env_python=env_python,
        )

        # Build high-level alarms
        if m_stand["arm_skewer_alert"]:
            report["alerts"].append(
                f"ARM_SKEWER_IN_STAND_72: {m_stand['clip_arms_verts']} hair verts penetrating arms/sleeves (max {m_stand['hair_max_penetration_mm']}mm)"
            )
        if m_twist["arm_skewer_alert"]:
            report["alerts"].append(
                f"ARM_SKEWER_IN_TWIST_WAVE: {m_twist['clip_arms_verts']} hair verts penetrating arms/sleeves (max {m_twist['hair_max_penetration_mm']}mm)"
            )
        if m_stand["clip_torso_verts"] >= 40:
            report["alerts"].append(f"TORSO_CLIP_IN_STAND_72: {m_stand['clip_torso_verts']} hair verts inside torso")
        if m_stand["clip_skirt_verts"] >= 40:
            report["alerts"].append(f"SKIRT_CLIP_IN_STAND_72: {m_stand['clip_skirt_verts']} hair verts inside skirt")

        report["outputs"] = {
            "semantic_flatcolor": str(sem_sheet),
            "clipping_diff_map": str(diff_sheet),
            "face_orientation": str(fo_sheet),
        }
        (outdir / "qa_high_contrast_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("[qa_hc] DONE:", json.dumps(report, ensure_ascii=False), flush=True)
        return report
    finally:
        s3.reset_pose(armature)
        _restore_materials(objects, mat_backup)
        _restore_render(scene, render_backup)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--vrm", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--env-python", default="")
    args = ap.parse_args(argv)

    vrm_path = Path(args.vrm).resolve()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    env_python = Path(args.env_python) if args.env_python else None

    bpy.ops.wm.read_factory_settings(use_empty=True)
    for mod in ("vrm", "bl_ext.blender_org.vrm", "bl_ext.user_default.vrm"):
        try:
            bpy.ops.preferences.addon_enable(module=mod)
        except Exception:
            pass
    bpy.ops.import_scene.vrm(filepath=str(vrm_path))

    armature = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
    objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if armature is None:
        raise RuntimeError("No armature found in imported VRM")

    doc, _ = s3.read_glb(vrm_path)
    glb_mat_map = s3.build_glb_material_map(doc)
    pb = s3.get_humanoid_pose_bones(armature)
    scene, camera, center, height = s3.setup_render(objects, outdir)

    run_high_contrast_qa(
        scene, camera, center, height, armature, objects, pb, glb_mat_map, outdir, env_python
    )


if __name__ == "__main__":
    main()
