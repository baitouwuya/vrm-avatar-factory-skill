"""Fresh-import VRM structural gate and visual-first studio QA renderer.

Usage from Blender:
  blender --background --factory-startup --python stage3_qa.py -- --vrm file.vrm --outdir qa_dir [--spec spec.json]
"""

from __future__ import annotations

import argparse
from hashlib import file_digest
from importlib.util import find_spec
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import bpy
except ModuleNotFoundError as exc:
    if exc.name != "bpy":
        raise
    bpy = None
else:
    from mathutils import Euler, Matrix, Quaternion, Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
ROOT = SCRIPT_DIR.parent

import skirt_physics
from underskirt_leg_textures import audit_underskirt_leg_textures, cleanup_from_spec, run_with_image_python
from vrm_glb import (GLB, collider_signed_clearance, node_world_matrices, read_glb as read_vrm_glb,
                     spring_rest_samples)


def log(*values):
    print("[stage3]", *values, flush=True)


def read_glb(path: Path):
    """Preserve the (JSON, BIN) interface used by qa_high_contrast.py."""
    glb = read_vrm_glb(path)
    return glb.document, glb.bin_payload or b""


def finite(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(finite(item) for item in value)
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    return True


def trs(node):
    if "matrix" in node:
        return Matrix([node["matrix"][row * 4:(row + 1) * 4] for row in range(4)]).transposed()
    translation = Vector(node.get("translation", (0.0, 0.0, 0.0)))
    rotation = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    scale = Vector(node.get("scale", (1.0, 1.0, 1.0)))
    gltf_x, gltf_y, gltf_z, gltf_w = rotation
    return Matrix.Translation(translation) @ Quaternion((gltf_w, gltf_x, gltf_y, gltf_z)).to_matrix().to_4x4() @ Matrix.Diagonal((scale.x, scale.y, scale.z, 1.0))


def has_nonidentity_rotation(node):
    rotation = trs(node).to_quaternion()
    # Both quaternion signs encode the same rotation. Matrix-form nodes also
    # need this check because a missing rotation property implies nothing there.
    return max(abs(rotation.x), abs(rotation.y), abs(rotation.z), abs(abs(rotation.w) - 1.0)) > 1e-5


def audit_long_skirt_profile(document: dict, spec: dict | None = None) -> dict:
    """Check serialized long_v5 springs against the exact runtime rest samples."""
    extensions = document.get("extensions", {})
    spring_bone = extensions.get("VRMC_springBone", {})
    groups = spring_bone.get("colliderGroups", [])
    skirt = ((spec or {}).get("physics_spec") or {}).get("skirt", {})
    tagged = any(group.get("name") == skirt_physics.COLLIDER_GROUP for group in groups)
    tagged |= any(isinstance(node.get("extras"), dict) and skirt_physics.DRAPE_BASE_KEY in node["extras"]
                  for node in document.get("nodes", []))
    if not tagged and skirt.get("physics_profile") != skirt_physics.PROFILE:
        return {"status": "not_applicable", "passed": True, "failures": []}
    try:
        metrics = skirt_physics.inspect_long_skirt(document, margin=0.)
    except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
        return {"status": "invalid_profile", "passed": False, "failures": [f"long_v5: {exc}"]}
    failures = []
    center_has_index_type = all(type(row.get("center")) is int for row in spring_bone["springs"]
                                if re.fullmatch(r"SEC_Skirt_\d+", row.get("name", "")))
    metrics["hips_center_enforced"] &= center_has_index_type
    if not metrics["hips_center_enforced"]:
        failures.append("long_v5 hips center is missing, incorrect or outside the skirt chain hierarchy")
    if not metrics["knees_connected"]:
        failures.append("long_v5 thigh/shin capsule centerlines do not meet at both anatomical knees")
    if metrics["min_rest_clearance_m"] < 0:
        failures.append(f"long_v5 negative rest clearance {metrics['min_rest_clearance_m']:.9f} m at {metrics['worst_contact']}")
    if not metrics["passed"] and not failures:
        failures.append("long_v5 managed collider binding or drape ratios are incorrect")
    return {**metrics, "status": "passed" if not failures else "failed", "failures": failures, "passed": not failures}


def audit_serialized_vrm(asset: GLB | Path, spec: dict | None = None, *, source_path: Path | None = None) -> dict:
    """Release gates that are testable in Python without the Blender import or visual QA."""
    if isinstance(asset, GLB):
        glb = asset
    else:
        source_path = Path(asset)
        glb = read_vrm_glb(source_path)
    spec = {} if spec is None else spec
    long_skirt = audit_long_skirt_profile(glb.document, spec)
    failures = list(long_skirt["failures"])
    texture = {"status": "not_declared", "passed": True, "materials": []}
    try:
        options = cleanup_from_spec(spec)
        if options is not None:
            if find_spec("PIL") is None and options.get("expect_bare_skin") is not False and source_path is not None:
                texture = run_with_image_python(ROOT / "config" / "env.json", SCRIPT_DIR / "underskirt_leg_textures.py",
                                                ["--audit", "--in-vrm", str(source_path), "--options-json", json.dumps(options)])
            else:
                texture = audit_underskirt_leg_textures(glb, options)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        texture = {"status": "invalid_texture_audit", "passed": False, "error": str(exc)}
    if not texture["passed"]:
        failures.append(f"under-skirt leg texture audit: {texture.get('error', texture['status'])}")
    return {"passed": not failures, "failures": failures, "long_skirt_physics": long_skirt,
            "underskirt_leg_textures": texture}


def structural_gate(path: Path, imported_objects, doc=None, world_state=None):
    if doc is None:
        doc, _ = read_glb(path)
    extensions = doc.get("extensions", {})
    vrm = extensions.get("VRMC_vrm", {})
    spring = extensions.get("VRMC_springBone", {})
    bones = vrm.get("humanoid", {}).get("humanBones", {})
    worlds, parents = world_state if world_state is not None else node_world_matrices(doc)
    failures = []
    if doc.get("asset", {}).get("version") != "2.0":
        failures.append("asset.version is not 2.0")
    if vrm.get("specVersion") != "1.0":
        failures.append("VRMC_vrm.specVersion is not 1.0")
    if len(bones) != 54:
        failures.append(f"expected 54 humanoid bones, found {len(bones)}")
    if "VRMC_springBone" not in doc.get("extensionsUsed", []):
        failures.append("VRMC_springBone is not declared in extensionsUsed")
    if not finite(doc):
        failures.append("GLB JSON contains NaN or infinity")
    max_influences = 0
    mesh_stats = {}
    for obj in imported_objects:
        if obj.type != "MESH":
            continue
        influence_counts = [sum(1 for group in vertex.groups if group.weight > 1e-4) for vertex in obj.data.vertices]
        maximum = max(influence_counts, default=0)
        max_influences = max(max_influences, maximum)
        mesh_stats[obj.name] = {"vertices": len(obj.data.vertices), "faces": len(obj.data.polygons), "max_influences": maximum}
        if any(not math.isfinite(float(coordinate)) for vertex in obj.data.vertices for coordinate in vertex.co):
            failures.append(f"mesh {obj.name} has non-finite vertex coordinates")
    if max_influences > 4:
        failures.append(f"max joints per vertex is {max_influences}, expected <= 4")

    node_count = len(doc.get("nodes", []))
    collider_count = len(spring.get("colliders", []))
    group_count = len(spring.get("colliderGroups", []))
    spring_rows = []
    rest_overlap = 0.0
    rest_min_clearance = 999.0
    worst_contacts = {}
    rest_samples_checked = 0
    collider_rows = spring.get("colliders", [])
    collider_groups = spring.get("colliderGroups", [])
    for spring_row in spring.get("springs", []):
        name = spring_row.get("name")
        joints = spring_row.get("joints", [])
        nodes = [joint.get("node") for joint in joints]
        groups = spring_row.get("colliderGroups", [])
        spring_rows.append({"name": name, "joints": len(joints), "collider_groups": len(groups)})
        if len(joints) < 2:
            failures.append(f"spring {name} has fewer than two joints")
        if any(type(node) is not int or not 0 <= node < node_count for node in nodes):
            failures.append(f"spring {name} references an invalid node")
            continue
        if any(parents.get(child) != parent for parent, child in zip(nodes, nodes[1:])):
            failures.append(f"spring {name} is not a parent chain")
        valid_groups = [group for group in groups if type(group) is int and 0 <= group < group_count]
        if not groups or len(valid_groups) != len(groups):
            failures.append(f"spring {name} has invalid collider groups")
        bound = set()
        for index in valid_groups:
            for collider_index in collider_groups[index].get("colliders", []):
                if type(collider_index) is not int or not 0 <= collider_index < collider_count:
                    failures.append(f"spring {name} references invalid collider {collider_index}")
                    continue
                collider = collider_rows[collider_index]
                collider_node = collider.get("node")
                shape = collider.get("shape") or {}
                geometry = shape.get("sphere") or shape.get("capsule") or {}
                radius = geometry.get("radius")
                if (type(collider_node) is not int or not 0 <= collider_node < node_count or
                        not isinstance(radius, (float, int)) or not math.isfinite(radius) or radius < 0):
                    failures.append(f"spring {name} binds collider {collider_index} with an invalid node or shape")
                    continue
                bound.add(collider_index)
        if groups and not bound:
            failures.append(f"spring {name} has no valid colliders in the bound groups")
        if len(joints) < 2 or any(parents.get(child) != parent for parent, child in zip(nodes, nodes[1:])):
            continue
        try:
            # Samples alternate head and simulated tip, both using the controlling joint radius.
            points, radii = spring_rest_samples(spring_row, worlds, parents)
        except ValueError as exc:
            failures.append(f"spring {name}: {exc}")
            continue
        for collider_index in sorted(bound):
            try:
                signed = collider_signed_clearance(points, radii, collider_rows[collider_index], worlds)
            except ValueError as exc:
                failures.append(f"spring {name} collider {collider_index}: {exc}")
                continue
            rest_samples_checked += len(signed)
            sample = int(np.argmin(signed))
            clearance = float(signed[sample])
            rest_min_clearance = min(rest_min_clearance, clearance)
            if clearance < -1e-6:
                overlap = -clearance
                rest_overlap = max(rest_overlap, overlap)
                worst_contacts[name, collider_index] = {
                    "spring": name, "joint_index": sample // 2, "end": "tail" if sample % 2 else "head",
                    "collider_index": collider_index, "overlap_m": overlap,
                    "joint_xyz_gltf": [round(float(value), 6) for value in points[sample]],
                }
    rest_overlap_details = sorted(worst_contacts.values(), key=lambda row: -row["overlap_m"])[:24]
    if rest_overlap > 1e-5:
        failures.append(f"rest_overlap is {rest_overlap:.8f}m")

    packed_images = all("bufferView" in image for image in doc.get("images", [])) and all("uri" not in buffer for buffer in doc.get("buffers", []))
    if not packed_images:
        failures.append("one or more textures are external rather than packed in the GLB")
    node_rows = doc.get("nodes", [])
    non_identity_human_bones = []
    for hb_name, hb_info in bones.items():
        index = hb_info.get("node") if isinstance(hb_info, dict) else None
        if type(index) is not int or not 0 <= index < node_count:
            failures.append(f"human bone {hb_name} references an invalid node")
        elif has_nonidentity_rotation(node_rows[index]):
            non_identity_human_bones.append(hb_name)
    non_identity_spring_joints = []
    for spring_row in spring.get("springs", []):
        for joint in spring_row.get("joints", []):
            index = joint.get("node")
            if type(index) is int and 0 <= index < node_count and has_nonidentity_rotation(node_rows[index]):
                non_identity_spring_joints.append(node_rows[index].get("name", str(index)))
    warnings_list = []
    if non_identity_human_bones or non_identity_spring_joints:
        warnings_list.append(
            f"non_identity_human_bones={len(non_identity_human_bones)}, "
            f"non_identity_spring_joints={len(non_identity_spring_joints)} (verify Warudo normalization)"
        )
    report = {
        "passed": not failures,
        "floor_not_visual_approval": True,
        "visual_approval_required": True,
        "note": "Structural sanity PASS is a floor, not visual approval. Inspect every QA sheet.",
        "vrm": str(path),
        "file_bytes": path.stat().st_size,
        "spec_version": vrm.get("specVersion"),
        "humanoid_bones": len(bones),
        "non_identity_human_bones": len(non_identity_human_bones),
        "non_identity_spring_joints": len(non_identity_spring_joints),
        "max_joints_per_vertex": max_influences,
        "mesh_stats": mesh_stats,
        "springs": spring_rows,
        "colliders": collider_count,
        "collider_groups": group_count,
        "rest_overlap": rest_overlap,
        "rest_min_clearance_m": round(float(rest_min_clearance), 6) if rest_min_clearance < 900.0 else None,
        "rest_overlap_details": rest_overlap_details,
        "collider_rest_samples_checked": rest_samples_checked,
        "packed_textures": packed_images,
        "finite_json": finite(doc),
        "failures": failures,
        "warnings": warnings_list,
    }
    return report


def mesh_bounds(objects):
    points = [obj.matrix_world @ vertex.co for obj in objects if obj.type == "MESH" for vertex in obj.data.vertices]
    if not points:
        raise RuntimeError("fresh VRM import has no mesh vertices")
    return Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points))), Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))


def setup_render(objects, outdir):
    scene = bpy.context.scene
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except Exception:
        scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    world = bpy.data.worlds.new("Stage 3 neutral studio")
    world.use_nodes = True
    # Keep the porcelain material inside the textured studio instead of
    # clipping its folds and specular response against a near-white world.
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.44, 0.47, 0.52, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.38
    scene.world = world
    scene.view_settings.exposure = -0.58
    lo, hi = mesh_bounds(objects)
    center = (lo + hi) * 0.5
    height = max(hi.z - lo.z, 0.1)
    camera = bpy.data.objects.new("Stage 3 QA camera", bpy.data.cameras.new("Stage 3 QA camera"))
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = height * 1.16
    scene.collection.objects.link(camera)
    scene.camera = camera
    for name, energy, location, size in (("QA key", 520, (-2.2, -4.0, 2.6), 2.0), ("QA fill", 230, (2.8, -1.0, 1.7), 2.8), ("QA rim", 300, (0.0, 3.0, 2.5), 1.8)):
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
        light.data.energy = energy
        light.data.size = size
        light.location = center + Vector(location)
        light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(light)
    for obj in scene.objects:
        if obj.type == "EMPTY":
            obj.hide_render = True
        elif obj.type == "MESH":
            # Match Unity/Warudo Standard PBR Cull Back behavior on all non-MToon meshes so QA NEVER hides inverted/hollowed shells!
            for mat in obj.data.materials:
                if mat is None:
                    continue
                is_mtoon = False
                try:
                    is_mtoon = bool(getattr(mat, "vrm_addon_extension", None) and mat.vrm_addon_extension.mtoon1.enabled)
                except Exception:
                    is_mtoon = False
                if not is_mtoon:
                    mat.use_backface_culling = True
    return scene, camera, center, height


def render_one(scene, camera, center, height, path: Path, direction, target=None, scale=None, mode="textured"):
    if mode == "clay":
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "SINGLE"
        scene.display.shading.single_color = (0.68, 0.72, 0.78)
        scene.display.shading.show_shadows = True
        scene.display.shading.show_cavity = True
        scene.display.shading.cavity_type = "WORLD"
        scene.display.shading.curvature_ridge_factor = 1.9
        scene.display.shading.curvature_valley_factor = 1.8
    else:
        try:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        except Exception:
            scene.render.engine = "BLENDER_EEVEE"
    target = target or center
    direction = Vector(direction).normalized()
    camera.data.ortho_scale = float(scale or height * 1.16)
    camera.location = target + direction * max(height * 8.0, 4.0)
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def reset_pose(armature):
    armature.location = Vector((0.0, 0.0, 0.0))
    for bone in armature.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    try:
        bpy.ops.vrm.reset_spring_bone1_animation_state(armature_object_name=armature.name)
    except Exception:
        pass


def find_pose_bone(armature, candidates):
    for candidate in candidates:
        if candidate in armature.pose.bones:
            return armature.pose.bones[candidate]
    return None


def rotate_world(armature, bone, axis, degrees):
    if bone is None:
        return
    head = armature.matrix_world @ bone.head
    rotation = Matrix.Translation(head) @ Matrix.Rotation(math.radians(degrees), 4, axis) @ Matrix.Translation(-head)
    bone.matrix = armature.matrix_world.inverted() @ rotation @ armature.matrix_world @ bone.matrix
    bpy.context.view_layer.update()


def simulate_spring(armature, frames, *, strict=False):
    spring = armature.data.vrm_addon_extension.spring_bone1
    # Never re-assign enable_animation=True when already True: VRM Add-on's update callback resets solver velocity!
    if not spring.enable_animation:
        spring.enable_animation = True
    for _ in range(frames):
        try:
            status = bpy.ops.vrm.update_spring_bone1_animation(delta_time=1.0 / 30.0)
            if strict and "FINISHED" not in status:
                raise RuntimeError(f"spring simulation step returned {status}")
        except Exception as exc:
            if strict:
                raise
            log("spring simulation step skipped", exc)
            break
        bpy.context.view_layer.update()


def spring_motion_metric(armature):
    spring = armature.data.vrm_addon_extension.spring_bone1
    values = [
        bone.matrix_basis.to_quaternion().angle
        for spring_row in spring.springs
        for joint in spring_row.joints
        for bone in [armature.pose.bones.get(joint.node.bone_name)]
        if bone is not None
    ]
    return math.degrees(max(values, default=0.0))


def spring_motion_delta_metric(armature, baseline):
    values = []
    for spring_row in armature.data.vrm_addon_extension.spring_bone1.springs:
        for joint in spring_row.joints:
            bone = armature.pose.bones.get(joint.node.bone_name)
            if bone is None or bone.name not in baseline:
                continue
            delta = baseline[bone.name].inverted() @ bone.matrix_basis
            values.append(delta.to_quaternion().angle)
    return math.degrees(max(values, default=0.0))


def write_manifest(path: Path, output: Path, tiles, labels, columns):
    manifest = {"output": str(output), "tiles": [str(tile) for tile in tiles], "labels": labels, "columns": columns, "tile_size": [768, 768]}
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def stitch(path: Path, manifest: dict, env_python: Path | None):
    manifest_path = path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    python = env_python if env_python and env_python.is_file() else Path(sys.executable)
    stitch_script = Path(__file__).resolve().parent / "stitch_contact_sheet.py"
    if not stitch_script.is_file():
        stitch_script = ROOT / "tools" / "stitch_contact_sheet.py"
    result = subprocess.run([str(python), str(stitch_script), "--manifest", manifest_path], capture_output=True, text=True)
    if result.returncode:
        log("contact sheet stitch failed", result.stdout, result.stderr)
        raise RuntimeError("contact sheet stitch failed")


def render_qa(scene, camera, center, height, armature, objects, outdir: Path, env_python: Path | None):
    textured = []
    textured_labels = []
    views = [("Front", (0, -1, 0)), ("3/4-L", (-0.62, -1, 0.12)), ("Side-L", (-1, 0, 0)), ("Back", (0, 1, 0)), ("3/4-R", (0.62, -1, 0.12)), ("Side-R", (1, 0, 0))]
    for label, direction in views:
        path = outdir / f"textured_{label.replace('/', '_').replace(' ', '_')}.png"
        render_one(scene, camera, center, height, path, direction, mode="textured")
        textured.append(path)
        textured_labels.append(label)
    stitch(outdir / "qa_turnaround_textured.png", write_manifest(outdir / "textured.json", outdir / "qa_turnaround_textured.png", textured, textured_labels, 3), env_python)

    clay = []
    clay_labels = []
    for label, direction in (("Front", (0, -1, 0)), ("3/4-R", (0.62, -1, 0.12)), ("Side-R", (1, 0, 0)), ("Back", (0, 1, 0))):
        path = outdir / f"clay_{label.replace('/', '_')}.png"
        render_one(scene, camera, center, height, path, direction, mode="clay")
        clay.append(path)
        clay_labels.append(label)
    stitch(outdir / "qa_turnaround_clay.png", write_manifest(outdir / "clay.json", outdir / "qa_turnaround_clay.png", clay, clay_labels, 4), env_python)

    # Reconfigure EEVEE before close-up and pose renders.
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except Exception:
        scene.render.engine = "BLENDER_EEVEE"
    lo, hi = mesh_bounds(objects)
    head = find_pose_bone(armature, ("J_Bip_C_Head", "Head", "head"))
    chest = find_pose_bone(armature, ("J_Bip_C_UpperChest", "UpperChest", "J_Bip_C_Chest", "Chest"))
    hips = find_pose_bone(armature, ("J_Bip_C_Hips", "Hips", "hips"))
    hands = [find_pose_bone(armature, ("J_Bip_L_Hand", "LeftHand", "leftHand")), find_pose_bone(armature, ("J_Bip_R_Hand", "RightHand", "rightHand"))]
    feet = [find_pose_bone(armature, ("J_Bip_L_Foot", "LeftFoot", "leftFoot")), find_pose_bone(armature, ("J_Bip_R_Foot", "RightFoot", "rightFoot"))]
    head_target = armature.matrix_world @ head.head + Vector((0, 0, height * 0.10)) if head else center + Vector((0, 0, height * 0.43))
    leg_target = center + Vector((0, 0, -height * 0.22))
    hand_points = [armature.matrix_world @ hand.head for hand in hands if hand]
    foot_points = [armature.matrix_world @ foot.head for foot in feet if foot]
    extremity_points = hand_points + foot_points
    if extremity_points:
        min_z = min(point.z for point in extremity_points)
        max_z = max(point.z for point in extremity_points)
        hands_boots_target = Vector((
            sum(point.x for point in extremity_points) / len(extremity_points),
            sum(point.y for point in extremity_points) / len(extremity_points),
            (min_z + max_z) * 0.5,
        ))
        hands_boots_scale = max(height * 0.86, max_z - min_z + height * 0.22)
    else:
        hands_boots_target = center + Vector((0, 0, -height * 0.12))
        hands_boots_scale = height * 0.95
    targets = [
        ("Face_Mask_Ears", head_target, (0.28, -1, 0.08), height * 0.46),
        ("Hood_Wings_Tail_Back", armature.matrix_world @ chest.head if chest else center + Vector((0, 0, height * 0.16)), (0.22, 1, 0.08), height * 0.72),
        ("Shoulders_Sleeves_Collar", armature.matrix_world @ chest.head if chest else center + Vector((0, 0, height * 0.2)), (0.20, -1, 0.10), height * 0.48),
        ("Waist_Skirt_Ruffles", armature.matrix_world @ hips.head - Vector((0, 0, height * 0.08)) if hips else center, (0.28, -1, 0.10), height * 0.54),
        ("Legs_Socks_Front", leg_target, (0.20, -1, 0.02), height * 0.68),
        ("Legs_Socks_Back", leg_target, (0.20, 1, 0.02), height * 0.68),
        ("Hands_Bracelets", (hand_points[0] + (armature.matrix_world @ chest.head if chest else center)) * 0.5 if hand_points else center, (0.14, -1, 0.12), height * 0.44),
        ("Boots_Soles", Vector((0.0, foot_points[0].y if foot_points else center.y, (lo.z + (foot_points[0].z if foot_points else lo.z + 0.15)) * 0.5 + 0.06)), (0.28, -1, 0.08), height * 0.34),
    ]
    macros, macro_labels = [], []
    for label, target, direction, scale in targets:
        path = outdir / f"macro_{label}.png"
        render_one(scene, camera, center, height, path, direction, target=target, scale=scale, mode="textured")
        macros.append(path)
        macro_labels.append(label.replace("_", " / "))
    stitch(outdir / "qa_macros.png", write_manifest(outdir / "macros.json", outdir / "qa_macros.png", macros, macro_labels, 4), env_python)

    poses, pose_labels = [], []
    pose_bones = {
        "lua": find_pose_bone(armature, ("J_Bip_L_UpperArm", "LeftUpperArm", "leftUpperArm")),
        "rua": find_pose_bone(armature, ("J_Bip_R_UpperArm", "RightUpperArm", "rightUpperArm")),
        "lla": find_pose_bone(armature, ("J_Bip_L_LowerArm", "LeftLowerArm", "leftLowerArm")),
        "rla": find_pose_bone(armature, ("J_Bip_R_LowerArm", "RightLowerArm", "rightLowerArm")),
        "lul": find_pose_bone(armature, ("J_Bip_L_UpperLeg", "LeftUpperLeg", "leftUpperLeg")),
        "lll": find_pose_bone(armature, ("J_Bip_L_LowerLeg", "LeftLowerLeg", "leftLowerLeg")),
        "head": head,
        "spine": chest,
        "hips": hips,
    }
    # VRoid Blender world convention: facing -Y, left arm along +X, right arm along -X.
    # +Y rotation lowers Left arm (+X -> -Z); -Y rotation lowers Right arm (-X -> -Z).
    pose_actions = [
        ("A_Pose_42deg", lambda: (rotate_world(armature, pose_bones["lua"], "Y", 42), rotate_world(armature, pose_bones["rua"], "Y", -42))),
        ("Arms_Raised_55deg", lambda: (rotate_world(armature, pose_bones["lua"], "Y", -55), rotate_world(armature, pose_bones["rua"], "Y", 55))),
        ("High_Knee_75deg", lambda: (rotate_world(armature, pose_bones["lua"], "Y", 36), rotate_world(armature, pose_bones["rua"], "Y", -36), rotate_world(armature, pose_bones["lul"], "X", -75), rotate_world(armature, pose_bones["lll"], "X", 85))),
        ("Head_Tilt_Turn", lambda: (rotate_world(armature, pose_bones["lua"], "Y", 42), rotate_world(armature, pose_bones["rua"], "Y", -42), rotate_world(armature, pose_bones["head"], "Y", 22), rotate_world(armature, pose_bones["head"], "Z", -16))),
        ("Walk_Twist", lambda: (rotate_world(armature, pose_bones["hips"], "Z", 14), rotate_world(armature, pose_bones["spine"], "Z", -18), rotate_world(armature, pose_bones["lua"], "Y", 44), rotate_world(armature, pose_bones["rua"], "Y", -34), rotate_world(armature, pose_bones["lla"], "Z", 32), rotate_world(armature, pose_bones["rla"], "Z", -25))),
    ]
    for label, action in pose_actions:
        reset_pose(armature)
        if "High_Knee" in label:
            # Physically raise the leg smoothly from rest -> 75 deg so VRM 1.0 SpringBone leg colliders
            # continuously sweep the skirt outward (never teleport leg through cloth before resetting SpringBones!).
            sb_pose = armature.data.vrm_addon_extension.spring_bone1
            if not sb_pose.enable_animation:
                sb_pose.enable_animation = True
            rotate_world(armature, pose_bones["lua"], "Y", 36)
            rotate_world(armature, pose_bones["rua"], "Y", -36)
            bpy.context.view_layer.update()
            bpy.ops.vrm.reset_spring_bone1_animation_state(armature_object_name=armature.name)
            simulate_spring(armature, 4)
            n_ramp = 15
            for _step in range(n_ramp):
                rotate_world(armature, pose_bones["lul"], "X", -75.0 / n_ramp)
                rotate_world(armature, pose_bones["lll"], "X", 85.0 / n_ramp)
                bpy.context.view_layer.update()
                simulate_spring(armature, 1)
            simulate_spring(armature, 12)
        else:
            action()
        path = outdir / f"pose_{label}.png"
        render_one(scene, camera, center, height, path, (0.3, -1, 0.12), mode="textured")
        poses.append(path)
        pose_labels.append(label.replace("_", " "))
    physics_paths = []
    physics_labels = []
    physics_metrics = []
    reset_pose(armature)
    try:
        sb = armature.data.vrm_addon_extension.spring_bone1
        # Start in relaxed A-pose so arms don't obscure ears/wings/skirt during physics sweep
        rotate_world(armature, pose_bones["lua"], "Y", 42)
        rotate_world(armature, pose_bones["rua"], "Y", -42)
        if not sb.enable_animation:
            sb.enable_animation = True
        bpy.ops.vrm.reset_spring_bone1_animation_state(armature_object_name=armature.name)
        simulate_spring(armature, 35)
        physics_target = center
        physics_direction = (0.36, -1, 0.10)
        physics_scale = height * 1.12
        spring_baseline = {
            bone.name: bone.matrix_basis.copy()
            for spring_row in sb.springs
            for joint in spring_row.joints
            for bone in [armature.pose.bones.get(joint.node.bone_name)]
            if bone is not None
        }
        path = outdir / "physics_1.png"
        render_one(scene, camera, center, height, path, physics_direction, target=physics_target, scale=physics_scale, mode="textured")
        physics_paths.append(path)
        physics_labels.append("SpringBone rest")
        physics_metrics.append({"frame_group": 1, "state": "rest", "max_joint_angle_deg": round(spring_motion_metric(armature), 3), "delta_from_rest_deg": 0.0})

        # Apply a brisk 4-frame lateral dash + head/torso turn (keep enable_animation=True continuously!)
        for _step_i in range(4):
            armature.location.x += 0.032
            rotate_world(armature, pose_bones["spine"], "Z", 3.0)
            rotate_world(armature, pose_bones["head"], "Y", -3.0)
            bpy.context.view_layer.update()
            simulate_spring(armature, 1)
        impulse_angle = round(spring_motion_metric(armature), 3)
        impulse_delta = round(spring_motion_delta_metric(armature, spring_baseline), 3)
        track_target = physics_target + armature.location
        path = outdir / "physics_2.png"
        render_one(scene, camera, center, height, path, physics_direction, target=track_target, scale=physics_scale, mode="textured")
        physics_paths.append(path)
        physics_labels.append("SpringBone impulse")
        physics_metrics.append({"frame_group": 2, "state": "impulse", "max_joint_angle_deg": impulse_angle, "delta_from_rest_deg": impulse_delta})

        # Hold stopped pose for 12 frames to capture smooth elastic settling/rebound
        simulate_spring(armature, 12)
        settle_angle = round(spring_motion_metric(armature), 3)
        settle_delta = round(spring_motion_delta_metric(armature, spring_baseline), 3)
        path = outdir / "physics_3.png"
        render_one(scene, camera, center, height, path, physics_direction, target=track_target, scale=physics_scale, mode="textured")
        physics_paths.append(path)
        physics_labels.append("SpringBone settling")
        physics_metrics.append({"frame_group": 3, "state": "settling", "max_joint_angle_deg": settle_angle, "delta_from_rest_deg": settle_delta})
    except Exception as exc:
        log("physics render failed", exc)
    stitch(outdir / "qa_poses_and_physics.png", write_manifest(outdir / "poses.json", outdir / "qa_poses_and_physics.png", [*poses, *physics_paths], [*pose_labels, *physics_labels], 4), env_python)
    reset_pose(armature)
    return physics_metrics


def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(arr, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(arr, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 0.0), 1.0 / 2.4) - 0.055)


def srgb_luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def load_png_srgb_rgb(path: Path) -> np.ndarray | None:
    """Load a rendered PNG into an (H, W, 3) float32 array in [0, 1] sRGB, bottom-to-top rows."""
    if not path.is_file():
        return None
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = int(img.size[0]), int(img.size[1])
        channels = int(img.channels)
        if width <= 0 or height <= 0 or channels < 3:
            return None
        pixels = np.empty(width * height * channels, dtype=np.float32)
        img.pixels.foreach_get(pixels)
        arr = pixels.reshape((height, width, channels))[..., :3].copy()
        return np.clip(arr, 0.0, 1.0)
    finally:
        try:
            bpy.data.images.remove(img)
        except Exception:
            pass


def build_glb_material_map(doc: dict | None) -> dict[str, dict]:
    mat_map: dict[str, dict] = {}
    if not doc:
        return mat_map
    for mat in doc.get("materials", []):
        name = mat.get("name")
        if name:
            mat_map[name] = mat
    return mat_map


def lookup_glb_material(mat, glb_mat_map: dict[str, dict]) -> dict | None:
    if mat is None or not glb_mat_map:
        return None
    if mat.name in glb_mat_map:
        return glb_mat_map[mat.name]
    base = mat.name.rsplit(".", 1)[0]
    return glb_mat_map.get(base)


def is_hidden_material(mat, glb_mat_map: dict[str, dict] | None = None) -> bool:
    """Detect M_Body_Occluded_Hidden and any alpha==0 masked/hidden materials."""
    if mat is None:
        return False
    low = mat.name.lower()
    if low == "m_body_occluded_hidden" or "occluded_hidden" in low or low.endswith("_hidden"):
        return True
    glb_mat = lookup_glb_material(mat, glb_mat_map or {})
    if glb_mat is not None:
        pbr = glb_mat.get("pbrMetallicRoughness") or {}
        bcf = pbr.get("baseColorFactor")
        if isinstance(bcf, (list, tuple)) and len(bcf) >= 4 and float(bcf[3]) <= 0.01:
            return True
    try:
        mtoon1 = getattr(getattr(mat, "vrm_addon_extension", None), "mtoon1", None)
        if mtoon1 and mtoon1.enabled:
            bcf = mtoon1.pbr_metallic_roughness.base_color_factor
            if len(bcf) >= 4 and float(bcf[3]) <= 0.01:
                return True
    except Exception:
        pass
    node_tree = getattr(mat, "node_tree", None)
    if node_tree is not None:
        for node in node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                alpha_in = node.inputs.get("Alpha")
                if alpha_in is not None and not alpha_in.is_linked and float(alpha_in.default_value) <= 0.01:
                    return True
            elif node.type == "GROUP" and node.node_tree and "mtoon" in node.node_tree.name.lower():
                for inp_name in ("Alpha", "Base Color Alpha", "BaseColorAlpha"):
                    inp = node.inputs.get(inp_name)
                    if inp is not None and not inp.is_linked and float(inp.default_value) <= 0.01:
                        return True
    elif len(mat.diffuse_color) >= 4 and float(mat.diffuse_color[3]) <= 0.01:
        return True
    return False


def is_double_sided_material(mat, glb_mat_map: dict[str, dict] | None = None) -> bool:
    if mat is None:
        return False
    glb_mat = lookup_glb_material(mat, glb_mat_map or {})
    if glb_mat is not None and "doubleSided" in glb_mat:
        return bool(glb_mat["doubleSided"])
    try:
        mtoon1 = getattr(getattr(mat, "vrm_addon_extension", None), "mtoon1", None)
        if mtoon1 and mtoon1.enabled:
            return bool(getattr(mtoon1, "double_sided", not mat.use_backface_culling))
    except Exception:
        pass
    return not bool(mat.use_backface_culling)


def is_skin_material(mat, glb_mat_map: dict[str, dict] | None = None) -> bool:
    if mat is None or is_hidden_material(mat, glb_mat_map):
        return False
    low = mat.name.lower()
    if any(tok in low for tok in ("eye", "mouth", "brow", "lash", "cheek", "hair", "cloth", "shoe", "boot", "sock", "metal", "gold")):
        if "skin" not in low:
            return False
    return "skin" in low


def is_face_mesh(obj) -> bool:
    if obj.type != "MESH":
        return False
    low = obj.name.lower()
    if low.split(".")[0].startswith("face") or "(clone)" in low and "face" in low:
        return True
    for mat in obj.data.materials:
        if mat and any(tok in mat.name.lower() for tok in ("face_00_skin", "eyeiris", "eyewhite", "facemouth")):
            return True
    return False


def is_base_body_mesh(obj) -> bool:
    if obj.type != "MESH" or is_face_mesh(obj):
        return False
    low = obj.name.lower()
    base_name = low.split(".")[0]
    if base_name == "body" or base_name.startswith("body("):
        return True
    if any(tok in low for tok in ("outfit", "hair", "wig", "hood", "wing", "tail", "acc", "prop")):
        return False
    for mat in obj.data.materials:
        if mat and "body_00_skin" in mat.name.lower():
            return True
    return False


def is_hair_mesh(obj) -> bool:
    if obj.type != "MESH" or is_face_mesh(obj) or is_base_body_mesh(obj):
        return False
    low = obj.name.lower()
    if any(tok in low for tok in ("hair", "wig", "bang", "twintail", "ponytail", "braid")):
        return True
    non_empty_mats = [m for m in obj.data.materials if m is not None]
    if non_empty_mats and all("hair" in m.name.lower() for m in non_empty_mats):
        return True
    return False


def is_outer_garment_mesh(obj) -> bool:
    return obj.type == "MESH" and not is_face_mesh(obj) and not is_base_body_mesh(obj) and not is_hair_mesh(obj)


def find_humanoid_pose_bone(armature, vrm_attr: str, fallback_candidates: tuple[str, ...]):
    try:
        hb = armature.data.vrm_addon_extension.vrm1.humanoid.human_bones
        entry = getattr(hb, vrm_attr, None)
        if entry is not None:
            bone_name = getattr(getattr(entry, "node", None), "bone_name", "")
            if bone_name and bone_name in armature.pose.bones:
                return armature.pose.bones[bone_name]
    except Exception:
        pass
    return find_pose_bone(armature, fallback_candidates)


def get_humanoid_pose_bones(armature) -> dict[str, object]:
    chest = find_humanoid_pose_bone(armature, "upper_chest", ("J_Bip_C_UpperChest", "UpperChest"))
    if chest is None:
        chest = find_humanoid_pose_bone(armature, "chest", ("J_Bip_C_Chest", "Chest"))
    return {
        "hips": find_humanoid_pose_bone(armature, "hips", ("J_Bip_C_Hips", "Hips", "hips")),
        "spine": find_humanoid_pose_bone(armature, "spine", ("J_Bip_C_Spine", "Spine", "spine")),
        "chest": chest,
        "neck": find_humanoid_pose_bone(armature, "neck", ("J_Bip_C_Neck", "Neck", "neck")),
        "head": find_humanoid_pose_bone(armature, "head", ("J_Bip_C_Head", "Head", "head")),
        "lsh": find_humanoid_pose_bone(armature, "left_shoulder", ("J_Bip_L_Shoulder", "LeftShoulder", "leftShoulder")),
        "rsh": find_humanoid_pose_bone(armature, "right_shoulder", ("J_Bip_R_Shoulder", "RightShoulder", "rightShoulder")),
        "lua": find_humanoid_pose_bone(armature, "left_upper_arm", ("J_Bip_L_UpperArm", "LeftUpperArm", "leftUpperArm")),
        "rua": find_humanoid_pose_bone(armature, "right_upper_arm", ("J_Bip_R_UpperArm", "RightUpperArm", "rightUpperArm")),
        "lla": find_humanoid_pose_bone(armature, "left_lower_arm", ("J_Bip_L_LowerArm", "LeftLowerArm", "leftLowerArm")),
        "rla": find_humanoid_pose_bone(armature, "right_lower_arm", ("J_Bip_R_LowerArm", "RightLowerArm", "rightLowerArm")),
        "lhand": find_humanoid_pose_bone(armature, "left_hand", ("J_Bip_L_Hand", "LeftHand", "leftHand")),
        "rhand": find_humanoid_pose_bone(armature, "right_hand", ("J_Bip_R_Hand", "RightHand", "rightHand")),
        "lul": find_humanoid_pose_bone(armature, "left_upper_leg", ("J_Bip_L_UpperLeg", "LeftUpperLeg", "leftUpperLeg")),
        "rul": find_humanoid_pose_bone(armature, "right_upper_leg", ("J_Bip_R_UpperLeg", "RightUpperLeg", "rightUpperLeg")),
        "lll": find_humanoid_pose_bone(armature, "left_lower_leg", ("J_Bip_L_LowerLeg", "LeftLowerLeg", "leftLowerLeg")),
        "rll": find_humanoid_pose_bone(armature, "right_lower_leg", ("J_Bip_R_LowerLeg", "RightLowerLeg", "rightLowerLeg")),
        "lfoot": find_humanoid_pose_bone(armature, "left_foot", ("J_Bip_L_Foot", "LeftFoot", "leftFoot")),
        "rfoot": find_humanoid_pose_bone(armature, "right_foot", ("J_Bip_R_Foot", "RightFoot", "rightFoot")),
    }


def arm_lower_sign(armature, pb: dict) -> float:
    """Return +1.0 when LeftUpperArm is at +X (standard VRM facing -Y), else -1.0."""
    lua, rua = pb.get("lua"), pb.get("rua")
    if lua is not None and rua is not None:
        dx = (armature.matrix_world @ lua.head).x - (armature.matrix_world @ rua.head).x
        if abs(dx) > 1e-4:
            return 1.0 if dx > 0.0 else -1.0
    return 1.0


def apply_natural_standing_68_pose(armature, pb: dict, settle_frames: int = 0):
    """Apply the universal 68-degree natural lowered-arm standing pose."""
    reset_pose(armature)
    sgn = arm_lower_sign(armature, pb)
    rotate_world(armature, pb.get("lua"), "Y", 68.0 * sgn)
    rotate_world(armature, pb.get("rua"), "Y", -68.0 * sgn)
    if settle_frames > 0:
        sb = armature.data.vrm_addon_extension.spring_bone1
        if not sb.enable_animation:
            sb.enable_animation = True
        try:
            bpy.ops.vrm.reset_spring_bone1_animation_state(armature_object_name=armature.name)
        except Exception:
            pass
        simulate_spring(armature, settle_frames)


def apply_dynamic_twist_raised_pose(armature, pb: dict, settle_frames: int = 0):
    """Apply the universal Torso-Twist + Raised-Arm dynamic showcase pose."""
    reset_pose(armature)
    sgn = arm_lower_sign(armature, pb)
    rotate_world(armature, pb.get("hips"), "Z", 12.0 * sgn)
    rotate_world(armature, pb.get("spine") or pb.get("chest"), "Z", -12.0 * sgn)
    rotate_world(armature, pb.get("chest"), "Z", -12.0 * sgn)
    rotate_world(armature, pb.get("head"), "Z", 14.0 * sgn)
    rotate_world(armature, pb.get("head"), "Y", -6.0 * sgn)
    rotate_world(armature, pb.get("lua"), "Y", -48.0 * sgn)
    rotate_world(armature, pb.get("lla"), "Z", 26.0 * sgn)
    rotate_world(armature, pb.get("rua"), "Y", -58.0 * sgn)
    rotate_world(armature, pb.get("rla"), "Z", -18.0 * sgn)
    rotate_world(armature, pb.get("lul"), "X", -10.0)
    rotate_world(armature, pb.get("rul"), "X", 8.0)
    rotate_world(armature, pb.get("rll"), "X", 10.0)
    if settle_frames > 0:
        sb = armature.data.vrm_addon_extension.spring_bone1
        if not sb.enable_animation:
            sb.enable_animation = True
        try:
            bpy.ops.vrm.reset_spring_bone1_animation_state(armature_object_name=armature.name)
        except Exception:
            pass
        simulate_spring(armature, settle_frames)


def evaluated_mesh_bounds(objects) -> tuple[Vector, Vector]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    xs, ys, zs = [], [], []
    for obj in objects:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            if not mesh.vertices:
                continue
            mat = eval_obj.matrix_world
            coords = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", coords)
            pts = coords.reshape((-1, 3))
            rot = np.array(mat.to_3x3(), dtype=np.float64)
            trans = np.array(mat.translation, dtype=np.float64)
            world_pts = pts @ rot.T + trans
            xs.append((float(world_pts[:, 0].min()), float(world_pts[:, 0].max())))
            ys.append((float(world_pts[:, 1].min()), float(world_pts[:, 1].max())))
            zs.append((float(world_pts[:, 2].min()), float(world_pts[:, 2].max())))
        finally:
            eval_obj.to_mesh_clear()
    if not xs:
        return mesh_bounds(objects)
    lo = Vector((min(v[0] for v in xs), min(v[0] for v in ys), min(v[0] for v in zs)))
    hi = Vector((max(v[1] for v in xs), max(v[1] for v in ys), max(v[1] for v in zs)))
    return lo, hi


def build_evaluated_scene_bvh(objects, glb_mat_map: dict[str, dict], *, include_hidden: bool = False):
    """Build per-object world-space BVHTrees + polygon metadata from evaluated deformed meshes."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    entries = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            if not mesh.polygons:
                continue
            mat_w = eval_obj.matrix_world.copy()
            normal_mat = mat_w.to_3x3().inverted_safe().transposed()
            mats = list(mesh.materials)
            hidden_flags = [is_hidden_material(m, glb_mat_map) for m in mats]
            verts = [mat_w @ v.co for v in mesh.vertices]
            polys = []
            poly_mats = []
            poly_normals = []
            poly_centroids = []
            n_mats = len(mats)
            for poly in mesh.polygons:
                mi = poly.material_index
                if 0 <= mi < n_mats:
                    if not include_hidden and hidden_flags[mi]:
                        continue
                    mat = mats[mi]
                else:
                    mat = None
                polys.append(tuple(poly.vertices))
                poly_mats.append(mat)
                n_w = (normal_mat @ poly.normal).normalized()
                poly_normals.append(n_w)
                poly_centroids.append(mat_w @ poly.center)
            if not polys:
                continue
            bvh = BVHTree.FromPolygons(verts, polys)
            entries.append({
                "obj": obj,
                "bvh": bvh,
                "mats": poly_mats,
                "normals": poly_normals,
                "centroids": poly_centroids,
            })
        finally:
            eval_obj.to_mesh_clear()
    return entries


def ortho_camera_basis(target: Vector, direction, height: float, scale: float):
    direction_v = Vector(direction).normalized()
    cam_loc = target + direction_v * max(height * 8.0, 4.0)
    cam_rot = (target - cam_loc).to_track_quat("-Z", "Y").to_matrix()
    cam_right = cam_rot.col[0].normalized()
    cam_up = cam_rot.col[1].normalized()
    cam_dir = (-cam_rot.col[2]).normalized()
    return cam_loc, cam_right, cam_up, cam_dir, float(scale)


def render_natural_poses_sheet(scene, camera, center, height, armature, objects, pb, outdir: Path, env_python: Path | None) -> Path:
    """Render the 7th standard QA board: qa_natural_poses.png (4-tile contact sheet)."""
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except Exception:
        scene.render.engine = "BLENDER_EEVEE"

    tiles = []
    labels = []

    # Tiles 1-3: 68-degree natural lowered-arm standing pose (settled softly under gravity)
    apply_natural_standing_68_pose(armature, pb, settle_frames=20)
    lo_68, hi_68 = evaluated_mesh_bounds(objects)
    center_68 = (lo_68 + hi_68) * 0.5
    height_68 = max(hi_68.z - lo_68.z, height, 0.1)

    # Height-agnostic upper-body close-up target derived strictly from humanoid bone landmarks
    hips_b = pb.get("hips")
    chest_b = pb.get("chest") or pb.get("spine")
    upper_top = hi_68.z + height_68 * 0.02
    if hips_b is not None:
        upper_bot = (armature.matrix_world @ hips_b.head).z - height_68 * 0.06
    elif chest_b is not None:
        upper_bot = (armature.matrix_world @ chest_b.head).z - height_68 * 0.24
    else:
        upper_bot = lo_68.z + height_68 * 0.44
    upper_target = Vector((center_68.x, center_68.y, 0.5 * (upper_top + upper_bot)))
    upper_scale = max(height_68 * 0.48, min(height_68 * 0.64, (upper_top - upper_bot) * 1.08))

    stand_specs = [
        ("Stand_68_Front", "Stand 68 Front", (0, -1, 0), center_68, height_68 * 1.16),
        ("Stand_68_Upper_Body", "Stand 68 Upper-Body", (0, -1, 0), upper_target, upper_scale),
        ("Stand_68_Back", "Stand 68 Back", (0, 1, 0), center_68, height_68 * 1.16),
    ]
    for fname, label, direction, target, scale in stand_specs:
        path = outdir / f"natural_{fname}.png"
        render_one(scene, camera, center_68, height_68, path, direction, target=target, scale=scale, mode="textured")
        tiles.append(path)
        labels.append(label)

    # Tile 4: Torso-Twist + Raised-Arm Dynamic pose
    apply_dynamic_twist_raised_pose(armature, pb, settle_frames=12)
    lo_dyn, hi_dyn = evaluated_mesh_bounds(objects)
    center_dyn = (lo_dyn + hi_dyn) * 0.5
    height_dyn = max(hi_dyn.z - lo_dyn.z, height, 0.1)
    dyn_path = outdir / "natural_Dynamic_Twist_Raise.png"
    render_one(scene, camera, center_dyn, height_dyn, dyn_path, (0.22, -1, 0.08), target=center_dyn, scale=height_dyn * 1.18, mode="textured")
    tiles.append(dyn_path)
    labels.append("Dynamic Twist+Raise")

    sheet_path = outdir / "qa_natural_poses.png"
    stitch(sheet_path, write_manifest(outdir / "natural_poses.json", sheet_path, tiles, labels, 4), env_python)
    reset_pose(armature)
    return sheet_path


def evaluate_front_render_gates(center: Vector, height: float, armature, objects, pb: dict, front_png: Path, glb_mat_map: dict[str, dict]):
    """Evaluate Cross-Material Skin Parity (sRGB) and Highlight Clipping Ratio on the main studio-lit front render."""
    reset_pose(armature)
    img_rgb = load_png_srgb_rgb(front_png)
    if img_rgb is None:
        empty_skin = {
            "passed": True,
            "status": "skipped_missing_render",
            "reference_region": None,
            "exposed_region_count": 0,
            "median_srgb": None,
            "max_color_delta": 0.0,
            "max_luma_delta": 0.0,
            "max_channel_delta": 0.0,
            "regions": {},
        }
        empty_clip = {
            "passed": True,
            "highlight_clipping_ratio": 0.0,
            "target_max": 0.05,
            "clipped_pixels": 0,
            "foreground_garment_pixels": 0,
            "p95_srgb_luma": 0.0,
            "p95_linear_luma": 0.0,
        }
        return empty_skin, empty_clip

    img_h, img_w = img_rgb.shape[0], img_rgb.shape[1]
    scale = height * 1.16
    cam_loc, cam_right, cam_up, cam_dir, ortho_scale = ortho_camera_basis(center, (0, -1, 0), height, scale)
    span_x = ortho_scale if img_w >= img_h else ortho_scale * (img_w / float(img_h))
    span_y = ortho_scale if img_h >= img_w else ortho_scale * (img_h / float(img_w))

    entries = build_evaluated_scene_bvh(objects, glb_mat_map, include_hidden=False)
    has_separate_garment = any(is_outer_garment_mesh(e["obj"]) for e in entries)

    # Landmarks for classifying exposed bare skin regions on Body
    lhand_p = armature.matrix_world @ pb["lhand"].head if pb.get("lhand") else None
    rhand_p = armature.matrix_world @ pb["rhand"].head if pb.get("rhand") else None
    lla_p = armature.matrix_world @ pb["lla"].head if pb.get("lla") else None
    rla_p = armature.matrix_world @ pb["rla"].head if pb.get("rla") else None
    hips_z = (armature.matrix_world @ pb["hips"].head).z if pb.get("hips") else center.z
    neck_z = (armature.matrix_world @ pb["neck"].head).z if pb.get("neck") else (center.z + height * 0.30)
    hand_radius = max(0.11 * height, 0.14)

    # Project character world bounds to restrict rays cleanly to the character's 2D footprint
    lo, hi = evaluated_mesh_bounds(objects)
    corners = [Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
    px_xs = [int(((c - cam_loc).dot(cam_right) / span_x + 0.5) * img_w) for c in corners]
    px_ys = [int(((c - cam_loc).dot(cam_up) / span_y + 0.5) * img_h) for c in corners]
    x0 = max(0, min(px_xs) - 4)
    x1 = min(img_w - 1, max(px_xs) + 4)
    y0 = max(0, min(px_ys) - 4)
    y1 = min(img_h - 1, max(px_ys) + 4)

    step = 2  # ~384x384 effective density over character footprint (fast & accurate)
    skin_samples: dict[str, list[np.ndarray]] = {}
    skin_mats: dict[str, set[str]] = {}
    garment_pixels_srgb: list[np.ndarray] = []
    all_fg_pixels_srgb: list[np.ndarray] = []

    for iy in range(y0, y1 + 1, step):
        ny = (iy + 0.5) / img_h - 0.5
        row_base = cam_loc + cam_up * (ny * span_y)
        for ix in range(x0, x1 + 1, step):
            nx = (ix + 0.5) / img_w - 0.5
            origin = row_base + cam_right * (nx * span_x)
            best_dist = float("inf")
            best_hit = None
            for e in entries:
                loc, normal, idx, dist = e["bvh"].ray_cast(origin, cam_dir)
                if loc is not None and dist < best_dist:
                    best_dist = dist
                    best_hit = (e, loc, e["normals"][idx], e["mats"][idx])
            if best_hit is None:
                continue
            entry, hit_loc, hit_n, hit_mat = best_hit
            obj = entry["obj"]
            rgb = img_rgb[iy, ix]
            all_fg_pixels_srgb.append(rgb)

            # Classify foreground garment pixels for highlight clipping gate
            mat_is_skin = is_skin_material(hit_mat, glb_mat_map)
            if has_separate_garment:
                if is_outer_garment_mesh(obj) and not mat_is_skin:
                    garment_pixels_srgb.append(rgb)
            else:
                if is_base_body_mesh(obj) and not mat_is_skin:
                    garment_pixels_srgb.append(rgb)

            # Classify front-facing lit exposed bare skin pixels (avoid grazing shadows)
            facing = -hit_n.dot(cam_dir)
            if not mat_is_skin or facing < 0.48:
                continue

            if is_face_mesh(obj):
                region = "face"
            elif is_base_body_mesh(obj):
                near_hand = False
                for hp in (lhand_p, rhand_p):
                    if hp is not None and (hit_loc - hp).length <= hand_radius:
                        near_hand = True
                        break
                if not near_hand and lla_p is not None and lhand_p is not None:
                    seg = lhand_p - lla_p
                    t = max(0.0, min(1.0, (hit_loc - lla_p).dot(seg) / max(seg.length_squared, 1e-8)))
                    if t > 0.55 and (hit_loc - (lla_p + seg * t)).length <= 0.065 * height:
                        near_hand = True
                if not near_hand and rla_p is not None and rhand_p is not None:
                    seg = rhand_p - rla_p
                    t = max(0.0, min(1.0, (hit_loc - rla_p).dot(seg) / max(seg.length_squared, 1e-8)))
                    if t > 0.55 and (hit_loc - (rla_p + seg * t)).length <= 0.065 * height:
                        near_hand = True
                if near_hand:
                    region = "hand"
                elif hit_loc.z < hips_z:
                    region = "body_legs_skin"
                elif hit_loc.z >= neck_z - 0.08 * height:
                    region = "body_neck_skin"
                else:
                    region = "body_torso_arm_skin"
            else:
                mat_label = hit_mat.name if hit_mat else obj.name
                region = f"outfit_skin:{mat_label}"

            skin_samples.setdefault(region, []).append(rgb)
            if hit_mat is not None:
                skin_mats.setdefault(region, set()).add(hit_mat.name)

    # 1. Cross-Material Skin Parity (sRGB)
    min_region_samples = 24
    region_stats: dict[str, dict] = {}
    for region, samples in sorted(skin_samples.items()):
        if len(samples) < min_region_samples:
            continue
        arr = np.asarray(samples, dtype=np.float64)
        lumas = srgb_luma(arr)
        # Use upper-midtone lit pixels (p45..p90 luma) to avoid hair/collar cast shadows & specular peaks
        lo_q, hi_q = np.percentile(lumas, [45.0, 90.0])
        lit_mask = (lumas >= lo_q) & (lumas <= hi_q)
        lit_arr = arr[lit_mask] if int(lit_mask.sum()) >= 10 else arr
        med_srgb = np.median(lit_arr, axis=0)
        med_lin = srgb_to_linear(med_srgb)
        region_stats[region] = {
            "sample_count": int(len(samples)),
            "median_srgb": [round(float(v), 4) for v in med_srgb],
            "median_srgb_255": [int(round(float(v) * 255.0)) for v in med_srgb],
            "median_linear": [round(float(v), 4) for v in med_lin],
            "luma_srgb": round(float(srgb_luma(med_srgb)), 4),
            "materials": sorted(skin_mats.get(region, set())),
        }

    ref_region = "face" if "face" in region_stats else (next(iter(region_stats.keys()), None))
    max_color_delta = 0.0
    max_luma_delta = 0.0
    max_channel_delta = 0.0
    worst_pair = None
    region_names = list(region_stats.keys())
    if ref_region is not None:
        ref_rgb = np.asarray(region_stats[ref_region]["median_srgb"], dtype=np.float64)
        ref_luma = float(region_stats[ref_region]["luma_srgb"])
        for name, info in region_stats.items():
            cur_rgb = np.asarray(info["median_srgb"], dtype=np.float64)
            info["delta_rgb_from_ref"] = round(float(np.linalg.norm(cur_rgb - ref_rgb)), 4)
            info["delta_luma_from_ref"] = round(abs(float(info["luma_srgb"]) - ref_luma), 4)
    for i in range(len(region_names)):
        for j in range(i + 1, len(region_names)):
            a, b = region_names[i], region_names[j]
            rgb_a = np.asarray(region_stats[a]["median_srgb"], dtype=np.float64)
            rgb_b = np.asarray(region_stats[b]["median_srgb"], dtype=np.float64)
            c_delta = float(np.linalg.norm(rgb_a - rgb_b))
            l_delta = abs(float(region_stats[a]["luma_srgb"]) - float(region_stats[b]["luma_srgb"]))
            ch_delta = float(np.max(np.abs(rgb_a - rgb_b)))
            if c_delta > max_color_delta:
                max_color_delta = c_delta
                worst_pair = [a, b]
            max_luma_delta = max(max_luma_delta, l_delta)
            max_channel_delta = max(max_channel_delta, ch_delta)

    if len(region_stats) < 2:
        skin_passed = True
        skin_status = "single_or_no_exposed_skin_region"
    elif max_color_delta > 0.28 or max_luma_delta > 0.20:
        skin_passed = False
        skin_status = "fail_severe_mismatch"
    elif max_color_delta > 0.14 or max_luma_delta > 0.10:
        skin_passed = True
        skin_status = "warning_moderate_delta"
    else:
        skin_passed = True
        skin_status = "ok"

    skin_report = {
        "passed": skin_passed,
        "status": skin_status,
        "reference_region": ref_region,
        "exposed_region_count": len(region_stats),
        "median_srgb": region_stats[ref_region]["median_srgb"] if ref_region else None,
        "max_color_delta": round(max_color_delta, 4),
        "max_luma_delta": round(max_luma_delta, 4),
        "max_channel_delta": round(max_channel_delta, 4),
        "worst_pair": worst_pair,
        "regions": region_stats,
    }

    # 2. Linear-Space Highlight Clipping Gate
    clip_arr = np.asarray(garment_pixels_srgb if garment_pixels_srgb else all_fg_pixels_srgb, dtype=np.float64)
    if clip_arr.size == 0:
        clip_report = {
            "passed": True,
            "highlight_clipping_ratio": 0.0,
            "target_max": 0.05,
            "clipped_pixels": 0,
            "foreground_garment_pixels": 0,
            "p95_srgb_luma": 0.0,
            "p95_linear_luma": 0.0,
            "used_fallback_all_fg": not bool(garment_pixels_srgb),
        }
    else:
        luma_s = srgb_luma(clip_arr)
        lin_arr = srgb_to_linear(clip_arr)
        luma_lin = 0.2126 * lin_arr[:, 0] + 0.7152 * lin_arr[:, 1] + 0.0722 * lin_arr[:, 2]
        min_ch = np.min(clip_arr, axis=1)
        clipped = (min_ch >= 0.97) | (luma_s >= 0.975)
        ratio = float(np.mean(clipped))
        clip_report = {
            "passed": ratio < 0.05,
            "highlight_clipping_ratio": round(ratio, 6),
            "target_max": 0.05,
            "clipped_pixels": int(np.sum(clipped)),
            "foreground_garment_pixels": int(len(clip_arr)),
            "p95_srgb_luma": round(float(np.percentile(luma_s, 95.0)), 4),
            "p95_linear_luma": round(float(np.percentile(luma_lin, 95.0)), 4),
            "used_fallback_all_fg": not bool(garment_pixels_srgb),
        }

    return skin_report, clip_report


def audit_xyz(point):
    return [round(float(coordinate), 6) for coordinate in point]


def audit_components(count, edges):
    """Label the connected components of an indexed (possibly induced) graph."""
    labels = np.arange(count, dtype=np.int32)
    a, b = edges.T
    while True:
        lo = np.minimum(labels[a], labels[b])
        hi = np.maximum(labels[a], labels[b])
        merge = lo != hi
        if not merge.any():
            return labels
        np.minimum.at(labels, hi[merge], lo[merge])
        while not np.array_equal(labels, labels[labels]):
            labels = labels[labels]


class RigAuditMesh:
    def __init__(self, obj, bones):
        self.obj = obj
        self.name = obj.name
        self.module = obj.name.lower().split('__', 1)[0].split('.', 1)[0]
        self.mesh = obj.data
        self.points = self.world_points(self.mesh.vertices)
        groups = {group.index: group.name for group in obj.vertex_groups if group.name in bones}
        self.weights = []
        for vertex in self.mesh.vertices:
            row = {groups[g.group]: float(g.weight) for g in vertex.groups if g.group in groups and g.weight > 1e-6}
            total = sum(row.values())
            self.weights.append({name: weight / total for name, weight in row.items()} if total else {})
        self._topology = None

    def world_points(self, coordinates):
        local = np.empty(len(coordinates) * 3, dtype=np.float32)
        coordinates.foreach_get('co', local)
        world = np.asarray(self.obj.matrix_world, dtype=np.float64)
        return local.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]

    def topology(self):
        """Use real surface edges and stitch only unambiguous, exact glTF split seams.

        A seam needs a matching boundary edge and identical endpoint skin weights.
        Proximity or a single coincident point cannot join independent shoes/islands.
        """
        if self._topology is not None:
            return self._topology
        edges = np.empty(len(self.mesh.edges) * 2, dtype=np.int32)
        self.mesh.edges.foreach_get('vertices', edges)
        edges = edges.reshape(-1, 2)
        loops = np.empty(len(self.mesh.loops), dtype=np.int32)
        self.mesh.loops.foreach_get('edge_index', loops)
        face_uses = np.bincount(loops, minlength=len(edges))
        boundary = edges[face_uses == 1]
        stitch, sewn = [], []
        if len(boundary):
            vertices, inverse = np.unique(boundary, return_inverse=True)
            _, point_ids = np.unique(self.points[vertices], axis=0, return_inverse=True)
            ends = point_ids.reshape(-1)[inverse.reshape(-1, 2)]
            # Order both indices by the same geometric endpoint.
            ordered = np.where((ends[:, :1] <= ends[:, 1:]), boundary, boundary[:, ::-1])
            keys = np.sort(ends, axis=1)
            _, ids, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
            ids = ids.reshape(-1)
            paired = np.flatnonzero((counts[ids] == 2) & (keys[:, 0] != keys[:, 1]))
            paired = paired[np.argsort(ids[paired])]
            for i, j in paired.reshape(-1, 2):
                a, b = map(int, ordered[i])
                c, d = map(int, ordered[j])
                if self.weights[a] == self.weights[c] and self.weights[b] == self.weights[d]:
                    stitch.extend(((a, c), (b, d)))
                    sewn.append((a, b))
        surface = edges[face_uses > 0]
        interior = edges[face_uses == 2]
        if stitch:
            surface = np.vstack((surface, np.asarray(stitch, dtype=np.int32)))
            interior = np.vstack((interior, np.asarray(sewn, dtype=np.int32)))
        labels = audit_components(len(self.points), surface)
        self._topology = (surface, interior, labels)
        return self._topology


def audit_polyline(points, joints):
    """Return distance and segment index for the closest point on a rest polyline."""
    best = np.full(len(points), np.inf)
    segment = np.zeros(len(points), dtype=np.int32)
    for index, (start, end) in enumerate(zip(joints, joints[1:])):
        axis = end - start
        rel = points - start
        t = np.clip(np.einsum('ij,j->i', rel, axis) / max(float(axis @ axis), 1e-20), 0.0, 1.0)
        residual = rel - t[:, None] * axis
        squared = np.einsum('ij,ij->i', residual, residual)
        nearer = squared < best
        best[nearer] = squared[nearer]
        segment[nearer] = index
    return np.sqrt(best), segment


def audit_landmarks(armature, objects):
    humanoid = get_humanoid_pose_bones(armature)
    for side, prefix in (('left', 'l'), ('right', 'r')):
        for kind in ('toes', 'eye'):
            humanoid[prefix + kind] = find_humanoid_pose_bone(
                armature, f'{side}_{kind}', (f'J_Bip_{prefix.upper()}_{kind.title()}',)
            )
    sites = {key: np.array(armature.matrix_world @ bone.bone.head_local) for key, bone in humanoid.items() if bone}
    pair = next(((a, b) for a, b in (('lua', 'rua'), ('lfoot', 'rfoot')) if {a, b} <= sites.keys()), None)
    width = sites[pair[0]] - sites[pair[1]] if pair else np.zeros(3)
    width[2] = 0.0
    lateral = width / max(np.linalg.norm(width), 1e-12)
    front = np.cross(lateral, (0.0, 0.0, 1.0))
    head_span = max(
        (float(np.ptp(mesh.points[:, 2])) for mesh in objects if is_face_mesh(mesh.obj)),
        default=0.45 * np.linalg.norm(sites.get('head', np.zeros(3)) - sites.get('hips', np.zeros(3))),
    )
    return humanoid, sites, lateral, front, head_span


def audit_zone(point, sites, lateral, front, head_span):
    origin = sites['hips']
    levels = (
        ('head', sites.get('neck', sites['head'])[2]),
        ('upper torso', sites.get('chest', sites['head'])[2]),
        ('waist/torso', origin[2]),
        ('hip/thigh', np.mean([sites[k][2] for k in ('lll', 'rll')])),
        ('shin', np.mean([sites[k][2] for k in ('lfoot', 'rfoot')])),
        ('foot', -np.inf),
    )
    zone = next(label for label, z in levels if point[2] >= z)
    x, depth = (point - origin) @ lateral, (point - origin) @ front
    if zone in {'upper torso', 'waist/torso'} and {'lua', 'rua'} <= sites.keys():
        shoulder_half_span = 0.5 * abs((sites['lua'] - sites['rua']) @ lateral)
        if abs(x) > shoulder_half_span:
            zone = 'arm/sleeve'
    side = 'left' if x > 0.1 * head_span else 'right' if x < -0.1 * head_span else 'center'
    depth_region = 'front' if depth > 0.1 * head_span else 'back' if depth < -0.1 * head_span else 'mid-depth'
    return f'{side} {depth_region} {zone}'


def evaluate_mesh_weight_cliff_edges(meshes, sites, lateral, front, head_span, highlights):
    """Measure normalized weight transfer once for the legacy gate and audit breakdown."""
    legacy_threshold, threshold = 0.50, 0.45
    per_mesh, groups = {}, {}
    total_cliffs = 0
    global_worst, global_score = None, -1.0
    for mesh in meshes:
        legacy_mesh = not (is_base_body_mesh(mesh.obj) or is_face_mesh(mesh.obj))
        _, interior, labels = mesh.topology()
        shell_ids, shell_index, shell_sizes = np.unique(labels, return_inverse=True, return_counts=True)
        shell_index = shell_index.reshape(-1)
        cliff_count = 0
        marked = highlights.setdefault(mesh.name, set())
        worst, worst_score = None, -1.0
        for a, b in interior:
            wa, wb = mesh.weights[a], mesh.weights[b]
            if wa == wb:
                continue
            changes = {name: wa.get(name, 0.0) - wb.get(name, 0.0) for name in wa.keys() | wb.keys()}
            bone_jump = max(map(abs, changes.values()))
            l1_jump = sum(map(abs, changes.values()))
            score = max(bone_jump, 0.5 * l1_jump)
            if legacy_mesh and score > legacy_threshold:
                cliff_count += 1
            if score <= threshold and score <= worst_score:
                continue
            mid = (mesh.points[a] + mesh.points[b]) * 0.5
            shell = int(shell_index[a])
            sample = {
                'mesh': mesh.name, 'edge_vertices': [int(a), int(b)], 'max_bone_jump': round(bone_jump, 4),
                'half_l1_jump': round(0.5 * l1_jump, 4), 'l1_jump': round(l1_jump, 4),
                'shell_id': shell, 'shell_vertices': int(shell_sizes[shell]), 'midpoint_xyz': audit_xyz(mid),
                'bones_a': {name: round(w, 3) for name, w in wa.items()},
                'bones_b': {name: round(w, 3) for name, w in wb.items()},
            }
            if score > worst_score:
                worst, worst_score = sample, score
            if score > threshold:
                marked.update((int(a), int(b)))
                # Measure the largest actual loss/gain, even when both vertices share a dominant bone.
                loss = min((name for name in changes if changes[name] > 0), key=lambda n: (-changes[n], n), default=None)
                gain = min((name for name in changes if changes[name] < 0), key=lambda n: (changes[n], n), default=None)
                pair = tuple(sorted((loss or '(unweighted)', gain or '(unweighted)')))
                zone = audit_zone(mid, sites, lateral, front, head_span)
                group = groups.setdefault((mesh.name, zone, pair), {'count': 0, 'score': -1.0})
                group['count'] += 1
                if score > group['score']:
                    group.update(score=score, worst_edge=sample)
        if not legacy_mesh:
            continue
        total_cliffs += cliff_count
        per_mesh[mesh.name] = {
            'shells': len(shell_ids), 'interior_edges_checked': len(interior), 'cliff_edges': cliff_count,
            'cliff_ratio': round(cliff_count / max(len(interior), 1), 6), 'worst_edge': worst,
        }
        if worst_score > global_score:
            global_worst, global_score = worst, worst_score
    breakdown = [
        {'mesh': mesh, 'zone': zone, 'bone_pair': list(pair), 'edge_count': row['count'],
         'max_jump': round(row['score'], 6), 'worst_edge': row['worst_edge']}
        for (mesh, zone, pair), row in sorted(groups.items(), key=lambda item: (-item[1]['count'], item[0]))
    ]
    return (
        {'threshold': legacy_threshold, 'total_cliff_edges': total_cliffs, 'per_mesh': per_mesh, 'worst_edge': global_worst},
        {'threshold': threshold, 'total_cliff_edges': sum(row['edge_count'] for row in breakdown), 'groups': breakdown},
    )


def audit_spring_chains(armature, meshes, doc, parents, sites, front, head_span, report, highlights):
    extensions = doc.get('extensions', {})
    spring_bone = extensions.get('VRMC_springBone', {})
    raw_springs = spring_bone.get('springs', [])
    live_springs = armature.data.vrm_addon_extension.spring_bone1.springs
    nodes = doc.get('nodes', [])
    human = extensions.get('VRMC_vrm', {}).get('humanoid', {}).get('humanBones', {})
    arm_nodes = {human[name]['node'] for name in ('leftLowerArm', 'rightLowerArm', 'leftHand', 'rightHand') if name in human}
    groups = spring_bone.get('colliderGroups', [])
    colliders = spring_bone.get('colliders', [])
    drapery = {'sleeveforearm', 'skirt', 'pendant', 'hairornament'}
    cos_limit = math.cos(math.radians(32.0))
    coverage = {'secondary_chains': 0, 'weighted_vertices': 0, 'drapery_chains': 0,
                'spring_bindings': 0, 'gravity_joints': 0, 'unweighted_chains': []}
    chains, owners, families = {}, defaultdict(list), defaultdict(list)
    thigh_span = float(np.mean([np.linalg.norm(sites[key] - sites['hips']) for key in ('lll', 'rll')]))
    arm_spans = [np.linalg.norm(sites[side + 'la'] - sites[side + 'hand']) for side in ('l', 'r')
                 if {side + 'la', side + 'hand'} <= sites.keys()]

    for i, spring in enumerate(raw_springs):
        name = spring.get('name') or f'spring[{i}]'
        joints = spring.get('joints', [])
        invalid_gravity = []
        for index, joint in enumerate(joints[:-1]):
            if joint.get('gravityPower', 0) <= 0:
                continue
            coverage['gravity_joints'] += 1
            direction = joint.get('gravityDir', (0.0, -1.0, 0.0))
            if (not isinstance(direction, (list, tuple)) or len(direction) != 3 or
                    any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in direction) or direction[1] >= 0):
                invalid_gravity.append({'joint_index': index, 'gravity_dir_gltf': direction if finite(direction) else str(direction)})
        if invalid_gravity:
            report('error', 'spring_gravity_direction', {'spring': name, 'joints': invalid_gravity},
                   'Set active gravity to a downward vector in glTF Y-up space and check the Blender-to-glTF conversion.')

        first_node = joints[0].get('node') if joints else None
        first_name = nodes[first_node].get('name', '') if type(first_node) is int and 0 <= first_node < len(nodes) else ''
        label = name if name.startswith('SEC_') else first_name
        if not label.startswith('SEC_'):
            continue
        family = label.split('_')[1].lower()
        live = live_springs[i] if i < len(live_springs) else None
        bones = [armature.data.bones.get(j.node.bone_name) for j in live.joints] if live else []
        if (len(bones) != len(joints) or len(bones) < 2 or not all(bones) or
                (spring.get('name') and live.vrm_name != name)):
            report('error', 'secondary_chain_import', {'spring': name, 'exported_joints': len(joints)},
                   'Resolve every exported spring joint to its imported armature bone before auditing the skin.')
            continue
        points = np.array([armature.matrix_world @ bone.head_local for bone in bones])
        deltas = np.diff(points, axis=0)
        lengths = np.linalg.norm(deltas, axis=1)
        if np.any(lengths <= head_span * 1e-6):
            report('error', 'degenerate_secondary_segment',
                   {'spring': name, 'segments': np.flatnonzero(lengths <= head_span * 1e-6).tolist()},
                   'Remove coincident joints and rebuild the chain through distinct points on its own part.')
            continue
        coverage['secondary_chains'] += 1
        for bone in bones[:-1]:
            owners[bone.name].append(i)
        if bones[-1].name.startswith('SEC_'):
            owners[bones[-1].name].append(i)

        # Segment length and the simulated collision spheres give an independent
        # scale for the tube. Long/tessellation-sparse chains do not gain radius
        # proportional to their entire length.
        hit = np.array([max(0.0, float(j.get('hitRadius', 0))) for j in joints[:-1]])
        landmark_span = thigh_span if family in {'skirt', 'pendant'} else head_span
        if family.startswith('sleeve') and arm_spans:
            landmark_span = float(np.mean(arm_spans))
        tube_core = np.maximum(2.0 * hit, np.clip(lengths, 0.12 * landmark_span, 0.35 * landmark_span))
        chains[i] = (name, points, tube_core)
        families[family].append(i)

        if family in drapery:
            coverage['drapery_chains'] += 1
            directions = deltas / lengths[:, None]
            down = -directions[:, 2]
            bends = np.r_[1.0, np.einsum('ij,ij->i', directions[:-1], directions[1:])]
            radial = points[0] - sites['hips']
            radial[2] = 0.0
            radial /= max(np.linalg.norm(radial), 1e-12)
            radial_motion = directions @ radial
            inward = radial_motion < -0.35
            active = np.array([j.get('gravityPower', 0) > 0 for j in joints[:-1]])
            # Constant outward flare is native to A-line garments. The physics
            # risk is an inward bias, fold-back, or an abrupt near-horizontal turn.
            off_axis = down < cos_limit
            continuing_flare = (radial_motion > 0) & np.r_[False, radial_motion[:-1] > 0]
            abrupt = (bends < cos_limit) & (~continuing_flare | (family == 'sleeveforearm'))
            hooked = off_axis & ((inward & (family in {'sleeveforearm', 'skirt'})) | (down < 0.0))
            for segment in np.flatnonzero(active & (abrupt | hooked)):
                report('warning', 'drapery_rest_axis', {
                    'spring': name, 'segment': int(segment), 'bone': bones[segment].name,
                    'tilt_from_down_deg': round(math.degrees(math.acos(np.clip(down[segment], -1, 1))), 2),
                    'bend_from_previous_deg': round(math.degrees(math.acos(np.clip(bends[segment], -1, 1))), 2),
                    'start_xyz': audit_xyz(points[segment]), 'end_xyz': audit_xyz(points[segment + 1]),
                    'inward': bool(inward[segment]),
                }, 'Trace the rest axis on its own suspended shell and verify the settled drape with the limb lowered.')

        if family != 'sideburn':
            continue
        chest = sites.get('chest', sites['hips'])
        neck_z = sites.get('neck', sites['head'])[2]
        chest_samples = []
        for a, b in zip(points, points[1:]):
            if max(a[2], b[2]) < sites['hips'][2] or min(a[2], b[2]) > neck_z:
                continue
            if a[2] != b[2]:
                fractions = np.clip((np.array([sites['hips'][2], neck_z]) - a[2]) / (b[2] - a[2]), 0, 1)
                chest_samples.extend(a + f * (b - a) for f in fractions)
            else:
                chest_samples.extend((a, b))
        if not any((point - chest) @ front > 0.02 * head_span for point in chest_samples):
            continue
        bound = []
        seen = set()
        for group_index in spring.get('colliderGroups', []):
            if type(group_index) is not int or not 0 <= group_index < len(groups):
                continue
            group = groups[group_index]
            for index in group.get('colliders', []):
                if type(index) is not int or not 0 <= index < len(colliders) or index in seen:
                    continue
                seen.add(index)
                node = colliders[index].get('node')
                ancestor = node
                while ancestor is not None and ancestor not in arm_nodes:
                    ancestor = parents.get(ancestor)
                if ancestor in arm_nodes and type(node) is int and 0 <= node < len(nodes):
                    bound.append({'group': group.get('name'), 'collider_index': index, 'node': nodes[node].get('name', node)})
        coverage['spring_bindings'] += len(seen)
        if bound:
            report('warning', 'sideburn_collider_sandwich', {'spring': name, 'forearm_hand_colliders': bound},
                   'Exclude forearm/hand backing from the front-chest lock. Probe hands crossing the chest with its torso colliders active.')

    # Pleat/lock arrays intentionally share weight near adjacent axes. Measure
    # spacing on the rig so a broad flare gets proportionate radial support.
    for family in ('skirt', 'bobhair'):
        neighbors = families[family]
        if len(neighbors) < 2:
            continue
        for index in neighbors:
            _, points, core = chains[index]
            mids = (points[:-1] + points[1:]) * 0.5
            distances = [audit_polyline(mids, chains[other][1])[0] for other in neighbors if other != index]
            nearest = np.minimum.reduce(distances)
            core[:] = np.maximum(core, 0.55 * nearest)

    evaluated_chains = set()
    for mesh in meshes:
        samples, unbound = defaultdict(list), {}
        for vertex, weights in enumerate(mesh.weights):
            influence = defaultdict(float)
            for bone, weight in weights.items():
                if weight > 0.15 and bone.startswith('SEC_') and bone not in owners:
                    unbound.setdefault(bone, vertex)
                for index in owners.get(bone, ()):
                    influence[index] += weight
            for index, weight in influence.items():
                if weight > 0.15:
                    samples[index].append((vertex, weight))
        if unbound:
            report('warning', 'unbound_secondary_skinning', {'mesh': mesh.name, 'bone_sample_vertices': unbound},
                   'Check whether these secondary groups lost their exported SpringBone chain or were deliberately authored as rigid attachments.')
        for index, weighted in samples.items():
            name, points, tube_core = chains[index]
            evaluated_chains.add(index)
            coverage['weighted_vertices'] += len(weighted)
            vertices = np.asarray([vertex for vertex, _ in weighted], dtype=np.int32)
            distances, segments = audit_polyline(mesh.points[vertices], points)
            limits = 1.5 * tube_core
            if 'sleeveforearm' in name.lower():
                limits = np.maximum(limits, 0.175)
            # Enlarge around supported core samples only. A wholly misplaced
            # island cannot bootstrap its own outliers into the fitted envelope.
            for segment in range(len(limits)):
                core = distances[(segments == segment) & (distances <= tube_core[segment])]
                if core.size:
                    limits[segment] = max(limits[segment], 2.0 * float(np.median(core)))
            ratio = distances / limits[segments]
            outside = ratio > 1.0
            if outside.any():
                highlights[mesh.name].update(vertices[outside].tolist())
                worst = int(np.argmax(ratio))
                vertex, weight = weighted[worst]
                report('warning', 'secondary_chain_reach', {
                    'spring': name, 'mesh': mesh.name, 'vertices_outside': int(outside.sum()),
                    'vertex': vertex, 'chain_weight': round(weight, 4), 'segment': int(segments[worst]),
                    'component': int(mesh.topology()[2][vertex]),
                    'vertex_xyz': audit_xyz(mesh.points[vertex]), 'distance_m': round(float(distances[worst]), 6),
                    'envelope_m': round(float(limits[segments[worst]]), 6),
                }, 'Inspect the sampled vertex shell and competing domains. Refit or reassign on the owning surface before normalizing weights.')
    coverage['unweighted_chains'] = [chains[i][0] for i in sorted(chains.keys() - evaluated_chains)]
    return coverage


def audit_cross_limb(meshes, humanoid, sites, lateral, report):
    sides = ('l', 'r')
    ankle_mid = 0.5 * (sites['lfoot'] + sites['rfoot'])
    signed_span = (sites['lfoot'] - sites['rfoot']) @ lateral
    if signed_span < 0.0:
        lateral = -lateral
    span = abs(signed_span)
    knee_z = min(sites[side + 'll'][2] for side in sides)
    shin = min(np.linalg.norm(sites[side + 'll'] - sites[side + 'foot']) for side in sides)
    distal_z = max(sites[side + 'foot'][2] for side in sides) + 0.20 * shin
    leg_names = [{humanoid[side + key].name for key in ('ul', 'll', 'foot', 'toes') if humanoid.get(side + key)} for side in sides]
    foot_names = [{humanoid[side + key].name for key in ('foot', 'toes') if humanoid.get(side + key)} for side in sides]
    axes = [np.array([sites[side + 'll'], sites[side + 'foot'], sites.get(side + 'toes', sites[side + 'foot'])]) for side in sides]
    coverage = {'shells_with_leg_weights': 0, 'assigned_shells': 0, 'ambiguous_shells': 0,
                'shells_without_leg_ownership': 0, 'distal_shells': 0}
    if min(span, shin) <= 1e-8:
        report('error', 'degenerate_leg_landmarks', {'ankle_span_m': float(span), 'shin_length_m': float(shin)},
               'Restore distinct knee and ankle landmarks before determining geometric side.')
        return coverage
    for mesh in meshes:
        below = mesh.points[:, 2] < knee_z
        if not below.any():
            continue
        edges, _, _ = mesh.topology()
        low_edges = edges[below[edges].all(axis=1)]
        low_ids = np.unique(low_edges)
        if not len(low_ids):
            continue
        totals = np.array([[sum(mesh.weights[i].get(bone, 0.0) for bone in names) for names in leg_names] for i in low_ids])
        if not np.any(totals > 0.05):
            continue
        points = mesh.points[low_ids]
        coords = (points - ankle_mid) @ lateral
        distances = np.column_stack([audit_polyline(points, axis)[0] for axis in axes])
        # Seeds are confidently closer to one limb's knee/ankle/toe axis, away
        # from the sagittal bisector. The shell, not each vertex's sign, owns the side.
        core = np.column_stack((coords > 0.22 * span, coords < -0.22 * span))
        core &= (distances[:, ::-1] - distances) > 0.20 * span
        compact_edges = np.searchsorted(low_ids, low_edges)
        labels = audit_components(len(low_ids), compact_edges)
        order = np.argsort(labels, kind='stable')
        ranges = np.flatnonzero(np.diff(labels[order])) + 1
        for local in np.split(order, ranges):
            if not np.any(totals[local] > 0.05):
                continue
            coverage['shells_with_leg_weights'] += 1
            if not np.any(totals[local].sum(axis=1) > 0.50):
                coverage['shells_without_leg_ownership'] += 1
                continue
            votes = core[local].sum(axis=0)
            side = int(np.argmax(votes))
            if not votes[side] or votes[side] < 4 * votes[1 - side]:
                coverage['ambiguous_shells'] += 1
                continue
            coverage['assigned_shells'] += 1
            opposite = totals[local, 1 - side]
            contaminated = opposite > 0.05 + 1e-7
            if contaminated.any():
                sample = local[int(np.argmax(opposite))]
                vertex = int(low_ids[sample])
                report('error', 'cross_limb_skin_weights', {
                    'mesh': mesh.name, 'component': int(low_ids[labels[sample]]), 'side': ('left', 'right')[side],
                    'vertices': int(contaminated.sum()), 'vertex': vertex, 'vertex_xyz': audit_xyz(mesh.points[vertex]),
                    'opposite_weight': round(float(totals[sample, 1 - side]), 6), 'weights': mesh.weights[vertex],
                }, 'Assign the connected leg or shoe shell to its landmark-defined limb, then transfer/normalize only within that domain.')

        # Seed the anatomical feet, then look for a connecting path anywhere
        # below the knees. Pants joined above the knees remain separate here.
        distal = points[:, 2] < distal_z
        support = []
        for side in range(2):
            seeds = np.flatnonzero(distal & core[:, side] & (distances[:, side] < max(0.70 * span, 0.15 * shin)))
            support.append({int(labels[j]): int(j) for j in seeds
                            if sum(mesh.weights[low_ids[j]].get(bone, 0.0) for bone in foot_names[side]) > 0.5})
        coverage['distal_shells'] += len(support[0].keys() | support[1].keys())
        crossing_edges = compact_edges[np.prod(coords[compact_edges], axis=1) <= 0]
        for component in sorted(support[0].keys() & support[1].keys()):
            crossings = crossing_edges[labels[crossing_edges[:, 0]] == component]
            report('error', 'shoe_gap_topology_bridge', {
                'mesh': mesh.name, 'component': int(low_ids[component]), 'crossing_edges': len(crossings),
                'edge_vertices': low_ids[crossings[:4]].tolist(),
                'foot_core_vertices': [int(low_ids[seed[component]]) for seed in support],
            }, 'Trace the connected path between both foot cores. Remove only the joining geometry and recheck each intact shoe shell.')
    return coverage


def audit_face_expressions(armature, meshes, doc, sites, head_span, spec, report):
    """Validate serialized bindings and sum their real per-vertex morph deltas."""
    expressions = doc.get('extensions', {}).get('VRMC_vrm', {}).get('expressions', {})
    live = armature.data.vrm_addon_extension.vrm1.expressions
    live_presets = live.preset.name_to_expression_dict()
    live_custom = {item.custom_name: item for item in live.custom}
    models = {mesh.name: mesh for mesh in meshes}
    faces = [mesh for mesh in meshes if is_face_mesh(mesh.obj) and mesh.mesh.shape_keys]
    native = {key.name for mesh in faces for key in mesh.mesh.shape_keys.key_blocks if key.name.startswith('Fcl_')}
    coverage = {'face_meshes_with_keys': len(faces), 'expressions_checked': 0, 'neutral_blink_comparisons': 0}
    eye_span = np.linalg.norm(sites['leye'] - sites['reye']) if {'leye', 'reye'} <= sites.keys() else 0.35 * head_span
    face_scale = max(float(eye_span), 0.15 * head_span)
    epsilon = 1e-6 * face_scale
    basis_cache, delta_cache = {}, {}
    face_names = {mesh.name for mesh in faces}
    presets, customs = {}, {}

    def delta(mesh, key):
        token = (mesh.name, key.name)
        if token not in delta_cache:
            if mesh.name not in basis_cache:
                basis_cache[mesh.name] = mesh.world_points(mesh.mesh.shape_keys.reference_key.data)
            delta_cache[token] = mesh.world_points(key.data) - basis_cache[mesh.name]
        return delta_cache[token]

    for category, runtime, previews in (('preset', live_presets, presets), ('custom', live_custom, customs)):
        for name, expr in expressions.get(category, {}).items():
            controller = runtime.get(name)
            live_binds = controller.morph_target_binds if controller is not None else ()
            drives = []
            for i, bind in enumerate(expr.get('morphTargetBinds', [])):
                node, index, weight = bind.get('node'), bind.get('index'), bind.get('weight')
                nodes = doc.get('nodes', [])
                mesh_index = nodes[node].get('mesh') if type(node) is int and 0 <= node < len(nodes) else None
                raw_meshes = doc.get('meshes', [])
                primitives = raw_meshes[mesh_index].get('primitives', []) if type(mesh_index) is int and 0 <= mesh_index < len(raw_meshes) else []
                imported = live_binds[i] if i < len(live_binds) else None
                model = models.get(imported.node.mesh_object_name) if imported else None
                keys = model.mesh.shape_keys.key_blocks if model and model.mesh.shape_keys else None
                key = keys.get(imported.index) if keys is not None else None
                valid = (type(index) is int and index >= 0 and primitives and
                         all(index < len(primitive.get('targets', [])) for primitive in primitives) and
                         isinstance(weight, (float, int)) and 0 <= weight <= 1 and
                         key is not None and keys.find(key.name) == index + 1)
                if not valid:
                    report('error', 'invalid_expression_bind', {'category': category, 'expression': name, 'bind_index': i,
                           'node': node, 'target_index': index, 'weight': weight if finite(weight) else str(weight)},
                           'Restore the intended exported morph target and verify that a fresh import resolves the same mesh and key index.')
                elif weight > 0.0:
                    drives.append((model, key, float(weight)))
            # Keep bindings to makeup/accessory meshes for the expression strip.
            previews[name] = drives
            if not drives:
                continue
            coverage['expressions_checked'] += 1
            per_face = defaultdict(list)
            for model, key, weight in drives:
                if model.name in face_names:
                    per_face[model.name].append((key, weight))
            for mesh_name, targets in per_face.items():
                mesh = models[mesh_name]
                parts = [delta(mesh, key) for key, _ in targets]
                if not all(np.isfinite(part).all() for part in parts):
                    report('error', 'nonfinite_expression_target', {'expression': name, 'mesh': mesh_name,
                           'keys': [key.name for key, _ in targets]}, 'Repair the offending shape-key coordinates and export again.')
                    continue
                composed = sum(part * weight for part, (_, weight) in zip(parts, targets))
                motion = np.linalg.norm(composed, axis=1)
                keys = [key.name for key, _ in targets]
                if motion.max() <= epsilon:
                    if name.lower() != 'neutral' and not (expr.get('materialColorBinds') or expr.get('textureTransformBinds')):
                        report('warning', 'degenerate_expression', {'expression': name, 'mesh': mesh_name, 'keys': keys},
                               'Replace zero or cancelling bindings with an effective facial target and preview the complete expression.')
                    continue
                if len(parts) > 1:
                    strongest = np.maximum.reduce([np.linalg.norm(part, axis=1) for part in parts])
                    stacked = (motion > 1.50 * strongest) & (motion > 0.15 * face_scale)
                    if stacked.any():
                        vertex = int(np.argmax(np.where(stacked, motion, 0)))
                        report('warning', 'expression_layer_overshoot', {'expression': name, 'mesh': mesh_name, 'keys': keys,
                               'vertex': vertex, 'vertices': int(stacked.sum()),
                               'relative_to_largest_target': round(float(motion[vertex] / strongest[vertex]), 4)},
                               'Isolate facial channels and compare the summed expression against each full target in the affected region.')
                edges, _, _ = mesh.topology()
                if not len(edges):
                    continue
                left, right = edges.T
                rest_edges = basis_cache[mesh_name][left] - basis_cache[mesh_name][right]
                rest_len = np.linalg.norm(rest_edges, axis=1)
                gradient = composed[left] - composed[right]
                posed_len = np.linalg.norm(rest_edges + gradient, axis=1)
                # A rigid translation or normal VRoid eyelid/lip opening (4-5x) cannot trigger a
                # spike. Require a large absolute motion AND an extreme torn-edge stretch (>7.5x).
                spikes = ((rest_len > epsilon) & (posed_len > 7.5 * rest_len) &
                          (np.linalg.norm(gradient, axis=1) > 0.14 * face_scale) &
                          (np.maximum(motion[left], motion[right]) > 0.55 * face_scale))
                if spikes.any():
                    strain = np.divide(posed_len, rest_len, out=np.zeros_like(rest_len), where=spikes)
                    edge = int(np.argmax(strain))
                    report('warning', 'expression_displacement_spike', {'expression': name, 'mesh': mesh_name, 'keys': keys,
                           'edges': int(spikes.sum()), 'edge_vertices': edges[edge].tolist(),
                           'rest_length_m': round(float(rest_len[edge]), 6), 'posed_length_m': round(float(posed_len[edge]), 6),
                           'edge_stretch_ratio': round(float(strain[edge]), 4)},
                           'Inspect this edge on Basis and at full expression weight. Repair its deltas or remove the conflicting bind.')

    for name, key in (('blink', 'Fcl_EYE_Close'), ('happy', 'Fcl_ALL_Joy'), ('surprised', 'Fcl_ALL_Surprised')):
        exported = expressions.get('preset', {}).get(name, {})
        if key in native and not (presets.get(name) or exported.get('materialColorBinds') or exported.get('textureTransformBinds')):
            report('warning', 'missing_face_expression_driver', {'expression': name, 'available_native_key': key},
                   'Bind the available facial target to its intended VRM preset when that action is part of the performance.')
    configured = spec.get('vrm_expressions') or {}
    if configured.get('enabled', True) and faces:
        for name, definition in (configured.get('custom') or {}).items():
            requested = {key for key, weight in (definition.get('binds') or {}).items() if float(weight) > 0}
            missing = requested - {key.name for model, key, _ in customs.get(name, []) if model.name in face_names}
            if missing:
                report('error', 'missing_spec_expression_target', {'expression': name, 'missing_keys': sorted(missing)},
                       'Resolve the declared Face keys and re-export the spec so the intended binds survive import.')

    # Closure correlated with the inverse of an authored neutral displacement
    # is observable drift. The original Basis cannot be reconstructed if all
    # keys, including the neutral reference, were re-authored together.
    for mesh in faces:
        keys = mesh.mesh.shape_keys.key_blocks
        close_key = keys.get('Fcl_EYE_Close')
        if close_key is None:
            continue
        close = delta(mesh, close_key)
        neutral_binds = [(key, weight) for model, key, weight in presets.get('neutral', []) if model.name == mesh.name]
        if not neutral_binds:
            neutral_key = keys.get('Fcl_ALL_Neutral')
            if neutral_key is not None:
                neutral_binds = [(neutral_key, 1.0)]
        if not neutral_binds:
            continue
        neutral = sum(delta(mesh, key) * weight for key, weight in neutral_binds)
        magnitude = np.linalg.norm(close, axis=1)
        mask = magnitude > max(epsilon, 0.20 * magnitude.max())
        closing, reopening = close[mask].ravel(), neutral[mask].ravel()
        if not len(closing) or np.linalg.norm(reopening) <= epsilon:
            continue
        coverage['neutral_blink_comparisons'] += 1
        dot = -float(closing @ reopening)
        projection = dot / float(closing @ closing)
        similarity = dot / (np.linalg.norm(closing) * np.linalg.norm(reopening))
        if projection > 0.10 and similarity > 0.90:
            report('warning', 'blink_neutral_drift', {'mesh': mesh.name, 'close_key': close_key.name,
                   'neutral_keys': [key.name for key, _ in neutral_binds], 'sample_vertices': int(mask.sum()),
                   'reopening_in_close_units': round(projection, 4), 'inverse_direction_similarity': round(float(similarity), 4)},
                   'Compare Basis, authored neutral and full blink against the sculpted eyes. Remove unintended eyelid offsets from the Basis and retest the bind.')

    wink = next((binds for name, binds in customs.items() if ''.join(c for c in name.lower() if c.isalpha()) in {'winkleft', 'winkl'} and binds), [])
    previews = [('Neutral', []), ('Blink', presets.get('blink', [])),
                ('Wink (L)', wink or presets.get('blinkLeft', [])),
                ('Happy / Joy', presets.get('happy', [])), ('Surprised', presets.get('surprised', [])), ('Aa', presets.get('aa', []))]
    return coverage, previews


def audit_dangling_islands(meshes, humanoid, sites, lateral, head_span, spec, report):
    physics = spec.get('physics_spec') or {}
    neck = sites.get('neck', sites['head'])
    hips = sites['hips']
    thigh_span = float(np.mean([np.linalg.norm(sites[key] - hips) for key in ('lll', 'rll')]))
    side_roles = [('l', 'left sleeve'), ('r', 'right sleeve')]
    head_roles = {humanoid['head'].name: 'temple'}
    cloth_roles = {humanoid['hips'].name: 'skirt'}
    scales = {'temple': head_span, 'skirt': thigh_span}
    axes = {}
    for side, label in side_roles:
        if side + 'la' not in sites or side + 'hand' not in sites:
            continue
        axes[label] = np.array([sites[side + 'la'], sites[side + 'hand']])
        scales[label] = float(np.linalg.norm(np.diff(axes[label], axis=0)))
        for key in ('ua', 'la', 'hand'):
            if humanoid.get(side + key):
                cloth_roles[humanoid[side + key].name] = label

    candidates, hosts = defaultdict(list), defaultdict(list)
    coverage = {'attachment_shells_checked': 0, 'clusters_with_free_drop': 0}
    for mesh in meshes:
        if is_face_mesh(mesh.obj):
            hosts['hair'].append(mesh.points)
        scope = 'hair' if mesh.module in {'hair_ears', 'hair_wig'} else 'cloth' if mesh.module == 'outfit_body' else None
        if scope is None:
            continue
        if scope == 'hair' and (physics.get('hair_ornaments') or {}).get('enabled') is False:
            continue
        edges, _, labels = mesh.topology()
        surface_ids = np.unique(edges)
        order = surface_ids[np.argsort(labels[surface_ids], kind='stable')]
        splits = np.flatnonzero(np.diff(labels[order])) + 1
        support = np.ones(len(mesh.points), dtype=bool)
        for island in np.split(order, splits):
            if not len(island):
                continue
            coverage['attachment_shells_checked'] += 1
            weights = mesh.weights[island[0]]
            if len(weights) != 1:
                continue
            bone = next(iter(weights))
            role = (head_roles if scope == 'hair' else cloth_roles).get(bone)
            if role is None or (role == 'skirt' and (physics.get('skirt_pendants') or {}).get('enabled') is False):
                continue
            scale = scales[role]
            xyz = mesh.points[island]
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            center = (lo + hi) * 0.5
            top = xyz[xyz[:, 2] == hi[2]][0]
            footprint = np.linalg.norm((hi - lo)[:2])
            if footprint > 0.48 * scale or (hi - lo).max() < 0.015 * scale:
                continue
            if role == 'temple':
                in_zone = neck[2] - 0.12 * scale < top[2] < sites['head'][2] + 0.85 * scale
                in_zone &= abs((center - sites['head']) @ lateral) > 0.18 * scale
            elif role == 'skirt':
                in_zone = abs(top[2] - hips[2]) < 0.65 * scale and np.linalg.norm((center - hips)[:2]) < scale
            else:
                in_zone = audit_polyline(top[None, :], axes[role])[0][0] < 0.55 * scale
            if not in_zone or not all(mesh.weights[i].get(bone, 0.0) >= 1 - 1e-6 for i in island):
                continue
            support[island] = False
            candidates[(scope, mesh.name, role, bone)].append((island, lo, hi, center))
        hosts[scope].append(mesh.points[surface_ids[support[surface_ids]]])

    trees = {}
    for (scope, mesh_name, role, bone), islands in candidates.items():
        if scope not in trees:
            points = np.concatenate(hosts[scope])
            host = KDTree(len(points)) if len(points) else None
            if host is not None:
                for i, point in enumerate(points):
                    host.insert(point, i)
                host.balance()
            trees[scope] = host
        host = trees[scope]
        if host is None:
            continue
        mesh = next(item for item in meshes if item.name == mesh_name)
        scale = scales[role]
        island_tree = KDTree(len(islands))
        for i, (_, _, _, center) in enumerate(islands):
            island_tree.insert(center, i)
        island_tree.balance()
        down, up = {}, {}
        for i, (_, lo, hi, center) in enumerate(islands):
            for _, j, _ in island_tree.find_range(center, 0.75 * scale):
                _, lower_lo, lower_hi, lower_center = islands[j]
                gap = lo[2] - lower_hi[2]
                lateral_gap = np.linalg.norm(np.maximum(np.maximum(lo[:2] - lower_hi[:2], lower_lo[:2] - hi[:2]), 0))
                if lower_center[2] >= center[2] or not -0.04 * scale <= gap <= 0.10 * scale or lateral_gap > 0.05 * scale:
                    continue
                distance = math.hypot(max(0, gap), lateral_gap)
                down[i] = min(down.get(i, (math.inf, j)), (distance, j))
                up[j] = min(up.get(j, (math.inf, i)), (distance, i))
        # Link only mutually nearest vertical neighbors. A horizontally nearby
        # independent earring or buckle does not extend the measured drop.
        links = {i: j for i, (_, j) in down.items() if up[j][1] == i}
        roots = set(range(len(islands))) - set(links.values())
        for root in sorted(roots):
            cluster = [root]
            while cluster[-1] in links:
                cluster.append(links[cluster[-1]])
            ids = np.concatenate([islands[i][0] for i in cluster])
            xyz = mesh.points[ids]
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            drop = hi[2] - lo[2]
            if drop < (0.24 if role == 'temple' else 0.19 if role == 'skirt' else 0.30) * scale:
                continue
            if np.linalg.norm((hi - lo)[:2]) > min(0.85 * drop, 0.48 * scale):
                continue
            top_gap = min(host.find(point)[2] for point in xyz[xyz[:, 2] >= hi[2] - 0.15 * drop])
            tip_gap = min(host.find(point)[2] for point in xyz[xyz[:, 2] <= lo[2] + 0.15 * drop])
            if top_gap > 0.13 * scale or tip_gap <= top_gap + 0.06 * scale:
                continue
            coverage['clusters_with_free_drop'] += 1
            report('warning', 'unrigged_dangling_island', {
                'mesh': mesh.name, 'zone': role, 'rigid_bone': bone,
                'sample_vertices_by_island': [int(islands[i][0][0]) for i in cluster],
                'vertex_count': int(len(ids)), 'drop_m': round(float(drop), 6), 'landmark_scale_m': round(scale, 6),
                'top_gap_m': round(float(top_gap), 6), 'tip_gap_m': round(float(tip_gap), 6),
                'top_xyz': audit_xyz(xyz[np.argmax(xyz[:, 2])]), 'tip_xyz': audit_xyz(xyz[np.argmin(xyz[:, 2])]),
            }, 'Confirm the visible suspension and intended mobility. Fit a local hinge or chain and keep rigid weights inside each bead or charm.')
    return coverage


STRESS_ROTATIONS = (
    ('Split + high kick', (('lul', 'Y', -49), ('rul', 'Y', 46), ('lul', 'X', -56))),
    ('Arms raised', (('lua', 'Y', -70), ('rua', 'Y', 70))),
    ('Arms lowered 75 deg', (('lua', 'Y', 75), ('rua', 'Y', -75))),
    ('Arms crossed in front', (('lua', 'Y', 35), ('rua', 'Y', -44), ('lua', 'Z', -52), ('rua', 'Z', 52),
                               ('lla', 'Z', -83), ('rla', 'Z', 83))),
    ('Head tilt -30 deg', (('head', 'F', -30),)),
    ('Head tilt +30 deg', (('head', 'F', 30),)),
)


def apply_stress_rotations(armature, humanoid, lateral, front, rotations):
    axes = {'X': Vector(lateral), 'Y': -Vector(front), 'Z': Vector((0, 0, 1)), 'F': Vector(front)}
    for bone, axis, degrees in rotations:
        rotate_world(armature, humanoid.get(bone), axes[axis], degrees)


def audit_leg_and_skirt_surfaces(armature, meshes, humanoid, sites, lateral, front, glb_mat_map, report):
    """Audit actual rendered surface topology and evaluated armature deformation."""
    required = {'hips', 'lul', 'rul', 'lll', 'rll', 'lfoot', 'rfoot'}
    if not required <= sites.keys():
        report('error', 'missing_leg_audit_landmarks', {'missing': sorted(required - sites.keys())},
               'Assign both thighs, knees and feet to the humanoid rig.')
        return {}
    hip_width = float(np.linalg.norm(sites['lul'] - sites['rul']))
    thigh = float(np.mean([sites[side + 'ul'][2] - sites[side + 'll'][2] for side in ('l', 'r')]))
    if min(hip_width, thigh) <= 1e-5:
        report('error', 'degenerate_leg_audit_landmarks', {'hip_width_m': hip_width, 'thigh_height_m': thigh},
               'Check the reference pose and separate coincident hip or knee joints.')
        return {}
    skirt_roots = [armature.matrix_world @ b.head_local for b in armature.data.bones
                   if re.fullmatch(r'SEC_Skirt_\d+_1', b.name)]
    root_z = float(np.median([p.z for p in skirt_roots])) if skirt_roots else None
    hues = audit_bone_domains(armature, humanoid)
    leg_bones = {side: {humanoid[k].name for k in (side + 'ul', side + 'll', side + 'foot', side + 'toes')
                        if humanoid.get(k)} for side in ('l', 'r')}
    front_axis = np.array(front)
    lateral_axis = np.array(lateral)
    intervals = {'l': [], 'r': []}
    segments = {'l': [], 'r': []}
    tracked = []
    metrics = {'skirt_root_m': root_z, 'skirt_leg_edges': 0, 'outer_waist_upperleg_vertices': 0,
               'skirt_cliff_edges': 0, 'legs': {}}
    for mesh in meshes:
        if is_face_mesh(mesh.obj) or is_hair_mesh(mesh.obj):
            continue
        points = mesh.points
        data = mesh.mesh
        materials = data.materials
        hidden = [is_hidden_material(m, glb_mat_map) for m in materials]
        data.calc_loop_triangles()
        tri = np.array([tuple(t.vertices) for t in data.loop_triangles
                        if t.material_index >= len(hidden) or not hidden[t.material_index]], dtype=np.int32)
        if not tri.size:
            continue
        visible = np.unique(tri)
        edges = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
        skirt_w = np.array([sum(w for b, w in row.items() if hues.get(b) == 'Skirt') for row in mesh.weights])
        leg_w = {s: np.array([sum(row.get(b, 0.0) for b in bones) for row in mesh.weights])
                 for s, bones in leg_bones.items()}
        leg_total = leg_w['l'] + leg_w['r']
        surface_edges, _, shell = mesh.topology()
        # Exact sewn boundaries from the visible surface, independent of
        # material splits, form the only extra links in the leg graph.
        seam = surface_edges[np.all(points[surface_edges[:, 0]] == points[surface_edges[:, 1]], axis=1)]
        for side in ('l', 'r'):
            top, knee, foot = (sites[side + key] for key in ('ul', 'll', 'foot'))
            z = points[:, 2]
            center = np.column_stack([np.interp(z, [foot[2], knee[2], top[2]], [foot[i], knee[i], top[i]])
                                      for i in range(3)])
            delta = points - center
            near_leg = ((np.abs(delta @ lateral_axis) < 0.61 * hip_width)
                        & (np.abs(delta @ front_axis) < 0.78 * hip_width))
            eligible = near_leg & (leg_w[side] >= 0.32) & (skirt_w < 0.20)
            # Face intervals cover actual mesh between samples. Labels join UV
            # seams only where the geometry and weights agree.
            leg_tris = tri[eligible[tri].all(axis=1)]
            if not len(leg_tris):
                continue
            zspan = points[leg_tris, 2]
            length = np.ptp(zspan, axis=1)
            # A large bridge or a vertical strip of zero width is not evidence
            # of an anatomical cross-section.
            usable = (length < 0.34 * thigh) & (length > 1e-5)
            leg_tris = leg_tris[usable]
            spans = zspan[usable]
            if not len(spans):
                continue
            intervals[side].extend(zip(spans.min(axis=1), spans.max(axis=1)))
            ids = np.unique(leg_tris)
            surface = np.zeros(len(points), dtype=bool)
            surface[ids] = True
            links = leg_tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
            labels = audit_components(len(points), np.vstack((links, seam[surface[seam].all(axis=1)])))
            for label in np.unique(labels[ids]):
                region = points[ids[labels[ids] == label]]
                z0, z1 = float(region[:, 2].min()), float(region[:, 2].max())
                collar = 0.08 * thigh
                if len(region) >= 4:
                    segments[side].append((z0, z1, region[region[:, 2] <= z0 + collar, :2],
                                           region[region[:, 2] >= z1 - collar, :2]))

        a, b = edges.T
        if root_z is not None and not is_base_body_mesh(mesh.obj):
            leg = (leg_total >= 0.46) & (leg_total > skirt_w)
            cloth = (skirt_w >= 0.24) & (skirt_w > leg_total)
            bridge = (leg[a] & cloth[b]) | (cloth[a] & leg[b])
            if bridge.any():
                metrics['skirt_leg_edges'] += int(bridge.sum())
                report('error', 'welded_skirt_leg_boundary', {'mesh': mesh.name, 'edges': int(bridge.sum()),
                       'sample_edges': edges[bridge][:8].tolist()},
                       'Separate the leg or stocking tube from the skirt underside and skin each surface independently.')
            hips = sites['hips']
            outer = ((np.abs((points - hips) @ front_axis) > 0.64 * hip_width)
                     | (np.abs((points - hips) @ lateral_axis) > 0.97 * hip_width))
            below_knee = points[:, 2] < min(sites['lll'][2], sites['rll'][2]) - 0.10 * thigh
            cloth_shells = np.unique(shell[skirt_w > 0.25])
            leg_shells = np.setdiff1d(np.unique(shell[below_knee & leg]), cloth_shells)
            outer |= np.isin(shell, cloth_shells)
            outer &= ~np.isin(shell, leg_shells)
            waist_floor = min(root_z, 0.5 * (sites['lul'][2] + sites['rul'][2]) - 0.20 * thigh)
            at_waist = (points[:, 2] >= waist_floor) & (points[:, 2] <= hips[2] + 0.42 * thigh)
            up = np.array([sum(row.get(humanoid[side + 'ul'].name, 0.0) for side in ('l', 'r'))
                           for row in mesh.weights])
            bleed = visible[(outer & at_waist & (up > 0.20))[visible]]
            if len(bleed):
                metrics['outer_waist_upperleg_vertices'] += len(bleed)
                worst = int(bleed[np.argmax(up[bleed])])
                report('error', 'skirt_waist_upperleg_bleed', {'mesh': mesh.name, 'vertices': len(bleed),
                       'sample_xyz': audit_xyz(points[worst]), 'upperleg_weight': round(float(up[worst]), 5)},
                       'Anchor the dress, waist and apron to the torso or skirt rig, and keep thigh weights on the leg tube.')
            for i, j in edges[(skirt_w[a] > 0.25) & (skirt_w[b] > 0.25)]:
                wa, wb = mesh.weights[i], mesh.weights[j]
                metrics['skirt_cliff_edges'] += sum(abs(wa.get(k, 0.0) - wb.get(k, 0.0))
                                                    for k in wa.keys() | wb.keys()) > 0.90
        z = points[:, 2]
        band = (z < sites['hips'][2] + 0.33 * thigh) & (z > 0.5 * min(sites['lfoot'][2], sites['rfoot'][2]))
        torso_or_leg = band & (np.abs((points - sites['hips']) @ lateral_axis) < 3.6 * hip_width)
        if root_z is None:
            torso_or_leg &= leg_total > 0.25
        edge_mask = torso_or_leg[edges].any(axis=1)
        face_mask = torso_or_leg[tri].any(axis=1)
        if edge_mask.any():
            check_edges, check_tri = edges[edge_mask], tri[face_mask]
            d = np.linalg.norm(points[check_edges[:, 1]] - points[check_edges[:, 0]], axis=1)
            a0, b0, c0 = points[check_tri].transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(b0 - a0, c0 - a0), axis=1)
            tracked.append((mesh, check_edges, d, check_tri, area))

    for side, spans in intervals.items():
        top, knee, foot = (sites[side + key][2] for key in ('ul', 'll', 'foot'))
        lower = foot + 0.06 * (knee - foot)
        # Shorts smoothly relinquish thigh weighting at the crotch. A skirt
        # may need its legs exposed farther up in an extreme kick.
        upper = top - (0.30 if root_z is not None else 0.47) * thigh
        gaps = []
        cursor = lower
        for start, stop in sorted(spans):
            if stop <= cursor or start >= upper:
                continue
            if start > cursor:
                gaps.append((cursor, start))
            cursor = max(cursor, stop)
        if cursor < upper:
            gaps.append((cursor, upper))
        start, stop = max(gaps, key=lambda span: span[1] - span[0], default=(0.0, 0.0))
        # A separate boot and stocking are allowed to meet at overlapping
        # cuffs. Connect those spans only if the two rims also meet in XY.
        # This distinguishes a usable seam from offset floating components.
        sections = sorted(segments[side], key=lambda segment: segment[0])
        seam_tol = 0.08 * thigh
        supported = {i for i, (z0, z1, _, _) in enumerate(sections)
                     if z0 <= lower + seam_tol and z1 >= lower - seam_tol}
        for i, (z0, z1, lower_rim, _) in enumerate(sections):
            if i in supported:
                continue
            for j in supported:
                _, previous_top, _, upper_rim = sections[j]
                if not -seam_tol <= z0 - previous_top <= seam_tol:
                    continue
                # Axis-aligned rim bounds are stable even with coarse or
                # different tessellation on the two mating shells.
                rim_gap = np.maximum(lower_rim.min(axis=0) - upper_rim.max(axis=0),
                                     upper_rim.min(axis=0) - lower_rim.max(axis=0))
                if np.all(rim_gap <= seam_tol):
                    supported.add(i)
                    break
        connected_top = max((sections[i][1] for i in supported), default=lower)
        row = {'supported_z_m': [round(float(min(a for a, _ in spans)), 5),
                                 round(float(max(b for _, b in spans)), 5)] if spans else None,
               'connected_to_z_m': round(float(connected_top), 5),
               'largest_gap_m': round(float(stop - start), 5),
               'gap_z_m': [round(float(start), 5), round(float(stop), 5)]}
        metrics['legs'][side] = row
        if max(stop - start, upper - connected_top) > 0.16 * thigh:
            report('error', 'incomplete_visible_leg', {'side': side, **row},
                   'Keep a continuous fitted leg or reveal the anatomical base through the missing interval. Verify the calf meets the shoe under deformation.')

    label, rotations = STRESS_ROTATIONS[0]
    pose_stats = {'pose': label, 'edges_checked': 0, 'stretched_edges': 0,
                  'stretched_triangles': 0, 'max_edge_stretch_ratio': 1.0}
    if tracked:
        spring = armature.data.vrm_addon_extension.spring_bone1
        saved_matrix = armature.matrix_world.copy()
        saved_pose = [(bone, bone.matrix_basis.copy()) for bone in armature.pose.bones]
        saved_spring = spring.enable_animation
        try:
            spring.enable_animation = False
            reset_pose(armature)
            armature.matrix_world = saved_matrix
            bpy.context.view_layer.update()
            apply_stress_rotations(armature, humanoid, lateral, front, rotations)
            simulate_spring(armature, 12, strict=True)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            for mesh, edges, rest, tri, rest_area in tracked:
                evaluated = mesh.obj.evaluated_get(depsgraph)
                posed = mesh.world_points(evaluated.data.vertices)
                a, b = edges.T
                lengths = np.linalg.norm(posed[b] - posed[a], axis=1)
                ratio = lengths / np.maximum(rest, 1e-9)
                meaningful = (rest > 0.005 * thigh) & (lengths > 0.065 * thigh)
                tear = meaningful & (ratio >= 3.0) & (lengths - rest > 0.09 * thigh)
                p0, p1, p2 = posed[tri].transpose(1, 0, 2)
                area = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
                stretch_tri = ((rest_area > 1e-5 * thigh ** 2) & (area > 4.5 * rest_area)
                               & (area - rest_area > 0.006 * thigh ** 2))
                pose_stats['edges_checked'] += len(edges)
                pose_stats['max_edge_stretch_ratio'] = max(pose_stats['max_edge_stretch_ratio'],
                                                           round(float(np.max(ratio[meaningful], initial=1.0)), 3))
                pose_stats['stretched_edges'] += int(tear.sum())
                pose_stats['stretched_triangles'] += int(stretch_tri.sum())
                if tear.any() or stretch_tri.any():
                    worst = int(np.argmax(np.where(tear, ratio, 0.0))) if tear.any() else int(np.argmax(lengths - rest))
                    report('error', 'stress_pose_surface_tear', {'pose': label, 'mesh': mesh.name,
                           'edges': int(tear.sum()), 'triangles': int(stretch_tri.sum()),
                           'edge_vertices': edges[worst].tolist(), 'ratio': round(float(ratio[worst]), 4),
                           'rest_edge_m': round(float(rest[worst]), 6), 'pose_edge_m': round(float(lengths[worst]), 6),
                           'rest_midpoint_xyz': audit_xyz(0.5 * (mesh.points[a[worst]] + mesh.points[b[worst]]))},
                           'Inspect the stretched surface at the recorded pose. Correct welded bridges and abrupt skin weight changes.')
        finally:
            spring.enable_animation = False
            reset_pose(armature)
            armature.matrix_world = saved_matrix
            for bone, basis in saved_pose:
                bone.matrix_basis = basis
            spring.enable_animation = saved_spring
            bpy.context.view_layer.update()
    metrics['stress'] = pose_stats
    return metrics


def audit_rig_anomalies(armature, objects, doc, parents, sanity, spec):
    """Audit the fresh import, then restore the rest pose before rendering."""
    findings, coverage = [], {}
    highlights = {'reach': defaultdict(set), 'cliff': {}}
    bones = {bone.name for bone in armature.data.bones}
    meshes = [RigAuditMesh(obj, bones) for obj in objects
              if obj.type == 'MESH' and len(obj.data.vertices)]

    def report(severity, anomaly_class, evidence, remediation_hint):
        findings.append({'severity': severity, 'anomaly_class': anomaly_class, 'evidence': evidence,
                         'remediation_hint': remediation_hint})

    humanoid, sites, lateral, front, head_span = audit_landmarks(armature, meshes)
    required = {'head', 'hips', 'lll', 'rll', 'lfoot', 'rfoot'}
    previews = []
    breakdown = {'threshold': 0.45, 'total_cliff_edges': 0, 'groups': []}
    cliffs = {'threshold': 0.50, 'total_cliff_edges': 0, 'per_mesh': {}, 'worst_edge': None}
    if not required <= sites.keys() or head_span <= 0 or not np.any(lateral):
        report('error', 'missing_audit_landmarks', {'missing': sorted(required - sites.keys()),
               'head_span_m': head_span, 'lateral_axis': audit_xyz(lateral)},
               'Resolve required humanoid landmarks and a nondegenerate left/right axis on the fresh import.')
    else:
        coverage['springs'] = audit_spring_chains(armature, meshes, doc, parents, sites, front, head_span, report, highlights['reach'])
        coverage['leg_and_skirt_surfaces'] = audit_leg_and_skirt_surfaces(
            armature, meshes, humanoid, sites, lateral, front, build_glb_material_map(doc), report)
        coverage['leg_and_skirt_surfaces']['skirt_chain_reach_samples'] = sum(
            row['evidence']['vertices_outside'] for row in findings
            if row['anomaly_class'] == 'secondary_chain_reach' and row['evidence']['spring'].startswith('SEC_Skirt_'))
        coverage['cross_limb'] = audit_cross_limb(meshes, humanoid, sites, lateral, report)
        coverage['expressions'], previews = audit_face_expressions(armature, meshes, doc, sites, head_span, spec, report)
        coverage['dangling_islands'] = audit_dangling_islands(meshes, humanoid, sites, lateral, head_span, spec, report)
        cliffs, breakdown = evaluate_mesh_weight_cliff_edges(meshes, sites, lateral, front, head_span, highlights['cliff'])
    coverage['collider_rest'] = {'samples_checked': sanity['collider_rest_samples_checked'],
                                 'min_clearance_m': sanity['rest_min_clearance_m']}
    if sanity['rest_overlap'] > 1e-5:
        report('error', 'spring_collider_rest_overlap', {'max_overlap_m': sanity['rest_overlap'],
               'worst_contacts': sanity['rest_overlap_details']},
               'Refit the bound sphere or capsule to its backing surface. Check each simulated tip and the root-inclusive rest margin.')
    if breakdown['groups']:
        report('info', 'weight_cliff_breakdown', {'edge_count': breakdown['total_cliff_edges'],
               'groups': len(breakdown['groups'])},
               'Locate the strongest edges by bone pair and anatomical zone. Stress the relevant joints to distinguish a designed seam from a weight discontinuity.')
    counts = {severity: sum(row['severity'] == severity for row in findings) for severity in ('error', 'warning', 'info')}
    status = 'fail' if counts['error'] else 'review' if counts['warning'] else 'no_findings'
    result = {'status': status, 'severity_counts': counts, 'coverage': coverage,
              'findings': findings, 'weight_cliff_breakdown': breakdown}
    return result, cliffs, (meshes, highlights, humanoid, sites, lateral, front, head_span, previews)


AUDIT_PALETTE = {
    'Head': '#cfdae5', 'Ear L': '#fa3ccb', 'Ear R': '#fb862d', 'Ahoge': '#baff29',
    'Hair ornament': '#ffbb36', 'Sideburn': '#18f4f1', 'Bob hair': '#3667ff',
    'Bangs': '#a0aaff', 'Braid': '#3958c2', 'Arm / sleeve L': '#00d67e',
    'Arm / sleeve R': '#fff23b', 'Skirt': '#b04cff', 'Leg L': '#ff463b',
    'Leg R': '#47baff', 'Tail': '#0bb19a', 'Pendant': '#ffa1dc',
    'Other spring': '#af8a73', 'Trunk / other': '#677890', 'Shared collider': '#cbd5e1',
    'Weight cliff': '#ffffff', 'Reach outlier': '#ff0052',
}


def audit_bone_domains(armature, humanoid):
    explicit = {bone.name: 'Head' for key, bone in humanoid.items() if bone and key in {'head', 'leye', 'reye'}}
    for side in ('l', 'r'):
        for kind, domain in (('ua', 'Arm / sleeve'), ('la', 'Arm / sleeve'), ('hand', 'Arm / sleeve'),
                             ('ul', 'Leg'), ('ll', 'Leg'), ('foot', 'Leg'), ('toes', 'Leg')):
            if humanoid.get(side + kind):
                explicit[humanoid[side + kind].name] = f'{domain} {side.upper()}'
    families = {'ahoge': 'Ahoge', 'hairornament': 'Hair ornament', 'hairclip': 'Hair ornament',
                'sideburn': 'Sideburn', 'bobhair': 'Bob hair', 'bangs': 'Bangs', 'braid': 'Braid',
                'skirt': 'Skirt', 'tail': 'Tail', 'pendant': 'Pendant'}
    domains = {}
    for bone in armature.data.bones:
        ancestor = bone
        domain = 'Trunk / other'
        while ancestor:
            tokens = ancestor.name.casefold().split('_')
            if ancestor.name in explicit:
                domain = explicit[ancestor.name]
                break
            if len(tokens) > 1 and tokens[0] == 'sec':
                family = tokens[1]
                side = next((token.upper() for token in tokens[2:] if token in {'l', 'r', 'left', 'right'}), '')[:1]
                if not side and (family == 'ear' or family.startswith('sleeve')):
                    limb = ancestor.parent
                    while limb and limb.name not in explicit:
                        limb = limb.parent
                    side = explicit.get(limb.name, '')[-1:] if limb else ''
                if family == 'ear' and side in {'L', 'R'}:
                    domain = f'Ear {side}'
                elif family.startswith('sleeve') and side in {'L', 'R'}:
                    domain = f'Arm / sleeve {side}'
                else:
                    domain = families.get(family, 'Other spring')
                break
            ancestor = ancestor.parent
        domains[bone.name] = domain
    return domains


def diagnostic_emission(name, color=None, attribute=None, opacity=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new('ShaderNodeOutputMaterial')
    emission = tree.nodes.new('ShaderNodeEmission')
    if color is not None:
        emission.inputs['Color'].default_value = (*color, 1)
    if attribute is not None:
        attrs = tree.nodes.new('ShaderNodeAttribute')
        attrs.attribute_name = attribute
        tree.links.new(attrs.outputs['Color'], emission.inputs['Color'])
    surface = emission.outputs[0]
    if opacity < 1.0:
        transparent = tree.nodes.new('ShaderNodeBsdfTransparent')
        mix = tree.nodes.new('ShaderNodeMixShader')
        mix.inputs[0].default_value = opacity
        tree.links.new(transparent.outputs[0], mix.inputs[1])
        tree.links.new(surface, mix.inputs[2])
        surface = mix.outputs[0]
        if hasattr(mat, 'surface_render_method'):
            mat.surface_render_method = 'DITHERED'
        else:
            mat.blend_method = 'BLEND'
    tree.links.new(surface, out.inputs['Surface'])
    return mat


def diagnostic_tube(geometry, start, end, radius, sides=8):
    verts, faces = geometry
    start, end = Vector(start), Vector(end)
    axis = end - start
    if axis.length_squared < 1e-16:
        return
    u = axis.orthogonal().normalized() * radius
    v = axis.normalized().cross(u)
    offsets = [u * math.cos(t * math.tau / sides) + v * math.sin(t * math.tau / sides) for t in range(sides)]
    first = len(verts)
    verts.extend(point + offset for point in (start, end) for offset in offsets)
    for k in range(sides):
        n = (k + 1) % sides
        faces.append((first + k, first + n, first + sides + n, first + sides + k))


def diagnostic_sphere(geometry, center, radius, line_radius=None):
    if radius <= 0.0:
        return
    center = Vector(center)
    # Three great circles show collider size without hiding the chain axes.
    if line_radius is not None:
        for u, v in ((0, 1), (1, 2), (2, 0)):
            ring = []
            for k in range(24):
                a = k * math.tau / 24
                point = center.copy()
                point[u] += radius * math.cos(a)
                point[v] += radius * math.sin(a)
                ring.append(point)
            for a, b in zip(ring, ring[1:] + ring[:1]):
                diagnostic_tube(geometry, a, b, line_radius, sides=5)
        return
    verts, faces = geometry
    first = len(verts)
    verts.extend(center + Vector((radius * math.cos(k * math.pi / 4), radius * math.sin(k * math.pi / 4), 0)) for k in range(8))
    verts.extend((center + Vector((0, 0, radius)), center - Vector((0, 0, radius))))
    for k in range(8):
        n = (k + 1) % 8
        faces.append((first + k, first + n, first + 8))
        faces.append((first + n, first + k, first + 9))


def make_audit_xray(scene, armature, domains, palette, height):
    colliders, groups = collect_live_spring_colliders(armature)
    geometry = defaultdict(lambda: ([], []))
    collider_domains = defaultdict(set)
    for spring in armature.data.vrm_addon_extension.spring_bone1.springs:
        bones = [armature.data.bones.get(joint.node.bone_name) for joint in spring.joints]
        if len(bones) < 2 or not all(bones):
            continue
        if not (spring.vrm_name.startswith('SEC_') or bones[0].name.startswith('SEC_')):
            continue
        domain = domains.get(bones[0].name, 'Other spring')
        points = [armature.matrix_world @ bone.head_local for bone in bones]
        for i, point in enumerate(points):
            diagnostic_sphere(geometry[domain], point, height * (0.0068 if i == 0 else 0.0042))
        for start, end in zip(points, points[1:]):
            diagnostic_tube(geometry[domain], start, end, height * 0.0028)
        for group in spring.collider_groups:
            for collider in groups.get(str(group.collider_group_uuid), ()):
                collider_domains[collider].add(domain)
    for identifier, collider in colliders.items():
        bound = collider_domains[identifier]
        domain = next(iter(bound)) if len(bound) == 1 else 'Shared collider'
        marker = height * 0.0011
        if collider['type'] == 'Capsule':
            start, end = Vector(collider['start']), Vector(collider['end'])
            diagnostic_sphere(geometry[domain], start, collider['radius'], marker)
            diagnostic_sphere(geometry[domain], end, collider['radius'], marker)
            axis = end - start
            if axis.length_squared:
                rim = axis.orthogonal().normalized() * collider['radius']
                for step in range(4):
                    side = Quaternion(axis.normalized(), math.pi * step / 2) @ rim
                    diagnostic_tube(geometry[domain], start + side, end + side, marker)
        else:
            diagnostic_sphere(geometry[domain], collider['center'], collider['radius'], marker)
    objects = []
    for domain, (vertices, faces) in geometry.items():
        if not faces:
            continue
        data = bpy.data.meshes.new(f'QA x-ray {domain}')
        data.from_pydata(vertices, [], faces)
        data.materials.append(diagnostic_emission(f'QA axis {domain}', palette[domain]))
        obj = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(obj)
        objects.append(obj)
    used_domains = {domain for domain, (_, faces) in geometry.items() if faces}
    return objects, used_domains


def add_audit_legend(path, env_python, legend):
    code = """
import json, sys
from PIL import Image, ImageDraw, ImageFont
path, legend = sys.argv[1], json.loads(sys.argv[2])
with Image.open(path) as source:
    board = source.convert('RGB')
try:
    font = ImageFont.truetype('segoeui.ttf', 20)
except OSError:
    font = ImageFont.load_default()
line, rows = [], []
x = 18
for title, color in legend:
    width = int(font.getlength(title)) + 58
    if x + width > board.width - 18 and line:
        rows.append(line)
        line, x = [], 18
    line.append((x, title, color))
    x += width
if line:
    rows.append(line)
canvas = Image.new('RGB', (board.width, board.height + 14 + 32 * len(rows)), '#111923')
canvas.paste(board, (0, 0))
draw = ImageDraw.Draw(canvas)
for row_number, row in enumerate(rows):
    y = board.height + 8 + 32 * row_number
    for x, title, color in row:
        draw.rectangle((x, y + 3, x + 18, y + 21), fill=color)
        draw.text((x + 26, y), title, fill='#edf2f8', font=font)
canvas.save(path)
"""
    python = env_python if env_python and env_python.is_file() else sys.executable
    result = subprocess.run([str(python), '-c', code, str(path), json.dumps(legend)], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'diagnostic legend failed: {result.stderr.strip()}')


def render_diagnostic_boards(scene, camera, center, height, armature, probes, outdir, env_python, glb_mat_map):
    meshes, highlights, humanoid, sites, lateral, front, head_span, previews = probes
    if not len(previews):
        raise RuntimeError('diagnostic boards need the imported humanoid landmarks')
    domains = audit_bone_domains(armature, humanoid)
    palette = {domain: srgb_to_linear(np.array([int(rgb[i:i + 2], 16) / 255 for i in (1, 3, 5)]))
               for domain, rgb in AUDIT_PALETTE.items()}
    face_meshes = [mesh for mesh in meshes if is_face_mesh(mesh.obj)]
    face_points = np.concatenate([mesh.points for mesh in face_meshes]) if face_meshes else None
    head = Vector((face_points.min(axis=0) + face_points.max(axis=0)) * 0.5) if face_points is not None else Vector(sites['head'])
    side, forward = Vector(lateral), Vector(front)
    full_scale = 1.14 * max(height, *(float(np.ptp(np.concatenate([m.points @ axis for m in meshes]))) for axis in (lateral, front)))
    spring = armature.data.vrm_addon_extension.spring_bone1
    bg = scene.world.node_tree.nodes['Background']
    render = scene.render
    view = scene.view_settings
    saved = (render.resolution_x, render.resolution_y, render.filepath, render.engine, view.exposure,
             tuple(bg.inputs[0].default_value), bg.inputs[1].default_value, spring.enable_animation,
             camera.matrix_world.copy(), camera.data.ortho_scale, armature.matrix_world.copy())
    samples = getattr(scene.eevee, 'taa_render_samples', None)
    hidden = {mesh.name: mesh.obj.hide_render for mesh in meshes}
    original_data = {mesh.name: mesh.obj.data for mesh in meshes}
    original_materials = {mesh.name: list(mesh.mesh.materials) for mesh in meshes}
    # Use temporary mesh copies for instanced data. Per-object weights and hidden
    # material masks then remain correct even if the source mesh was shared.
    copies, attrs, materials, xray = [], [], [], []
    key_values = [(key, key.value, key.slider_max) for mesh in meshes if mesh.mesh.shape_keys
                  for key in mesh.mesh.shape_keys.key_blocks[1:]]
    outputs = {}

    def rest():
        spring.enable_animation = False
        reset_pose(armature)
        armature.matrix_world = saved[-1]
        bpy.context.view_layer.update()

    def set_materials(flat):
        for mesh in meshes:
            data = mesh.obj.data
            slots = original_materials[mesh.name]
            if not slots:
                if data.materials:
                    data.materials[0] = flat
                else:
                    data.materials.append(flat)
            for i, material in enumerate(slots):
                data.materials[i] = transparent if is_hidden_material(material, glb_mat_map) else flat

    def restore_meshes():
        for mesh in meshes:
            data = mesh.obj.data
            if data == original_data[mesh.name]:
                slots = original_materials[mesh.name]
                if not slots:
                    data.materials.clear()
                else:
                    for i, material in enumerate(slots):
                        data.materials[i] = material
            else:
                mesh.obj.data = original_data[mesh.name]

    try:
        with tempfile.TemporaryDirectory(prefix='.stage3_diagnostic_', dir=outdir) as temporary:
            folder = Path(temporary)
            tile_size = 480
            render.resolution_x = render.resolution_y = tile_size
            if samples is not None:
                scene.eevee.taa_render_samples = 8
            view.exposure = 0.0
            bg.inputs[0].default_value = (0.008, 0.012, 0.020, 1)
            bg.inputs[1].default_value = 1.0
            rest()

            def tile(name, direction, target=center, scale=full_scale):
                path = folder / f'{name}.png'
                render_one(scene, camera, center, height, path, direction, target=target, scale=scale)
                return str(path)

            def board(name, tiles, labels, columns, legend=()):
                path = outdir / f'{name}.png'
                stitch(folder / name, {'output': str(path), 'tiles': tiles, 'labels': labels,
                       'columns': columns, 'tile_size': [tile_size, tile_size]}, env_python)
                if legend:
                    add_audit_legend(path, env_python, [(domain, AUDIT_PALETTE[domain]) for domain in legend])
                outputs[name] = str(path)

            attr_name = 'Stage3_QA_Domain'
            while any(attr_name in mesh.mesh.attributes for mesh in meshes):
                attr_name += '_'
            flat = diagnostic_emission('QA weight domains', attribute=attr_name)
            ghost = diagnostic_emission('QA ghost', (0.35, 0.42, 0.54), opacity=0.115)
            transparent = diagnostic_emission('QA masked material', (0, 0, 0), opacity=0)
            materials.extend((flat, ghost, transparent))
            used = {'Weight cliff', 'Reach outlier'}
            for mesh in meshes:
                if mesh.mesh.users > 1:
                    copy = mesh.mesh.copy()
                    copies.append(copy)
                    mesh.obj.data = copy
                data = mesh.obj.data
                attr = data.color_attributes.new(name=attr_name, type='FLOAT_COLOR', domain='POINT')
                attrs.append((data, attr))
                color_table = np.ones((len(mesh.points), 4), dtype=np.float32)
                labels = defaultdict(list)
                for index, weights in enumerate(mesh.weights):
                    votes = defaultdict(float)
                    for name, weight in weights.items():
                        votes[domains.get(name, 'Trunk / other')] += weight
                    label = max(votes, key=votes.get) if votes else 'Trunk / other'
                    labels[label].append(index)
                for label, indices in labels.items():
                    color_table[indices, :3] = palette[label]
                for kind, label in (('cliff', 'Weight cliff'), ('reach', 'Reach outlier')):
                    indices = sorted(highlights[kind].get(mesh.name, ()))
                    color_table[indices, :3] = palette[label]
                used.update(labels)
                attr.data.foreach_set('color', color_table.ravel())
            set_materials(flat)
            board('qa_weight_domain_map', [tile('weight_front', forward), tile('weight_back', -forward),
                  tile('weight_head', forward, head + Vector((0, 0, 0.18 * head_span)), 1.65 * head_span)],
                  ['Front', 'Back', 'Head close-up'], 3, [label for label in AUDIT_PALETTE if label in used])

            set_materials(ghost)
            xray, visible_domains = make_audit_xray(scene, armature, domains, palette, height)
            board('qa_skeleton_xray', [tile('xray_front', forward), tile('xray_side', side), tile('xray_back', -forward)],
                  ['Front | solid axes', 'Side | wire collider bounds', 'Back | shared colliders in gray'],
                  3, [label for label in AUDIT_PALETTE if label in visible_domains])
            for obj in xray:
                obj.hide_render = True
            set_materials(flat)
            stress_tiles, stress_labels = [], []
            directions = (forward + side * 0.40, forward, forward, forward + side * 0.18, forward, forward)
            for i, ((label, rotations), direction) in enumerate(zip(STRESS_ROTATIONS, directions)):
                rest()
                apply_stress_rotations(armature, humanoid, lateral, front, rotations)
                simulate_spring(armature, 12, strict=True)
                if i == 0:
                    for mesh in meshes:
                        for slot, material in enumerate(original_materials[mesh.name]):
                            mesh.obj.data.materials[slot] = material
                    view.exposure = saved[4]
                    bg.inputs[0].default_value, bg.inputs[1].default_value = saved[5:7]
                    kick_path = outdir / 'qa_split_high_kick_textured.png'
                    render_one(scene, camera, center, height, kick_path, direction, scale=full_scale)
                    outputs['qa_split_high_kick_textured'] = str(kick_path)
                    view.exposure = 0
                    bg.inputs[0].default_value = (0.015, 0.020, 0.031, 1.0)
                    bg.inputs[1].default_value = 1.0
                    set_materials(flat)
                target = head if i >= 4 else center
                zoom = 1.85 * head_span if i >= 4 else full_scale
                stress_tiles.append(tile(f'stress_{i}', direction, target, zoom))
                stress_labels.append(label)

            rest()
            restore_meshes()
            view.exposure = saved[4]
            bg.inputs[0].default_value, bg.inputs[1].default_value = saved[5:7]
            if face_meshes:
                for mesh in meshes:
                    mesh.obj.hide_render = hidden[mesh.name] or mesh not in face_meshes
            for i, (label, drives) in enumerate(previews):
                for key, _, _ in key_values:
                    key.value = 0.0
                composed = defaultdict(float)
                targets = {}
                for mesh, key, weight in drives:
                    token = (mesh.name, key.name)
                    composed[token] += weight
                    targets[token] = key
                for token, value in composed.items():
                    key = targets[token]
                    if key.slider_max < value:
                        key.slider_max = value
                    key.value = value
                bpy.context.view_layer.update()
                stress_tiles.append(tile(f'expression_{i}', forward, head, 1.20 * head_span))
                stress_labels.append(label if i == 0 or drives else f'{label} | no morph bind')
            board('qa_stress_and_expressions', stress_tiles, stress_labels, 6)
    finally:
        restore_meshes()
        for key, value, slider_max in key_values:
            key.slider_max = slider_max
            key.value = value
        for mesh in meshes:
            mesh.obj.hide_render = hidden[mesh.name]
        for data, attr in attrs:
            data.color_attributes.remove(attr)
        for data in copies:
            bpy.data.meshes.remove(data)
        for obj in xray:
            data = obj.data
            materials.extend(data.materials)
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(data)
        for material in materials:
            bpy.data.materials.remove(material)
        rest()
        (render.resolution_x, render.resolution_y, render.filepath, render.engine, view.exposure,
         bg.inputs[0].default_value, bg.inputs[1].default_value, spring.enable_animation,
         camera.matrix_world, camera.data.ortho_scale, _) = saved
        if samples is not None:
            scene.eevee.taa_render_samples = samples
    return outputs


def measure_pose_base_poke(objects, height: float, glb_mat_map: dict[str, dict]) -> dict:
    """In the current evaluated pose, detect visible base Body faces poking outside enclosing outer clothing shells.

    Explicitly excludes base Body faces assigned to M_Body_Occluded_Hidden or alpha==0 masked materials.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    body_all_verts: list[Vector] = []
    body_all_polys: list[tuple[int, ...]] = []
    visible_body_faces: list[tuple[Vector, Vector, str]] = []
    excluded_hidden_faces = 0

    garment_verts: list[Vector] = []
    garment_polys: list[tuple[int, ...]] = []
    garment_normals: list[Vector] = []

    cover_verts: list[Vector] = []
    cover_polys: list[tuple[int, ...]] = []

    for obj in objects:
        if obj.type != "MESH" or is_face_mesh(obj):
            continue
        is_body = is_base_body_mesh(obj)
        is_garment = is_outer_garment_mesh(obj)
        is_hair = is_hair_mesh(obj)
        if not is_body and not is_garment and not is_hair:
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            if not mesh.polygons:
                continue
            mat_w = eval_obj.matrix_world.copy()
            normal_mat = mat_w.to_3x3().inverted_safe().transposed()
            mats = list(mesh.materials)
            n_mats = len(mats)
            hidden_flags = [is_hidden_material(m, glb_mat_map) for m in mats]
            skin_flags = [is_skin_material(m, glb_mat_map) for m in mats]
            verts_w = [mat_w @ v.co for v in mesh.vertices]

            if is_body:
                v_off = len(body_all_verts)
                body_all_verts.extend(verts_w)
                for poly in mesh.polygons:
                    body_all_polys.append(tuple(idx + v_off for idx in poly.vertices))
                    mi = poly.material_index
                    has_mat = 0 <= mi < n_mats
                    if has_mat and hidden_flags[mi]:
                        excluded_hidden_faces += 1
                        continue
                    # Only check bare skin surfaces on base Body
                    if has_mat and mats[mi] is not None and not skin_flags[mi]:
                        continue
                    n_w = (normal_mat @ poly.normal).normalized()
                    c_w = mat_w @ poly.center
                    visible_body_faces.append((c_w, n_w, mats[mi].name if (has_mat and mats[mi]) else obj.name))
            else:
                c_off = len(cover_verts)
                cover_verts.extend(verts_w)
                g_off = len(garment_verts) if is_garment else 0
                if is_garment:
                    garment_verts.extend(verts_w)
                for poly in mesh.polygons:
                    mi = poly.material_index
                    has_mat = 0 <= mi < n_mats
                    if has_mat and hidden_flags[mi]:
                        continue
                    cover_polys.append(tuple(idx + c_off for idx in poly.vertices))
                    if is_garment and not (has_mat and skin_flags[mi]):
                        garment_polys.append(tuple(idx + g_off for idx in poly.vertices))
                        garment_normals.append((normal_mat @ poly.normal).normalized())
        finally:
            eval_obj.to_mesh_clear()

    if not visible_body_faces or not garment_polys:
        return {
            "poke_faces": 0,
            "max_protrusion_m": 0.0,
            "visible_body_faces_checked": len(visible_body_faces),
            "excluded_hidden_body_faces": excluded_hidden_faces,
            "garment_faces_indexed": len(garment_polys),
        }

    garment_bvh = BVHTree.FromPolygons(garment_verts, garment_polys)
    cover_bvh = BVHTree.FromPolygons(cover_verts, cover_polys)
    body_bvh = BVHTree.FromPolygons(body_all_verts, body_all_polys)

    min_protrusion_m = 0.0020  # 2.0 mm clearance threshold ignores sub-mm boundary grazing
    max_poke_depth = max(0.018 * height, 0.022)
    outward_cover_dist = max(0.060 * height, 0.080)

    poke_faces = 0
    max_protrusion = 0.0
    sample_locations = []

    for c_w, n_w, _mname in visible_body_faces:
        # 1. Check inward ray (-n): if Body poked outside garment, garment outer shell lies behind c_w inside body volume
        loc_in, _n_in, idx_in, dist_in = garment_bvh.ray_cast(c_w - n_w * 0.0005, -n_w, max_poke_depth)
        if loc_in is None or dist_in < min_protrusion_m:
            continue
        if garment_normals[idx_in].dot(n_w) < 0.45:
            continue
        # 2. Confirm garment hit lies strictly INSIDE body volume (before hitting far wall of Body)
        loc_b, _nb, _ib, dist_b = body_bvh.ray_cast(c_w - n_w * 0.001, -n_w, dist_in)
        if loc_b is not None and dist_b < dist_in - 0.0008:
            continue
        # 3. Confirm face is genuinely protruding into open exterior air (not occluded underneath hair/hood/outer layers)
        loc_out, _n_out, _idx_out, _dist_out = cover_bvh.ray_cast(c_w + n_w * 0.0005, n_w, outward_cover_dist)
        if loc_out is not None:
            continue
        poke_faces += 1
        if dist_in > max_protrusion:
            max_protrusion = float(dist_in)
        if len(sample_locations) < 5:
            sample_locations.append([round(float(c_w.x), 4), round(float(c_w.y), 4), round(float(c_w.z), 4)])

    return {
        "poke_faces": poke_faces,
        "max_protrusion_m": round(max_protrusion, 5),
        "visible_body_faces_checked": len(visible_body_faces),
        "excluded_hidden_body_faces": excluded_hidden_faces,
        "garment_faces_indexed": len(garment_polys),
        "sample_poke_xyz": sample_locations,
    }


def measure_front_backface_holes(objects, center: Vector, height: float, direction, scale: float, glb_mat_map: dict[str, dict]) -> dict:
    """Cast front-camera rays with backface-culling awareness to detect visible single-sided backface holes on outer garment shells."""
    entries = build_evaluated_scene_bvh(objects, glb_mat_map, include_hidden=False)
    if not entries:
        return {"single_sided_backface_hits": 0, "double_sided_backface_hits": 0, "total_garment_rays": 0, "affected_meshes": []}

    lo, hi = evaluated_mesh_bounds(objects)
    cam_loc, cam_right, cam_up, cam_dir, ortho_scale = ortho_camera_basis(center, direction, height, scale)
    grid = 224
    corners = [Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
    gx = [int(((c - cam_loc).dot(cam_right) / ortho_scale + 0.5) * grid) for c in corners]
    gy = [int(((c - cam_loc).dot(cam_up) / ortho_scale + 0.5) * grid) for c in corners]
    x0, x1 = max(0, min(gx) - 2), min(grid - 1, max(gx) + 2)
    y0, y1 = max(0, min(gy) - 2), min(grid - 1, max(gy) + 2)

    single_sided_hits = 0
    double_sided_hits = 0
    total_garment_rays = 0
    affected_meshes: set[str] = set()

    for iy in range(y0, y1 + 1):
        ny = (iy + 0.5) / grid - 0.5
        row_base = cam_loc + cam_up * (ny * ortho_scale)
        for ix in range(x0, x1 + 1):
            nx = (ix + 0.5) / grid - 0.5
            origin = row_base + cam_right * (nx * ortho_scale)
            best_dist = float("inf")
            best_hit = None
            for e in entries:
                loc, _n, idx, dist = e["bvh"].ray_cast(origin, cam_dir)
                if loc is not None and dist < best_dist:
                    best_dist = dist
                    best_hit = (e, e["normals"][idx], e["mats"][idx])
            if best_hit is None:
                continue
            entry, hit_n, hit_mat = best_hit
            obj = entry["obj"]
            if not is_outer_garment_mesh(obj):
                continue
            total_garment_rays += 1
            # Backface relative to camera ray: normal points away from camera (dot > 0.15 ignores grazing silhouette edges)
            if hit_n.dot(cam_dir) > 0.15:
                if is_double_sided_material(hit_mat, glb_mat_map):
                    double_sided_hits += 1
                else:
                    single_sided_hits += 1
                    affected_meshes.add(obj.name)

    return {
        "single_sided_backface_hits": single_sided_hits,
        "double_sided_backface_hits": double_sided_hits,
        "total_garment_rays": total_garment_rays,
        "affected_meshes": sorted(affected_meshes),
    }


def measure_standing_shoulder_ratio(armature, objects, pb: dict, height: float, glb_mat_map: dict[str, dict]) -> dict:
    """Measure silhouette shoulder width in 68-degree standing pose relative to head width and base-body shoulder width."""
    lua, rua = pb.get("lua"), pb.get("rua")
    head_b = pb.get("head")
    neck_b = pb.get("neck")
    if lua is None or rua is None:
        return {
            "status": "skipped_missing_arm_bones",
            "silhouette_shoulder_width_m": None,
            "base_body_shoulder_width_m": None,
            "head_width_m": None,
            "shoulder_to_head_ratio": None,
            "shoulder_to_base_body_ratio": None,
        }

    lua_p = armature.matrix_world @ lua.head
    rua_p = armature.matrix_world @ rua.head
    shoulder_z = 0.5 * (lua_p.z + rua_p.z)
    shoulder_y = 0.5 * (lua_p.y + rua_p.y)
    z_band_half = max(0.024 * height, 0.028)
    y_band_half = max(0.16 * height, 0.18)

    head_z_lo = (armature.matrix_world @ head_b.head).z if head_b else (
        (armature.matrix_world @ neck_b.head).z + 0.03 * height if neck_b else shoulder_z + 0.08 * height
    )
    head_z_hi = head_z_lo + 0.14 * height

    depsgraph = bpy.context.evaluated_depsgraph_get()
    sil_xs: list[float] = []
    body_xs: list[float] = []
    head_xs: list[float] = []

    for obj in objects:
        if obj.type != "MESH":
            continue
        is_hair = is_hair_mesh(obj)
        is_body = is_base_body_mesh(obj)
        is_face = is_face_mesh(obj)
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            if not mesh.vertices:
                continue
            mat_w = eval_obj.matrix_world.copy()
            mats = list(mesh.materials)
            verts_w = [mat_w @ v.co for v in mesh.vertices]

            # Base body anatomical shoulder width uses ALL body vertices (even occluded-hidden ones)
            if is_body:
                for p in verts_w:
                    if abs(p.z - shoulder_z) <= z_band_half and abs(p.y - shoulder_y) <= y_band_half:
                        body_xs.append(float(p.x))

            # Head anatomical width uses Face mesh (or Body above head_z_lo as fallback)
            if is_face:
                for p in verts_w:
                    if head_z_lo <= p.z <= head_z_hi:
                        head_xs.append(float(p.x))

            # Outer silhouette shoulder width excludes hair & hidden faces
            if not is_hair and not is_face:
                hidden_flags = [is_hidden_material(m, glb_mat_map) for m in mats]
                n_mats = len(mats)
                visible_verts: set[int] = set()
                for poly in mesh.polygons:
                    mi = poly.material_index
                    if 0 <= mi < n_mats and hidden_flags[mi]:
                        continue
                    for vi in poly.vertices:
                        visible_verts.add(vi)
                for vi in visible_verts:
                    p = verts_w[vi]
                    if abs(p.z - shoulder_z) <= z_band_half and abs(p.y - shoulder_y) <= y_band_half:
                        sil_xs.append(float(p.x))
        finally:
            eval_obj.to_mesh_clear()

    if not head_xs:
        # Fallback if VRM has no separate Face mesh
        for obj in objects:
            if obj.type != "MESH" or is_hair_mesh(obj):
                continue
            eval_obj = obj.evaluated_get(depsgraph)
            mesh = eval_obj.to_mesh()
            try:
                mat_w = eval_obj.matrix_world.copy()
                for v in mesh.vertices:
                    p = mat_w @ v.co
                    if head_z_lo <= p.z <= head_z_hi:
                        head_xs.append(float(p.x))
            finally:
                eval_obj.to_mesh_clear()

    def robust_span(vals: list[float], p_lo: float = 1.0, p_hi: float = 99.0) -> float | None:
        if len(vals) < 6:
            return None
        arr = np.asarray(vals, dtype=np.float64)
        return float(np.percentile(arr, p_hi) - np.percentile(arr, p_lo))

    sil_w = robust_span(sil_xs, 0.5, 99.5)
    body_w = robust_span(body_xs, 0.5, 99.5)
    head_w = robust_span(head_xs, 1.5, 98.5)

    # Fallback: if all body shoulder faces were visible and no separate outfit existed, sil_w == body_w
    if sil_w is None and body_w is not None:
        sil_w = body_w

    sh_to_head = (sil_w / head_w) if (sil_w is not None and head_w and head_w > 1e-4) else None
    sh_to_body = (sil_w / body_w) if (sil_w is not None and body_w and body_w > 1e-4) else None
    body_to_head = (body_w / head_w) if (body_w is not None and head_w and head_w > 1e-4) else None

    status = "ok"
    warning_msg = None
    if sh_to_body is not None and sh_to_body < 0.90:
        status = "warning_collapsed"
        warning_msg = f"standing_shoulder_ratio collapsed vs base body ({sh_to_body:.3f} < 0.90)"
    elif sh_to_body is not None and sh_to_body > 1.85:
        status = "warning_inflated"
        warning_msg = f"standing_shoulder_ratio inflated vs base body ({sh_to_body:.3f} > 1.85)"
    elif sh_to_head is not None and sh_to_head < 1.10:
        status = "warning_collapsed"
        warning_msg = f"standing_shoulder_ratio collapsed vs head ({sh_to_head:.3f} < 1.10)"
    elif sh_to_head is not None and sh_to_head > 3.60:
        status = "warning_inflated"
        warning_msg = f"standing_shoulder_ratio inflated vs head ({sh_to_head:.3f} > 3.60)"

    return {
        "status": status,
        "warning": warning_msg,
        "shoulder_z_m": round(float(shoulder_z), 4),
        "silhouette_shoulder_width_m": round(sil_w, 4) if sil_w is not None else None,
        "base_body_shoulder_width_m": round(body_w, 4) if body_w is not None else None,
        "head_width_m": round(head_w, 4) if head_w is not None else None,
        "shoulder_to_head_ratio": round(sh_to_head, 4) if sh_to_head is not None else None,
        "shoulder_to_base_body_ratio": round(sh_to_body, 4) if sh_to_body is not None else None,
        "base_body_shoulder_to_head_ratio": round(body_to_head, 4) if body_to_head is not None else None,
    }


def evaluate_pose_geometry_gates(center: Vector, height: float, armature, objects, pb: dict, glb_mat_map: dict[str, dict]):
    """Run pose_base_poke_count, front_backface_hole_count, and standing_shoulder_ratio in 68-deg standing & dynamic poses."""
    # Pose 1: 68-degree natural standing (settled softly to match qa_natural_poses.png)
    apply_natural_standing_68_pose(armature, pb, settle_frames=16)
    lo_68, hi_68 = evaluated_mesh_bounds(objects)
    center_68 = (lo_68 + hi_68) * 0.5
    height_68 = max(hi_68.z - lo_68.z, height, 0.1)

    poke_68 = measure_pose_base_poke(objects, height_68, glb_mat_map)
    bf_68 = measure_front_backface_holes(objects, center_68, height_68, (0, -1, 0), height_68 * 1.16, glb_mat_map)
    shoulder_report = measure_standing_shoulder_ratio(armature, objects, pb, height_68, glb_mat_map)

    # Pose 2: Torso-Twist + Raised-Arm Dynamic pose
    apply_dynamic_twist_raised_pose(armature, pb, settle_frames=12)
    lo_dyn, hi_dyn = evaluated_mesh_bounds(objects)
    center_dyn = (lo_dyn + hi_dyn) * 0.5
    height_dyn = max(hi_dyn.z - lo_dyn.z, height, 0.1)

    poke_dyn = measure_pose_base_poke(objects, height_dyn, glb_mat_map)
    bf_dyn = measure_front_backface_holes(objects, center_dyn, height_dyn, (0.22, -1, 0.08), height_dyn * 1.18, glb_mat_map)

    reset_pose(armature)

    total_pokes = int(poke_68["poke_faces"] + poke_dyn["poke_faces"])
    pose_base_poke = {
        "passed": total_pokes == 0,
        "target": 0,
        "total_poke_faces": total_pokes,
        "max_protrusion_m": round(max(poke_68["max_protrusion_m"], poke_dyn["max_protrusion_m"]), 5),
        "excluded_hidden_body_faces": int(poke_68["excluded_hidden_body_faces"]),
        "poses": {
            "stand_68": poke_68,
            "dynamic_twist_raise": poke_dyn,
        },
    }

    total_bf_holes = int(bf_68["single_sided_backface_hits"] + bf_dyn["single_sided_backface_hits"])
    front_backface_holes = {
        "passed": total_bf_holes == 0,
        "target": 0,
        "total_single_sided_backface_hits": total_bf_holes,
        "total_double_sided_backface_hits": int(bf_68["double_sided_backface_hits"] + bf_dyn["double_sided_backface_hits"]),
        "poses": {
            "stand_68": bf_68,
            "dynamic_twist_raise": bf_dyn,
        },
    }

    return total_pokes, pose_base_poke, total_bf_holes, front_backface_holes, shoulder_report


def collect_live_spring_colliders(armature) -> tuple[dict[str, dict], dict[str, set[str]]]:
    """Read live world-space Sphere/Capsule collider geometry in the current Blender pose."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    sb = armature.data.vrm_addon_extension.spring_bone1
    colliders: dict[str, dict] = {}
    for col in sb.colliders:
        cid = str(col.uuid)
        obj = getattr(col, "bpy_object", None)
        if obj is None:
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        start = Vector(eval_obj.matrix_world.translation)
        shape_type = str(getattr(col, "shape_type", "Sphere"))
        if shape_type == "Capsule":
            tail_obj = next(iter(obj.children), None)
            if tail_obj is not None:
                end = Vector(tail_obj.evaluated_get(depsgraph).matrix_world.translation)
            else:
                off = Vector(col.shape.capsule.offset)
                tail = Vector(col.shape.capsule.tail)
                end = start + (eval_obj.matrix_world.to_3x3() @ (tail - off))
            colliders[cid] = {
                "type": "Capsule",
                "name": obj.name,
                "start": start,
                "end": end,
                "radius": float(col.shape.capsule.radius),
            }
        else:
            colliders[cid] = {
                "type": "Sphere",
                "name": obj.name,
                "center": start,
                "radius": float(col.shape.sphere.radius),
            }
    group_map = {
        str(g.uuid): {str(item.collider_uuid) for item in g.colliders}
        for g in sb.collider_groups
    }
    return colliders, group_map


def live_collider_closest_and_penetration(point: Vector, hit_radius: float, col: dict) -> tuple[Vector, float]:
    if col["type"] == "Capsule":
        start, end = col["start"], col["end"]
        delta = end - start
        t = min(1.0, max(0.0, (point - start).dot(delta) / max(delta.length_squared, 1e-12)))
        closest = start + delta * t
    else:
        closest = col["center"]
    dist = (point - closest).length
    pen = max(0.0, float(col["radius"]) + float(hit_radius) - dist)
    return closest, pen


def evaluate_spring_clearances_in_current_pose(armature) -> tuple[float, float, dict | None]:
    """Return (max_forced_deflection_deg, max_penetration_m, worst_detail) in the current armature pose."""
    sb = armature.data.vrm_addon_extension.spring_bone1
    colliders, group_map = collect_live_spring_colliders(armature)
    max_deflection_deg = 0.0
    max_pen_m = 0.0
    worst = None

    for spring_row in sb.springs:
        bound_cids: set[str] = set()
        for sg in spring_row.collider_groups:
            bound_cids.update(group_map.get(str(sg.collider_group_uuid), set()))
        bound_cols = [colliders[cid] for cid in bound_cids if cid in colliders]
        if not bound_cols:
            continue
        joints = list(spring_row.joints)
        for ji in range(len(joints) - 1):
            j_cur = joints[ji]
            j_nxt = joints[ji + 1]
            pb_cur = armature.pose.bones.get(j_cur.node.bone_name)
            pb_nxt = armature.pose.bones.get(j_nxt.node.bone_name)
            if pb_cur is None or pb_nxt is None:
                continue
            head = armature.matrix_world @ pb_cur.head
            tail = armature.matrix_world @ pb_nxt.head
            seg = tail - head
            seg_len = seg.length
            if seg_len < 1e-6:
                continue
            hit_radius = float(j_cur.hit_radius)

            # Measure direct penetration and iteratively project tail out of overlapping bound colliders
            pushed = tail.copy()
            joint_max_pen = 0.0
            worst_col_name = None
            for col in bound_cols:
                closest, pen = live_collider_closest_and_penetration(tail, hit_radius, col)
                if pen > joint_max_pen:
                    joint_max_pen = pen
                    worst_col_name = col["name"]
            if joint_max_pen > 0.0:
                for _ in range(3):
                    for col in bound_cols:
                        closest, pen = live_collider_closest_and_penetration(pushed, hit_radius, col)
                        if pen > 0.0:
                            push_dir = pushed - closest
                            if push_dir.length < 1e-8:
                                push_dir = seg.normalized()
                            else:
                                push_dir.normalize()
                            pushed = closest + push_dir * (float(col["radius"]) + hit_radius)
                    p_vec = pushed - head
                    if p_vec.length > 1e-8:
                        pushed = head + p_vec.normalized() * seg_len
                v_rest = seg.normalized()
                v_pushed = (pushed - head).normalized()
                deflection_deg = math.degrees(v_rest.angle(v_pushed))
            else:
                deflection_deg = 0.0

            if joint_max_pen > max_pen_m or deflection_deg > max_deflection_deg:
                if joint_max_pen > max_pen_m:
                    max_pen_m = joint_max_pen
                if deflection_deg > max_deflection_deg:
                    max_deflection_deg = deflection_deg
                if worst is None or deflection_deg >= worst["deflection_deg"] or joint_max_pen >= worst["penetration_m"]:
                    worst = {
                        "spring": str(getattr(spring_row, "vrm_name", "") or spring_row.name),
                        "joint": str(pb_cur.name),
                        "collider": worst_col_name,
                        "penetration_m": round(float(joint_max_pen), 6),
                        "deflection_deg": round(float(deflection_deg), 3),
                    }

    return max_deflection_deg, max_pen_m, worst


def evaluate_dynamic_spring_safety(armature, pb: dict) -> tuple[float, float, dict]:
    """Evaluate natural_pose_max_deflection_deg (68-deg standing) and impulse_penetration_m (deterministic impulse sim)."""
    # 1. Pure 68-degree natural standing pose clearance & forced collision deflection (pre-sim rest posture)
    apply_natural_standing_68_pose(armature, pb, settle_frames=0)
    nat_deflection_deg, nat_overlap_m, nat_worst = evaluate_spring_clearances_in_current_pose(armature)

    # 2. Deterministic multi-step SpringBone impulse simulation (gravity settle + lateral/forward torso impulse + rebound)
    sb = armature.data.vrm_addon_extension.spring_bone1
    if not sb.enable_animation:
        sb.enable_animation = True
    try:
        bpy.ops.vrm.reset_spring_bone1_animation_state(armature_object_name=armature.name)
    except Exception:
        pass

    sgn = arm_lower_sign(armature, pb)
    spine_b = pb.get("chest") or pb.get("spine")
    head_b = pb.get("head")

    max_imp_pen = 0.0
    max_imp_deflection = 0.0
    imp_worst = None
    total_steps = 0

    def sample_step(phase_name: str, step_idx: int):
        nonlocal max_imp_pen, max_imp_deflection, imp_worst
        d_deg, pen_m, detail = evaluate_spring_clearances_in_current_pose(armature)
        if pen_m > max_imp_pen:
            max_imp_pen = pen_m
            if detail is not None:
                imp_worst = {**detail, "phase": phase_name, "step": step_idx}
        if d_deg > max_imp_deflection:
            max_imp_deflection = d_deg

    # Phase A: Gravity settle (10 steps at 30 Hz)
    for i in range(10):
        simulate_spring(armature, 1)
        total_steps += 1
        sample_step("gravity_settle", i)

    # Phase B: Lateral + forward torso impulse (6 steps)
    for i in range(6):
        armature.location.x += 0.024 * sgn
        armature.location.y -= 0.018
        rotate_world(armature, spine_b, "Z", 2.5 * sgn)
        rotate_world(armature, spine_b, "X", 1.8)
        rotate_world(armature, head_b, "Y", -2.0 * sgn)
        bpy.context.view_layer.update()
        simulate_spring(armature, 1)
        total_steps += 1
        sample_step("torso_impulse", i)

    # Phase C: Sudden stop & rebound under gravity (10 steps)
    for i in range(10):
        simulate_spring(armature, 1)
        total_steps += 1
        sample_step("rebound_settle", i)

    reset_pose(armature)

    nat_deflection_r = round(float(nat_deflection_deg), 3)
    imp_pen_r = round(float(max_imp_pen), 6)
    detail_report = {
        "natural_pose_max_deflection_deg": nat_deflection_r,
        "natural_pose_max_overlap_m": round(float(nat_overlap_m), 6),
        "natural_pose_worst": nat_worst,
        "impulse_penetration_m": imp_pen_r,
        "impulse_max_deflection_deg": round(float(max_imp_deflection), 3),
        "impulse_worst": imp_worst,
        "impulse_steps": total_steps,
        "passed": (nat_deflection_r <= 35.0) and (imp_pen_r <= 0.015),
    }
    return nat_deflection_r, imp_pen_r, detail_report


def evaluate_hair_forehead_gap(armature, objects, glb_mat_map: dict[str, dict]) -> dict:
    """Measure frontmost bangs/upper-hair protrusion ahead of VRoid Face in rest pose (-Y is forward in Blender).
    Flags visor-like floating hair overhangs (> 0.045 m) caused by blind total-hair-height scaling."""
    reset_pose(armature)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    face_pts: list[np.ndarray] = []
    hair_pts: list[np.ndarray] = []

    for obj in objects:
        if obj.type != "MESH":
            continue
        is_f = is_face_mesh(obj)
        is_h = is_hair_mesh(obj)
        if not is_f and not is_h:
            continue
        if "scalp_liner" in obj.name.lower():
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            if not mesh.vertices:
                continue
            mat_w = eval_obj.matrix_world
            coords = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", coords)
            pts = coords.reshape((-1, 3))
            rot = np.array(mat_w.to_3x3(), dtype=np.float64)
            trans = np.array(mat_w.translation, dtype=np.float64)
            world_pts = pts @ rot.T + trans
            if is_f:
                face_pts.append(world_pts)
            else:
                hair_pts.append(world_pts)
        finally:
            eval_obj.to_mesh_clear()

    if not face_pts or not hair_pts:
        return {"status": "skipped_no_separate_hair_or_face", "forehead_gap_m": None, "target_max_m": 0.045}

    F = np.vstack(face_pts)
    H = np.vstack(hair_pts)
    f_lo, f_hi = F.min(axis=0), F.max(axis=0)
    head_cx = 0.5 * float(f_lo[0] + f_hi[0])
    face_min_y = float(F[:, 1].min())
    upper_m = (H[:, 2] > float(f_lo[2]) - 0.02) & (H[:, 2] < float(f_hi[2]) + 0.08) & (np.abs(H[:, 0] - head_cx) < 0.16)
    if int(upper_m.sum()) < 20:
        return {"status": "skipped_insufficient_upper_hair", "forehead_gap_m": None, "target_max_m": 0.045}

    hair_p05_y = float(np.percentile(H[upper_m, 1], 0.5))
    hair_raw_min_y = float(H[upper_m, 1].min())
    gap_p05 = face_min_y - hair_p05_y
    gap_raw = face_min_y - hair_raw_min_y
    # Also verify lateral crown centering (catches off-center wigs from asymmetric bangs)
    crown_m = (H[:, 2] >= float(f_lo[2]) + 0.09) & (H[:, 2] <= float(f_hi[2]) + 0.06)
    crown_x_offset = None
    if int(crown_m.sum()) >= 40:
        cp5, cp95 = np.percentile(H[crown_m, 0], [5.0, 95.0])
        crown_x_offset = 0.5 * float(cp5 + cp95) - head_cx
    status = "warning_overhang" if gap_p05 > 0.045 else ("warning_offcenter" if (crown_x_offset is not None and abs(crown_x_offset) > 0.012) else "ok")
    return {
        "status": status,
        "forehead_gap_m": round(gap_p05, 5),
        "forehead_gap_raw_max_m": round(gap_raw, 5),
        "hair_crown_x_offset_m": round(crown_x_offset, 5) if crown_x_offset is not None else None,
        "target_max_m": 0.045,
        "face_front_y_m": round(face_min_y, 5),
        "hair_front_y_m": round(hair_p05_y, 5),
    }


def evaluate_effective_physics_sway(sanity: dict, physics_metrics: list[dict]) -> dict:
    """Verify SpringBones exhibit real observable deflection under lateral/head impulse (catches frozen/over-weighted chains)."""
    spring_count = len(sanity.get("springs", []))
    if spring_count == 0:
        return {"status": "skipped_no_springs", "spring_count": 0, "impulse_delta_deg": None, "settling_delta_deg": None}
    by_state = {m.get("state"): m for m in physics_metrics}
    imp = by_state.get("impulse")
    stl = by_state.get("settling")
    imp_delta = float(imp["delta_from_rest_deg"]) if imp and "delta_from_rest_deg" in imp else 0.0
    stl_delta = float(stl["delta_from_rest_deg"]) if stl and "delta_from_rest_deg" in stl else 0.0
    status = "warning_frozen_physics" if imp_delta < 3.0 else "ok"
    return {
        "status": status,
        "spring_count": spring_count,
        "impulse_delta_deg": round(imp_delta, 3),
        "settling_delta_deg": round(stl_delta, 3),
        "min_expected_impulse_deg": 3.0,
    }


def evaluate_visible_hand_integrity(armature, objects, pb, glb_mat_map: dict[str, dict]) -> dict:
    """Hard gate verifying BOTH left and right hands have visible geometry (either VRoid Body fingers
    or a gloved outfit shell). Catches mutual-deletion bugs where strip_arms=True strips Tripo hands
    AND fit_overrides.occlude_hand_sides hides VRoid base hands simultaneously!"""
    hips_pb = pb.get("hips")
    cx = float((armature.matrix_world @ armature.data.bones[hips_pb.name].head_local).x) if (hips_pb and hips_pb.name in armature.data.bones) else 0.0

    side_targets: dict[str, tuple[Vector, float]] = {}
    for side, key in (("left", "lhand"), ("right", "rhand")):
        h_pb = pb.get(key)
        if not h_pb or h_pb.name not in armature.data.bones:
            continue
        b = armature.data.bones[h_pb.name]
        head_w = armature.matrix_world @ b.head_local
        side_sign = 1.0 if (float(head_w.x) - cx) >= 0.0 else -1.0
        side_targets[side] = (head_w, side_sign)

    counts = {side: {"total_verts": 0, "body_verts": 0, "garment_verts": 0} for side in side_targets}
    for obj in objects:
        if obj.type != "MESH" or is_face_mesh(obj) or is_hair_mesh(obj):
            continue
        me = obj.data
        if not me or not me.polygons:
            continue
        mats = list(me.materials)
        n_mats = len(mats)
        hidden_flags = [is_hidden_material(m, glb_mat_map) for m in mats]
        vis_verts: set[int] = set()
        for poly in me.polygons:
            mi = poly.material_index
            if 0 <= mi < n_mats and hidden_flags[mi]:
                continue
            for vi in poly.vertices:
                vis_verts.add(int(vi))
        if not vis_verts:
            continue
        is_body = is_base_body_mesh(obj)
        mw = obj.matrix_world
        for vi in vis_verts:
            w = mw @ me.vertices[vi].co
            for side, (hand_w, side_sign) in side_targets.items():
                dx_out = (float(w.x) - float(hand_w.x)) * side_sign
                if dx_out >= -0.005 and abs(float(w.z) - float(hand_w.z)) < 0.085 and abs(float(w.y) - float(hand_w.y)) < 0.085:
                    counts[side]["total_verts"] += 1
                    if is_body:
                        counts[side]["body_verts"] += 1
                    else:
                        counts[side]["garment_verts"] += 1

    min_verts = 80
    missing_sides = [side for side, info in counts.items() if info["total_verts"] < min_verts]
    return {
        "passed": len(missing_sides) == 0,
        "min_verts_per_hand": min_verts,
        "missing_hand_sides": missing_sides,
        "per_side": counts,
    }


def build_input_vs_output_sheet(spec_path: Path | None, vrm_front_png: Path, out_png: Path, env_python: Path | None) -> str | None:
    """Build a 6-panel Input-vs-Final-VRM comparison sheet (Full + Face/Collar, side-by-side & 50/50 overlay)."""
    if not spec_path or not spec_path.exists() or not vrm_front_png.exists() or not env_python or not env_python.exists():
        return None
    try:
        spec_doc = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    dv = spec_doc.get("design_views") or {}
    ref_str = dv.get("front") or spec_doc.get("design_sheet")
    if not ref_str or not Path(ref_str).exists():
        return None
    py_code = r'''
import sys, numpy as np
from PIL import Image, ImageDraw
ref = Image.open(sys.argv[1]).convert("RGB")
vrm = Image.open(sys.argv[2]).convert("RGB")
out = sys.argv[3]
def norm(im, size=900):
    arr = np.asarray(im, dtype=np.float32)
    bg = np.median(arr[0], axis=0)
    mask = np.linalg.norm(arr - bg, axis=2) > 22.0
    ys = np.flatnonzero(mask.any(axis=1)); xs = np.flatnonzero(mask.any(axis=0))
    if ys.size < 20 or xs.size < 20:
        return im.resize((size, size), Image.Resampling.LANCZOS)
    y0, y1 = int(ys[0]), int(ys[-1]); x0, x1 = int(xs[0]), int(xs[-1])
    h = max(y1 - y0, 1); cx = 0.5 * (x0 + x1); cy = 0.5 * (y0 + y1)
    side = int(h * 1.06)
    box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
    canvas = Image.new("RGB", (side, side), tuple(bg.astype(int)))
    sx0, sy0, sx1, sy1 = max(0, box[0]), max(0, box[1]), min(im.width, box[2]), min(im.height, box[3])
    canvas.paste(im.crop((sx0, sy0, sx1, sy1)), (sx0 - box[0], sy0 - box[1]))
    return canvas.resize((size, size), Image.Resampling.LANCZOS)
r_full = norm(ref, 900); v_full = norm(vrm, 900); ov_full = Image.blend(r_full, v_full, 0.5)
r_face = r_full.crop((225, 20, 675, 420)).resize((900, 800), Image.Resampling.LANCZOS)
v_face = v_full.crop((225, 20, 675, 420)).resize((900, 800), Image.Resampling.LANCZOS)
ov_face = Image.blend(r_face, v_face, 0.5)
sheet = Image.new("RGB", (2700, 1780), (24, 26, 34))
draw = ImageDraw.Draw(sheet)
for i, (im_t, lbl) in enumerate([(r_full, "1. INPUT DESIGN (Full)"), (v_full, "2. FINAL VRM (Full)"), (ov_full, "3. 50/50 OVERLAY (Full)")]):
    sheet.paste(im_t, (i * 900, 40)); draw.text((i * 900 + 20, 12), lbl, fill=(255, 255, 255))
for i, (im_t, lbl) in enumerate([(r_face, "4. INPUT FACE & COLLAR"), (v_face, "5. FINAL VRM FACE & COLLAR"), (ov_face, "6. 50/50 OVERLAY FACE & COLLAR")]):
    sheet.paste(im_t, (i * 900, 960)); draw.text((i * 900 + 20, 932), lbl, fill=(255, 255, 255))
for y in [105, 225, 290, 505, 875]:
    draw.line([(0, 40 + y), (2700, 40 + y)], fill=(255, 80, 120), width=1)
sheet.save(out)
'''
    proc = subprocess.run([str(env_python), "-c", py_code, str(ref_str), str(vrm_front_png), str(out_png)], capture_output=True, text=True)
    if proc.returncode != 0:
        log("input_vs_output comparison skipped", proc.stderr.strip()[:200])
        return None
    log("input_vs_output comparison written:", out_png)
    return str(out_png)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vrm", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--fail-on-sanity", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    args.vrm = args.vrm.resolve()
    args.outdir = args.outdir.resolve()
    if bpy is None:
        parser.error("Stage 3 visual QA requires Blender. Use audit_serialized_vrm() for the Python GLB gates")
    args.outdir.mkdir(parents=True, exist_ok=True)
    with args.vrm.open("rb") as stream:
        vrm_sha256 = file_digest(stream, "sha256").hexdigest()
    glb = read_vrm_glb(args.vrm)
    doc = glb.document
    spec = {}
    spec_error = None
    if args.spec:
        try:
            spec = json.loads(args.spec.read_text(encoding="utf-8-sig"))
            if not isinstance(spec, dict):
                raise ValueError("expected a JSON object")
        except (ValueError, OSError) as exc:
            spec_error = f"invalid Stage 3 QA spec {args.spec}: {exc}"
            spec = {}
    serialized = audit_serialized_vrm(glb, spec, source_path=args.vrm)
    del glb
    bpy.ops.wm.read_factory_settings(use_empty=True)
    enable_vrm = getattr(bpy.ops.preferences, "addon_enable", None)
    if enable_vrm:
        try:
            bpy.ops.preferences.addon_enable(module="bl_ext.user_default.vrm")
        except Exception:
            pass
    imported = bpy.ops.import_scene.vrm(filepath=str(args.vrm))
    if "FINISHED" not in imported:
        raise RuntimeError(f"fresh VRM import failed: {imported}")
    objects = list(bpy.context.scene.objects)
    armature = next((obj for obj in objects if obj.type == "ARMATURE"), None)
    if armature is None:
        raise RuntimeError("fresh VRM import produced no armature")
    bpy.context.view_layer.update()
    world_state = node_world_matrices(doc)
    sanity = structural_gate(args.vrm, objects, doc, world_state)
    sanity["long_skirt_physics"] = serialized["long_skirt_physics"]
    sanity["failures"].extend(serialized["long_skirt_physics"]["failures"])
    sanity["passed"] = not sanity["failures"]
    (args.outdir / "sanity_report.json").write_text(json.dumps(sanity, indent=2) + "\n", encoding="utf-8")
    self_audit, mesh_weight_cliff_edges, probes = audit_rig_anomalies(armature, objects, doc, world_state[1], sanity, spec)
    audit_errors = [row for row in serialized["failures"] if row not in sanity["failures"]]
    audit_errors.extend(f"self_audit: {row['anomaly_class']}" for row in self_audit['findings'] if row['severity'] == 'error')
    if spec_error:
        audit_errors.append(spec_error)
    audit_warnings = [f"self_audit: {row['anomaly_class']}" for row in self_audit['findings'] if row['severity'] == 'warning']
    report_path = args.outdir / "qa_report.json"
    # Publish rest evidence before issuing render calls. An interrupted render
    # leaves an explicitly incomplete report for this import.
    report_path.write_text(json.dumps({"sanity": sanity, "self_audit": self_audit, "fresh_import": True,
                                       "serialized_glb": serialized, "vrm_sha256": vrm_sha256,
                                       "passed": False, "qa_complete": False,
                                       "failures": [*sanity["failures"], *dict.fromkeys(audit_errors)],
                                       "warnings": [*sanity["warnings"], *dict.fromkeys(audit_warnings)]}, indent=2) + "\n",
                           encoding="utf-8")
    if args.fail_on_sanity and (not sanity["passed"] or not serialized["passed"]):
        raise RuntimeError("Stage 3 structural or serialized VRM gate failed")
    try:
        env_doc = json.loads((ROOT / "config" / "env.json").read_text(encoding="utf-8"))
        env_python = Path(env_doc.get("python", ""))
    except Exception:
        env_python = None
    scene, camera, center, height = setup_render(objects, args.outdir)
    glb_mat_map = build_glb_material_map(doc)
    pb = get_humanoid_pose_bones(armature)
    diagnostics_failure = None
    try:
        diagnostic_boards = render_diagnostic_boards(scene, camera, center, height, armature, probes, args.outdir, env_python, glb_mat_map)
    except Exception as exc:
        diagnostics_failure = f"diagnostic_boards: {type(exc).__name__}: {exc}"
        diagnostic_boards = {}
        log(diagnostics_failure)
    del probes
    physics_metrics = render_qa(scene, camera, center, height, armature, objects, args.outdir, env_python)
    natural_poses_sheet = render_natural_poses_sheet(scene, camera, center, height, armature, objects, pb, args.outdir, env_python)
    skin_tone_parity, highlight_clipping = evaluate_front_render_gates(
        center, height, armature, objects, pb, args.outdir / "textured_Front.png", glb_mat_map
    )
    (
        pose_base_poke_count,
        pose_base_poke,
        front_backface_hole_count,
        front_backface_holes,
        standing_shoulder_ratio,
    ) = evaluate_pose_geometry_gates(center, height, armature, objects, pb, glb_mat_map)
    natural_pose_max_deflection_deg, impulse_penetration_m, dynamic_spring_safety = evaluate_dynamic_spring_safety(armature, pb)
    hair_forehead_gap = evaluate_hair_forehead_gap(armature, objects, glb_mat_map)
    effective_physics_sway = evaluate_effective_physics_sway(sanity, physics_metrics)
    visible_hand_integrity = evaluate_visible_hand_integrity(armature, objects, pb, glb_mat_map)
    cmp_png = build_input_vs_output_sheet(args.spec, args.outdir / "textured_Front.png", args.outdir / "qa_input_vs_output.png", env_python)

    face_match_png = None
    try:
        if args.spec and args.spec.is_file() and (args.outdir / "textured_Front.png").is_file():
            spec_fm = json.loads(args.spec.read_text(encoding="utf-8"))
            dv = spec_fm.get("design_views") or {}
            ref_src = dv.get("front") or spec_fm.get("design_sheet")
            if ref_src and Path(ref_src).is_file():
                py_bin = env_python if (env_python and env_python.is_file()) else Path(sys.executable)
                t0_dir = str(Path(__file__).resolve().parent)
                out_fm = args.outdir / "qa_face_match.png"
                code_fm = (
                    "import sys; from pathlib import Path; "
                    f"sys.path.insert(0, {t0_dir!r}); "
                    "import stage0_tpose_ref as s0; "
                    f"s0.render_face_match_board(Path({str(ref_src)!r}), Path({str(args.outdir / 'textured_Front.png')!r}), Path({str(out_fm)!r}))"
                )
                r_fm = subprocess.run([str(py_bin), "-c", code_fm], capture_output=True, text=True)
                if r_fm.returncode == 0 and out_fm.is_file():
                    face_match_png = str(out_fm)
                    log("qa_face_match rendered:", face_match_png)
    except Exception as exc:
        log("qa_face_match skipped due to error:", exc)

    high_contrast_qa = None
    try:
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import qa_high_contrast as qhc
        high_contrast_qa = qhc.run_high_contrast_qa(
            scene, camera, center, height, armature, objects, pb, glb_mat_map, args.outdir, env_python
        )
    except Exception as exc:
        log("high_contrast_qa skipped due to error:", exc)
        high_contrast_qa = {"error": str(exc)}

    qa_failures = list(dict.fromkeys(audit_errors))
    qa_warnings = list(dict.fromkeys(audit_warnings))
    if diagnostics_failure:
        qa_failures.append(diagnostics_failure)

    if not skin_tone_parity["passed"]:
        qa_failures.append(
            f"skin_tone_parity failed: max_color_delta={skin_tone_parity['max_color_delta']}, "
            f"max_luma_delta={skin_tone_parity['max_luma_delta']} ({skin_tone_parity['worst_pair']})"
        )
    elif skin_tone_parity.get("status") == "warning_moderate_delta":
        qa_warnings.append(
            f"skin_tone_parity moderate delta: max_color_delta={skin_tone_parity['max_color_delta']}, "
            f"max_luma_delta={skin_tone_parity['max_luma_delta']} ({skin_tone_parity['worst_pair']})"
        )

    clip_ratio = float(highlight_clipping["highlight_clipping_ratio"])
    if clip_ratio >= 0.12:
        qa_failures.append(f"highlight_clipping_ratio={clip_ratio:.4f} >= 0.12 (severe highlight blowout)")
    elif clip_ratio >= 0.05:
        qa_warnings.append(f"highlight_clipping_ratio={clip_ratio:.4f} >= 0.05 target")

    if pose_base_poke_count >= 12 and float(pose_base_poke["max_protrusion_m"]) >= 0.004:
        qa_failures.append(
            f"pose_base_poke_count={pose_base_poke_count} (max_protrusion={pose_base_poke['max_protrusion_m']:.4f}m)"
        )
    elif pose_base_poke_count > 0:
        qa_warnings.append(
            f"pose_base_poke_count={pose_base_poke_count} (max_protrusion={pose_base_poke['max_protrusion_m']:.4f}m)"
        )

    total_cliffs = int(mesh_weight_cliff_edges["total_cliff_edges"])
    max_cliff_ratio = max(
        (float(m.get("cliff_ratio", 0.0)) for m in mesh_weight_cliff_edges.get("per_mesh", {}).values()),
        default=0.0,
    )
    if total_cliffs > 200 and max_cliff_ratio > 0.02:
        qa_failures.append(f"mesh_weight_cliff_edges severe: {total_cliffs} edges (max_ratio={max_cliff_ratio:.4f})")
    elif total_cliffs > 0:
        qa_warnings.append(f"mesh_weight_cliff_edges: {total_cliffs} interior edges > 0.50 jump")

    if front_backface_hole_count >= 25:
        qa_failures.append(f"front_backface_hole_count={front_backface_hole_count} single-sided backface hits")
    elif front_backface_hole_count > 0:
        qa_warnings.append(f"front_backface_hole_count={front_backface_hole_count} single-sided backface hits")

    if standing_shoulder_ratio.get("warning"):
        qa_warnings.append(str(standing_shoulder_ratio["warning"]))

    if natural_pose_max_deflection_deg > 45.0:
        qa_failures.append(f"natural_pose_max_deflection_deg={natural_pose_max_deflection_deg:.2f}deg > 45deg")
    elif natural_pose_max_deflection_deg > 15.0:
        qa_warnings.append(f"natural_pose_max_deflection_deg={natural_pose_max_deflection_deg:.2f}deg > 15deg")

    if impulse_penetration_m > 0.020:
        qa_failures.append(f"impulse_penetration_m={impulse_penetration_m:.5f}m > 0.020m")
    elif impulse_penetration_m > 0.005:
        qa_warnings.append(f"impulse_penetration_m={impulse_penetration_m:.5f}m > 0.005m")

    if hair_forehead_gap.get("status") == "warning_overhang":
        qa_warnings.append(
            f"hair_forehead_gap={hair_forehead_gap['forehead_gap_m']:.4f}m > {hair_forehead_gap['target_max_m']:.3f}m (visor overhang)"
        )
    if effective_physics_sway.get("status") == "warning_frozen_physics":
        qa_warnings.append(
            f"effective_physics_sway frozen: impulse_delta_deg={effective_physics_sway['impulse_delta_deg']:.2f}deg < 3.0deg"
        )

    if not visible_hand_integrity["passed"]:
        qa_failures.append(
            f"missing_hands_detected: sides={visible_hand_integrity['missing_hand_sides']} "
            f"(per_side={visible_hand_integrity['per_side']}; never combine strip_arms=true with occlude_hand_sides)"
        )

    high_contrast_complete = isinstance(high_contrast_qa, dict) and "poses" in high_contrast_qa
    if not high_contrast_complete:
        qa_failures.append(f"high_contrast_qa: {high_contrast_qa}")
    if high_contrast_complete:
        hc_stand = high_contrast_qa["poses"].get("stand_72", {})
        hc_twist = high_contrast_qa["poses"].get("twist_wave", {})
        if int(hc_stand.get("clip_arms_verts", 0)) >= 250:
            qa_failures.append(
                f"high_contrast_arm_skewer_stand72: {hc_stand['clip_arms_verts']} hair verts penetrating lowered arms/sleeves"
            )
        elif high_contrast_qa.get("alerts"):
            for alert in high_contrast_qa["alerts"]:
                qa_warnings.append(f"high_contrast: {alert}")
        if int(hc_twist.get("clip_arms_verts", 0)) >= 350:
            qa_failures.append(
                f"high_contrast_arm_skewer_twist: {hc_twist['clip_arms_verts']} hair verts penetrating arms in twist+wave"
            )

    with args.vrm.open("rb") as stream:
        artifact_unchanged = file_digest(stream, "sha256").hexdigest() == vrm_sha256
    if not artifact_unchanged:
        qa_failures.append("VRM bytes changed during Stage 3 QA")
    all_failures = [*sanity["failures"], *qa_failures]
    all_warnings = [*sanity.get("warnings", []), *qa_warnings]
    qa_complete = diagnostics_failure is None and high_contrast_complete and artifact_unchanged

    report = {
        "sanity": sanity,
        "self_audit": self_audit,
        "serialized_glb": serialized,
        "vrm_sha256": vrm_sha256,
        "diagnostic_boards": diagnostic_boards,
        "qa_complete": qa_complete,
        "qa_dir": str(args.outdir),
        "fresh_import": True,
        "physics_metrics": physics_metrics,
        "input_vs_output": cmp_png,
        "face_match_board": face_match_png,
        "spec": str(args.spec) if args.spec else None,
        "natural_poses_sheet": str(natural_poses_sheet),
        "passed": bool(qa_complete and sanity["passed"] and not qa_failures),
        "failures": all_failures,
        "warnings": all_warnings,
        "rest_overlap": sanity["rest_overlap"],
        "rest_min_clearance_m": sanity.get("rest_min_clearance_m"),
        "skin_tone_parity": skin_tone_parity,
        "highlight_clipping_ratio": clip_ratio,
        "highlight_clipping": highlight_clipping,
        "pose_base_poke_count": pose_base_poke_count,
        "pose_base_poke": pose_base_poke,
        "mesh_weight_cliff_edges": mesh_weight_cliff_edges,
        "front_backface_hole_count": front_backface_hole_count,
        "front_backface_holes": front_backface_holes,
        "standing_shoulder_ratio": standing_shoulder_ratio,
        "natural_pose_max_deflection_deg": natural_pose_max_deflection_deg,
        "impulse_penetration_m": impulse_penetration_m,
        "dynamic_spring_safety": dynamic_spring_safety,
        "hair_forehead_gap": hair_forehead_gap,
        "effective_physics_sway": effective_physics_sway,
        "visible_hand_integrity": visible_hand_integrity,
        "missing_hand_sides": visible_hand_integrity["missing_hand_sides"],
        "high_contrast_qa": high_contrast_qa,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(json.dumps(report, indent=2))
    if not (report["qa_complete"] and report["passed"]):
        raise RuntimeError(f"Stage 3 release gate failed. See {report_path}")


if __name__ == "__main__":
    main()
