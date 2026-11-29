"""Fresh-import VRM structural gate and visual-first studio QA renderer.

Usage from Blender:
  blender --background --factory-startup --python stage3_qa.py -- --vrm file.vrm --outdir qa_dir [--spec spec.json]
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
from collections import deque
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree


ROOT = Path(__file__).resolve().parents[1]


def log(*values):
    print("[stage3]", *values, flush=True)


def read_glb(path: Path):
    with path.open("rb") as handle:
        magic, version, total = struct.unpack("<4sII", handle.read(12))
        if magic != b"glTF" or version != 2:
            raise ValueError(f"not a GLB 2.0 file: {path}")
        json_length, json_type = struct.unpack("<II", handle.read(8))
        if json_type != 0x4E4F534A:
            raise ValueError("GLB JSON chunk missing")
        document = json.loads(handle.read(json_length).decode("utf-8"))
        bin_payload = b""
        while handle.tell() < total:
            length, chunk_type = struct.unpack("<II", handle.read(8))
            chunk = handle.read(length)
            if chunk_type == 0x004E4942:
                bin_payload = chunk
        return document, bin_payload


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


def node_world_matrices(doc):
    nodes = doc.get("nodes", [])
    parents = {child: index for index, node in enumerate(nodes) for child in node.get("children", [])}
    cache = {}

    def world(index):
        if index in cache:
            return cache[index]
        local = trs(nodes[index])
        parent = parents.get(index)
        cache[index] = world(parent) @ local if parent is not None else local
        return cache[index]

    return [world(index) for index in range(len(nodes))], parents


def collider_signed_clearance(point, hit_radius, collider, worlds):
    """Return signed clearance in meters (>0 clear, <0 penetrating)."""
    node_matrix = worlds[collider["node"]]
    shape = collider["shape"]
    if "sphere" in shape:
        sphere = shape["sphere"]
        center = node_matrix @ Vector(sphere.get("offset", (0, 0, 0)))
        distance = (point - center).length
        return distance - (float(sphere["radius"]) + hit_radius)
    capsule = shape.get("capsule", {})
    start = node_matrix @ Vector(capsule.get("offset", (0, 0, 0)))
    end = node_matrix @ Vector(capsule.get("tail", capsule.get("offset", (0, 0, 0))))
    delta = end - start
    factor = min(1.0, max(0.0, (point - start).dot(delta) / max(delta.length_squared, 1e-12)))
    closest = start + delta * factor
    return (point - closest).length - (float(capsule["radius"]) + hit_radius)


def collider_penetration(point, hit_radius, collider, worlds):
    return max(0.0, -collider_signed_clearance(point, hit_radius, collider, worlds))


def structural_gate(path: Path, imported_objects):
    doc, payload = read_glb(path)
    extensions = doc.get("extensions", {})
    vrm = extensions.get("VRMC_vrm", {})
    spring = extensions.get("VRMC_springBone", {})
    bones = vrm.get("humanoid", {}).get("humanBones", {})
    worlds, parents = node_world_matrices(doc)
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
    rest_overlap_details = []
    for spring_row in spring.get("springs", []):
        joints = spring_row.get("joints", [])
        if len(joints) < 2:
            failures.append(f"spring {spring_row.get('name')} has fewer than two joints")
        nodes = [joint.get("node") for joint in joints]
        if any(node is None or node < 0 or node >= node_count for node in nodes):
            failures.append(f"spring {spring_row.get('name')} references an invalid node")
        for parent, child in zip(nodes, nodes[1:]):
            if parents.get(child) != parent:
                failures.append(f"spring {spring_row.get('name')} is not a parent chain")
        groups = spring_row.get("colliderGroups", [])
        if not groups or any(group < 0 or group >= group_count for group in groups):
            failures.append(f"spring {spring_row.get('name')} has invalid collider groups")
        # Root-inclusive rest-overlap check: verify BOTH joint head (including root *_1!) and tail against all bound colliders.
        for joint_index, joint in enumerate(joints[:-1]):
            head_pt = worlds[nodes[joint_index]].translation
            tail_pt = worlds[nodes[joint_index + 1]].translation
            hit_r = float(joint.get("hitRadius", 0.0))
            for group_index in groups:
                group = spring.get("colliderGroups", [])[group_index]
                for collider_index in group.get("colliders", []):
                    if collider_index < 0 or collider_index >= collider_count:
                        failures.append(f"spring {spring_row.get('name')} references invalid collider {collider_index}")
                        continue
                    col_obj = spring["colliders"][collider_index]
                    for pt_tag, pt in (("head", head_pt), ("tail", tail_pt)):
                        clr = collider_signed_clearance(pt, hit_r, col_obj, worlds)
                        if clr < rest_min_clearance:
                            rest_min_clearance = clr
                        if clr < -1e-6:
                            ov = float(-clr)
                            rest_overlap = max(rest_overlap, ov)
                            if len(rest_overlap_details) < 24:
                                rest_overlap_details.append({
                                    "spring": spring_row.get("name"),
                                    "joint_index": joint_index,
                                    "end": pt_tag,
                                    "collider_index": collider_index,
                                    "overlap_m": round(ov, 6),
                                })
        spring_rows.append({"name": spring_row.get("name"), "joints": len(joints), "collider_groups": len(groups)})
    if rest_overlap > 1e-5:
        failures.append(f"rest_overlap is {rest_overlap:.8f}m")

    packed_images = all("bufferView" in image for image in doc.get("images", [])) and all("uri" not in buffer for buffer in doc.get("buffers", []))
    if not packed_images:
        failures.append("one or more textures are external rather than packed in the GLB")
    non_identity_human_bones = []
    for hb_name, hb_info in bones.items():
        if isinstance(hb_info, dict) and "node" in hb_info:
            r = doc["nodes"][int(hb_info["node"])].get("rotation", [0.0, 0.0, 0.0, 1.0])
            if max(abs(r[0]), abs(r[1]), abs(r[2]), abs(r[3] - 1.0)) > 1e-5:
                non_identity_human_bones.append(hb_name)
    non_identity_spring_joints = []
    for sp_row in spring.get("springs", []):
        for jt in sp_row.get("joints", []):
            if "node" in jt:
                ni = int(jt["node"])
                r = doc["nodes"][ni].get("rotation", [0.0, 0.0, 0.0, 1.0])
                if max(abs(r[0]), abs(r[1]), abs(r[2]), abs(r[3] - 1.0)) > 1e-5:
                    non_identity_spring_joints.append(doc["nodes"][ni].get("name", str(ni)))
    warnings_list = []
    if non_identity_human_bones:
        warnings_list.append(
            f"non_identity_human_bones={len(non_identity_human_bones)} (may trigger Warudo BoneNormalizer gravity inversion)"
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


def simulate_spring(armature, frames):
    spring = armature.data.vrm_addon_extension.spring_bone1
    # Never re-assign enable_animation=True when already True: VRM Add-on's update callback resets solver velocity!
    if not spring.enable_animation:
        spring.enable_animation = True
    for _ in range(frames):
        try:
            bpy.ops.vrm.update_spring_bone1_animation(delta_time=1.0 / 30.0)
        except Exception as exc:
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


def evaluate_mesh_weight_cliff_edges(armature, objects, threshold: float = 0.50) -> dict:
    """Count interior edges within each connected topological shell of attached outfit/hair meshes with weight jump > threshold."""
    deform_bones = {b.name for b in armature.data.bones}
    per_mesh: dict[str, dict] = {}
    total_cliffs = 0
    global_worst = None

    for obj in objects:
        if obj.type != "MESH" or is_base_body_mesh(obj) or is_face_mesh(obj):
            continue
        mesh = obj.data
        vg_names = [vg.name for vg in obj.vertex_groups]
        valid_vg = {i for i, name in enumerate(vg_names) if name in deform_bones}
        v_weights: list[dict[int, float]] = []
        for v in mesh.vertices:
            raw = {g.group: float(g.weight) for g in v.groups if g.group in valid_vg and g.weight > 1e-6}
            total_w = sum(raw.values())
            if total_w > 1e-6:
                inv = 1.0 / total_w
                v_weights.append({k: w * inv for k, w in raw.items()})
            else:
                v_weights.append({})

        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()

            # Partition vertices into connected topological shells
            n_verts = len(bm.verts)
            shell_id = [-1] * n_verts
            shell_sizes: list[int] = []
            cur_shell = 0
            for v in bm.verts:
                if shell_id[v.index] != -1:
                    continue
                q = deque([v])
                shell_id[v.index] = cur_shell
                count = 0
                while q:
                    u = q.popleft()
                    count += 1
                    for e in u.link_edges:
                        other = e.other_vert(u)
                        if shell_id[other.index] == -1:
                            shell_id[other.index] = cur_shell
                            q.append(other)
                shell_sizes.append(count)
                cur_shell += 1

            interior_checked = 0
            cliff_count = 0
            worst = None
            mat_w = obj.matrix_world
            for e in bm.edges:
                if len(e.link_faces) < 2:
                    continue
                i0, i1 = e.verts[0].index, e.verts[1].index
                if shell_id[i0] != shell_id[i1]:
                    continue
                interior_checked += 1
                wa, wb = v_weights[i0], v_weights[i1]
                if not wa and not wb:
                    continue
                keys = wa.keys() | wb.keys()
                max_bone_jump = 0.0
                l1_jump = 0.0
                for k in keys:
                    d = abs(wa.get(k, 0.0) - wb.get(k, 0.0))
                    if d > max_bone_jump:
                        max_bone_jump = d
                    l1_jump += d
                half_l1_jump = 0.5 * l1_jump
                score = max(max_bone_jump, half_l1_jump)
                if score > threshold:
                    cliff_count += 1
                if worst is None or score > worst["score"]:
                    mid = mat_w @ ((e.verts[0].co + e.verts[1].co) * 0.5)
                    worst = {
                        "score": score,
                        "mesh": obj.name,
                        "max_bone_jump": round(max_bone_jump, 4),
                        "half_l1_jump": round(half_l1_jump, 4),
                        "l1_jump": round(l1_jump, 4),
                        "shell_id": int(shell_id[i0]),
                        "shell_vertices": int(shell_sizes[shell_id[i0]]),
                        "midpoint_xyz": [round(float(mid.x), 4), round(float(mid.y), 4), round(float(mid.z), 4)],
                        "bones_a": {vg_names[k]: round(w, 3) for k, w in sorted(wa.items(), key=lambda kv: -kv[1])[:4]},
                        "bones_b": {vg_names[k]: round(w, 3) for k, w in sorted(wb.items(), key=lambda kv: -kv[1])[:4]},
                    }
        finally:
            bm.free()

        total_cliffs += cliff_count
        worst_clean = {k: v for k, v in worst.items() if k != "score"} if worst is not None else None
        per_mesh[obj.name] = {
            "shells": len(shell_sizes),
            "interior_edges_checked": interior_checked,
            "cliff_edges": cliff_count,
            "cliff_ratio": round(cliff_count / max(interior_checked, 1), 6),
            "worst_edge": worst_clean,
        }
        if worst is not None and (global_worst is None or worst["score"] > global_worst["score"]):
            global_worst = worst

    return {
        "threshold": threshold,
        "total_cliff_edges": total_cliffs,
        "per_mesh": per_mesh,
        "worst_edge": {k: v for k, v in global_worst.items() if k != "score"} if global_worst is not None else None,
    }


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
    args.outdir.mkdir(parents=True, exist_ok=True)
    doc, _payload = read_glb(args.vrm)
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
    sanity = structural_gate(args.vrm, objects)
    (args.outdir / "sanity_report.json").write_text(json.dumps(sanity, indent=2) + "\n", encoding="utf-8")
    try:
        env_doc = json.loads((ROOT / "config" / "env.json").read_text(encoding="utf-8"))
        env_python = Path(env_doc.get("python", ""))
    except Exception:
        env_python = None
    scene, camera, center, height = setup_render(objects, args.outdir)
    glb_mat_map = build_glb_material_map(doc)
    pb = get_humanoid_pose_bones(armature)
    physics_metrics = render_qa(scene, camera, center, height, armature, objects, args.outdir, env_python)
    natural_poses_sheet = render_natural_poses_sheet(scene, camera, center, height, armature, objects, pb, args.outdir, env_python)
    skin_tone_parity, highlight_clipping = evaluate_front_render_gates(
        center, height, armature, objects, pb, args.outdir / "textured_Front.png", glb_mat_map
    )
    mesh_weight_cliff_edges = evaluate_mesh_weight_cliff_edges(armature, objects, threshold=0.50)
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

    qa_failures: list[str] = []
    qa_warnings: list[str] = []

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

    if isinstance(high_contrast_qa, dict) and "poses" in high_contrast_qa:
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

    all_failures = [*sanity["failures"], *qa_failures]
    all_warnings = [*sanity.get("warnings", []), *qa_warnings]
    overall_passed = bool(sanity["passed"] and not qa_failures)

    report = {
        "sanity": sanity,
        "qa_dir": str(args.outdir),
        "fresh_import": True,
        "physics_metrics": physics_metrics,
        "input_vs_output": cmp_png,
        "face_match_board": face_match_png,
        "spec": str(args.spec) if args.spec else None,
        "natural_poses_sheet": str(natural_poses_sheet),
        "passed": overall_passed,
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
    (args.outdir / "qa_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(json.dumps(report, indent=2))
    if args.fail_on_sanity and not sanity["passed"]:
        raise RuntimeError("Stage 3 structural sanity gate failed")


if __name__ == "__main__":
    main()
