"""Audit and render a native VRM 1.0 base avatar.

Usage from Blender:
  blender --background --factory-startup --python stage0_audit_base.py -- --vrm file.vrm --outdir dir
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def read_glb(path: Path) -> dict:
    with path.open("rb") as handle:
        magic, version, _total = struct.unpack("<4sII", handle.read(12))
        if magic != b"glTF" or version != 2:
            raise ValueError(f"not a glTF 2.0 binary: {path}")
        chunk_length, chunk_type = struct.unpack("<II", handle.read(8))
        if chunk_type != 0x4E4F534A:
            raise ValueError("GLB JSON chunk missing")
        return json.loads(handle.read(chunk_length).decode("utf-8"))


def enable_vrm() -> None:
    try:
        bpy.ops.preferences.addon_enable(module="bl_ext.user_default.vrm")
    except Exception as exc:
        print("[stage0-audit] VRM add-on enable skipped:", exc, flush=True)


def mesh_bounds(objects):
    points = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        points.extend(obj.matrix_world @ vertex.co for vertex in obj.data.vertices)
    if not points:
        raise RuntimeError("VRM contains no mesh vertices")
    return Vector((min(point.x for point in points), min(point.y for point in points), min(point.z for point in points))), Vector((max(point.x for point in points), max(point.y for point in points), max(point.z for point in points)))


def setup_scene(objects, resolution: int = 1024):
    scene = bpy.context.scene
    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = scene.render.resolution_y = int(resolution)
    scene.render.resolution_percentage = 100
    scene.render.dither_intensity = 0.0
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 48
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.display_settings.display_device = "sRGB"

    world = bpy.data.worlds.new("Stage 0 neutral studio")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    env = nt.nodes.new("ShaderNodeBackground")
    env.inputs[0].default_value = (0.16, 0.16, 0.16, 1.0)
    backdrop = nt.nodes.new("ShaderNodeBackground")
    backdrop.inputs[0].default_value = (0.90, 0.90, 0.90, 1.0)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(nt.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(env.outputs[0], mix.inputs[1])
    nt.links.new(backdrop.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes.new("ShaderNodeOutputWorld").inputs[0])
    scene.world = world

    lo, hi = mesh_bounds(objects)
    height = max(hi.z - lo.z, 0.1)
    width = max(hi.x - lo.x, 0.1)
    # Matched orthographic framing with headroom above the crown (for tall ears/hats)
    # and sole margin below the feet (for platform boots).
    ortho_scale = max(height * 1.34, width * 1.18)
    center = Vector(((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z + 0.425 * ortho_scale))

    camera_data = bpy.data.cameras.new("Stage 0 orthographic camera")
    camera = bpy.data.objects.new("Stage 0 orthographic camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = ortho_scale
    camera_data.clip_start = 0.05
    camera_data.clip_end = 50.0

    sun_data = bpy.data.lights.new("Stage 0 MToon key", "SUN")
    sun_data.use_shadow = False
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("Stage 0 MToon key", sun_data)
    scene.collection.objects.link(sun)
    return scene, camera, sun, center, height, ortho_scale, lo, hi


def _shoot_views(scene, camera, sun, center, height, outdir: Path, prefix: str, views: dict[str, Vector], ortho_scale: float):
    distance = max(height * 6.0, 8.0)
    camera.data.ortho_scale = ortho_scale
    outputs = {}
    for name, direction in views.items():
        camera.location = center + direction.normalized() * distance
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        sun.rotation_euler = (camera.rotation_euler.to_matrix() @ Vector((0.20, -0.55, -1.0))).to_track_quat("-Z", "Y").to_euler()
        path = outdir / f"{prefix}{name}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        outputs[name] = str(path)
    return outputs


def _apply_modest_bodysuit_preserve_textures(objects, lo: Vector, hi: Vector):
    """Preserve 100% of the VRM's original textured anime/MToon materials (face, eyes, hair,
    skin, existing clothing) while applying a clean matte slate-gray modest unitard ONLY to
    bare Body skin polygons across the torso/hips band. Keeps true character art style & eyes
    intact while preventing Tripo image-safety false positives (code 2008)."""
    height = max(hi.z - lo.z, 0.1)
    cx = (lo.x + hi.x) * 0.5
    z_hip_lo = lo.z + height * 0.415
    z_chest_hi = lo.z + height * 0.725
    torso_half_x = max(height * 0.145, 0.19)

    unitard_mat = bpy.data.materials.new("Stage0_Modest_Unitard")
    unitard_mat.use_nodes = True
    nt = unitard_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.28, 0.30, 0.36, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.12
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    for obj in objects:
        if obj.type != "MESH" or not obj.data or not obj.data.polygons:
            continue
        mesh = obj.data
        skin_slot_indices = set()
        for idx, mat in enumerate(mesh.materials):
            if mat is None:
                continue
            lname = mat.name.lower()
            if "occluded_hidden" in lname:
                continue
            if ("body" in lname and "skin" in lname) or lname in {"n00_000_00_body_00_skin", "body_00_skin"}:
                skin_slot_indices.add(idx)
        if not skin_slot_indices:
            continue

        unitard_idx = len(mesh.materials)
        mesh.materials.append(unitard_mat)
        mw = obj.matrix_world
        assigned = 0
        for poly in mesh.polygons:
            if poly.material_index not in skin_slot_indices:
                continue
            wp = mw @ poly.center
            if z_hip_lo <= wp.z <= z_chest_hi and abs(wp.x - cx) <= torso_half_x:
                poly.material_index = unitard_idx
                assigned += 1
        if assigned == 0:
            mesh.materials.pop()


def render_views(scene, camera, sun, center, height, ortho_scale, lo, hi, audit_outdir: Path, views_outdir: Path, views_res: int = 1024, objects=None):
    # 1. Stage 0 audit views (tight framing around the bare VRoid base with original skin/face)
    audit_center = (lo + hi) * 0.5
    audit_views = {
        "front": Vector((0, -1, 0)),
        "three_quarter": Vector((0.62, -1, 0.12)).normalized(),
        "side": Vector((1, 0, 0)),
        "back": Vector((0, 1, 0)),
    }
    scene.render.resolution_x = scene.render.resolution_y = 1024
    audit_outputs = _shoot_views(
        scene, camera, sun, audit_center, height, audit_outdir, "stage0_base_", audit_views, max(height * 1.14, (hi.x - lo.x) * 1.08)
    )

    # 2. Pixel-locked Stage 1 orthographic base views (textured character + modest torso unitard)
    if objects:
        _apply_modest_bodysuit_preserve_textures(objects, lo, hi)
    views_outdir.mkdir(parents=True, exist_ok=True)
    scene.render.resolution_x = scene.render.resolution_y = int(views_res)
    ortho_views = {
        "front": Vector((0, -1, 0)),
        "left": Vector((1, 0, 0)),
        "back": Vector((0, 1, 0)),
        "right": Vector((-1, 0, 0)),
    }
    stage1_outputs = _shoot_views(
        scene, camera, sun, center, height, views_outdir, "base_body_", ortho_views, ortho_scale
    )
    return audit_outputs, stage1_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vrm", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--views-outdir", type=Path, default=None, help="directory for base_body_{front,left,back,right}.png (default: <outdir>/../stage0_views)")
    parser.add_argument("--views-res", type=int, default=1024, help="square resolution for stage0_views orthographic renders")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    args.vrm = args.vrm.resolve()
    args.outdir = args.outdir.resolve()
    args.outdir.mkdir(parents=True, exist_ok=True)
    views_outdir = (args.views_outdir.resolve() if args.views_outdir else (args.outdir.parent / "stage0_views").resolve())
    views_outdir.mkdir(parents=True, exist_ok=True)

    doc = read_glb(args.vrm)
    exts = doc.get("extensions", {})
    vrm1 = exts.get("VRMC_vrm")
    vrm0 = exts.get("VRM")
    if isinstance(vrm1, dict):
        spec_version = vrm1.get("specVersion") or "1.0"
        bones = vrm1.get("humanoid", {}).get("humanBones", {})
        mapped_bones = len(bones) if isinstance(bones, dict) else 0
        springs = (exts.get("VRMC_springBone") or {}).get("springs") or []
    elif isinstance(vrm0, dict):
        spec_version = f"0.x ({vrm0.get('specVersion', '0.0')})"
        bones_list = vrm0.get("humanoid", {}).get("humanBones", [])
        mapped_bones = len(bones_list) if isinstance(bones_list, list) else 0
        springs = (vrm0.get("secondaryAnimation") or {}).get("boneGroups") or []
    else:
        spec_version = None
        mapped_bones = 0
        springs = []
    bpy.ops.wm.read_factory_settings(use_empty=True)
    enable_vrm()
    result = bpy.ops.import_scene.vrm(filepath=str(args.vrm))
    if "FINISHED" not in result:
        raise RuntimeError(f"VRM import failed: {result}")
    objects = list(bpy.context.scene.objects)
    armatures = [obj for obj in objects if obj.type == "ARMATURE"]
    if not armatures:
        raise RuntimeError("VRM import produced no armature")
    armature = armatures[0]
    identity_error = max(
        abs(pose_bone.matrix_basis[row][column] - float(row == column))
        for pose_bone in armature.pose.bones
        for row in range(4)
        for column in range(4)
    ) if armature.pose.bones else 0.0
    # Blender's VRM importer can label a clean imported rest pose as POSE while
    # leaving every pose-bone basis near identity (float32 glTF round-trip is ~6e-5).
    rest_clean = identity_error < 1e-3
    scene, camera, sun, center, height, ortho_scale, lo, hi = setup_scene(objects, resolution=args.views_res)
    renders, stage0_views = render_views(
        scene, camera, sun, center, height, ortho_scale, lo, hi, args.outdir, views_outdir, views_res=args.views_res, objects=objects
    )
    digest = hashlib.sha256(args.vrm.read_bytes()).hexdigest()
    views_meta = {
        "vrm": str(args.vrm),
        "sha256": digest,
        "resolution": int(args.views_res),
        "ortho_scale_m": round(float(ortho_scale), 6),
        "camera_target_m": [round(float(v), 6) for v in center],
        "bbox_min_m": [round(float(v), 6) for v in lo],
        "bbox_max_m": [round(float(v), 6) for v in hi],
        "height_m": round(float(height), 6),
        "views": stage0_views,
    }
    (views_outdir / "base_views_meta.json").write_text(json.dumps(views_meta, indent=2) + "\n", encoding="utf-8")
    mesh_summary = [
        {"name": o.name, "verts": len(o.data.vertices), "faces": len(o.data.polygons)}
        for o in objects
        if o.type == "MESH"
    ]
    report = {
        "passed": mapped_bones >= 50 and rest_clean,
        "floor_not_visual_approval": True,
        "vrm": str(args.vrm),
        "sha256": digest,
        "blender": bpy.app.version_string,
        "spec_version": spec_version,
        "mapped_humanoid_bones": mapped_bones,
        "spring_chains": len(springs),
        "meshes": mesh_summary,
        "armature": armature.name,
        "pose_position": armature.data.pose_position,
        "rest_pose_identity_check": rest_clean,
        "max_pose_matrix_basis_error": identity_error,
        "height_m": height,
        "ortho_scale_m": ortho_scale,
        "camera_target_m": list(center),
        "renders": renders,
        "stage0_views_dir": str(views_outdir),
        "stage0_views": stage0_views,
    }
    (args.outdir / "stage0_base_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not report["passed"]:
        raise RuntimeError("Stage 0 base audit failed")


if __name__ == "__main__":
    main()
