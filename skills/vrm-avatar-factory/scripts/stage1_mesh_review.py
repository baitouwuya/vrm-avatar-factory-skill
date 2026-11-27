"""Render a Tripo module as textured and clay 4-view review images."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def enable_vrm() -> None:
    try:
        bpy.ops.preferences.addon_enable(module="bl_ext.user_default.vrm")
    except Exception:
        pass


def import_model(path: Path, yaw_deg: float = -90.0):
    before = set(bpy.data.objects)
    suffix = path.suffix.lower()
    if suffix in {".glb", ".gltf"}:
        result = bpy.ops.import_scene.gltf(filepath=str(path))
    elif suffix == ".fbx":
        result = bpy.ops.import_scene.fbx(filepath=str(path), automatic_bone_orientation=False)
    else:
        raise ValueError(f"unsupported review mesh format: {path.suffix}")
    if "FINISHED" not in result:
        raise RuntimeError(f"mesh import failed: {result}")
    objs = [obj for obj in bpy.data.objects if obj not in before]
    rot = Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
    meshes = [o for o in objs if o.type == "MESH" and o.data and len(o.data.vertices)]
    for m in meshes:
        world = m.matrix_world.copy()
        m.parent = None
        m.data.transform(rot @ world)
        m.matrix_world = Matrix.Identity(4)
        m.data.update()
    for o in objs:
        if o not in meshes:
            o.hide_render = True
    return meshes


def bounds(objects):
    points = [obj.matrix_world @ vertex.co for obj in objects if obj.type == "MESH" for vertex in obj.data.vertices]
    if not points:
        raise RuntimeError("no mesh vertices after import")
    return (
        Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points))),
        Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points))),
    )


def configure_scene(objects):
    scene = bpy.context.scene
    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.20

    world = bpy.data.worlds.new("Stage 1 review world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.52, 0.56, 0.62, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.65
    scene.world = world

    lo, hi = bounds(objects)
    center = (lo + hi) * 0.5
    span = max(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 0.1)
    camera = bpy.data.objects.new("Stage 1 review camera", bpy.data.cameras.new("Stage 1 review camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = span * 1.18

    for lname, energy, offset, size_fac in (
        ("Stage 1 key", 750, (-2.2, -4.0, 2.5), 0.9),
        ("Stage 1 fill", 360, (2.6, -1.5, 1.4), 1.3),
        ("Stage 1 rim", 420, (0.0, 3.2, 2.2), 1.0),
    ):
        light = bpy.data.objects.new(lname, bpy.data.lights.new(lname, "AREA"))
        light.data.energy = energy
        light.data.size = max(span * size_fac, 0.5)
        light.location = center + Vector(offset) * max(span, 0.8)
        light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(light)
    return scene, camera, center, span


def configure_clay(scene):
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.68, 0.72, 0.78)
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = "WORLD"
    scene.display.shading.curvature_ridge_factor = 1.9
    scene.display.shading.curvature_valley_factor = 1.7


def render_mode(scene, camera, center, span, outdir: Path, mode: str):
    if mode == "clay":
        configure_clay(scene)
    else:
        engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
        scene.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else "BLENDER_EEVEE_NEXT"
    outputs = {}
    directions = {
        "front": Vector((0, -1, 0)),
        "three_quarter": Vector((0.62, -1, 0.12)).normalized(),
        "side": Vector((1, 0, 0)),
        "back": Vector((0, 1, 0)),
    }
    dist = max(span * 6.0, 4.0)
    for name, direction in directions.items():
        camera.location = center + direction * dist
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        path = outdir / f"{mode}_{name}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        outputs[name] = path
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--yaw-deg", type=float, default=-90.0, help="Z rotation to align Tripo +X forward to Blender -Y forward")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    args.mesh = args.mesh.resolve()
    args.outdir = args.outdir.resolve()
    args.outdir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    enable_vrm()
    objects = import_model(args.mesh, yaw_deg=args.yaw_deg)
    scene, camera, center, span = configure_scene(objects)
    render_mode(scene, camera, center, span, args.outdir, "textured")
    render_mode(scene, camera, center, span, args.outdir, "clay")
    print(f"[stage1-review] rendered {args.mesh} (yaw={args.yaw_deg})", flush=True)


if __name__ == "__main__":
    main()
