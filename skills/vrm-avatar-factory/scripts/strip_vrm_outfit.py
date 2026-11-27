#!/usr/bin/env python3
"""Deterministic Blender helper for reoutfit Branch B:
Strip or hide old outfit meshes from an existing clothed VRM so Stage 1 can
render clean orthogonal T-Pose base-body 4-views without manual ad-hoc scripts.

Usage:
  blender --background --factory-startup --python-exit-code 1 \
    --python strip_vrm_outfit.py -- --vrm input.vrm --out clean_base.vrm [--keep-hair]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import bpy


DEFAULT_STRIP_REGEX = re.compile(
    r"(outfit|cloth|dress|hoodie|jacket|shirt|skirt|shorts|pants|collar|"
    r"sleeve|glove|gauntlet|boot|shoe|sneaker|sock|greave|armor|wing|"
    r"hairclip|accessory|prop|cape|belt|ribbon|bow|hat|mask)",
    re.IGNORECASE,
)
HAIR_REGEX = re.compile(r"(hair|bang|ponytail|braid|ahoge|ear)", re.IGNORECASE)
BASE_KEEP_REGEX = re.compile(r"(^body$|^face$|body_baked|face_baked|vroid_body|skin)", re.IGNORECASE)
HAIR_SPRING_REGEX = re.compile(r"(hair|bang|sideburn|bob|braid|twintail|ponytail|ahoge|ear)", re.IGNORECASE)
OUTFIT_SPRING_REGEX = re.compile(
    r"(skirt|hood|hem|sleeve|cloth|outfit|bow|ribbon|tail|wing|cape|coat|dress|drawstring|apron|tie|scarf|collar|belt|tassel|frill|lace|necklace)",
    re.IGNORECASE,
)


def enable_vrm() -> None:
    try:
        bpy.ops.preferences.addon_enable(module="bl_ext.user_default.vrm")
    except Exception as exc:
        print(f"[strip_vrm_outfit] VRM addon enable notice: {exc}", flush=True)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--vrm", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep-hair", action="store_true", default=True)
    ap.add_argument("--strip-hair", action="store_true", default=False)
    ap.add_argument("--keep-outfit", action="store_true", default=False)
    ap.add_argument("--restore-body-vrm", type=Path, default=None)
    ap.add_argument("--extra-pattern", default="")
    return ap.parse_args(argv)


def prune_stripped_springs(main_arm, strip_outfit: bool, strip_hair: bool) -> list[str]:
    """Remove stale VRM 1.0 SpringBone chains that belong exclusively to stripped meshes."""
    if main_arm is None or not hasattr(main_arm.data, "vrm_addon_extension"):
        return []
    sb = getattr(main_arm.data.vrm_addon_extension, "spring_bone1", None)
    if sb is None or not hasattr(sb, "springs"):
        return []
    removed_springs: list[str] = []
    for idx in range(len(sb.springs) - 1, -1, -1):
        sp = sb.springs[idx]
        sp_name = str(getattr(sp, "vrm_name", "") or "")
        joint_names = " ".join(
            str(getattr(getattr(j, "node", None), "bone_name", "") or "")
            for j in getattr(sp, "joints", [])
        )
        haystack = f"{sp_name} {joint_names}".strip()
        is_hair_spring = bool(HAIR_SPRING_REGEX.search(haystack))
        is_outfit_spring = bool(OUTFIT_SPRING_REGEX.search(haystack))
        should_remove = (strip_hair and is_hair_spring) or (strip_outfit and is_outfit_spring)
        if should_remove:
            removed_springs.append(sp_name or f"spring_{idx}")
            sb.springs.remove(idx)
    return removed_springs


def find_main_armature():
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not arms:
        return None
    arms.sort(key=lambda o: len(o.data.bones), reverse=True)
    return arms[0]


def is_hidden_occlusion_material(mat) -> bool:
    if mat is None:
        return False
    low = mat.name.lower()
    if "occluded_hidden" in low or "body_hidden" in low or mat.get("stage2_hidden_base_occlusion"):
        return True
    try:
        m1 = mat.vrm_addon_extension.mtoon1
        if m1.enabled and m1.alpha_mode == "MASK":
            bcf = tuple(m1.pbr_metallic_roughness.base_color_factor)
            if len(bcf) >= 4 and float(bcf[3]) < 0.05 and float(m1.alpha_cutoff) >= 0.9:
                return True
    except Exception:
        pass
    return False


def restore_embedded_hidden_base(body_objs) -> int:
    """Restore Body polygons hidden via `M_Body_Occluded_Hidden` back to the visible skin material
    so a single exported .vrm restores its 100% intact base body without any external _base.vrm."""
    restored_faces = 0
    for obj in body_objs:
        me = obj.data
        if not me or not me.materials:
            continue
        hidden_slots = {i for i, m in enumerate(me.materials) if is_hidden_occlusion_material(m)}
        if not hidden_slots:
            continue
        # Pick the primary visible skin material slot
        skin_slot = None
        for i, m in enumerate(me.materials):
            if i in hidden_slots or m is None:
                continue
            if "skin" in m.name.lower() or "body" in m.name.lower():
                skin_slot = i
                break
        if skin_slot is None:
            for i, m in enumerate(me.materials):
                if i not in hidden_slots and m is not None:
                    skin_slot = i
                    break
        if skin_slot is None:
            continue
        for poly in me.polygons:
            if poly.material_index in hidden_slots:
                poly.material_index = skin_slot
                restored_faces += 1
        # Remove hidden material slots in reverse order (adjusting poly indices if needed)
        for slot_idx in sorted(hidden_slots, reverse=True):
            for poly in me.polygons:
                if poly.material_index > slot_idx:
                    poly.material_index -= 1
            me.materials.pop(index=slot_idx)
        me.update()
    return restored_faces


def restore_intact_body_mesh(main_arm, restore_vrm: Path):
    """Replace an occluded Body mesh (<4000 verts) with the intact Body mesh from sibling *_base.vrm
    while preserving the main VRM's Armature, Face, hair_wig, expressions, and head SpringBones."""
    before_objs = set(bpy.data.objects)
    bpy.ops.import_scene.vrm(filepath=str(restore_vrm))
    new_objs = [o for o in bpy.data.objects if o not in before_objs]

    new_body = None
    for o in new_objs:
        if o.type == "MESH" and re.search(r"^body(\.\d+)?$|^body_baked", o.name, re.IGNORECASE):
            if new_body is None or len(o.data.vertices) > len(new_body.data.vertices):
                new_body = o
    if new_body is None or len(new_body.data.vertices) < 4000:
        for o in new_objs:
            if o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        return None

    # Remove old occluded Body mesh(es)
    old_bodies = [
        o for o in before_objs
        if o.name in bpy.data.objects and o.type == "MESH" and re.search(r"^body(\.\d+)?$|^body_baked", o.name, re.IGNORECASE)
    ]
    old_verts = sum(len(o.data.vertices) for o in old_bodies)
    for ob in old_bodies:
        bpy.data.objects.remove(ob, do_unlink=True)

    # Re-bind intact Body mesh to main_arm
    new_body.parent = main_arm
    new_body.matrix_parent_inverse.identity()
    new_body.location = (0.0, 0.0, 0.0)
    new_body.rotation_euler = (0.0, 0.0, 0.0)
    new_body.scale = (1.0, 1.0, 1.0)
    has_arm_mod = False
    for mod in list(new_body.modifiers):
        if mod.type == "ARMATURE":
            mod.object = main_arm
            has_arm_mod = True
    if not has_arm_mod:
        mod = new_body.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = main_arm
    new_body.name = "Body"
    new_verts = len(new_body.data.vertices)

    # Remove all other temporary imported objects (second armature, duplicate Face, empties, etc.)
    for o in new_objs:
        if o == new_body:
            continue
        if o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)

    return {"source": str(restore_vrm), "vertsBefore": old_verts, "vertsAfter": new_verts}


def main() -> int:
    args = parse_args()
    strip_hair = bool(args.strip_hair)
    keep_hair = args.keep_hair and not strip_hair
    strip_outfit = not bool(args.keep_outfit)
    extra_re = re.compile(args.extra_pattern, re.IGNORECASE) if args.extra_pattern else None

    clear_scene()
    enable_vrm()

    bpy.ops.import_scene.vrm(filepath=str(args.vrm))
    main_arm = find_main_armature()

    removed = []
    kept = []
    for obj in list(bpy.data.objects):
        if obj.type != "MESH":
            continue
        name = obj.name
        if BASE_KEEP_REGEX.search(name):
            kept.append(name)
            continue
        is_hair_mesh = bool(HAIR_REGEX.search(name)) and not re.search(r"hairclip", name, re.IGNORECASE)
        if is_hair_mesh:
            if strip_hair:
                removed.append(name)
                bpy.data.objects.remove(obj, do_unlink=True)
            else:
                kept.append(name)
            continue
        if keep_hair and re.search(r"hairclip", name, re.IGNORECASE) and not strip_outfit:
            kept.append(name)
            continue
        should_strip_outfit = strip_outfit and (
            bool(DEFAULT_STRIP_REGEX.search(name))
            or (extra_re is not None and bool(extra_re.search(name)))
        )
        should_strip_extra = (not strip_outfit) and (extra_re is not None and bool(extra_re.search(name)))
        if should_strip_outfit or should_strip_extra:
            removed.append(name)
            bpy.data.objects.remove(obj, do_unlink=True)
        else:
            kept.append(name)

    removed_springs = prune_stripped_springs(main_arm, strip_outfit=strip_outfit, strip_hair=strip_hair)

    # First restore any non-destructively hidden Body polygons (`M_Body_Occluded_Hidden`) embedded inside this single VRM!
    body_objs = [o for o in bpy.data.objects if o.type == "MESH" and re.search(r"^body(\.\d+)?$|^body_baked", o.name, re.IGNORECASE)]
    restored_hidden_faces = restore_embedded_hidden_base(body_objs) if strip_outfit else 0

    # Fallback for older legacy VRMs whose occluded torso/legs vertices were deleted:
    # auto-restore intact Body mesh from --restore-body-vrm or sibling `<stem>_base.vrm`.
    body_verts = sum(len(o.data.vertices) for o in body_objs)
    restored_body = None
    if strip_outfit and main_arm is not None and body_verts < 4000:
        restore_candidate = args.restore_body_vrm
        if restore_candidate is None or not restore_candidate.is_file():
            sibling = args.vrm.parent / f"{args.vrm.stem}_base.vrm"
            if sibling.is_file():
                restore_candidate = sibling
        if restore_candidate is not None and restore_candidate.is_file():
            restored_body = restore_intact_body_mesh(main_arm, restore_candidate)
            if restored_body is not None and "Body" not in kept:
                kept.append("Body")

    if main_arm is not None and main_arm.pose is not None:
        for pb in main_arm.pose.bones:
            pb.matrix_basis.identity()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(".vrm.tmp")
    bpy.ops.export_scene.vrm(filepath=str(tmp_out))
    if not tmp_out.is_file() or tmp_out.stat().st_size == 0:
        raise RuntimeError(f"Failed to export stripped base VRM to {tmp_out}")
    if args.out.exists():
        args.out.unlink()
    tmp_out.rename(args.out)

    print(
        json.dumps(
            {
                "ok": True,
                "sourceVrm": str(args.vrm),
                "outVrm": str(args.out),
                "stripOutfit": strip_outfit,
                "stripHair": strip_hair,
                "removedMeshes": removed,
                "keptMeshes": kept,
                "removedSprings": removed_springs,
                "restoredHiddenFaces": restored_hidden_faces,
                "restoredBody": restored_body,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
