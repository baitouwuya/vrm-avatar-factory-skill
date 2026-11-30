#!/usr/bin/env python3
"""Lossless MToon 1.0 cel styling for embedded VRM 1.0 files."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np

from vrm_glb import GLB, read_glb, write_glb

MTOON = "VRMC_materials_mtoon"
SHADE_BASE = "vrmAvatarFactoryCelShadeBase"
FACE_DETAIL = re.compile(r"(?:^|[_ ])eye|faceeye|eye(?:lash|line|brow|iris|white|highlight)|"
                         r"iris|highlight|brow|mouth|teeth|tongue|blush|scalp[_ -]?liner", re.I)
ROLE_STYLE = {
    # toony, shift, GI, outline width/RGB/mix, rim RGB/power/lift
    "face_skin": (.90, None, .86, .00075, (.42, .24, .22), .65, (.14, .09, .08), 4.8, .02),
    "body_skin": (.90, None, .86, .00095, (.30, .14, .13), .65, (.16, .10, .09), 4.6, .03),
    "metal": (.90, -.08, .78, .00085, (.12, .08, .04), .55, (.62, .50, .22), 3.2, .08),
    "hair": (.86, -.14, .86, .00105, (.34, .30, .42), .90, (.28, .30, .42), 4.4, .05),
    "cloth": (.88, -.16, .86, .00130, (.12, .11, .18), .72, (.26, .28, .42), 4.2, .05),
}
SHADE_STYLES = {"hair": (.68, (.68, .68, .80)), "cloth": (.64, (.62, .64, .76))}
THIN_OUTLINE = (.00075, (.36, .30, .28), .88)


def _names(value, label: str) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)) or any(not isinstance(name, str) or not name for name in value):
        raise ValueError(f"{label} must be an array of nonempty material names")
    return tuple(value)


def cel_options(value) -> dict | None:
    """Parse the optional lookdev.cel_shader spec value."""
    if value is False or value is None:
        return None
    if value is True:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("lookdev.cel_shader must be boolean or an options object")
    supported = {"enabled", "outline_scale", "thin_wall_outline", "thin_wall_materials", "authored_materials"}
    if value.keys() - supported:
        raise ValueError(f"unknown cel options: {sorted(value.keys() - supported)}")
    enabled = value.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("lookdev.cel_shader.enabled must be boolean")
    scale = value.get("outline_scale", 1.0)
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale < 0:
        raise ValueError("outline_scale must be finite and nonnegative")
    thin = value.get("thin_wall_outline", "off")
    if thin not in ("off", "auto"):
        raise ValueError("thin_wall_outline must be 'off' or 'auto'")
    return {"outline_scale": scale, "thin_wall_outline": thin,
            "thin_wall_materials": _names(value.get("thin_wall_materials", ()), "thin_wall_materials"),
            "authored_materials": _names(value.get("authored_materials", ()), "authored_materials")} if enabled else None


def _role(material: dict, authored: set[str]) -> str:
    name = material.get("name", "")
    lower = name.lower()
    if lower.startswith("cel_") or name in authored:
        return "authored"
    alpha_factor = material.get("pbrMetallicRoughness", {}).get("baseColorFactor", (1, 1, 1, 1))[3]
    if "hidden" in lower or "occluded" in lower or FACE_DETAIL.search(name) or (
            material.get("alphaMode") in {"MASK", "BLEND"} and alpha_factor == 0):
        return "preserved"
    if MTOON not in material.get("extensions", {}):
        return "no_mtoon"
    if material.get("alphaMode") == "BLEND":
        return "translucent"
    if "skin" in lower:
        return "face_skin" if "face" in lower else "body_skin"
    if any(token in lower for token in ("metal", "gold", "silver_trim", "stud", "ornament", "buckle")):
        return "metal"
    if re.search(r"hair|(?:^|[_ ])(?:tail|fur|ears?)(?:$|[_ .])", lower):
        return "hair"
    return "cloth"


def _boost_shade(baseline: list[float] | None, minimum: float, tint: tuple) -> list[float]:
    if baseline is None:
        return list(tint)
    peak = max(baseline)
    if peak < .05:
        return [round(channel, 4) for channel in baseline]
    lift = max(1.0, minimum / peak)
    return [round(max(.02, min(.96, .80 * channel * lift + .20 * cool)), 4)
            for channel, cool in zip(baseline, tint)]


def _style(material: dict, role: str, outline_scale: float, soften: bool) -> bool:
    if role in {"authored", "preserved", "no_mtoon"}:
        return False
    toon = material["extensions"][MTOON]
    if role == "translucent":
        settings = {"shadingToonyFactor": max(toon.get("shadingToonyFactor", .5), .72),
                    "giEqualizationFactor": max(toon.get("giEqualizationFactor", .7), .85),
                    "outlineWidthMode": "none", "outlineWidthFactor": 0.0}
        baseline_added = False
    else:
        toony, shift, gi, width, ink, mix, rim, power, lift = ROLE_STYLE[role]
        if soften:
            width, ink, mix = THIN_OUTLINE
        if role.endswith("_skin"):
            gi = max(toon.get("giEqualizationFactor", .85), gi)
        if role == "metal":
            rim = toon.get("parametricRimColorFactor", rim)
        settings = {
            "shadingToonyFactor": toony, "giEqualizationFactor": gi,
            "outlineWidthMode": "worldCoordinates", "outlineWidthFactor": round(width * outline_scale, 8),
            "outlineColorFactor": list(ink), "outlineLightingMixFactor": mix,
            "parametricRimColorFactor": list(rim), "parametricRimFresnelPowerFactor": power,
            "parametricRimLiftFactor": lift,
        }
        if shift is not None:
            settings["shadingShiftFactor"] = shift
        baseline_added = False
        if role in SHADE_STYLES:
            extras = material.setdefault("extras", {})
            if not isinstance(extras, dict):
                raise ValueError(f"{material.get('name')!r} requires object extras to store the cel shade baseline")
            baseline = extras.get(SHADE_BASE, toon.get("shadeColorFactor"))
            if baseline is not None and (not isinstance(baseline, list) or len(baseline) != 3 or any(
                type(channel) not in (int, float) or not (0 <= channel <= 1) for channel in baseline
            )):
                raise ValueError(f"{material.get('name')!r} has an invalid MToon shadeColorFactor baseline")
            if SHADE_BASE not in extras:
                extras[SHADE_BASE] = baseline
                baseline_added = True
            settings["shadeColorFactor"] = _boost_shade(baseline, *SHADE_STYLES[role])
    changed = baseline_added or any(toon.get(key) != value for key, value in settings.items())
    toon.update(settings)
    return changed


def apply_cel(glb: GLB, *, outline_scale: float = 1.0, thin_wall_outline: str = "off",
              thin_wall_materials=(), authored_materials=()) -> dict:
    """Update only MToon JSON. Named thin-wall overrides declare measured artwork exceptions."""
    options = cel_options({"outline_scale": outline_scale, "thin_wall_outline": thin_wall_outline,
                           "thin_wall_materials": thin_wall_materials, "authored_materials": authored_materials})
    if glb.document.get("extensions", {}).get("VRMC_vrm", {}).get("specVersion") != "1.0":
        raise ValueError("cel shading requires a VRM 1.0 asset")
    materials = glb.document.get("materials", [])
    authored = set(options["authored_materials"])
    missing = authored - {material.get("name") for material in materials}
    if missing:
        raise ValueError(f"authored material names were not found: {sorted(missing)}")
    roles = [_role(material, authored) for material in materials]
    cloth_names = {material.get("name") for material, role in zip(materials, roles) if role == "cloth"}
    overrides = set(options["thin_wall_materials"])
    if overrides - cloth_names:
        raise ValueError(f"thin-wall overrides must name editable MToon cloth: {sorted(overrides - cloth_names)}")
    measurements = {}
    if thin_wall_outline == "auto":
        candidates = [index for index, role in enumerate(roles)
                      if role == "cloth" and materials[index].get("doubleSided", False)]
        measurements = measure_thin_bright_cloth(glb, candidates, ROLE_STYLE["cloth"][3] * outline_scale)
    rows = []
    for index, (material, role) in enumerate(zip(materials, roles)):
        name = material.get("name", "")
        measurement = measurements.get(index)
        soften = name in overrides or bool(measurement and measurement["thin_bright_wall"])
        changed = _style(material, role, outline_scale, soften)
        row = {"index": index, "name": name, "role": role, "changed": changed, "outline_softened": soften}
        if measurement is not None:
            row["outline_measurement"] = measurement
        rows.append(row)
    return {"passed": True, "materials_changed": sum(row["changed"] for row in rows), "materials": rows}


def apply_cel_to_vrm(src_vrm: Path, dst_vrm: Path, **options) -> dict:
    glb = read_glb(src_vrm)
    report = apply_cel(glb, **options)
    write_glb(dst_vrm, glb)
    return report


def _parallel_walls(vertices, normals, centroids, checks, width):
    lower = vertices.min(axis=1) - width
    upper = vertices.max(axis=1) + width
    edge0, edge1 = (vertices[:, i] - vertices[:, 0] for i in (1, 2))
    norm0, norm1 = ((edge * edge).sum(axis=1) for edge in (edge0, edge1))
    cross = (edge0 * edge1).sum(axis=1)
    det = norm0 * norm1 - cross ** 2
    distances = []
    for index in checks:
        point = centroids[index]
        near = np.all((lower <= point) & (point <= upper), axis=1)
        candidates = np.flatnonzero(near)
        candidates = candidates[(normals[candidates] @ normals[index] < -.70) & (det[candidates] > 1e-24)]
        delta = point - vertices[candidates, 0]
        separation = (delta * normals[candidates]).sum(axis=1)
        u = (delta * edge0[candidates]).sum(axis=1)
        v = (delta * edge1[candidates]).sum(axis=1)
        b = (norm1[candidates] * u - cross[candidates] * v) / det[candidates]
        c = (norm0[candidates] * v - cross[candidates] * u) / det[candidates]
        hits = (b >= 0) & (c >= 0) & (b + c <= 1) & (separation <= 1e-6) & (separation >= -width)
        if hits.any():
            distances.append(float(np.min(np.abs(separation[hits]))))
    return distances


def measure_thin_bright_cloth(glb: GLB, material_indices, outline_width_m: float) -> dict:
    """Sample bright rendered base colors and verify opposing walls by actual triangle projection."""
    if not material_indices or outline_width_m <= 0:
        return {}
    from underskirt_leg_textures import LUMA, Scene

    scene = Scene(glb)
    groups = defaultdict(list)
    for primitive in scene.primitives:
        if primitive.material in material_indices and primitive.node is not None and not primitive.variant:
            groups[primitive.material].append(primitive)
    measurements = {}
    for index, primitives in groups.items():
        material = scene.materials[index]
        sample_color = scene.base_color_sampler(material, original_atlas=True)
        vertices, colors = [], []
        for primitive in primitives:
            triangles = scene.indices(primitive)
            points, _ = scene.vertices(primitive)
            vertices.append(points[triangles])
            rgb, alpha = sample_color(primitive, triangles)
            colors.append(rgb * alpha[:, None])
        vertices, colors = np.concatenate(vertices), np.concatenate(colors)
        normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
        area = np.linalg.norm(normals, axis=1)
        present = area > 1e-12
        area, vertices, colors, normals = area[present], vertices[present], colors[present], normals[present]
        if not len(area):
            raise ValueError(f"{material.get('name')}: outline measurement requires nondegenerate triangles")
        normals /= area[:, None]
        bright = (colors @ LUMA >= .48) & (colors.min(axis=1) >= .62 * colors.max(axis=1))
        total = np.cumsum(area)
        samples = np.searchsorted(total, (np.arange(384) + .5) * total[-1] / 384)
        selected = samples[bright[samples]]
        hits = _parallel_walls(vertices, normals, vertices.mean(axis=1), selected, outline_width_m)
        measurements[index] = {"bright_samples": len(selected), "thin_wall_samples": len(hits),
                               "sample_count": len(samples), "median_wall_thickness_m": float(np.median(hits)) if hits else None,
                               "thin_bright_wall": len(hits) >= 12 and len(hits) >= .09 * len(selected)}
    return measurements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-vrm", type=Path, required=True)
    parser.add_argument("--out-vrm", type=Path, required=True)
    parser.add_argument("--outline-scale", type=float, default=1.0)
    parser.add_argument("--thin-wall-outline", choices=("off", "auto"), default="off")
    parser.add_argument("--thin-wall-material", action="append", default=[])
    parser.add_argument("--authored-material", action="append", default=[])
    args = parser.parse_args()
    try:
        result = apply_cel_to_vrm(args.in_vrm, args.out_vrm, outline_scale=args.outline_scale,
                                 thin_wall_outline=args.thin_wall_outline, thin_wall_materials=args.thin_wall_material,
                                 authored_materials=args.authored_material)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f"cel shading: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
