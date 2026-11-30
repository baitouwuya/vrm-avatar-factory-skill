"""Author the long_v5 SpringBone profile in Blender or an existing VRM 1.0."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from vrm_glb import (
    collider_signed_clearance,
    distance_to_segment,
    node_world_matrices,
    nonnegative_number,
    read_glb,
    require_index,
    spring_collider_indices,
    spring_rest_samples,
    transform_points,
    world_to_local,
    write_glb,
)


PROFILE = "long_v5"
DEFAULT_MARGIN = 0.006
COLLIDER_GROUP = "SkirtLegCapsules"
DRAPE_BASE_KEY = "vrmAvatarFactoryLongSkirtDrapeBase"
LEGACY_LEG_GROUPS = frozenset((
    "UpperThighs", "LowerThighs", "LowerLeg", "Thighs", "Hips", "Stage2 far-field clearance",
))
HUMANOID_KEYS = ("hips", *(side + joint for side in ("left", "right")
                         for joint in ("UpperLeg", "LowerLeg", "Foot")))
_SPRING_NAME = re.compile(r"SEC_Skirt_(\d+)")
_DRAPE_NAME = re.compile(r"Skirt_Drape_(\d+)_(left|right)(?:\.\d+)?")
_SECTOR_RATIO = {"FRONT": 1.00, "SIDE": 0.72, "BACK": 0.30}
_JOINT_KEYS = ("stiffness", "dragForce", "gravityPower", "hitRadius")
_JOINT_PROFILE = (
    (0.88, 0.56, 0.16, 0.020),
    (0.76, 0.54, 0.20, 0.022),
    (0.66, 0.52, 0.24, 0.022),
    (0.58, 0.50, 0.28, 0.020),
    (0.52, 0.48, 0.30, 0.020),
    (0.48, 0.46, 0.32, 0.018),
)


@dataclass(frozen=True)
class Drape:
    baseline: float
    weight: float
    zone: str


@dataclass(frozen=True)
class LongSkirtPlan:
    hips: int
    springs: dict[int, dict]
    drapes: dict[int, Drape]
    colliders: tuple[dict, ...]


def capped_radius(distances, hit_radii, target_radius: float, margin: float, label: str) -> float:
    """Return a positive radius that satisfies every paired sample clearance."""
    distances = np.asarray(distances, dtype=np.float64)
    hit_radii = np.asarray(hit_radii, dtype=np.float64)
    if (distances.shape != hit_radii.shape or distances.size == 0
            or not np.isfinite(distances).all() or not np.isfinite(hit_radii).all()
            or np.any(distances < 0) or np.any(hit_radii < 0)):
        raise ValueError(f"{label}: expected paired nonnegative sample distances and radii")
    target_radius = nonnegative_number(target_radius, "target radius")
    margin = nonnegative_number(margin, "rest margin")
    limits = distances - hit_radii - margin
    limiting = int(np.argmin(limits))
    cap = float(limits.flat[limiting])
    radius = min(target_radius, cap)
    if radius <= 0:
        raise ValueError(
            f"{label}: no positive radius at sample {limiting}; distance={distances.flat[limiting]:.9f} m, "
            f"hitRadius={hit_radii.flat[limiting]:.9f} m, margin={margin:.9f} m, cap={cap:.9f} m"
        )
    # Subtract only floating-point roundoff here. Blender's float32 guard is
    # applied separately when requesting an authoring plan.
    return float(np.nextafter(radius, 0.0)) if radius == cap else radius


def _physics(document: dict) -> tuple[dict[str, int], dict]:
    extensions = document.get("extensions", {})
    vrm = extensions.get("VRMC_vrm", {})
    spring_bone = extensions.get("VRMC_springBone", {})
    if vrm.get("specVersion") != "1.0" or spring_bone.get("specVersion") != "1.0":
        raise ValueError("long_v5 requires VRM 1.0 and VRMC_springBone 1.0")
    bones = vrm.get("humanoid", {}).get("humanBones", {})
    missing = [key for key in HUMANOID_KEYS if key not in bones]
    if missing:
        raise ValueError(f"long_v5 is missing humanoid bones: {', '.join(missing)}")
    count = len(document.get("nodes", []))
    humanoid = {key: require_index(bones[key]["node"], count, f"humanoid {key}") for key in HUMANOID_KEYS}
    if len(set(humanoid.values())) != len(humanoid):
        raise ValueError("long_v5 requires distinct hips and bilateral leg nodes")
    return humanoid, spring_bone


def _under(node: int, ancestor: int, parents: dict[int, int]) -> bool:
    while node != ancestor and node in parents:
        node = parents[node]
    return node == ancestor


def _skirt_springs(spring_bone: dict) -> dict[int, int]:
    skirts = {}
    for index, spring in enumerate(spring_bone.get("springs", [])):
        match = _SPRING_NAME.fullmatch(spring.get("name", ""))
        if match:
            sector = int(match[1])
            if sector in skirts.values():
                raise ValueError(f"Duplicate skirt spring sector {sector}")
            skirts[index] = sector
    if not skirts:
        raise ValueError("long_v5 requires SEC_Skirt_<sector> spring chains")
    return skirts


def _managed_group_index(spring_bone: dict) -> int | None:
    indices = [i for i, group in enumerate(spring_bone.get("colliderGroups", []))
               if group.get("name") == COLLIDER_GROUP]
    if len(indices) > 1:
        raise ValueError(f"More than one {COLLIDER_GROUP} collider group")
    return indices[0] if indices else None


def _sector_zone(spring: dict, worlds: np.ndarray, hips: int) -> str:
    middle = spring["joints"][min(2, len(spring["joints"]) - 1)]["node"]
    depth = worlds[middle, 2, 3] - worlds[hips, 2, 3]
    return "FRONT" if depth > 0.025 else "BACK" if depth < -0.025 else "SIDE"


def _drape_plan(document: dict, humanoid: dict[str, int], sectors: dict[int, tuple[str, int]],
                parents: dict[int, int], legacy: bool) -> dict[int, Drape]:
    plan = {}
    hips = humanoid["hips"]
    for sector, (zone, root) in sectors.items():
        index = parents.get(root)
        while index is not None and index != hips:
            node = document["nodes"][index]
            match = _DRAPE_NAME.fullmatch(node.get("name", ""))
            if match:
                if int(match[1]) != sector or index in plan:
                    raise ValueError(f"{node['name']}: drape driver must belong to one skirt sector")
                constraint = node.get("extensions", {}).get("VRMC_node_constraint", {}).get("constraint", {})
                side = match[2]
                if set(constraint) != {"rotation"} or constraint["rotation"].get("source") != humanoid[side + "UpperLeg"]:
                    raise ValueError(f"{node['name']}: expected a rotation constraint from the {side} thigh")
                rotation = constraint["rotation"]
                weight = nonnegative_number(rotation.get("weight", 1.0), f"{node['name']} weight")
                extras = node.get("extras", {})
                if not isinstance(extras, dict):
                    raise ValueError(f"{node['name']}: drape baseline requires object-valued node extras")
                ratio = _SECTOR_RATIO[zone]
                # Old V5 outputs contain already-scaled weights with no baseline.
                # Adopt those rounded weights once using their managed group marker.
                if weight > 1.0 or (legacy and DRAPE_BASE_KEY not in extras and weight > ratio + 0.00005):
                    raise ValueError(f"{node['name']}: invalid drape weight {weight}")
                base = extras.get(DRAPE_BASE_KEY, min(1.0, weight / ratio) if legacy else weight)
                base = nonnegative_number(base, f"{node['name']} base weight")
                if base > 1.0:
                    raise ValueError(f"{node['name']}: drape base weight exceeds 1")
                plan[index] = Drape(base, round(base * ratio, 12), zone)
            index = parents.get(index)
    return plan


def _rest_samples(springs, worlds: np.ndarray, parents: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    samples = [spring_rest_samples(spring, worlds, parents) for spring in springs]
    return np.concatenate([pair[0] for pair in samples]), np.concatenate([pair[1] for pair in samples])


def plan_long_skirt(document: dict, *, margin: float = DEFAULT_MARGIN) -> LongSkirtPlan:
    """Plan updates without mutating the document or depending on bpy."""
    margin = nonnegative_number(margin, "rest margin")
    humanoid, spring_bone = _physics(document)
    worlds, parents = node_world_matrices(document)
    hips = humanoid["hips"]
    skirt_indices = _skirt_springs(spring_bone)
    managed = _managed_group_index(spring_bone)
    existing = spring_bone["springs"]
    legacy = managed is not None and all(
        existing[index].get("center") == hips and managed in existing[index].get("colliderGroups", [])
        for index in skirt_indices
    )
    springs = {}
    sectors = {}
    for index, sector in skirt_indices.items():
        spring = deepcopy(existing[index])
        first = require_index(spring["joints"][0]["node"], len(worlds), spring["name"]) if spring["joints"] else None
        if first is None or not _under(first, hips, parents):
            raise ValueError(f"{spring['name']}: humanoid hips must be an ancestor or the first joint")
        spring["center"] = hips
        for i, joint in enumerate(spring["joints"]):
            joint.update(zip(_JOINT_KEYS, _JOINT_PROFILE[min(i, len(_JOINT_PROFILE) - 1)]))
        springs[index] = spring
        spring_rest_samples(spring, worlds, parents)
        sectors[sector] = (_sector_zone(spring, worlds, hips), first)
    for index, spring in enumerate(existing):
        if index in springs:
            continue
        for joint in spring["joints"]:
            node = require_index(joint["node"], len(worlds), "other spring joint")
            if _under(hips, node, parents):
                raise ValueError(f"humanoid hips is on or under another spring: {spring.get('name', index)}")
    points, hit_radii = _rest_samples(springs.values(), worlds, parents)
    drapes = _drape_plan(document, humanoid, sectors, parents, legacy)

    def make_collider(node: int, start: np.ndarray, end: np.ndarray | None, target: float, label: str) -> dict:
        kind = "sphere" if end is None else "capsule"
        local = world_to_local(worlds[node], (start, start if end is None else end))
        # Use the inverse-transformed endpoints as serialized to calculate the cap.
        start, tail = transform_points(worlds[node], local)
        distances = distance_to_segment(points, start, tail)
        precision_guard = 8 * float(np.spacing(max(1.0, float(distances.max()), margin)))
        radius = capped_radius(distances, hit_radii, target, margin + precision_guard, label)
        geometry = {"offset": local[0].tolist(), "radius": radius}
        if end is not None:
            geometry["tail"] = local[1].tolist()
        return {"node": node, "shape": {kind: geometry}}

    colliders = []
    for side in ("left", "right"):
        upper, lower, foot = (humanoid[side + key] for key in ("UpperLeg", "LowerLeg", "Foot"))
        if not (_under(upper, hips, parents) and _under(lower, upper, parents) and _under(foot, lower, parents)):
            raise ValueError(f"{side} leg nodes must follow hips -> thigh -> knee -> foot")
        hip, knee, ankle = worlds[[upper, lower, foot], :3, 3]
        thigh_length = np.linalg.norm(knee - hip)
        if min(thigh_length, np.linalg.norm(ankle - knee)) <= 1e-6:
            raise ValueError(f"{side} thigh or shin has a degenerate rest length")
        # Both endpoints at the knee are exactly at the hinge. Lower-leg
        # rotation therefore keeps the centerlines connected during flexion.
        thigh_start = hip + min(0.20, 0.05 / thigh_length) * (knee - hip) + (0.0, 0.0, 0.012)
        shin_end = ankle + (0.0, 0.0, 0.008)
        colliders.append(make_collider(upper, thigh_start, knee, 0.088, f"{side} thigh capsule"))
        colliders.append(make_collider(lower, knee, shin_end, 0.078, f"{side} shin capsule"))
    pelvis_center = worlds[hips, :3, 3] + (0.0, -0.02, 0.0)
    colliders.append(make_collider(hips, pelvis_center, None, 0.090, "pelvis sphere"))
    return LongSkirtPlan(hips, springs, drapes, tuple(colliders))


def _collider_role(collider: dict) -> tuple[int, str]:
    return collider["node"], next(iter(collider["shape"]))


def _install_colliders(spring_bone: dict, plan: LongSkirtPlan) -> int:
    colliders = spring_bone.setdefault("colliders", [])
    groups = spring_bone.setdefault("colliderGroups", [])
    managed = _managed_group_index(spring_bone)
    slots = {}
    if managed is None:
        managed = len(groups)
        groups.append({"name": COLLIDER_GROUP, "colliders": []})
    else:
        for index, spring in enumerate(spring_bone["springs"]):
            if index not in plan.springs and managed in spring.get("colliderGroups", []):
                raise ValueError(f"{COLLIDER_GROUP} is also bound to {spring.get('name', index)}")
        indices = groups[managed]["colliders"]
        slots = {_collider_role(colliders[require_index(i, len(colliders), COLLIDER_GROUP)]): i for i in indices}
        if len(slots) != len(indices) or set(slots) != {_collider_role(row) for row in plan.colliders}:
            raise ValueError(f"{COLLIDER_GROUP} must own exactly four bilateral capsules and one hips sphere")
    other_indices = {i for j, group in enumerate(groups) if j != managed for i in group["colliders"]}
    active = []
    for row in plan.colliders:
        index = slots.get(_collider_role(row))
        if index is None or index in other_indices:
            index = len(colliders)
            colliders.append(row)
        else:
            colliders[index] = row
        active.append(index)
    groups[managed]["colliders"] = active
    return managed


def inspect_long_skirt(document: dict, *, margin: float = DEFAULT_MARGIN) -> dict:
    """Verify serialized profile geometry and report on all bound skirt colliders."""
    margin = nonnegative_number(margin, "rest margin")
    humanoid, spring_bone = _physics(document)
    hips = humanoid["hips"]
    worlds, parents = node_world_matrices(document)
    indices = _skirt_springs(spring_bone)
    group_index = _managed_group_index(spring_bone)
    if group_index is None:
        raise ValueError(f"Missing {COLLIDER_GROUP} collider group")
    groups = spring_bone["colliderGroups"]
    colliders = spring_bone["colliders"]
    ids = groups[group_index]["colliders"]
    rows = [colliders[require_index(i, len(colliders), COLLIDER_GROUP)] for i in ids]
    by_role = {_collider_role(row): row for row in rows}
    expected_roles = {(hips, "sphere"), *((humanoid[key], "capsule") for key in HUMANOID_KEYS
                                           if key.endswith(("UpperLeg", "LowerLeg")))}
    if len(rows) != 5 or by_role.keys() != expected_roles:
        raise ValueError(f"{COLLIDER_GROUP} must contain one capsule per thigh and shin and a hips sphere")
    cap_radii = []
    knees_connected = True
    for side in ("left", "right"):
        upper, lower = (humanoid[side + key] for key in ("UpperLeg", "LowerLeg"))
        thigh = by_role[(upper, "capsule")]["shape"]["capsule"]
        shin = by_role[(lower, "capsule")]["shape"]["capsule"]
        knee = worlds[lower, :3, 3]
        for endpoint in (transform_points(worlds[upper], thigh["tail"]),
                         transform_points(worlds[lower], shin["offset"])):
            knees_connected &= bool(np.linalg.norm(endpoint - knee) <= 1e-5)
        cap_radii.extend((thigh["radius"], shin["radius"]))
    pelvis_radius = by_role[(hips, "sphere")]["shape"]["sphere"]["radius"]
    radii = [*cap_radii, pelvis_radius]
    if any(nonnegative_number(radius, f"{COLLIDER_GROUP} radius") == 0 for radius in radii):
        raise ValueError(f"{COLLIDER_GROUP} must contain positive collider radii")

    hips_enforced = True
    group_bound = True
    minimum = float("inf")
    worst = {}
    sectors = {}
    for index, sector in indices.items():
        spring = spring_bone["springs"][index]
        points, hit_radii = spring_rest_samples(spring, worlds, parents)
        hips_enforced &= spring.get("center") == hips and _under(spring["joints"][0]["node"], hips, parents)
        group_bound &= group_index in spring.get("colliderGroups", [])
        sectors[sector] = (_sector_zone(spring, worlds, hips), spring["joints"][0]["node"])
        for ci in sorted(spring_collider_indices(spring, spring_bone)):
            signed = collider_signed_clearance(points, hit_radii, colliders[ci], worlds)
            pi = int(np.argmin(signed))
            if signed[pi] < minimum:
                minimum = float(signed[pi])
                worst = {"spring": spring["name"], "collider_index": ci,
                         "joint_index": pi // 2, "end": "tail" if pi % 2 else "head"}
    if not np.isfinite(minimum):
        raise ValueError("No bound skirt collider samples to verify")
    drapes = _drape_plan(document, humanoid, sectors, parents, legacy=True)
    drape_metrics = {}
    drape_ok = True
    for index, entry in drapes.items():
        node = document["nodes"][index]
        constraint = node["extensions"]["VRMC_node_constraint"]["constraint"]["rotation"]
        actual = float(constraint.get("weight", 1.0))
        drape_ok &= abs(actual - entry.weight) <= 2e-7
        drape_metrics[node["name"]] = {"zone": entry.zone, "weight": actual}
    return {
        "profile": PROFILE,
        "margin_m": margin,
        "min_rest_clearance_m": minimum,
        "hips_center_enforced": hips_enforced,
        "colliders_authored": len(rows),
        "collider_radii_m": radii,
        "knees_connected": knees_connected,
        "drape": drape_metrics,
        "worst_contact": worst,
        "passed": bool(hips_enforced and group_bound and knees_connected and drape_ok and minimum >= margin),
    }


def apply_long_skirt_profile(document: dict, *, margin: float = DEFAULT_MARGIN) -> dict:
    """Apply long_v5 as one validated change, preserving unrelated bindings."""
    plan = plan_long_skirt(document, margin=margin)
    spring_bone = deepcopy(document["extensions"]["VRMC_springBone"])
    managed = _install_colliders(spring_bone, plan)
    groups = spring_bone["colliderGroups"]
    for index, spring in plan.springs.items():
        preserved = []
        for i in spring.get("colliderGroups", []):
            group = groups[require_index(i, len(groups), "skirt collider group")]
            if i != managed and group.get("name") not in LEGACY_LEG_GROUPS:
                preserved.append(i)
        spring["colliderGroups"] = [*dict.fromkeys(preserved), managed]
        spring_bone["springs"][index] = spring
    nodes = list(document["nodes"])
    for index, drape in plan.drapes.items():
        node = deepcopy(nodes[index])
        node.setdefault("extras", {})[DRAPE_BASE_KEY] = drape.baseline
        node["extensions"]["VRMC_node_constraint"]["constraint"]["rotation"]["weight"] = drape.weight
        nodes[index] = node
    extensions = {**document["extensions"], "VRMC_springBone": spring_bone}
    updated = {**document, "nodes": nodes, "extensions": extensions}
    metrics = inspect_long_skirt(updated, margin=margin)
    if not metrics["passed"]:
        raise ValueError(f"long_v5 failed validation: {metrics['min_rest_clearance_m']:.9f} m minimum, "
                         f"{margin:.9f} m required, contact={metrics['worst_contact']}")
    document.update(nodes=nodes, extensions=extensions)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-vrm", type=Path, required=True)
    parser.add_argument("--out-vrm", type=Path, required=True)
    parser.add_argument("--profile", choices=(PROFILE,), default=PROFILE)
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN, help="minimum rest clearance in meters")
    args = parser.parse_args()
    try:
        glb = read_glb(args.in_vrm)
        metrics = apply_long_skirt_profile(glb.document, margin=args.margin)
        write_glb(args.out_vrm, glb)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{args.profile}: {exc}\n")
    print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
