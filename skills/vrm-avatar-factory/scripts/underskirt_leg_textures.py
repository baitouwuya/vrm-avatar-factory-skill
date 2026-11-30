#!/usr/bin/env python3
"""Repair and audit baked shadows on under-skirt leg surfaces in a VRM 1.0 atlas.

Cuff heights are in rest-pose VRM +Y meters. An explicit skin_rgb is the desired
lit base color in sRGB 0–255, before compensation for the cloth material tint.
Auto mode treats ambiguous dark legwear as an explicit no-edit outcome.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from vrm_glb import (GLB, distance_to_segment, node_world_matrices, read_accessor,
                     read_glb, require_index, transform_points, write_glb)

LUMA = np.array((.2126, .7152, .0722))
SOURCE_TEXTURE = "vrmAvatarFactoryLegSourceTexture"
CLOTH = re.compile(r"^Outfit_Anime_Cloth(?:[._].+)?$", re.I)
SKIN = re.compile(r"(Face_00_SKIN|Body_00_SKIN|ExposedSkin)", re.I)
SKIN_PRIORITY = {"face_00_skin": 0, "body_00_skin": 1, "exposedskin": 2}
MODES = ("auto", "dark_only", "full_leg")
GUTTER_PX = 6
SAMPLING_GUARD_PX = 2  # Texel quantization plus the base-level bilinear footprint.
# Leave isolated seams and raster fringes below this fraction to visual QA.
MAX_DARK_FRACTION = .075
REPEAT, CLAMP, MIRROR = 10497, 33071, 33648
MTOON = "VRMC_materials_mtoon"
BASE_SLOT = ("pbrMetallicRoughness", "baseColorTexture")
SHADE_SLOT = ("extensions", MTOON, "shadeMultiplyTexture")


def srgb_to_linear(color):
    color = np.asarray(color, dtype=np.float64)
    return np.where(color <= .04045, color / 12.92, ((color + .055) / 1.055) ** 2.4)


def linear_to_srgb(color):
    color = np.clip(np.asarray(color, dtype=np.float64), 0, 1)
    return np.where(color <= .0031308, 12.92 * color, 1.055 * color ** (1 / 2.4) - .055)


def cleanup_options(value) -> dict | None:
    if value is None or value is False:
        return None
    if value is True:
        value = {"mode": "auto"}
    elif isinstance(value, str):
        value = {"mode": value}
    if not isinstance(value, dict):
        raise ValueError("clean_underskirt_legs must be boolean, a mode, or an options object")
    options = dict(value)
    supported = {"enabled", "mode", "materials", "skin_rgb", "expect_bare_skin", "stocking_cuff_y_m",
                 "boot_cuff_y_m", "feather_m", "max_leg_radius_m", "min_leg_weight"}
    if options.keys() - supported:
        raise ValueError(f"unknown under-skirt cleanup options: {sorted(options.keys() - supported)}")
    enabled = options.pop("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("clean_underskirt_legs.enabled must be boolean")
    if options.setdefault("mode", "auto") not in MODES:
        raise ValueError(f"clean_underskirt_legs.mode must be one of {MODES}")
    if "expect_bare_skin" in options and type(options["expect_bare_skin"]) is not bool:
        raise ValueError("expect_bare_skin must be boolean")
    if options.get("expect_bare_skin") is False and options["mode"] != "auto":
        raise ValueError("explicit leg cleanup conflicts with expect_bare_skin=false")
    if "materials" in options and (not isinstance(options["materials"], (list, tuple)) or not options["materials"]
                                   or any(not isinstance(name, str) or not name for name in options["materials"])):
        raise ValueError("materials must name one or more base-color cloth materials")
    if "skin_rgb" in options:
        rgb = options["skin_rgb"]
        if (not isinstance(rgb, (list, tuple)) or len(rgb) != 3
                or any(type(c) not in (int, float) or not 0 <= c <= 255 for c in rgb)):
            raise ValueError("skin_rgb must be an sRGB triplet in the range 0–255")
    for key in ("stocking_cuff_y_m", "boot_cuff_y_m", "feather_m", "max_leg_radius_m", "min_leg_weight"):
        if key in options and (type(options[key]) not in (int, float) or not math.isfinite(options[key])):
            raise ValueError(f"{key} must be a finite number")
    if not (0 < options.get("min_leg_weight", .35) <= 1):
        raise ValueError("min_leg_weight must be in (0, 1]")
    if options.get("feather_m", .02) <= 0 or options.get("max_leg_radius_m", .1) <= 0:
        raise ValueError("feather_m and max_leg_radius_m must be positive")
    return options if enabled else None


def cleanup_from_spec(spec: dict) -> dict | None:
    """Resolve Stage 2/3 options. An explicit lookdev value wins over the skirt block."""
    lookdev = spec.get("lookdev", {})
    if not isinstance(lookdev, dict):
        raise ValueError("lookdev must be an object")
    skirt = (spec.get("physics_spec") or {}).get("skirt", {})
    value = lookdev.get("clean_underskirt_legs", skirt.get("clean_underskirt_legs", skirt.get("expect_bare_skin")))
    options = cleanup_options(value)
    if options is not None and "expect_bare_skin" in skirt:
        options.setdefault("expect_bare_skin", skirt["expect_bare_skin"])
    return cleanup_options(options)


def run_with_image_python(config_path: Path, script: Path, args: list[str]) -> dict:
    """Run an image operation in the factory's configured Pillow/NumPy environment."""
    if not config_path.is_file():
        raise ValueError(f"Pillow is unavailable in this interpreter. Set 'python' in {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    python = config.get("python")
    if not isinstance(python, str) or not Path(python).is_file():
        raise ValueError(f"{config_path}: 'python' must name the Python executable with Pillow and NumPy")
    result = subprocess.run([python, "-B", str(script), *args], capture_output=True, encoding="utf-8",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    # CLI validation failures include the structured audit on stdout and use code 2.
    if result.returncode not in (0, 2) or not result.stdout:
        raise ValueError(f"{script.name} failed: {result.stderr.strip() or result.stdout.strip()}")
    report = json.loads(result.stdout)
    if type(report.get("passed")) is not bool or report["passed"] != (result.returncode == 0):
        raise ValueError(f"{script.name}: inconsistent exit status and audit result")
    return report


@dataclass(frozen=True)
class Mapping:
    texture: int
    image: int
    texcoord: int
    affine: tuple[float, ...]
    wrap: tuple[int, int]

    @property
    def coordinates(self):
        return self.texcoord, self.affine, self.wrap


@dataclass(frozen=True)
class Primitive:
    node: int | None
    mesh: int
    index: int
    material: int
    definition: dict
    variant: bool = False

    @property
    def label(self):
        return f"mesh {self.mesh} primitive {self.index}"


def _texture_infos(row: dict, parent=()):
    for key, value in row.items():
        if key == "extras" or not isinstance(value, dict):
            continue
        path = (*parent, key)
        if key.lower().endswith("texture") and "index" in value:
            yield path, value
        else:
            yield from _texture_infos(value, path)


class Scene:
    def __init__(self, glb: GLB):
        self.glb = glb
        self.document = glb.document
        self.materials = glb.document.get("materials", [])
        self.textures = glb.document.get("textures", [])
        self.images = glb.document.get("images", [])
        self.nodes = glb.document.get("nodes", [])
        self.worlds, _ = node_world_matrices(glb.document)
        instances = defaultdict(list)
        meshes = glb.document.get("meshes", [])
        for index, node in enumerate(self.nodes):
            if "mesh" in node:
                instances[require_index(node["mesh"], len(meshes), "mesh")].append(index)
        self.primitives = []
        for mesh_index, mesh in enumerate(meshes):
            for index, primitive in enumerate(mesh["primitives"]):
                if "material" in primitive:
                    material = require_index(primitive["material"], len(self.materials), "primitive material")
                    for node in instances.get(mesh_index, (None,)):
                        self.primitives.append(Primitive(node, mesh_index, index, material, primitive))
                variants = primitive.get("extensions", {}).get("KHR_materials_variants", {}).get("mappings", [])
                for row in variants:
                    material = require_index(row["material"], len(self.materials), "variant material")
                    self.primitives.append(Primitive(None, mesh_index, index, material, primitive, True))
        self._accessors = {}

    def accessor(self, index):
        if index not in self._accessors:
            self._accessors[index] = read_accessor(self.glb, index)
        return self._accessors[index]

    def indices(self, primitive):
        row = primitive.definition
        count = len(self.accessor(row["attributes"]["POSITION"]))
        indices = self.accessor(row["indices"]) if "indices" in row else np.arange(count)
        if (row.get("mode", 4) != 4 or indices.ndim != 1 or indices.dtype.kind not in "ui"
                or len(indices) % 3 or np.any(indices < 0) or np.any(indices >= count)):
            raise ValueError(f"{primitive.label}: expected valid indexed or unindexed TRIANGLES")
        return indices.reshape(-1, 3)

    def vertices(self, primitive, leg_nodes=None):
        attrs = primitive.definition["attributes"]
        positions = self.accessor(attrs["POSITION"]).astype(np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
            raise ValueError(f"{primitive.label}: invalid POSITION")
        node = self.nodes[primitive.node]
        if "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
            raise ValueError(f"{primitive.label}: GPU mesh instances need explicit rest geometry")
        mesh = self.document["meshes"][primitive.mesh]
        morph_weights = node.get("weights", mesh.get("weights", ()))
        if morph_weights:
            targets = primitive.definition.get("targets", [])
            if len(morph_weights) != len(targets) or not np.isfinite(morph_weights).all():
                raise ValueError(f"{primitive.label}: invalid default morph weights")
            for weight, target in zip(morph_weights, targets):
                if weight and "POSITION" in target:
                    offset = self.accessor(target["POSITION"])
                    if offset.shape != positions.shape or not np.isfinite(offset).all():
                        raise ValueError(f"{primitive.label}: invalid POSITION morph target")
                    positions += weight * offset
        if "skin" not in node:
            if leg_nodes is not None:
                raise ValueError(f"{primitive.label}: leg cleanup requires a skinned mesh instance")
            return transform_points(self.worlds[primitive.node], positions), None
        skins = self.document["skins"]
        skin = skins[require_index(node["skin"], len(skins), "skin")]
        joints = np.array([require_index(index, len(self.nodes), "skin joint") for index in skin["joints"]])
        matrices = self.worlds[joints]
        if "inverseBindMatrices" in skin:
            inverse = self.accessor(skin["inverseBindMatrices"])
            if inverse.ndim != 3 or inverse.shape[1:] != (4, 4) or len(inverse) < len(joints) or not np.isfinite(inverse).all():
                raise ValueError(f"{primitive.label}: invalid inverse bind matrices")
            matrices = matrices @ inverse[:len(joints)]
        # In world space the skin matrices use joint world transforms and inverse binds.
        world = np.zeros_like(positions)
        total = np.zeros(len(positions))
        leg_weight = np.zeros(len(positions))
        joint_keys = {key[7:] for key in attrs if key.startswith("JOINTS_")}
        weight_keys = {key[8:] for key in attrs if key.startswith("WEIGHTS_")}
        if "0" not in joint_keys or joint_keys != weight_keys:
            raise ValueError(f"{primitive.label}: missing or unmatched JOINTS_n/WEIGHTS_n")
        for suffix in sorted(joint_keys):
            indices = self.accessor(attrs[f"JOINTS_{suffix}"])
            weights = self.accessor(attrs[f"WEIGHTS_{suffix}"]).astype(np.float64)
            if (indices.shape != (len(positions), 4) or weights.shape != indices.shape or indices.dtype.kind != "u"
                    or np.any(indices >= len(joints)) or not np.isfinite(weights).all() or np.any(weights < 0)):
                raise ValueError(f"{primitive.label}: invalid skin-local joint indices or weights")
            if leg_nodes is not None:
                leg_weight += (weights * np.isin(joints[indices], leg_nodes)).sum(axis=1)
            for column in range(4):
                active = weights[:, column] > 0
                transform = matrices[indices[active, column]]
                posed = np.einsum("nij,nj->ni", transform[:, :3, :3], positions[active]) + transform[:, :3, 3]
                world[active] += posed * weights[active, column, None]
            total += weights.sum(axis=1)
        if np.any(total <= 0):
            raise ValueError(f"{primitive.label}: skinned vertices have no joint weight")
        return world / total[:, None], leg_weight / total if leg_nodes is not None else None


    def texture_sources(self, index):
        texture = self.textures[require_index(index, len(self.textures), "texture")]
        sources = [texture["source"]] if "source" in texture else []
        sources += [row["source"] for row in texture.get("extensions", {}).values()
                    if isinstance(row, dict) and "source" in row]
        if not sources:
            raise ValueError(f"texture {index} has no image source")
        return {self.image_key(source) for source in sources}

    def image_key(self, index):
        image = self.images[require_index(index, len(self.images), "texture source")]
        return ("view", image["bufferView"]) if "bufferView" in image else ("image", index)

    def mapping(self, info):
        index = require_index(info["index"], len(self.textures), "texture")
        texture = self.textures[index]
        if "source" not in texture or any("source" in row for row in texture.get("extensions", {}).values()
                                          if isinstance(row, dict)):
            raise ValueError(f"texture {index}: alternate/extension image sources are unsupported for atlas analysis")
        image = require_index(texture["source"], len(self.images), "texture source")
        extensions = info.get("extensions", {})
        if extensions.keys() - {"KHR_texture_transform"}:
            raise ValueError(f"texture {index}: unsupported texture-coordinate extension")
        transform = extensions.get("KHR_texture_transform", {})
        texcoord = transform.get("texCoord", info.get("texCoord", 0))
        offset = transform.get("offset", (0., 0.))
        scale = transform.get("scale", (1., 1.))
        angle = transform.get("rotation", 0.)
        affine = (*offset, *scale, angle)
        if type(texcoord) is not int or texcoord < 0 or len(affine) != 5 or not np.isfinite(affine).all():
            raise ValueError(f"texture {index}: invalid UV transform")
        samplers = self.document.get("samplers", [])
        sampler = samplers[require_index(texture["sampler"], len(samplers), "sampler")] if "sampler" in texture else {}
        wrap = (sampler.get("wrapS", REPEAT), sampler.get("wrapT", REPEAT))
        if not set(wrap) <= {REPEAT, CLAMP, MIRROR}:
            raise ValueError(f"texture {index}: unsupported wrap mode {wrap}")
        return Mapping(index, image, texcoord, tuple(affine), wrap)

    def uv(self, primitive, mapping):
        key = f"TEXCOORD_{mapping.texcoord}"
        attrs = primitive.definition["attributes"]
        if key not in attrs:
            raise ValueError(f"{primitive.label}: texture {mapping.texture} requires {key}")
        uv = np.asarray(self.accessor(attrs[key]), dtype=np.float64)
        if uv.shape != (len(self.accessor(attrs["POSITION"])), 2) or not np.isfinite(uv).all():
            raise ValueError(f"{primitive.label}: invalid {key}")
        tx, ty, sx, sy, angle = mapping.affine
        if mapping.affine != (0., 0., 1., 1., 0.):
            cosine, sine = math.cos(angle), math.sin(angle)
            uv = (uv * (sx, sy)) @ np.array(((cosine, sine), (-sine, cosine))) + (tx, ty)
        # Never wrap vertices independently. Exact 1.0 rasterizes to the final texel.
        if np.any(uv < -1e-5) or np.any(uv > 1.0 + 1e-5):
            raise ValueError(f"{primitive.label}: texture {mapping.texture} extends outside its single atlas tile")
        return np.clip(uv, 0., 1.)

    def base_color_sampler(self, material, *, original_atlas=False):
        """Sample linear base color, including both the material and vertex tints."""
        factor = _factor(material)
        info = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        extras = material.get("extras")
        if original_atlas and info is not None and isinstance(extras, dict) and SOURCE_TEXTURE in extras:
            info = {**info, "index": extras[SOURCE_TEXTURE]}
        mapping = self.mapping(info) if info is not None else None
        image = self.rgba(mapping) if mapping is not None else None

        def sample(primitive, triangles):
            rgb = np.broadcast_to(factor[:3], (len(triangles), 3)).copy()
            alpha = np.full(len(triangles), factor[3])
            if image is not None:
                uv = self.uv(primitive, mapping)[triangles].mean(axis=1)
                pixels = _sample_pixels(image, uv) / 255.
                rgb *= srgb_to_linear(pixels[:, :3])
                alpha *= pixels[:, 3]
            vertex = _vertex_color(self, primitive)
            if vertex is not None:
                vertex_sample = vertex[triangles].mean(axis=1)
                rgb *= vertex_sample[:, :3]
                if vertex.shape[1] == 4:
                    alpha *= vertex_sample[:, 3]
            return rgb, alpha

        return sample

    def rgba(self, mapping):
        from PIL import Image

        image = self.images[mapping.image]
        if "bufferView" not in image or image["mimeType"] not in {"image/png", "image/jpeg", "image/webp"}:
            raise ValueError(f"image {mapping.image}: expected an embedded PNG, JPEG or WebP")
        raw = self.glb.view_bytes(image["bufferView"])
        if image["mimeType"] == "image/png" and len(raw) > 24 and raw[24] > 8:
            raise ValueError(f"image {mapping.image}: atlas repair requires an 8-bit color image")
        with Image.open(io.BytesIO(raw)) as source:
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError(f"image {mapping.image}: animated atlas images are unsupported")
            return np.array(source.convert("RGBA"))


def _pixel_coordinates(uv, width, height):
    return np.minimum((uv * (width, height)).astype(np.int32), (width - 1, height - 1))


def _sample_pixels(image, uv):
    height, width = image.shape[:2]
    x, y = _pixel_coordinates(uv, width, height).T
    return image[y, x]


def _factor(material):
    color = np.asarray(material.get("pbrMetallicRoughness", {}).get("baseColorFactor", (1., 1., 1., 1.)))
    if color.shape != (4,) or not np.isfinite(color).all() or np.any(color < 0) or np.any(color > 1):
        raise ValueError(f"{material.get('name')}: invalid linear baseColorFactor")
    return color.astype(float)


def _vertex_color(scene, primitive):
    attributes = primitive.definition["attributes"]
    if "COLOR_0" not in attributes:
        return None
    color = scene.accessor(attributes["COLOR_0"])
    if (color.ndim != 2 or color.shape[1] not in (3, 4) or len(color) != len(scene.accessor(attributes["POSITION"]))
            or not np.isfinite(color).all() or np.any(color < 0) or np.any(color > 1)):
        raise ValueError(f"{primitive.label}: invalid linear COLOR_0")
    return color


def _skin_reference(scene, override):
    if override is not None:
        return "explicit sRGB", srgb_to_linear(np.asarray(override) / 255.)
    groups = defaultdict(list)
    for primitive in scene.primitives:
        if primitive.variant or primitive.node is None:
            continue
        material = scene.materials[primitive.material]
        match = SKIN.search(material.get("name", ""))
        if match and material.get("alphaMode") != "BLEND":
            groups[SKIN_PRIORITY[match.group().lower()], primitive.material].append(primitive)
    for key in sorted(groups):
        material = scene.materials[key[1]]
        sample_color = scene.base_color_sampler(material)
        samples = []
        for primitive in groups[key]:
            rgb, alpha = sample_color(primitive, scene.indices(primitive))
            opaque = alpha > .95
            if np.any(opaque):
                samples.append(rgb[opaque])
        if samples:
            return material["name"], np.median(np.concatenate(samples), axis=0)
    raise ValueError("no visible Face_00_SKIN, Body_00_SKIN or ExposedSkin samples. Supply skin_rgb explicitly")


def _legs(scene):
    ext = scene.document.get("extensions", {}).get("VRMC_vrm", {})
    if ext.get("specVersion") != "1.0":
        raise ValueError("leg cleanup requires a VRM 1.0 asset")
    humanoid = ext.get("humanoid", {}).get("humanBones", {})
    keys = [[side + joint for joint in ("UpperLeg", "LowerLeg", "Foot")] for side in ("left", "right")]
    if not all(key in humanoid for row in keys for key in row):
        raise ValueError("leg cleanup requires bilateral humanoid UpperLeg, LowerLeg and Foot nodes")
    nodes = np.array([[require_index(humanoid[key]["node"], len(scene.nodes), key) for key in row] for row in keys])
    points = scene.worlds[nodes, :3, 3]
    if len(np.unique(nodes)) != 6 or np.any(points[:, :-1, 1] <= points[:, 1:, 1]):
        raise ValueError("leg cleanup requires upright, distinct VRM +Y anatomical leg joints")
    return nodes, points, points[:, :, 1].mean(axis=0)


@dataclass
class LegSurface:
    primitive: Primitive
    uv: np.ndarray
    y: np.ndarray
    tube: np.ndarray
    area: np.ndarray


def _leg_surface(scene, primitive, mapping, nodes, points, radius, min_weight):
    triangles = scene.indices(primitive)
    uv = scene.uv(primitive, mapping)[triangles]
    world, weights = scene.vertices(primitive, nodes.ravel())
    distances = np.minimum.reduce([distance_to_segment(world, a, b) for side in points for a, b in zip(side, side[1:])])
    tube = ((weights >= min_weight) & (distances <= radius))[triangles].all(axis=1)
    vertex_color = _vertex_color(scene, primitive)
    if vertex_color is not None and np.any(vertex_color[triangles[tube]] < 1 - 1e-5):
        raise ValueError(f"{primitive.label}: a non-white vertex color prevents an atlas-wide base-color target")
    vertices = world[triangles]
    area = np.linalg.norm(np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]), axis=1) / 2.
    return LegSurface(primitive, uv, vertices[..., 1], tube, area)


def _normalized_y(y, heights):
    hip, knee, ankle = heights
    return (y - knee) / np.where(y >= knee, hip - knee, knee - ankle)


def _stocking_boundary(y, pixels, heights, options):
    if "stocking_cuff_y_m" in options:
        return options["stocking_cuff_y_m"]
    q = _normalized_y(y, heights)
    light = _light_stocking(pixels)
    boundary = None
    for start in np.arange(-.4375, .5625, .0625):
        band = (q >= start) & (q < start + .0625)
        if band.sum() < 8 or light[band].mean() < .62:
            break
        boundary = start + .0625
    if boundary is None or boundary < -.125:
        return None
    hip, knee, ankle = heights
    return float(knee + boundary * (hip - knee if boundary >= 0 else knee - ankle))


def _light_stocking(pixels):
    rgb = pixels[..., :3].astype(float)
    return (rgb @ LUMA >= 182) & (rgb.max(axis=-1) - rgb.min(axis=-1) < 34) & (pixels[..., 3] == 255)


def _boot_boundary(y, triangle_area, heights, options):
    if "boot_cuff_y_m" in options:
        return options["boot_cuff_y_m"], "declared"
    _, knee, ankle = heights
    # Detailed shoes often terminate abruptly in a much coarser bare-leg surface.
    # Normalize density by geometric area so a widening calf alone is not evidence.
    edges = np.linspace(ankle, knee, 21)
    counts = np.histogram(y, bins=edges)[0]
    area = np.histogram(y, bins=edges, weights=triangle_area)[0]
    density = np.divide(counts, area, out=np.zeros_like(area), where=area > 0)
    for index in range(15, 3, -1):
        below = density[index-2:index]
        above = density[index:index+4]
        if np.all(counts[index-2:index+4] >= 8) and below.min() >= 2.25 * above.max() and below.min() > 0:
            return float(edges[index]), "shin tessellation transition"
    # An estimate is useful for low boots. A declared cuff controls unusual footwear.
    return float(ankle + .34 * (knee - ankle)), "lower-shin estimate"


def _choose_mode(options, y, pixels, heights, cuff, boot, target_luma):
    if options["mode"] != "auto":
        return options["mode"], "explicit mode"
    if cuff is not None:
        return "dark_only", "light stocking band observed"
    hip, knee, _ = heights
    band = (y > boot) & (y < hip) & (pixels[:, 3] == 255)
    rgb = pixels[band, :3].astype(float)
    if options.get("expect_bare_skin") is True:
        return "full_leg", "declared bare skin"
    if len(rgb):
        luma = rgb @ LUMA
        warm_light = (luma > .68 * target_luma) & ((rgb[:, 0] - rgb[:, 2]) > 32)
        dark = luma < min(170., .72 * target_luma)
        upper = y[band] > knee
        if upper.any() and (~upper).any() and warm_light.mean() > .18 and (
                warm_light[upper].any() and warm_light[~upper].any() and dark.mean() > .07):
            return "full_leg", "warm skin bands interrupted by a dark cavity"
    return None, "legwear or skin intent is ambiguous. Declare bare skin or choose an explicit mode"



def _draw_triangles(draw, triangles, values=255):
    if np.isscalar(values):
        for triangle in triangles.tolist():
            draw.polygon([tuple(point) for point in triangle], fill=int(values))
    else:
        for triangle, value in zip(triangles.tolist(), values.tolist()):
            draw.polygon([tuple(point) for point in triangle], fill=int(value))


def _dilate(mask, radius, wrap):
    from PIL import Image, ImageFilter

    padded = np.pad(mask, ((radius, radius), (0, 0)), mode="wrap" if wrap[1] == REPEAT else "edge")
    padded = np.pad(padded, ((0, 0), (radius, radius)), mode="wrap" if wrap[0] == REPEAT else "edge")
    spread = Image.fromarray(padded.astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * radius + 1))
    return np.asarray(spread, dtype=bool)[radius:-radius, radius:-radius]


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _animated_uv(toon):
    return any(toon.get(f"uvAnimation{motion}SpeedFactor", 0) for motion in ("ScrollX", "ScrollY", "Rotation"))


def _binding(scene, material):
    base_info = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if base_info is None:
        raise ValueError(f"{material.get('name')}: cleanup requires a baseColorTexture")
    live = scene.mapping(base_info)
    extras = material.get("extras", {})
    if not isinstance(extras, dict):
        raise ValueError(f"{material.get('name')}: storing the original atlas requires object extras")
    source = scene.mapping({**base_info, "index": extras.get(SOURCE_TEXTURE, live.texture)})
    toon = material.get("extensions", {}).get(MTOON, {})
    if _animated_uv(toon):
        raise ValueError(f"{material.get('name')}: UV animation prevents a fixed leg-atlas mask")
    shade = toon.get("shadeMultiplyTexture")
    sync = False
    if shade is not None and shade["index"] in {source.texture, live.texture}:
        sync = scene.mapping(shade).coordinates == source.coordinates
    return source, live, sync


def _atlas_masks(scene, material_index, source, live, sync_shade, surfaces, shape, mode, cuff, boot, heights, feather):
    from PIL import Image, ImageDraw

    height, width = shape
    size = width, height
    occupied_image, reserved_image, stockings_image, ramp_image = (Image.new("L", size) for _ in range(4))
    occupied, reserved, stockings, ramp = map(ImageDraw.Draw, (occupied_image, reserved_image, stockings_image, ramp_image))
    atlas = {scene.image_key(source.image), scene.image_key(live.image)}
    target = {(s.primitive.node, s.primitive.mesh, s.primitive.index): s for s in surfaces}
    ramps = []
    guard_wrap = list(source.wrap)
    for primitive in scene.primitives:
        surface = target.get((primitive.node, primitive.mesh, primitive.index))
        material = scene.materials[primitive.material]
        for slot, info in _texture_infos(material):
            if not atlas.intersection(scene.texture_sources(info["index"])):
                continue
            selected = (primitive.material == material_index and not primitive.variant and surface is not None
                        and (slot == BASE_SLOT or slot == SHADE_SLOT and sync_shade))
            if selected and slot == SHADE_SLOT:
                continue  # Identical UV mapping to the selected base binding.
            if slot[-1] == "matcapTexture" or _animated_uv(material.get("extensions", {}).get(MTOON, {})):
                # View-dependent and animated bindings have no fixed unused texels.
                reserved.rectangle((0, 0, width - 1, height - 1), fill=255)
                continue
            mapping = source if selected else scene.mapping(info)
            for axis, mode_on_axis in enumerate(mapping.wrap):
                if mode_on_axis == REPEAT:
                    guard_wrap[axis] = REPEAT
            uv = surface.uv if selected else scene.uv(primitive, mapping)[scene.indices(primitive)]
            triangles = _pixel_coordinates(uv, width, height)
            if not selected:
                _draw_triangles(reserved, triangles)
                continue
            _draw_triangles(occupied, triangles)
            floor = cuff if mode == "dark_only" and cuff is not None else boot
            # Preserve triangles crossing the cuff, including any overlapping UV island.
            eligible = surface.tube & (surface.y.min(axis=1) >= floor)
            if mode == "dark_only":
                thigh_limit = heights[1] + .86 * (heights[0] - heights[1])
                eligible &= surface.y.mean(axis=1) <= thigh_limit
            _draw_triangles(reserved, triangles[~eligible])
            if cuff is not None and mode == "dark_only":
                _draw_triangles(stockings, triangles[surface.tube & (surface.y.min(axis=1) < cuff)])
            weight = (_smoothstep((surface.y[eligible].mean(axis=1) - boot) / feather)
                      if mode == "full_leg" else np.ones(int(eligible.sum())))
            ramps.append((triangles[eligible], np.rint(weight * 255).astype(np.uint8)))
    if ramps:
        triangles = np.concatenate([row[0] for row in ramps])
        weights = np.concatenate([row[1] for row in ramps])
        # At overlapping target UVs, use the most conservative feather weight.
        order = np.argsort(-weights.astype(np.int16), kind="stable")
        _draw_triangles(ramp, triangles[order], weights[order])
    protected = _dilate(np.asarray(reserved_image, dtype=bool), SAMPLING_GUARD_PX, guard_wrap)
    used = _dilate(np.asarray(occupied_image, dtype=bool), SAMPLING_GUARD_PX, source.wrap) | protected
    stocking_pixels = _dilate(np.asarray(stockings_image, dtype=bool), SAMPLING_GUARD_PX, source.wrap)
    return np.asarray(ramp_image, dtype=np.float32) / 255., protected, used, stocking_pixels


def _defect_metrics(pixels, mask, target_luma):
    luma = pixels[..., :3][mask] @ LUMA
    dark = int(np.count_nonzero(luma < min(170., .72 * target_luma)))
    ratio = dark / len(luma) if len(luma) else 0.
    return {"sampled_texels": len(luma), "dark_texels": dark, "dark_fraction": round(ratio, 6),
            "passed": bool(len(luma) and ratio <= MAX_DARK_FRACTION)}


def _material_plan(scene, index, primitives, options, nodes, points, heights, skin_color, repair):
    from PIL import Image, ImageFilter

    material = scene.materials[index]
    source, live, sync = _binding(scene, material)
    original = scene.rgba(source)
    current = original if live.image == source.image else scene.rgba(live)
    if current.shape != original.shape:
        raise ValueError(f"{material.get('name')}: saved source and output atlas dimensions differ")
    factor = _factor(material)
    if material.get("alphaMode") == "BLEND" or factor[3] < 1 or np.any(factor[:3] <= 0):
        raise ValueError(f"{material.get('name')}: cleanup requires an opaque base color and positive RGB factors")
    scaled = skin_color / factor[:3]
    # A dark cloth tint can make the reference luminance unreachable. Preserve the
    # reference hue by scaling all linear channels together into the reachable gamut.
    scale = 1. / max(1., float(scaled.max()))
    target = np.rint(255 * linear_to_srgb(scaled * scale)).astype(np.uint8)
    target_luma = float(target @ LUMA)
    hip, knee, ankle = heights
    radius = options.get("max_leg_radius_m", .32 * (hip - knee))
    minimum = options.get("min_leg_weight", .35)
    surfaces = [_leg_surface(scene, primitive, source, nodes, points, radius, minimum) for primitive in primitives]
    ys = np.concatenate([surface.y[surface.tube].mean(axis=1) for surface in surfaces])
    if not len(ys):
        if material.get("name") in options.get("materials", ()):
            raise ValueError(f"{material.get('name')}: the requested cloth has no weighted leg tube triangles")
        return {"material": material.get("name", ""), "mode": None, "status": "no_leg_surfaces",
                "modified_texels": 0, "passed": True}, None
    uv = np.concatenate([surface.uv[surface.tube].mean(axis=1) for surface in surfaces])
    sampled = _sample_pixels(original, uv)
    cuff = _stocking_boundary(ys, sampled, heights, options)
    areas = np.concatenate([surface.area[surface.tube] for surface in surfaces])
    boot, boot_source = _boot_boundary(ys, areas, heights, options)
    if not ankle <= boot < hip or cuff is not None and not ankle <= cuff < hip:
        raise ValueError("boot/stocking cuff Y is outside the anatomical ankle-to-hip interval")
    mode, evidence = _choose_mode(options, ys, sampled, heights, cuff, boot, target_luma)
    row = {"material": material.get("name", ""), "mode": mode, "selection": evidence,
           "stocking_cuff_y_m": cuff, "boot_cuff_y_m": boot, "boot_cuff_source": boot_source,
           "target_texture_rgb": target.tolist(),
           "gamut_limited_channels": [channel for channel, value in zip("RGB", scaled) if value > 1],
           "gamut_luminance_scale": scale,
           "achievable_skin_srgb": np.rint(255 * linear_to_srgb(srgb_to_linear(target / 255.) * factor[:3])).astype(int).tolist()}
    if mode is None:
        return {**row, "status": "ambiguous", "modified_texels": 0, "passed": True}, None
    feather = options.get("feather_m", .05 * (knee - ankle))
    ramp, protected, occupied, stockings = _atlas_masks(
        scene, index, source, live, sync, surfaces, original.shape[:2], mode, cuff, boot, heights, feather)
    opaque = original[..., 3] == 255
    if mode == "dark_only" and cuff is not None:
        # Include light cuff details just above the estimated geometric boundary.
        bright_cuff = _light_stocking(original) & (ramp > 0)
        stockings |= _dilate(bright_cuff, 1, source.wrap)
    writable = (ramp > 0) & ~protected & ~stockings & opaque
    if not writable.any():
        raise ValueError(f"{row['material']}: no editable leg texels after protecting shared atlas and cuff coverage")
    # Include obstructed candidates in the audit so atlas overlap cannot hide a dark cavity.
    audit_mask = (ramp >= .95) & ~stockings & opaque
    before = _defect_metrics(current, audit_mask, target_luma)
    row.update(status="audited", before=before, passed=before["passed"], modified_texels=0,
               protected_texels=int(protected.sum()), stocking_texels=int(stockings.sum()))
    if not repair:
        return row, None
    if mode == "dark_only":
        luma = original[..., :3] @ LUMA
        low, high = min(145., .70 * target_luma), min(190., .89 * target_luma)
        weights = _smoothstep((high - luma) / max(1., high - low))
    else:
        blurred = Image.fromarray(np.rint(ramp * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
        weights = np.asarray(blurred) / 255.
        weights[ramp == 1.] = 1.
    weights *= writable
    result = original.copy()
    paint = weights > 0
    old = srgb_to_linear(original[..., :3][paint] / 255.)
    mixed = old + weights[paint, None] * (srgb_to_linear(target / 255.) - old)
    result[..., :3][paint] = np.rint(255 * linear_to_srgb(mixed)).astype(np.uint8)
    gutter = _dilate(weights >= .999, GUTTER_PX, source.wrap) & ~occupied & ~stockings & opaque
    result[..., :3][gutter] = target
    changed = np.any(current != result, axis=-1)
    if np.any(changed & (protected | stockings)) or not np.array_equal(result[..., 3], current[..., 3]):
        raise ValueError(f"{row['material']}: repair would change protected atlas pixels or alpha")
    after = _defect_metrics(result, audit_mask, target_luma)
    row.update(status="cleaned" if changed.any() else "unchanged", after=after, passed=after["passed"],
               modified_texels=int(changed.sum()), painted_texels=int((changed & paint).sum()),
               gutter_texels=int((changed & gutter).sum()))
    return row, (result, source, sync) if changed.any() else None



def _install_atlas(scene, index, plan):
    from PIL import Image

    rgba, source, sync = plan
    material = scene.materials[index]
    png = io.BytesIO()
    Image.fromarray(rgba).save(png, format="PNG")
    image = scene.glb.append_image(png.getvalue(), "image/png", name=f"{material['name']}_leg_cleanup")
    texture = {**scene.textures[source.texture], "source": image}
    texture_index = len(scene.textures)
    scene.textures.append(texture)
    material.setdefault("extras", {})[SOURCE_TEXTURE] = source.texture
    material["pbrMetallicRoughness"]["baseColorTexture"]["index"] = texture_index
    if sync:
        material["extensions"][MTOON]["shadeMultiplyTexture"]["index"] = texture_index


def _process(glb, options, repair):
    options = cleanup_options(options)
    if options is None:
        return {"status": "disabled", "passed": True, "materials": []}
    if options.get("expect_bare_skin") is False:
        return {"status": "declared_legwear", "passed": True, "materials": []}
    explicit = options.get("expect_bare_skin") is True or options["mode"] != "auto" or bool(options.get("materials"))
    springs = glb.document.get("extensions", {}).get("VRMC_springBone", {}).get("springs", [])
    if not explicit and not any(spring.get("name", "").startswith("SEC_Skirt_") for spring in springs):
        return {"status": "no_closed_skirt_evidence", "passed": True, "materials": []}
    scene = Scene(glb)
    names = set(options.get("materials", ()))
    groups = defaultdict(list)
    for primitive in scene.primitives:
        name = scene.materials[primitive.material].get("name", "")
        named_target = name in names if names else CLOTH.fullmatch(name) is not None
        if named_target and primitive.node is not None and not primitive.variant and "skin" in scene.nodes[primitive.node]:
            groups[primitive.material].append(primitive)
    missing = names - {scene.materials[index]["name"] for index in groups}
    if missing or not groups:
        raise ValueError(f"under-skirt cleanup has no instantiated target cloth for {sorted(missing) or 'Outfit_Anime_Cloth'}")
    nodes, points, heights = _legs(scene)
    ref, skin_color = _skin_reference(scene, options.get("skin_rgb"))
    plans = [(index, *_material_plan(scene, index, primitives, options, nodes, points, heights, skin_color, repair))
             for index, primitives in groups.items()]
    rows = [row for _, row, _ in plans]
    if all(row["status"] == "no_leg_surfaces" for row in rows):
        raise ValueError("no weighted leg tube triangles in any target cloth material")
    passed = all(row["passed"] for row in rows)
    if repair and passed:
        for index, _, plan in plans:
            if plan is not None:
                _install_atlas(scene, index, plan)
    status = "passed"
    if not passed:
        status = "baked_dark_cavity"
    elif all(row["mode"] is None for row in rows):
        status = "ambiguous"
    return {"status": status, "reference_material": ref, "reference_linear_rgb": skin_color.tolist(),
            "materials": rows, "passed": passed}


def audit_underskirt_leg_textures(glb: GLB, options) -> dict:
    """Audit the currently bound atlas pixels without mutating the asset."""
    return _process(glb, options, repair=False)


def clean_underskirt_leg_textures(glb: GLB, options) -> dict:
    """Repair only proven shared-atlas-safe texels, replaying from the immutable source."""
    return _process(glb, options, repair=True)


def clean_underskirt_vrm(src_vrm: Path, dst_vrm: Path, options=True) -> dict:
    glb = read_glb(src_vrm)
    report = clean_underskirt_leg_textures(glb, options)
    if report["passed"]:
        write_glb(dst_vrm, glb)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-vrm", type=Path, required=True)
    parser.add_argument("--out-vrm", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--options-json", help="cleanup options object as used by lookdev.clean_underskirt_legs")
    args = parser.parse_args()
    if bool(args.out_vrm) == args.audit:
        parser.error("use --audit or provide --out-vrm for repair")
    try:
        options = json.loads(args.options_json) if args.options_json else {}
        if args.mode:
            options["mode"] = args.mode
        if args.audit:
            report = audit_underskirt_leg_textures(read_glb(args.in_vrm), options)
        else:
            report = clean_underskirt_vrm(args.in_vrm, args.out_vrm, options)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f"under-skirt textures: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    if not report["passed"]:
        parser.exit(2)


if __name__ == "__main__":
    main()
