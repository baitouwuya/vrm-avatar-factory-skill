"""GLB 2.0 I/O and rest-space geometry shared by the VRM postprocessors."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np


_HEADER = struct.Struct("<4sII")
_CHUNK = struct.Struct("<I4s")
_JSON = b"JSON"
_BIN = b"BIN\0"
_COMPONENTS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_DIMENSIONS = {
    "SCALAR": (1, 1), "VEC2": (2, 1), "VEC3": (3, 1), "VEC4": (4, 1),
    "MAT2": (2, 2), "MAT3": (3, 3), "MAT4": (4, 4),
}


def _align4(length: int) -> int:
    return (length + 3) & ~3


def require_index(index: int, size: int, label: str) -> int:
    if type(index) is not int or not 0 <= index < size:
        raise ValueError(f"{label}: index {index!r} outside [0, {size})")
    return index


def _nonnegative_int(value: int, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label}: expected a nonnegative integer, got {value!r}")
    return value


@dataclass
class GLB:
    document: dict
    # The logical payload excludes the chunk's trailing zero padding.
    bin_payload: bytes | None = None
    extra_chunks: tuple[tuple[bytes, bytes], ...] = ()

    def validate(self) -> None:
        if not isinstance(self.document, dict):
            raise ValueError("GLB JSON must contain a glTF object")
        if self.document.get("asset", {}).get("version") != "2.0":
            raise ValueError("GLB JSON must declare glTF asset.version 2.0")
        buffers = self.document.get("buffers", [])
        for i, buffer in enumerate(buffers):
            length = _nonnegative_int(buffer["byteLength"], f"buffer {i} byteLength")
            if "uri" not in buffer:
                if i != 0 or self.bin_payload is None or length != len(self.bin_payload):
                    raise ValueError(f"buffer {i}: invalid GLB BIN binding or byteLength")
        if self.bin_payload is not None and (not buffers or "uri" in buffers[0]):
            raise ValueError("GLB BIN chunk has no embedded buffer 0")
        for i, view in enumerate(self.document.get("bufferViews", [])):
            index = require_index(view["buffer"], len(buffers), f"bufferView {i} buffer")
            offset = _nonnegative_int(view.get("byteOffset", 0), f"bufferView {i} byteOffset")
            length = _nonnegative_int(view["byteLength"], f"bufferView {i} byteLength")
            if length == 0 or offset + length > buffers[index]["byteLength"]:
                raise ValueError(f"bufferView {i}: invalid range in buffer {index}")
            if "byteStride" in view:
                stride = _nonnegative_int(view["byteStride"], f"bufferView {i} byteStride")
                if not 4 <= stride <= 252 or stride % 4:
                    raise ValueError(f"bufferView {i}: invalid byteStride {stride}")
        for i, image in enumerate(self.document.get("images", [])):
            if "bufferView" in image:
                views = self.document.get("bufferViews", [])
                require_index(image["bufferView"], len(views), f"image {i} bufferView")
                if "uri" in image or not isinstance(image.get("mimeType"), str):
                    raise ValueError(f"image {i}: embedded images require a MIME type and omit uri")
        for kind, payload in self.extra_chunks:
            if len(kind) != 4 or kind in (_JSON, _BIN) or len(payload) % 4:
                raise ValueError(f"Invalid extra GLB chunk {kind!r}")

    def view_bytes(self, index: int) -> bytes:
        views = self.document.get("bufferViews", [])
        view = views[require_index(index, len(views), "bufferView")]
        if view["buffer"] != 0 or self.bin_payload is None:
            raise ValueError(f"bufferView {index}: decoding requires an embedded GLB buffer")
        offset, length = view.get("byteOffset", 0), view["byteLength"]
        if offset < 0 or length <= 0 or offset + length > len(self.bin_payload):
            raise ValueError(f"bufferView {index}: invalid BIN range")
        return self.bin_payload[offset:offset + length]

    def append_buffer_view(self, payload: bytes) -> int:
        """Append an aligned bufferView while keeping all existing byte offsets."""
        if not payload:
            raise ValueError("Cannot append an empty bufferView")
        buffers = self.document.setdefault("buffers", [])
        if buffers and self.bin_payload is None:
            raise ValueError("Appending requires embedded buffer 0")
        if not buffers:
            buffers.append({"byteLength": 0})
        data = self.bin_payload or b""
        offset = _align4(len(data))
        self.bin_payload = data + bytes(offset - len(data)) + payload
        buffers[0]["byteLength"] = len(self.bin_payload)
        views = self.document.setdefault("bufferViews", [])
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(payload)})
        return len(views) - 1

    def append_image(self, payload: bytes, mime_type: str, *, name: str | None = None) -> int:
        _validate_image_mime(mime_type)
        view = self.append_buffer_view(payload)
        image = {"bufferView": view, "mimeType": mime_type}
        if name is not None:
            image["name"] = name
        images = self.document.setdefault("images", [])
        images.append(image)
        return len(images) - 1

    def replace_image(self, index: int, payload: bytes, mime_type: str) -> int:
        """Retarget an image to an appended view, leaving shared old views intact."""
        _validate_image_mime(mime_type)
        images = self.document.get("images", [])
        image = images[require_index(index, len(images), "image")]
        if ("bufferView" in image and image.get("mimeType") == mime_type
                and self.view_bytes(image["bufferView"]) == payload):
            return image["bufferView"]
        view = self.append_buffer_view(payload)
        image.pop("uri", None)
        image.update(bufferView=view, mimeType=mime_type)
        return view


def _validate_image_mime(mime_type: str) -> None:
    if mime_type not in ("image/png", "image/jpeg", "image/webp", "image/ktx2", "image/avif"):
        raise ValueError(f"Unsupported embedded glTF image MIME type {mime_type!r}")


def _invalid_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite GLB JSON constant {value}")


def read_glb(path: Path) -> GLB:
    path = Path(path)
    with path.open("rb") as stream:
        header = stream.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ValueError(f"{path}: truncated GLB header")
        magic, version, total = _HEADER.unpack(header)
        if magic != b"glTF" or version != 2 or total != os.fstat(stream.fileno()).st_size or total % 4:
            raise ValueError(f"{path}: invalid GLB 2.0 magic, version, or length")
        document = None
        binary = None
        extras = []
        while stream.tell() < total:
            chunk_header = stream.read(_CHUNK.size)
            if len(chunk_header) != _CHUNK.size:
                raise ValueError(f"{path}: truncated GLB chunk header")
            length, kind = _CHUNK.unpack(chunk_header)
            if length % 4 or length > total - stream.tell():
                raise ValueError(f"{path}: invalid length for GLB chunk {kind!r}")
            payload = stream.read(length)
            if len(payload) != length:
                raise ValueError(f"{path}: truncated GLB chunk {kind!r}")
            if document is None:
                if kind != _JSON:
                    raise ValueError(f"{path}: the first GLB chunk must be JSON")
                document = json.loads(payload.decode("utf-8"), parse_constant=_invalid_json_constant)
                if not isinstance(document, dict):
                    raise ValueError(f"{path}: GLB JSON must contain a glTF object")
            elif kind == _BIN:
                if binary is not None or extras:
                    raise ValueError(f"{path}: BIN must be the second and only BIN chunk")
                buffers = document.get("buffers", [])
                if not buffers or "uri" in buffers[0]:
                    raise ValueError(f"{path}: GLB BIN chunk has no embedded buffer 0")
                logical_length = _nonnegative_int(buffers[0]["byteLength"], "buffer 0 byteLength")
                if _align4(logical_length) != length or any(payload[logical_length:]):
                    raise ValueError(f"{path}: incorrect BIN length or nonzero padding")
                binary = payload[:logical_length]
            elif kind == _JSON:
                raise ValueError(f"{path}: duplicate JSON chunk")
            else:
                extras.append((kind, payload))
    glb = GLB(document, binary, tuple(extras))
    glb.validate()
    return glb


def write_glb(path: Path, glb: GLB) -> None:
    """Publish one GLB, preserving unknown chunks and writing proper padding."""
    glb.validate()
    encoded = json.dumps(glb.document, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    chunks = [(_JSON, encoded, b" ")]
    if glb.bin_payload is not None:
        chunks.append((_BIN, glb.bin_payload, b"\0"))
    chunks.extend((kind, payload, b"\0") for kind, payload in glb.extra_chunks)
    total = _HEADER.size + sum(_CHUNK.size + _align4(len(payload)) for _, payload, _ in chunks)
    if total > 0xFFFFFFFF:
        raise ValueError("GLB exceeds the 32-bit container size limit")
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(_HEADER.pack(b"glTF", 2, total))
            for kind, payload, pad in chunks:
                aligned = _align4(len(payload))
                stream.write(_CHUNK.pack(aligned, kind))
                stream.write(payload)
                stream.write(pad * (aligned - len(payload)))
            stream.close()
            os.replace(temporary, path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def read_accessor(glb: GLB, index: int) -> np.ndarray:
    """Decode embedded scalar, vector, or column-major matrix accessor data.

    Matrix results have shape (count, rows, columns). Normalized integers return
    floating-point values. Sparse and external-buffer accessors require a different reader.
    """
    doc = glb.document
    accessors = doc.get("accessors", [])
    accessor = accessors[require_index(index, len(accessors), "accessor")]
    if "sparse" in accessor or "bufferView" not in accessor:
        raise ValueError(f"accessor {index}: sparse or implicit data is unsupported")
    try:
        dtype = np.dtype(_COMPONENTS[accessor["componentType"]])
        rows, columns = _DIMENSIONS[accessor["type"]]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"accessor {index}: invalid componentType or type") from exc
    views = doc.get("bufferViews", [])
    view_index = require_index(accessor["bufferView"], len(views), f"accessor {index} bufferView")
    view = views[view_index]
    data = glb.view_bytes(view_index)
    count = _nonnegative_int(accessor["count"], f"accessor {index} count")
    offset = _nonnegative_int(accessor.get("byteOffset", 0), f"accessor {index} byteOffset")
    component_size = dtype.itemsize
    column_size = rows * component_size
    column_stride = _align4(column_size) if columns > 1 else column_size
    stride = view.get("byteStride", column_stride * columns)
    # Matrix column padding may be absent after the final element of a view.
    last_size = column_stride * (columns - 1) + column_size
    absolute_offset = view.get("byteOffset", 0) + offset
    alignment = 4 if columns > 1 else component_size
    if (count == 0 or offset % component_size or absolute_offset % alignment
            or stride < column_stride * columns or stride % alignment
            or offset + (count - 1) * stride + last_size > len(data)):
        raise ValueError(f"accessor {index}: misaligned or out-of-bounds data")
    if columns > 1:
        array = np.ndarray((count, rows, columns), dtype=dtype, buffer=data, offset=offset,
                           strides=(stride, component_size, column_stride))
    elif rows > 1:
        array = np.ndarray((count, rows), dtype=dtype, buffer=data, offset=offset,
                           strides=(stride, component_size))
    else:
        array = np.ndarray((count,), dtype=dtype, buffer=data, offset=offset, strides=(stride,))
    normalized = accessor.get("normalized", False)
    if type(normalized) is not bool:
        raise ValueError(f"accessor {index}: normalized must be boolean")
    if not normalized:
        return array.copy()
    if dtype.kind not in "iu" or component_size > 2:
        raise ValueError(f"accessor {index}: unsupported normalized component {dtype}")
    values = array.astype(np.float64) / np.iinfo(dtype).max
    return np.maximum(values, -1.0) if dtype.kind == "i" else values


def finite_vector(values, size: int, label: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{label}: expected {size} finite components")
    return vector


def nonnegative_number(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label}: expected a finite nonnegative number, got {value!r}")
    return float(value)


def node_local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        if any(key in node for key in ("translation", "rotation", "scale")):
            raise ValueError("glTF node must use either matrix or TRS")
        matrix = finite_vector(node["matrix"], 16, "node matrix").reshape((4, 4), order="F")
        if not np.array_equal(matrix[3], (0.0, 0.0, 0.0, 1.0)):
            raise ValueError("glTF node matrix must be affine")
        return matrix
    q = finite_vector(node.get("rotation", (0, 0, 0, 1)), 4, "node quaternion")
    norm = float(np.linalg.norm(q))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError(f"glTF node quaternion must be unit length, got {norm}")
    x, y, z, w = q / norm
    rotation = np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * finite_vector(node.get("scale", (1, 1, 1)), 3, "node scale")
    matrix[:3, 3] = finite_vector(node.get("translation", (0, 0, 0)), 3, "node translation")
    return matrix


def node_world_matrices(document: dict) -> tuple[np.ndarray, dict[int, int]]:
    nodes = document.get("nodes", [])
    parents = {}
    for parent, node in enumerate(nodes):
        for child in node.get("children", []):
            require_index(child, len(nodes), f"node {parent} child")
            if child in parents:
                raise ValueError(f"glTF node {child} has multiple parent entries")
            parents[child] = parent
    worlds = np.empty((len(nodes), 4, 4), dtype=np.float64)
    pending = deque(i for i in range(len(nodes)) if i not in parents)
    visited = 0
    while pending:
        index = pending.popleft()
        local = node_local_matrix(nodes[index])
        worlds[index] = worlds[parents[index]] @ local if index in parents else local
        pending.extend(nodes[index].get("children", []))
        visited += 1
    if visited != len(nodes) or not np.isfinite(worlds).all():
        raise ValueError("glTF node graph has a cycle or a non-finite world transform")
    return worlds, parents


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def world_to_local(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Inverse-transform one point or a batch through either side's bone matrix."""
    rhs = np.asarray(points, dtype=np.float64) - matrix[:3, 3]
    try:
        return np.linalg.solve(matrix[:3, :3], rhs.T).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("Cannot author collider on a singular bone transform") from exc


def distance_to_segment(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    delta = end - start
    length_sq = float(delta @ delta)
    offset = points - start
    if length_sq:
        t = np.clip((offset @ delta) / length_sq, 0.0, 1.0)
        offset = offset - np.asarray(t)[..., None] * delta
    return np.linalg.norm(offset, axis=-1)


def collider_world_geometry(collider: dict, worlds: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    node = require_index(collider["node"], len(worlds), "collider node")
    shape = collider["shape"]
    if len(shape) != 1 or next(iter(shape)) not in ("sphere", "capsule"):
        raise ValueError(f"collider on node {node}: expected one sphere or capsule shape")
    kind, geometry = next(iter(shape.items()))
    offset = finite_vector(geometry.get("offset", (0, 0, 0)), 3, "collider offset")
    tail = finite_vector(geometry.get("tail", (0, 0, 0)), 3, "capsule tail") if kind == "capsule" else offset
    radius = nonnegative_number(geometry["radius"], "collider radius")
    start, end = transform_points(worlds[node], (offset, tail))
    return start, end, radius


def collider_signed_clearance(points, hit_radii, collider: dict, worlds: np.ndarray) -> np.ndarray:
    """Match Stage 3's world-meter sphere/capsule minus joint hit radius."""
    start, end, radius = collider_world_geometry(collider, worlds)
    return distance_to_segment(np.asarray(points, dtype=np.float64), start, end) - (radius + np.asarray(hit_radii, dtype=np.float64))


def spring_rest_samples(spring: dict, worlds: np.ndarray, parents: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Pair the head and simulated tip with the controlling joint k's hitRadius."""
    joints = spring["joints"]
    name = spring.get("name", "<unnamed>")
    if len(joints) < 2:
        raise ValueError(f"spring {name}: expected at least two joints")
    nodes = [require_index(joint["node"], len(worlds), f"spring {name} joint") for joint in joints]
    if any(parents.get(child) != parent for parent, child in zip(nodes, nodes[1:])):
        raise ValueError(f"spring {name}: joints must form a direct parent chain")
    radii = [nonnegative_number(joint.get("hitRadius", 0.0), f"spring {name} hitRadius") for joint in joints]
    pairs = np.column_stack((nodes[:-1], nodes[1:])).reshape(-1)
    return worlds[pairs, :3, 3], np.repeat(radii[:-1], 2)


def spring_collider_indices(spring: dict, spring_bone: dict) -> set[int]:
    groups = spring_bone.get("colliderGroups", [])
    colliders = spring_bone.get("colliders", [])
    return {
        require_index(i, len(colliders), "group collider")
        for group in spring.get("colliderGroups", [])
        for i in groups[require_index(group, len(groups), "spring collider group")]["colliders"]
    }

