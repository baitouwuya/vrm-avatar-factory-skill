#!/usr/bin/env python3
"""Record one VRM 1.0 avatar on a centered Warudo stage, or generate its scene JSON."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from fractions import Fraction
import io
from itertools import chain
import json
import math
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import stage4_warudo_showcase as s4
from vrm_glb import GLB, node_world_matrices, read_accessor, read_glb, require_index, transform_points

SIZE, FPS, LEAD = s4.SIZE, s4.FPS, s4.LEAD
DEFAULT_BACKDROP = s4.PROJECT_ROOT / "assets" / "backdrops" / "twilight_rooftop_stage.png"
REFERENCE_HEIGHT = 1.423  # metres

KAWAII_DURATION = 42.0
KAWAII_BEATS = (
    (0.0,  "ka_d1",   "01 / KA DANCE 01",    "ka_idle13_dance01",          0.0,  "Cheerful"),
    (5.0,  "ka_d2",   "02 / KA DANCE 02",    "ka_idle14_dance02",          10.0, "PlayfulSurprised"),
    (10.0, "ka_d3",   "03 / KA DANCE 03",    "ka_idle23_dance03",          -10.0,"ShySmile"),
    (15.0, "ka_d4",   "04 / KA DANCE 04",    "ka_idle24_dance04",          0.0,  "WinkL"),
    (20.0, "ka_d5",   "05 / KA DANCE 05",    "ka_idle57_dance05",          8.0,  "SingHappy"),
    (25.0, "ka_d6",   "06 / KA DANCE 06",    "ka_idle58_dance06",          -8.0, "IdolBeam"),
    (30.0, "ka_loop", "07 / KA 63->64 LOOP", "ka_idle63_dance05_loop",     0.0,  "WinkR"),
    (36.0, "ka_spin", "08 / SPINNING JUMP",  "ka_idle07_spinningjump",     0.0,  "IdolBeam"),
)
# Expressive mid-beat accents every ~2.5s so faces stay lively and readable at full-body stage distance!
KAWAII_EXPR_CUES = (
    (2.6,  "expr_b1_wink",   "WinkR"),
    (7.6,  "expr_b2_beam",   "IdolBeam"),
    (12.6, "expr_b3_wink",   "WinkL"),
    (17.6, "expr_b4_beam",   "IdolBeam"),
    (22.6, "expr_b5_cheer",  "Cheerful"),
    (27.6, "expr_b6_wink",   "WinkL"),
    (32.8, "expr_b7_beam",   "IdolBeam"),
    (38.4, "expr_b8_surp",   "PlayfulSurprised"),
    (40.2, "expr_b8_wink",   "WinkL"),
)

# Full-body readable anime idol expressions for standard VRoid Face blendshapes
STAGE_FACE_EXPRESSIONS: dict[str, dict] = {
    "Cheerful": {
        "disable_blink": False,
        "binds": {"Fcl_EYE_Fun": 0.42, "Fcl_BRW_Joy": 0.45, "Fcl_MTH_Joy": 0.72},
    },
    "IdolBeam": {
        "disable_blink": True,
        "binds": {"Fcl_EYE_Joy": 0.88, "Fcl_BRW_Joy": 0.55, "Fcl_MTH_Joy": 0.84},
    },
    "WinkL": {
        "disable_blink": True,
        "binds": {"Fcl_EYE_Joy_L": 0.96, "Fcl_EYE_Fun_R": 0.28, "Fcl_BRW_Joy": 0.48, "Fcl_MTH_Joy": 0.70},
    },
    "WinkR": {
        "disable_blink": True,
        "binds": {"Fcl_EYE_Joy_R": 0.96, "Fcl_EYE_Fun_L": 0.28, "Fcl_BRW_Joy": 0.48, "Fcl_MTH_Fun": 0.72, "Fcl_MTH_Up": 0.24},
    },
    "ShySmile": {
        "disable_blink": False,
        "binds": {"Fcl_EYE_Fun": 0.36, "Fcl_BRW_Fun": 0.35, "Fcl_MTH_Fun": 0.58, "Fcl_MTH_Up": 0.34},
    },
    "SingHappy": {
        "disable_blink": False,
        "binds": {"Fcl_EYE_Fun": 0.40, "Fcl_BRW_Joy": 0.42, "Fcl_MTH_A": 0.66, "Fcl_MTH_Up": 0.28},
    },
    "PlayfulSurprised": {
        "disable_blink": False,
        "binds": {"Fcl_EYE_Surprised": 0.40, "Fcl_BRW_Surprised": 0.55, "Fcl_MTH_O": 0.58},
    },
}

# LED mask graphic relief expressions (e.g. Masked-Bunny-Avatar)
MASK_LED_EXPRESSIONS: dict[str, dict] = {
    "Cheerful": {"disable_blink": False, "binds": {"Emote_Happy": 0.85}},
    "IdolBeam": {"disable_blink": True, "binds": {"Emote_Happy": 1.0, "Emote_Sparkle": 0.65}},
    "WinkL": {"disable_blink": True, "binds": {"Emote_Wink": 1.0}},
    "WinkR": {"disable_blink": True, "binds": {"Emote_Wink": 1.0}},
    "ShySmile": {"disable_blink": False, "binds": {"Emote_Happy": 0.65}},
    "SingHappy": {"disable_blink": False, "binds": {"Emote_Sparkle": 1.0}},
    "PlayfulSurprised": {"disable_blink": False, "binds": {"Emote_Sparkle": 1.0}},
}


ENV_PRESETS = {
    # (label, built-in environment, (camera height, distance, focus height, vertical FOV))
    "backdrop": ("OpenStage", None, (0.72, 3.60, 0.68, 35.0)),
    "vr_room": ("VRRoom", "VR Room.warudo", (0.90, 2.72, 0.72, 36.5)),
    "classroom": ("Classroom", "Classroom.warudo", (0.90, 2.95, 0.72, 34.0)),
}
STUDIO_LIGHTS = (
    ("Key | Studio Soft", (1.0, 0.96, 0.93), 0.68, (26, 146, 0), True),
    ("Fill | Twilight Sky", (0.82, 0.88, 1.0), 0.25, (14, 224, 0), False),
    ("Rim | Horizon Glow", (1.0, 0.88, 0.92), 0.30, (18, -26, 0), False),
)


@dataclass(frozen=True)
class Choreography:
    duration: float
    beats: tuple
    expression_cues: tuple

    def events(self) -> list[tuple[float, str]]:
        events = [(at, action) for at, action, *_ in self.beats]
        events.extend((at, action) for at, action, _ in self.expression_cues)
        return sorted(events)


def _scene_nodes(document: dict) -> list[int]:
    nodes, scenes = document["nodes"], document["scenes"]
    pending = list(scenes[require_index(document.get("scene", 0), len(scenes), "scene")]["nodes"])
    seen = set()
    while pending:
        index = require_index(pending.pop(), len(nodes), "scene node")
        if index in seen:
            raise ValueError(f"Duplicate node {index} in active scene")
        seen.add(index)
        pending.extend(nodes[index].get("children", []))
    return sorted(seen)


def _skinned_positions(positions: np.ndarray, attributes: dict, matrices: np.ndarray, read) -> np.ndarray:
    joint_sets = {key[7:] for key in attributes if key.startswith("JOINTS_")}
    weight_sets = {key[8:] for key in attributes if key.startswith("WEIGHTS_")}
    if "0" not in joint_sets or joint_sets != weight_sets:
        raise ValueError("Skinned POSITION data needs paired JOINTS_n and WEIGHTS_n")
    points = np.zeros_like(positions)
    totals = np.zeros(len(points))
    for suffix in sorted(joint_sets):
        joints = read(attributes[f"JOINTS_{suffix}"])
        weights = read(attributes[f"WEIGHTS_{suffix}"])
        if (joints.shape != (len(points), 4) or weights.shape != joints.shape
                or joints.dtype.kind != "u" or joints.max() >= len(matrices)
                or not np.isfinite(weights).all() or np.any(weights < 0)):
            raise ValueError("Invalid skin-relative joint indices or weights")
        totals += weights.sum(axis=1, dtype=np.float64)
        for column in range(4):
            active = weights[:, column] > 0
            selected = matrices[joints[active, column]]
            posed = np.einsum("nij,nj->ni", selected[:, :3, :3], positions[active]) + selected[:, :3, 3]
            points[active] += posed * weights[active, column, None]
    if np.any(totals <= 0):
        raise ValueError("Skinned POSITION vertex without a joint weight")
    return points / totals[:, None]


def measure_character_bounds(glb: GLB) -> tuple[np.ndarray, np.ndarray]:
    """Bound rendered rest-pose POSITION data in glTF world space (Y up, metres)."""
    document = glb.document
    worlds, _ = node_world_matrices(document)
    nodes, meshes = document["nodes"], document["meshes"]
    materials, skins = document.get("materials", []), document.get("skins", [])
    lows, highs = [], []
    skin_matrices = {}

    def read(index):
        return read_accessor(glb, index)

    for index in _scene_nodes(document):
        node = nodes[index]
        if "mesh" not in node:
            continue
        if "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
            raise ValueError("Center-stage framing requires explicit mesh instances")
        mesh = meshes[require_index(node["mesh"], len(meshes), "mesh")]
        skin_index = node.get("skin")
        if skin_index is not None and skin_index not in skin_matrices:
            skin = skins[require_index(skin_index, len(skins), "skin")]
            joints = [require_index(joint, len(nodes), "skin joint") for joint in skin["joints"]]
            # In world space the skin uses jointWorld @ inverseBind. The mesh-node transform cancels.
            matrices = worlds[joints]
            if "inverseBindMatrices" in skin:
                inverse = read(skin["inverseBindMatrices"])
                if inverse.ndim != 3 or inverse.shape[1:] != (4, 4) or len(inverse) < len(joints):
                    raise ValueError("Invalid inverse bind matrices")
                matrices = matrices @ inverse[:len(joints)]
            skin_matrices[skin_index] = matrices
        for primitive in mesh["primitives"]:
            if "material" in primitive:
                material = materials[require_index(primitive["material"], len(materials), "material")]
                if material.get("name") == "M_Body_Occluded_Hidden":
                    continue
            attrs = primitive["attributes"]
            positions = read(attrs["POSITION"]).astype(np.float64)
            if positions.ndim != 2 or positions.shape[1] != 3:
                raise ValueError("POSITION must be a VEC3 accessor")
            weights = node.get("weights", mesh.get("weights", []))
            if weights:
                targets = primitive.get("targets", [])
                if len(weights) != len(targets) or not np.isfinite(weights).all():
                    raise ValueError("Invalid default morph weights")
                for weight, target in zip(weights, targets):
                    if weight and "POSITION" in target:
                        delta = read(target["POSITION"])
                        if delta.shape != positions.shape:
                            raise ValueError("POSITION morph has a different vertex count")
                        positions += weight * delta
            points = (transform_points(worlds[index], positions) if skin_index is None else
                      _skinned_positions(positions, attrs, skin_matrices[skin_index], read))
            if not np.isfinite(points).all():
                raise ValueError("Non-finite rest-pose POSITION")
            lows.append(points.min(axis=0))
            highs.append(points.max(axis=0))
    if not lows:
        raise ValueError("Active scene has no visible POSITION data")
    low, high = np.min(lows, axis=0), np.max(highs, axis=0)
    if high[1] <= low[1]:
        raise ValueError("Avatar has no measurable height")
    return low, high


def resolve_camera_scale(bounds: tuple[np.ndarray, np.ndarray], env: str, override: float = 0.0) -> float:
    """Fit rest bounds with motion headroom. A positive override sets the Z distance scale."""
    if not math.isfinite(override) or override < 0:
        raise ValueError("Camera Z scale must be zero (auto) or positive")
    if override:
        return override
    low, high = bounds
    _, distance, focus, fov = ENV_PRESETS[env][2]
    relative = float(high[1] - low[1]) / REFERENCE_HEIGHT
    focus_y = low[1] + focus * relative
    vertical_extent = max(high[1] - focus_y, focus_y - low[1])
    horizontal_extent = max(abs(low[0]), abs(high[0]))
    depth_extent = max(abs(low[2]), abs(high[2]))
    half_tan = math.tan(math.radians(fov) / 2)
    fit_distance = depth_extent + max(vertical_extent, horizontal_extent * SIZE[1] / SIZE[0]) / (0.80 * half_tan)
    return float(max(relative, fit_distance / distance))


def resolve_stage_expressions(document: dict, suite: str) -> tuple[str, dict]:
    """Resolve the renderer node and supported morphs. Prefer a working Face, then a mask."""
    face_exprs = STAGE_FACE_EXPRESSIONS if suite == "kawaii" else s4.DEFAULT_EXPRESSIONS
    candidates = []
    for index in _scene_nodes(document):
        node = document["nodes"][index]
        if "mesh" not in node or not node.get("name"):
            continue
        mesh = document["meshes"][node["mesh"]]
        shapes = set((mesh.get("extras") or {}).get("targetNames", []))
        name = node["name"]
        if name.casefold() == "face" and shapes.intersection({"Fcl_MTH_Joy", "Fcl_EYE_Joy_L"}):
            candidates.append((0, name, shapes, face_exprs))
        elif {"Emote_Happy", "Emote_Wink", "Emote_Sparkle"}.issubset(shapes):
            candidates.append((1 if name == "P2 Mask Graphic Relief" else 2, name, shapes, MASK_LED_EXPRESSIONS))
    if not candidates:
        return "", {}
    _, name, shapes, library = min(candidates, key=lambda item: (item[0], item[1]))
    if library is MASK_LED_EXPRESSIONS and suite == "showcase":
        library = {key: library[source] for key, source in (
            ("GentleSmile", "ShySmile"), ("Cheerful", "Cheerful"), ("PlayfulSurprised", "PlayfulSurprised"), ("Wink", "WinkL"),
        )}
    definitions = {}
    for expression, definition in library.items():
        binds = {key: value for key, value in definition["binds"].items() if key in shapes}
        if binds:
            definitions[expression] = {**definition, "binds": binds}
    return name, definitions


def build_center_stage_scene(
    cat: dict, warudo_root: Path, slug: str, vrm_filename: str, glb: GLB,
    *, env: str = "backdrop", suite: str = "kawaii", arm_padding: float = 0.055, camera_z_scale: float = 0.0,
) -> tuple[dict, Choreography, float]:
    """Build a single-camera scene and its matching cue timeline without installing it."""
    if not math.isfinite(arm_padding) or arm_padding < 0:
        raise ValueError("Arm padding must be finite and nonnegative")
    label, room, (base_y, base_z, focus, fov) = ENV_PRESETS[env]
    transparent = room is None
    bounds = measure_character_bounds(glb)
    scale = resolve_camera_scale(bounds, env, camera_z_scale)
    low, high = bounds
    height_scale = (high[1] - low[1]) / REFERENCE_HEIGHT
    cy, target_y = (float(low[1] + offset * height_scale) for offset in (base_y, focus))
    cz = base_z * scale
    mesh, definitions = resolve_stage_expressions(glb.document, suite)
    duration, beats, accents = {
        "kawaii": (KAWAII_DURATION, KAWAII_BEATS, KAWAII_EXPR_CUES),
        "showcase": (s4.DURATION, s4.BEATS, s4.EXPRESSION_CUES),
    }[suite]
    timeline = Choreography(duration, beats, tuple(cue for cue in accents if cue[2] in definitions))
    scene, defaults = s4.load_scene_template(warudo_root)
    types = cat["types"]

    def asset(group, name, **values):
        return s4.make_scene_asset(types, defaults, slug, group, name, values)

    # A scene-specific sender lets capture reject unrelated or older loaded scenes.
    scene_name = f"Factory-{slug}-CenterStage-{label}-{suite}"
    camera = asset(
        "CameraAsset", f"Center Stage | {slug} | {label} | {suite}",
        Transform=s4.trans((0, cy, cz), (math.degrees(math.atan2(cy - target_y, cz)), 180, 0)),
        ControlMode=s4.make_enum(types, "CameraControlMode", "None"), ControllerInputEnabled=False,
        FieldOfView=fov, OrthographicProjection=False, RenderEnvironment=not transparent,
        RenderScreen=False, RenderCharacters=True, ForceClearBackground=transparent,
        TransparentBackground=transparent, UseChromaKey=False, SpoutOutput=True,
        ACESTonemapping=True, EnableBloom=False, BloomIntensity=0.0,
    )
    # Rooms add visible geometry with their own lights and ambient contributions disabled.
    room_source = {} if transparent else {
        "Source": f"environment://data/Environments/{room}", "EnvironmentLightingSourceOverride": True,
    }
    environment = asset(
        "EnvironmentAsset", f"Stage | {label}",
        Enabled=not transparent, EnableLights=transparent, AllowLightsToAffectCharacters=transparent,
        AllowLightsToAffectProps=transparent, EnableAudioSources=False, EnablePostProcessingVolumes=False,
        AutoDeactivatedCameraInEnvironment=True, SkyboxLightingIntensity=0.42 if transparent else 0.0,
        EnvironmentLightingColor=s4.color((0.21, 0.20, 0.26) if transparent else (0.0, 0.0, 0.0)),
        EnvironmentReflectionsIntensityOverride=True, EnvironmentReflectionsIntensity=0.50 if transparent else 0.0,
        **room_source,
    )
    lights = [asset(
        "DirectionalLightAsset", name, Color=s4.color(rgb), Intensity=power,
        AffectCharacters=True, AffectProps=True, AffectEnvironment=not transparent, ShadowEnabled=shadow,
        Transform=s4.trans((0, 0, 0), rotation),
    ) for name, rgb, power, rotation, shadow in STUDIO_LIGHTS]
    character = s4.make_showcase_character(cat, defaults, slug, vrm_filename, camera, definitions, mesh,
                                           bool(definitions) and mesh.casefold() == "face")
    graph = s4.build_showcase_graph(cat, slug, character, timeline.beats, timeline.expression_cues,
                                    definitions, arm_padding=arm_padding)
    scene.update(name=scene_name, selectedAssetId=camera["id"], selectedGraphId=graph["id"],
                 assets=[camera, environment, *lights, character], graphs=[graph],
                 assetHierarchy=None, graphHierarchy=None)
    return scene, timeline, scale

@contextmanager
def _spout_receiver():
    import glfw
    import SpoutGL

    if not glfw.init():
        raise RuntimeError("GLFW init failed")
    try:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        window = glfw.create_window(32, 32, "Center Stage Spout", None, None)
        if not window:
            raise RuntimeError("Unable to create the Spout OpenGL context")
        try:
            glfw.make_context_current(window)
            receiver = SpoutGL.SpoutReceiver()
            try:
                yield receiver, SpoutGL.enums.GL_RGBA
            finally:
                receiver.releaseReceiver()
        finally:
            glfw.destroy_window(window)
    finally:
        glfw.terminate()


def validate_spout_alpha(frame: np.ndarray, convention: str) -> None:
    alpha = frame[:, :, 3]
    if not np.any(alpha == 0) or not np.any(alpha >= 128):
        raise RuntimeError("Transparent Spout needs both clear background and visible foreground alpha")
    if convention == "premultiplied":
        partial = (alpha > 0) & (alpha < 250)
        if np.any(frame[partial, :3].max(axis=1).astype(np.int16) > alpha[partial].astype(np.int16) + 4):
            raise RuntimeError("Spout RGB exceeds associated alpha. Check the sender or set --spout-alpha straight.")
    elif convention != "straight":
        raise ValueError(f"Unknown Spout alpha convention {convention!r}")


def _encoder_command(ffmpeg: str, path: Path, *, rgba: bool, lossless: bool = False) -> list[str]:
    width, height = SIZE
    codec = ["-c:v", "utvideo", "-pix_fmt", "rgba"] if lossless else [
        "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ]
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pixel_format", "rgba" if rgba else "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", "pipe:0",
            "-an", *codec, str(path)]


def _wait_encoder(proc: subprocess.Popen) -> None:
    try:
        status = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    if status:
        raise RuntimeError(f"FFmpeg encoder exited with code {status}")


def _capture_frames(receiver, rgba_format, enc: subprocess.Popen, ws_url: str,
                    timeline: Choreography, spout_alpha: str | None) -> int:
    width, height = SIZE
    frame_bytes = width * height * 4
    current = bytearray(frame_bytes)
    view = np.frombuffer(current, dtype=np.uint8).reshape(height, width, 4)
    free, pending, errors = queue.Queue(), queue.Queue(), queue.Queue()
    for _ in range(8):
        free.put(bytearray(frame_bytes))
    cancel = threading.Event()
    written = 0

    def grab() -> bool:
        ok = receiver.receiveImage(current, rgba_format, False, 0)
        updated = receiver.isUpdated()
        if (not ok or updated or not receiver.isConnected()
                or (receiver.getSenderWidth(), receiver.getSenderHeight()) != SIZE):
            raise RuntimeError("Spout sender disconnected or changed size")
        return receiver.isFrameNew()

    def writer():
        nonlocal written
        try:
            while (frame := pending.get()) is not None:
                if enc.stdin.write(frame) != frame_bytes:
                    raise RuntimeError("Short write to the FFmpeg encoder")
                written += 1
                free.put(frame)
        except Exception as exc:
            errors.put(exc)

    def check_workers():
        try:
            error = errors.get_nowait()
        except queue.Empty:
            pass
        else:
            raise RuntimeError("Center-stage capture worker failed") from error
        if enc.poll() is not None:
            raise RuntimeError(f"FFmpeg encoder exited during capture with code {enc.returncode}")

    lead, expected = round(LEAD * FPS), round(timeline.duration * FPS)
    zero = time.perf_counter() + 0.6

    def dispatch():
        try:
            for at, action in timeline.events():
                if cancel.wait(max(0.0, zero + lead / FPS + at - time.perf_counter())):
                    return
                s4.ws_send(ws_url, f"factory.{action}")
                if action == "turntable":
                    s4.ws_send(ws_url, "factory.spin360")
        except Exception as exc:
            errors.put(exc)

    write_thread = threading.Thread(target=writer, name="center-stage-ffmpeg")
    cue_thread = threading.Thread(target=dispatch, name="center-stage-cues")
    write_thread.start()
    cue_thread.start()
    try:
        last_update = zero
        for index in range(lead + expected):
            target = zero + index / FPS
            time.sleep(max(0.0, target - time.perf_counter()))
            check_workers()
            now = time.perf_counter()
            if now - target > 0.10:
                raise RuntimeError(f"Capture missed the {FPS} fps deadline at frame {index - lead}")
            if grab():
                last_update = now
            if now - last_update > 1.0:
                raise RuntimeError("Spout stopped publishing new frames")
            if index < lead:
                continue
            if index == lead and spout_alpha is not None:
                validate_spout_alpha(view, spout_alpha)
            try:
                frame = free.get_nowait()
            except queue.Empty as exc:
                check_workers()
                raise RuntimeError("FFmpeg cannot keep up with the Spout stream") from exc
            # Spout can leave the receive buffer untouched between sender frames. Keep it
            # persistent and give the encoder its own buffer for each CFR tick.
            frame[:] = current
            pending.put(frame)
    finally:
        cancel.set()
        pending.put(None)
        write_thread.join(timeout=15.0)
        if write_thread.is_alive():
            enc.kill()  # Unblock a pending pipe write before touching stdin in this thread.
            write_thread.join()
            cue_thread.join()
            raise RuntimeError("FFmpeg writer did not drain within 15 seconds")
        cue_thread.join()
    check_workers()
    if written != expected:
        raise RuntimeError(f"Expected {expected} encoded frames, wrote {written}")
    return written


def record_single_spout(cat: dict, ffmpeg: str, path: Path, timeline: Choreography,
                        sender: str, player: subprocess.Popen, *, spout_alpha: str | None) -> int:
    """Record the centered sender at native resolution and return the frame count."""
    ws_url = cat["runtime"]["websocket"]
    with _spout_receiver() as (receiver, rgba_format):
        deadline = time.perf_counter() + 90.0
        while sender not in (senders := receiver.getSenderList()):
            if player.poll() is not None:
                raise RuntimeError(f"Warudo exited with code {player.returncode} before publishing Spout")
            if time.perf_counter() >= deadline:
                raise RuntimeError(f"Timed out waiting for {sender!r}. Live senders: {senders}")
            time.sleep(0.25)
        time.sleep(3.5)  # Let the avatar and its SpringBones settle before dispatching cues.
        receiver.setReceiverName(sender)
        receiver.receiveImage(None, rgba_format, False, 0)
        receiver.isUpdated()  # Acknowledge initial allocation before handing Spout a buffer.
        dims = (receiver.getSenderWidth(), receiver.getSenderHeight())
        if not receiver.isConnected() or dims != SIZE:
            raise RuntimeError(f"{sender} must publish {SIZE} RGBA, received {dims}")
        s4.ws_send(ws_url, "factory.safe_init")
        s4.ws_send(ws_url, "factory.reset")
        time.sleep(0.8)
        with subprocess.Popen(_encoder_command(ffmpeg, path, rgba=True, lossless=spout_alpha is not None),
                              stdin=subprocess.PIPE) as encoder:
            try:
                written = _capture_frames(receiver, rgba_format, encoder, ws_url, timeline, spout_alpha)
                encoder.stdin.close()
                _wait_encoder(encoder)
            except BaseException:
                if encoder.poll() is None:
                    encoder.kill()
                raise
    return written


def _feet(frame: np.ndarray) -> tuple[int, float]:
    alpha = frame[:, :, 3]
    rows = np.flatnonzero(np.any(alpha >= 128, axis=1))
    if not len(rows):
        raise RuntimeError("No visible character in Spout frame")
    bottom = int(rows[-1])
    _, columns = np.where(alpha[max(0, bottom - 79):bottom + 1] >= 128)
    return bottom, float(np.median(columns))


def composite_stage_frame(frame: np.ndarray, background: np.ndarray, ground: int,
                          shift: int, convention: str) -> np.ndarray:
    height, width = frame.shape[:2]
    if shift:
        cut = frame[height - shift:] if shift > 0 else frame[:-shift]
        if abs(shift) >= height or np.any(cut[:, :, 3] >= 32):
            raise RuntimeError("Ground alignment would clip the avatar. Adjust the camera scale or --foot-y.")
        translated = np.zeros_like(frame)
        if shift > 0:
            translated[shift:] = frame[:-shift]
        else:
            translated[:shift] = frame[-shift:]
        frame = translated
    live_foot, cx = _feet(frame)
    jump = max(0.0, ground - live_foot)
    alpha = frame[:, :, 3:4].astype(np.float32) / 255
    rgb = frame[:, :, :3].astype(np.float32)
    if convention == "straight":
        rgb *= alpha
    else:
        rgb[alpha[:, :, 0] == 0] = 0
    stage = background.copy()

    # Blur associated color and alpha together to keep the reflection's edges clean.
    reflection_height = min(170, height - ground, ground)
    if reflection_height > 4:
        source = slice(ground - reflection_height, ground)
        reflection = np.empty((reflection_height, width, 4), dtype=np.uint8)
        reflection[:, :, :3] = np.rint(rgb[source][::-1]).astype(np.uint8)
        reflection[:, :, 3] = frame[source, :, 3][::-1]
        mirror = np.asarray(Image.fromarray(reflection).filter(ImageFilter.GaussianBlur(3.5)), dtype=np.float32)
        ramp = np.linspace(0.20, 0.0, reflection_height, dtype=np.float32)[:, None, None]
        gain = ramp * max(0.25, 1.0 - jump / 220.0)
        stage[ground:ground + reflection_height] *= 1 - gain * mirror[:, :, 3:4] / 255
        stage[ground:ground + reflection_height] += gain * mirror[:, :, :3]

    radius_x, radius_y = 95.0 + 0.35 * jump, 17.0 + 0.07 * jump
    strength = 0.30 * math.exp(-jump / 140.0)
    x0, x1 = max(0, int(cx - 3 * radius_x)), min(width, int(cx + 3 * radius_x))
    y0, y1 = max(0, int(ground - 3 * radius_y)), min(height, int(ground + 3 * radius_y))
    x = (np.arange(x0, x1) - cx) / radius_x
    y = (np.arange(y0, y1) - (ground + 2.0)) / radius_y
    shadow = strength * np.exp(-1.45 * (y[:, None] ** 2 + x[None, :] ** 2))
    stage[y0:y1, x0:x1] *= (1 - shadow[:, :, None]).astype(np.float32)
    return np.rint(np.clip(stage * (1 - alpha) + rgb, 0, 255)).astype(np.uint8)


def compose_backdrop_mp4(source: Path, bg: Path, output: Path, ffmpeg: str,
                         expected: int, foot_y: int, convention: str) -> None:
    width, height = SIZE
    frame_bytes = width * height * 4
    if expected <= 0 or not 0 < foot_y < height:
        raise ValueError("Expected a positive frame count and a foot target within the image")
    with Image.open(bg) as image:
        background = np.asarray(image.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS), dtype=np.float32)
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
               "-i", str(source), "-map", "0:v:0", "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder, \
            subprocess.Popen(_encoder_command(ffmpeg, output, rgba=False), stdin=subprocess.PIPE) as encoder:
        def read_frame(index):
            data = decoder.stdout.read(frame_bytes)
            if len(data) != frame_bytes:
                raise RuntimeError(f"Backdrop stream truncated at frame {index} of {expected} (decoder status {decoder.poll()})")
            return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)

        try:
            samples = [read_frame(index) for index in range(min(10, expected))]
            validate_spout_alpha(samples[0], convention)
            foot = int(np.median([_feet(frame)[0] for frame in samples]))
            frames = chain(samples, (read_frame(index) for index in range(len(samples), expected)))
            for frame in frames:
                payload = composite_stage_frame(frame, background, foot_y, foot_y - foot, convention).tobytes()
                if encoder.stdin.write(payload) != len(payload):
                    raise RuntimeError("Short write to the backdrop encoder")
            if decoder.stdout.read(1):
                raise RuntimeError(f"Backdrop stream has more than the expected {expected} frames")
            status = decoder.wait(timeout=15)
            if status != 0:
                raise RuntimeError(f"FFmpeg decoder exited with code {status}")
            encoder.stdin.close()
            _wait_encoder(encoder)
        except BaseException:
            for proc in (encoder, decoder):
                if proc.poll() is None:
                    proc.kill()
            raise


def verify_mp4(ffmpeg: str, path: Path, frames: int) -> None:
    executable = Path(ffmpeg)
    ffprobe = str(executable.with_name("ffprobe" + executable.suffix))
    raw = subprocess.check_output([ffprobe, "-v", "error", "-select_streams", "v:0",
                                   "-show_entries", "stream=width,height,avg_frame_rate,nb_frames",
                                   "-of", "json", str(path)])
    stream, = json.loads(raw)["streams"]
    actual = (stream["width"], stream["height"], Fraction(stream["avg_frame_rate"]), int(stream["nb_frames"]))
    expected = (*SIZE, FPS, frames)
    if actual != expected:
        raise RuntimeError(f"MP4 dimensions, rate, or frame count mismatch: expected {expected}, got {actual}")


def build_contact_sheet(mp4: Path, output: Path, ffmpeg: str, timeline: Choreography) -> None:
    cols, width, height, bar = 4, 640, 360, 32
    rows = math.ceil(len(timeline.beats) / cols)
    sheet = Image.new("RGB", (width * cols, (height + bar) * rows), (20, 22, 32))
    draw = ImageDraw.Draw(sheet)
    for index, (at, _, label, clip, _, _) in enumerate(timeline.beats):
        next_at = timeline.beats[index + 1][0] if index + 1 < len(timeline.beats) else timeline.duration
        sample = at + 0.46 * (next_at - at)
        png = subprocess.check_output([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
                                       "-ss", f"{sample:.3f}", "-i", str(mp4), "-frames:v", "1",
                                       "-vf", f"scale={width}:{height}", "-c:v", "png", "-f", "image2pipe", "pipe:1"])
        y, x = divmod(index, cols)
        x, y = x * width, y * (height + bar)
        with Image.open(io.BytesIO(png)) as image:
            sheet.paste(image.convert("RGB"), (x, y))
        draw.text((x + 12, y + height + 8), f"{label} ({clip}, {sample:.1f}s)", fill=(238, 242, 255))
    sheet.save(output)


def require_idle_warudo() -> None:
    """Keep installation and capture isolated from an already running player."""
    result = subprocess.check_output(["tasklist", "/fi", "IMAGENAME eq Warudo.exe", "/fo", "csv", "/nh"],
                                     text=True, errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
    if any(row and row[0].casefold() == "warudo.exe" for row in csv.reader(io.StringIO(result))):
        raise RuntimeError("Close the running Warudo player before installing or recording a center-stage scene")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vrm", type=Path, required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--warudo", type=Path, default=s4.WARUDO, help="Warudo install directory or Warudo.exe")
    parser.add_argument("--env", choices=ENV_PRESETS, default="backdrop")
    parser.add_argument("--bg", type=Path, default=DEFAULT_BACKDROP)
    parser.add_argument("--foot-y", type=int, default=835)
    parser.add_argument("--suite", choices=("kawaii", "showcase"), default="kawaii")
    parser.add_argument("--arm-padding", type=float, default=0.055)
    parser.add_argument("--camera-z-scale", type=float, default=0.0, help="0 auto-fits the transformed VRM rest bounds")
    parser.add_argument("--spout-alpha", choices=("premultiplied", "straight"), default="premultiplied")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable (ffprobe alongside it or on PATH)")
    parser.add_argument("--out-mp4", type=Path)
    parser.add_argument("--out-sheet", type=Path, help="Defaults to <out-mp4 stem>-contact-sheet.png")
    parser.add_argument("--out-scene", type=Path, help="Write a local copy of the Warudo scene JSON")
    parser.add_argument("--scene-only", action="store_true", help="Generate the scene and print JSON if --out-scene is absent")
    parser.add_argument("--install", action="store_true", help="Opt into Warudo installation for --scene-only")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.slug) or args.slug.endswith("."):
        parser.error("--slug must be a safe filename stem")
    if not args.scene_only and not args.out_mp4:
        parser.error("recording requires --out-mp4")
    if not 0 < args.foot_y < SIZE[1]:
        parser.error(f"--foot-y must be inside the {SIZE[1]}-pixel frame")
    root = s4.warudo_root(args.warudo).resolve()
    vrm = args.vrm.resolve(strict=True)
    transparent = args.env == "backdrop"
    if not args.scene_only and transparent and not args.bg.is_file():
        raise FileNotFoundError(args.bg)
    output = args.out_mp4.resolve() if args.out_mp4 and not args.scene_only else None
    sheet = args.out_sheet.resolve() if output and args.out_sheet else (
        output.with_name(output.stem + "-contact-sheet.png") if output else None
    )
    local_scene = args.out_scene.resolve() if args.out_scene else None
    destinations = [path for path in (local_scene, output, sheet) if path is not None]
    if (len(set(destinations)) != len(destinations) or vrm in destinations or args.bg.resolve() in destinations
            or any(path.is_relative_to(root) for path in destinations)):
        parser.error("output files must have distinct paths outside Warudo and away from inputs")

    cat = s4.load_catalog()
    vrm_name = f"{args.slug}.vrm"
    scene, timeline, scale = build_center_stage_scene(
        cat, root, args.slug, vrm_name, read_glb(vrm), env=args.env, suite=args.suite,
        arm_padding=args.arm_padding, camera_z_scale=args.camera_z_scale,
    )
    scene_text = json.dumps(scene, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if local_scene:
        local_scene.parent.mkdir(parents=True, exist_ok=True)
        local_scene.write_text(scene_text, encoding="utf-8")
    if args.install or output:
        require_idle_warudo()
        installed = s4.install_warudo_scene(root, vrm, vrm_name, scene["name"], scene_text)
        print(f"Installed {installed}", file=sys.stderr)
    if args.scene_only:
        if local_scene:
            print(local_scene)
        else:
            sys.stdout.write(scene_text)
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.parent.mkdir(parents=True, exist_ok=True)
    sender = f"Warudo {scene['assets'][0]['name']}"
    print(f"Recording {args.suite} at {FPS} fps, camera Z scale {scale:.3f}", flush=True)
    with tempfile.TemporaryDirectory(prefix="center-stage-", dir=output.parent) as directory:
        temp = Path(directory)
        mp4 = temp / "center.mp4"
        source = temp / "center-rgba.mkv" if transparent else mp4
        player = s4.launch_warudo(root, SIZE)
        try:
            frames = record_single_spout(cat, args.ffmpeg, source, timeline, sender, player,
                                         spout_alpha=args.spout_alpha if transparent else None)
        finally:
            s4.close_owned_warudo(player)
        if transparent:
            compose_backdrop_mp4(source, args.bg, mp4, args.ffmpeg, frames, args.foot_y, args.spout_alpha)
        verify_mp4(args.ffmpeg, mp4, round(timeline.duration * FPS))
        # Build the review before publishing the video so a failed record leaves prior output intact.
        review = temp / ("review" + sheet.suffix)
        build_contact_sheet(mp4, review, args.ffmpeg, timeline)
        shutil.move(review, sheet)
        mp4.replace(output)
    print(f"Recorded {frames} frames to {output}")
    print(f"Contact sheet {sheet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
