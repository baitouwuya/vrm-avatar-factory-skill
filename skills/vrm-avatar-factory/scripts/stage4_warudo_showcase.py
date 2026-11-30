#!/usr/bin/env python3
"""Generic real-time Warudo VRM 1.0 physics & turnaround showcase recorder for VRM Avatar Factory.

Works on ANY VRM 1.0 character produced by the factory:
1. Installs `<slug>.vrm` into Warudo StreamingAssets/Characters/.
2. Generates a clean generic Warudo scene (`Factory-<slug>-Showcase.json`) using
   `UseVrm10Instances: True`, 3-point studio lighting, dual Spout cameras (`Medium`
   and `Full Body`), and a 28 s high-motion choreography graph (idle reveal, wave,
   360° turntable, left/right whips, dance bounce, victory pose) to visibly exercise
   ears, wings, skirt, and tail SpringBones.
3. Launches Warudo cleanly, records dual lossless Spout streams, shuts Warudo down
   with zero lingering processes, composites a 1920x1080 30 fps H.264 `yuv420p`
   studio showcase MP4 (zero HUD), and extracts a 16-frame contact sheet + 4-frame
   physics-motion strip for visual verification.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import copy
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
import uuid

import numpy as np
from PIL import Image, ImageDraw, ImageOps

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
CATALOG_PATH = PROJECT_ROOT / "config" / "warudo_builtin_catalog.json"
SAFE_POSE_SRC = TOOLS_DIR / "warudo" / "FactorySafePoseRuntime.cs"
SAFE_POSE_NODE_ID = "f7a19e22-84c3-4e20-91b8-62c5f91c4d01"
WARUDO = Path(r"C:\Programs\Steam\steamapps\common\Warudo")
DELIVERABLES_ROOT = Path(r"D:\Output\Deliverables\vrm-avatar-factory")

SIZE = (1920, 1080)
MAIN = (0, 0, 1080, 1080)
FULL = (1084, 0, 1920, 1080)
FPS = 30
LEAD = 1.5
DURATION = 28.0
TAIL = 1.0
KEY = (0.02, 0.79, 0.36)
IDLE = "agia_idle_generic_01"

STUDIO_INK = (44, 48, 66)
STUDIO_DIVIDER = (108, 114, 142)
STUDIO_LABEL_BG = (28, 30, 44)
STUDIO_PALE = (242, 236, 210)

# Physics-focused 28 s showcase beats (native Warudo built-in animations + synchronized expressions)
# Tuple: (time_s, action, label, clip, yaw_deg, expression_name)
BEATS = (
    (0.0, "reveal", "01 / REVEAL", "agia_idle_concern_01_right_hand_front", 15.0, "GentleSmile"),
    (3.0, "wave", "02 / WAVE", "ka_idle16_wavehands", 0.0, "Cheerful"),
    (7.0, "turntable", "03 / 360 TURNTABLE", "agia_idle_cute_01_hands_on_front", None, "GentleSmile"),
    (12.8, "turn_left", "04 / WHIP LEFT", "agia_layer_turn_left_01", 0.0, "PlayfulSurprised"),
    (15.5, "turn_right", "05 / WHIP RIGHT", "agia_layer_turn_right_01", 0.0, "PlayfulSurprised"),
    (18.0, "dance", "06 / DANCE PHYSICS", "short_dance_01", 0.0, "Cheerful"),
    (24.8, "pose", "07 / HERO POSE", "agia_idle_energetic_02_right_hand_piece", 16.0, "Wink"),
)

# Mid-dance expressive accent cues: (time_s, action, expression_name)
EXPRESSION_CUES = (
    (20.4, "expr_dance_wink", "Wink"),
    (21.6, "expr_dance_cheer", "Cheerful"),
)

# Default VRM 1.0 / VRoid Face expression library (overridden/extended by character_spec.json vrm_expressions.custom)
# Carefully tuned without Fcl_EYE_Spread or stacked MTH_Joy+MTH_Fun so both standard and Chibi VRoid faces stay cute and natural.
DEFAULT_EXPRESSIONS: dict[str, dict] = {
    "GentleSmile": {
        "disable_blink": False,
        "binds": {"Fcl_EYE_Fun": 0.18, "Fcl_BRW_Fun": 0.25, "Fcl_MTH_Fun": 0.38, "Fcl_MTH_Up": 0.22},
    },
    "Cheerful": {
        "disable_blink": False,
        "binds": {"Fcl_EYE_Fun": 0.26, "Fcl_BRW_Joy": 0.38, "Fcl_MTH_Joy": 0.48},
    },
    "CoolSmirk": {
        "disable_blink": False,
        "binds": {"Fcl_EYE_Natural": 0.22, "Fcl_BRW_Fun": 0.30, "Fcl_MTH_Up": 0.45, "Fcl_MTH_Fun": 0.32},
    },
    "PlayfulSurprised": {
        "disable_blink": False,
        "binds": {"Fcl_EYE_Surprised": 0.28, "Fcl_BRW_Surprised": 0.45, "Fcl_MTH_Surprised": 0.36, "Fcl_MTH_Small": 0.18},
    },
    "Wink": {
        "disable_blink": True,
        "binds": {"Fcl_EYE_Joy_L": 0.92, "Fcl_BRW_Joy": 0.38, "Fcl_MTH_Joy": 0.42},
    },
    "WinkLeft": {
        "disable_blink": True,
        "binds": {"Fcl_EYE_Joy_L": 0.92, "Fcl_BRW_Joy": 0.38, "Fcl_MTH_Fun": 0.42},
    },
    "WinkRight": {
        "disable_blink": True,
        "binds": {"Fcl_EYE_Joy_R": 0.92, "Fcl_BRW_Joy": 0.38, "Fcl_MTH_Fun": 0.42},
    },
}


def load_catalog(path: Path = CATALOG_PATH) -> dict:
    return read_json(path)


def warudo_root(path: Path) -> Path:
    return path.parent if path.is_file() or path.suffix.lower() == ".exe" else path


def streaming_assets(root: Path) -> Path:
    return root / "Warudo_Data" / "StreamingAssets"


def install_warudo_scene(
    root: Path, vrm_source: Path, vrm_filename: str, scene_name: str, scene_text: str,
) -> Path:
    """Install the avatar and the bundled runtime before publishing the scene for auto-load."""
    for name in (vrm_filename, scene_name):
        if not name or name in (".", "..") or any(c in name for c in '/\\:*?"<>|'):
            raise ValueError(f"Unsafe Warudo asset name: {name!r}")
    data = streaming_assets(root)
    characters, scenes = data / "Characters", data / "Scenes"
    for folder in (characters, scenes):
        if not folder.is_dir():
            raise NotADirectoryError(folder)
    if not SAFE_POSE_SRC.is_file():
        raise FileNotFoundError(SAFE_POSE_SRC)
    character = characters / vrm_filename
    if not character.is_file() or not character.samefile(vrm_source):
        shutil.copy2(vrm_source, character)
    playground = data / "Playground"
    playground.mkdir(exist_ok=True)
    shutil.copy2(SAFE_POSE_SRC, playground / SAFE_POSE_SRC.name)
    scene = scenes / f"{scene_name}.json"
    scene.write_text(scene_text, encoding="utf-8")
    os.utime(scene, None)
    return scene


def launch_warudo(root: Path, size: tuple[int, int] = (1920, 1080)) -> subprocess.Popen:
    """Start the player and return the process handle owned by this capture."""
    width, height = size
    return subprocess.Popen(
        [str(root / "Warudo.exe"), "-screen-fullscreen", "0",
         "-screen-width", str(width), "-screen-height", str(height)],
        cwd=str(root), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def wire(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def ident(ns: str, name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"vrm-avatar-factory/{ns}/{name}"))


def color(rgb: tuple[float, float, float]) -> dict:
    return {"r": rgb[0], "g": rgb[1], "b": rgb[2], "a": 1.0}


def trans(pos: tuple[float, float, float], rot: tuple[float, float, float]) -> dict:
    return {
        "Position": wire({"x": pos[0], "y": pos[1], "z": pos[2]}),
        "Rotation": wire({"x": rot[0], "y": rot[1], "z": rot[2]}),
        "Scale": wire({"x": 1, "y": 1, "z": 1}),
    }


def make_enum(types: dict, group: str, name: str) -> dict:
    return {"label": name, "value": types[group]["values"][name]}


def make_ports(types: dict, group: str, values: dict) -> dict:
    result = {}
    enum_types = {t["type"] for t in types.values() if "values" in t}
    struct_arr_types = {
        types[n]["type"]
        for n in ("ExpressionData", "ExpressionBlendShapeEntry", "ToggleGameObjectEntry", "OverlappingAnimationData")
        if n in types
    }
    for key, value in values.items():
        typ = types[group]["inputs"][key]
        names = {
            "System.String": "string",
            "System.Boolean": "bool",
            "System.Single": "float",
            "System.Int32": "int",
            "System.String[]": "string[]",
        }
        if typ in enum_types:
            kind = "Enum"
        elif typ.endswith("[]") and typ[:-2] in struct_arr_types:
            kind = "StructuredDataArray"
        elif typ.endswith("Asset"):
            kind = "Asset"
        elif typ.endswith("TransformData"):
            kind = "StructuredData"
        else:
            kind = "Value"
        result[key] = {
            "type": names.get(typ, typ),
            "typeKind": kind,
            "defaultValue": None,
            "value": wire(value),
            "properties": {"transient": False},
            "key": key,
        }
    return result


def build_warudo_expressions(
    types: dict,
    slug: str,
    expr_defs: dict[str, dict],
    target_mesh: str = "Face",
    transition_sec: float = 0.22,
) -> list[dict]:
    """Build native Warudo CharacterAsset.Expressions (ExpressionData[]) with smooth transitions."""
    items = []
    for ename, edef in expr_defs.items():
        binds = edef.get("binds") or {}
        if not binds:
            continue
        bs_entries = []
        for bs_name, val in binds.items():
            bs_entries.append(
                {
                    "header": f"{ename}:{bs_name}",
                    "collapsed": True,
                    "id": ident(slug, f"expr/{ename}/bs/{bs_name}"),
                    "version": 0,
                    "dataInputs": make_ports(
                        types,
                        "ExpressionBlendShapeEntry",
                        dict(
                            TargetSkinnedMesh=target_mesh,
                            BlendShape=str(bs_name),
                            TargetValue=float(val),
                            IsBinary=False,
                            EnterDuration=float(transition_sec),
                            ExitDuration=float(transition_sec),
                        ),
                    ),
                    "triggers": None,
                }
            )
        disable_blink = bool(edef.get("disable_blink", str(edef.get("override_blink", "none")).lower() == "block"))
        items.append(
            {
                "header": ename,
                "collapsed": True,
                "id": ident(slug, f"expr/{ename}"),
                "version": 0,
                "dataInputs": make_ports(
                    types,
                    "ExpressionData",
                    dict(
                        Name=str(ename),
                        Layer=0,
                        DisableEyeBlinkTracking=disable_blink,
                        IsBinary=False,
                        BlendShapes=bs_entries,
                    ),
                ),
                "triggers": None,
            }
        )
    return items


def make_scene_asset(types: dict, defaults: dict, slug: str, group: str, name: str, values: dict) -> dict:
    item = copy.deepcopy(defaults[types[group]["typeId"]])
    fields = {
        k: {**(item["dataInputs"] or {}).get(k, p), "value": p["value"]}
        for k, p in make_ports(types, group, values).items()
    }
    item.update(id=ident(slug, name), name=name, active=True, dataInputs=fields)
    return item


def make_showcase_character(
    cat: dict, defaults: dict, slug: str, vrm_filename: str, camera: dict,
    expr_defs: dict, target_mesh: str, look_at: bool,
) -> dict:
    types = cat["types"]
    return make_scene_asset(
        types, defaults, slug, "CharacterAsset", f"Avatar | {slug}",
        dict(
            Source=f"character://data/Characters/{vrm_filename}",
            DefaultIdleAnimation=cat["animations"][IDLE]["uri"],
            TrackingEnabled=False,
            UseVrm10Instances=True,
            OverlappingAnimations=[],
            SwayingEnabled=False,
            BreathingEnabled=False,
            LookAtEnabled=look_at,
            LookAtTarget={"id": camera["id"], "name": camera["name"]} if look_at else None,
            LookAtWeight=1.0 if look_at else 0.0,
            LookAtEyesWeight=0.55,
            LookAtHeadWeight=0.30,
            LookAtBodyWeight=0.04,
            LookAtClampEyesWeight=0.90,
            LookAtClampHeadWeight=0.60,
            LookAtClampBodyWeight=0.65,
            Expressions=build_warudo_expressions(types, slug, expr_defs, target_mesh=target_mesh),
        ),
    )


def load_scene_template(root: Path) -> tuple[dict, dict]:
    scene = read_json(streaming_assets(root) / "Scenes" / "DefaultScene.json")
    return scene, {asset["typeId"]: asset for asset in scene["assets"]}


def build_showcase_scene(
    cat: dict,
    warudo_root: Path,
    slug: str,
    scene_name: str,
    vrm_filename: str,
    *,
    arm_padding: float = 0.032,
    skirt_core_ratio: float = 0.55,
    spec_data: dict | None = None,
) -> dict:
    types = cat["types"]
    scene, defaults = load_scene_template(warudo_root)

    def asset(group: str, name: str, values: dict) -> dict:
        return make_scene_asset(types, defaults, slug, group, name, values)

    # Dual Spout cameras: Medium (left hero bust/upper-body/ears/wings — eye-flattering height so LookAt stays crisp & level!)
    # + Full Body (right full turnaround & skirt/legs)
    cam_specs = (
        ("Medium", (0.00, 1.32, 2.02, 1.16, 32)),
        ("Full Body", (0.02, 0.86, 3.45, 0.84, 36)),
    )
    cameras = []
    for name, (x, y, z, target, fov) in cam_specs:
        pitch = math.degrees(math.atan2(y - target, z))
        cameras.append(
            asset(
                "CameraAsset",
                name,
                dict(
                    Transform=trans((x, y, z), (pitch, 180, 0)),
                    ControlMode=make_enum(types, "CameraControlMode", "None"),
                    ControllerInputEnabled=False,
                    FieldOfView=fov,
                    RenderEnvironment=False,
                    RenderScreen=False,
                    RenderCharacters=True,
                    ForceClearBackground=True,
                    TransparentBackground=True,
                    UseChromaKey=False,
                    ChromaKeyColor=color(KEY),
                    SpoutOutput=True,
                    ACESTonemapping=True,
                    EnableBloom=False,
                    BloomIntensity=0.0,
                ),
            )
        )

    # Resolve expression library & Camera LookAt config (skip expressions cleanly for masked/no-face characters)
    spec_data = spec_data or {}
    hide_head = bool((spec_data.get("fit_overrides") or {}).get("hide_base_head", False))
    use_expressions = not hide_head
    expr_defs: dict[str, dict] = {}
    if use_expressions:
        spec_exprs = (spec_data.get("vrm_expressions") or {}).get("custom") or {}
        expr_defs = copy.deepcopy(spec_exprs) if spec_exprs else copy.deepcopy(DEFAULT_EXPRESSIONS)
    character = make_showcase_character(
        cat, defaults, slug, vrm_filename, cameras[0], expr_defs, "Face", use_expressions,
    )

    lights = [
        asset(
            "DirectionalLightAsset",
            name,
            dict(
                Color=color(rgb),
                Intensity=power,
                AffectCharacters=True,
                AffectProps=True,
                AffectEnvironment=False,
                ShadowEnabled=shadow,
                Transform=trans((0, 0, 0), rotation),
            ),
        )
        for name, rgb, power, rotation, shadow in (
            ("Key | Studio Main", (1.0, 0.97, 0.93), 0.72, (28, 142, 0), True),
            ("Fill | Soft Cool", (0.86, 0.92, 1.0), 0.24, (16, 226, 0), False),
            ("Rim | Crisp Edge", (1.0, 0.94, 0.88), 0.30, (20, -24, 0), False),
        )
    ]

    environment = asset(
        "EnvironmentAsset",
        "Studio | Factory",
        dict(
            EnableLights=True,
            AllowLightsToAffectCharacters=True,
            AllowLightsToAffectProps=True,
            EnableAudioSources=False,
            EnablePostProcessingVolumes=False,
            SkyboxLightingIntensity=0.45,
            EnvironmentLightingColor=color((0.22, 0.21, 0.24)),
            EnvironmentReflectionsIntensityOverride=True,
            EnvironmentReflectionsIntensity=0.55,
        ),
    )

    graph = build_showcase_graph(
        cat, slug, character, BEATS, EXPRESSION_CUES, expr_defs,
        arm_padding=arm_padding, skirt_core_ratio=skirt_core_ratio,
    )
    scene.update(
        name=scene_name,
        selectedAssetId=cameras[0]["id"],
        selectedGraphId=graph["id"],
        assets=[*cameras, environment, *lights, character],
        graphs=[graph],
        assetHierarchy=None,
        graphHierarchy=None,
    )
    return scene



def build_showcase_graph(
    cat: dict, slug: str, character: dict, beats: tuple, expression_cues: tuple, expr_defs: dict,
    *, arm_padding: float, skirt_core_ratio: float = 0.55,
) -> dict:
    """Use the same Warudo cue nodes for both recorders with explicitly supplied timelines."""
    types = copy.deepcopy(cat["types"])
    types["FactorySafePoseRuntime"] = {
        "typeId": SAFE_POSE_NODE_ID,
        "inputs": {
            "Character": types["CharacterAsset"]["type"],
            "ArmPadding": "System.Single",
            "SkirtCoreRatio": "System.Single",
        },
        "flowInputs": ["Enter"],
    }

    def anim_uri(clip: str) -> str:
        return cat["animations"][clip]["uri"]

    # Build WebSocket cue graph
    nodes, flows, data_conns = {}, [], []
    line = 0
    ch_ref = {"id": character["id"], "name": character["name"]}

    def node(action: str, idx: int, group: str, values: dict) -> str:
        s = types[group]
        nid = ident(slug, f"cue/{action}/{idx}")
        nodes[nid] = {
            "id": nid,
            "version": 0,
            "typeId": s["typeId"],
            "name": group,
            "x": 260 * idx,
            "y": 115 * line,
            "dataInputs": make_ports(types, group, values),
            "triggers": None,
            "dataOutputs": {},
            "flowInputs": {k: {"key": k, "properties": {}} for k in s.get("flowInputs", ())},
            "flowOutputs": {k: {"key": k, "properties": {}} for k in s.get("flowOutputs", ())},
        }
        return nid

    def chain(action: str, steps: list[tuple[str, dict]]):
        nonlocal line
        trig = prev = node(
            action,
            0,
            "OnWebSocketActionNode",
            dict(Action=action, DataType=make_enum(types, "WebSocketActionDataType", "None")),
        )
        for i, (group, values) in enumerate(steps, 1):
            cur = node(action, i, group, values)
            flows.append({"outputNode": prev, "inputNode": cur, "outputPort": "Exit", "inputPort": "Enter"})
            prev = cur
        line += 1
        return trig, prev

    def idle_step(clip: str) -> tuple[str, dict]:
        return ("PlayCharacterIdleAnimationNode", dict(Character=ch_ref, Animation=anim_uri(clip), TransitionTime=0.25))

    def turn_step(deg: float, sec: float) -> tuple[str, dict]:
        return ("SetAssetRotationNode", dict(Asset=ch_ref, Rotation={"x": 0, "y": deg, "z": 0}, TransitionTime=sec))

    def expr_switch_steps(target_expr: str | None) -> list[tuple[str, dict]]:
        if not expr_defs:
            return []
        steps_e: list[tuple[str, dict]] = []
        for ename in expr_defs:
            if ename != target_expr:
                steps_e.append(
                    (
                        "ToggleCharacterExpressionNode",
                        dict(
                            Character=ch_ref,
                            Expression=ename,
                            IsTransient=False,
                            Action=make_enum(types, "ToggleAction", "Disable"),
                        ),
                    )
                )
        if target_expr and target_expr in expr_defs:
            steps_e.append(
                (
                    "ToggleCharacterExpressionNode",
                    dict(
                        Character=ch_ref,
                        Expression=target_expr,
                        IsTransient=False,
                        Action=make_enum(types, "ToggleAction", "Enable"),
                    ),
                )
            )
        return steps_e

    chain(
        "factory.safe_init",
        [
            (
                "FactorySafePoseRuntime",
                dict(Character=ch_ref, ArmPadding=float(arm_padding), SkirtCoreRatio=float(skirt_core_ratio)),
            )
        ],
    )
    chain("factory.reset", [*expr_switch_steps(None), turn_step(0, 0), idle_step(IDLE)])
    for _, action, _, clip, yaw, expr_name in beats:
        steps: list[tuple[str, dict]] = []
        steps.extend(expr_switch_steps(expr_name))
        if yaw is not None:
            steps.append(turn_step(yaw, 0.45))
        if cat["animations"][clip]["group"] in ("idle", "kawaii"):
            steps.append(idle_step(clip))
        else:
            steps.extend(
                [
                    idle_step(IDLE),
                    (
                        "PlayOneShotCharacterAnimationNode",
                        dict(
                            Character=ch_ref,
                            Animation=anim_uri(clip),
                            Speed=1.0,
                            TransitionTime=0.28,
                            Weight=1.0,
                            Additive=False,
                            Masked=False,
                        ),
                    ),
                ]
            )
        chain(f"factory.{action}", steps)

    # Dedicated mid-dance expression accent cues (e.g. playful mid-dance Wink -> Cheerful)
    for _, expr_action, expr_name in expression_cues:
        ex_steps = expr_switch_steps(expr_name)
        if ex_steps:
            chain(f"factory.{expr_action}", ex_steps)

    # Smooth 360-degree turntable chain
    _, last = chain("factory.spin360", [turn_step(120, 1.8)])
    for i, angle in enumerate((240, 360), 2):
        grp, vals = turn_step(angle, 1.8)
        nxt = node("factory.spin360", i, grp, vals)
        flows.append({"outputNode": last, "inputNode": nxt, "outputPort": "OnTransitionEnd", "inputPort": "Enter"})
        last = nxt

    graph = {
        "id": ident(slug, "graph"),
        "enabled": True,
        "name": "Factory | Showcase Cues",
        "order": 0,
        "group": None,
        "panningX": 0,
        "panningY": 0,
        "scaling": 1,
        "nodes": nodes,
        "dataConnections": data_conns,
        "flowConnections": flows,
        "properties": None,
    }
    return graph

def open_scene_api(cat: dict, scene_name: str, timeout: float = 60.0) -> dict:
    cfg = cat["runtime"]["sceneApi"]
    transport = build_opener(ProxyHandler({})).open
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("WARUDO_API_TOKEN")
    if token:
        headers[cfg["tokenHeader"]] = token
    started = time.perf_counter()
    while True:
        try:
            req = Request(
                cfg["url"],
                data=wire({cfg["bodyKey"]: scene_name}).encode(),
                headers=headers,
                method=cfg["openMethod"],
            )
            with transport(req, timeout=15):
                break
        except (HTTPError, URLError):
            if time.perf_counter() - started >= timeout:
                raise
            time.sleep(0.5)
    started = time.perf_counter()
    while True:
        req = Request(cfg["url"], headers=headers, method=cfg["verifyMethod"])
        with transport(req, timeout=15) as resp:
            scene = json.load(resp)
        if scene.get("name") == scene_name and any(
            g.get("name") == "Factory | Showcase Cues" for g in (scene.get("graphs") or [])
        ):
            return scene
        if time.perf_counter() - started >= 35.0:
            raise RuntimeError(f"Warudo did not load {scene_name}: got {scene.get('name')}")
        time.sleep(0.5)


def wait_for_spout_senders(timeout: float = 60.0) -> list[str]:
    import glfw
    import SpoutGL

    if not glfw.init():
        raise RuntimeError("GLFW init failed")
    glfw.window_hint(glfw.VISIBLE, 0)
    win = glfw.create_window(32, 32, "Spout probe", None, None)
    glfw.make_context_current(win)
    rx = SpoutGL.SpoutReceiver()
    try:
        started = time.perf_counter()
        while True:
            senders = rx.getSenderList()
            if "Warudo Medium" in senders and "Warudo Full Body" in senders:
                return senders
            if time.perf_counter() - started >= timeout:
                raise RuntimeError(f"Timed out waiting for Warudo Spout senders; saw {senders}")
            time.sleep(0.5)
    finally:
        rx.releaseReceiver()
        glfw.destroy_window(win)
        glfw.terminate()


class SpoutPair:
    def __enter__(self):
        import glfw
        import SpoutGL

        self.glfw, self.gl = glfw, SpoutGL
        if not glfw.init():
            raise RuntimeError("GLFW init failed")
        glfw.window_hint(glfw.VISIBLE, 0)
        self.window = glfw.create_window(32, 32, "Warudo showcase receiver", None, None)
        glfw.make_context_current(self.window)
        self.receivers = []
        for title in ("Warudo Medium", "Warudo Full Body"):
            rx = SpoutGL.SpoutReceiver()
            if title not in rx.getSenderList():
                raise RuntimeError(f"Missing live Spout camera: {title}")
            rx.setReceiverName(title)
            rx.receiveImage(None, SpoutGL.enums.GL_RGBA, False, 0)
            rx.isUpdated()
            dims = (rx.getSenderWidth(), rx.getSenderHeight())
            if dims != SIZE:
                raise RuntimeError(f"{title} is {dims}; expected {SIZE}")
            self.receivers.append(rx)
        warm = [bytearray(SIZE[0] * SIZE[1] * 4) for _ in self.receivers]
        for _ in range(10):
            self.grab(warm)
            time.sleep(0.02)
        if any(max(memoryview(b)[::1021]) == 0 for b in warm):
            raise RuntimeError("Spout returned a black texture")
        return self

    def grab(self, buffers):
        clocks = []
        for r, buf in zip(self.receivers, buffers):
            if not r.receiveImage(buf, self.gl.enums.GL_RGBA, False, 0) or r.isUpdated():
                raise RuntimeError("Spout sender lost or resized")
            clocks.append(time.perf_counter())
        return clocks

    def __exit__(self, *_):
        for r in self.receivers:
            r.releaseReceiver()
        self.glfw.destroy_window(self.window)
        self.glfw.terminate()


def ws_send(ws_url: str, action: str) -> None:
    import websocket

    with closing(websocket.create_connection(ws_url, timeout=3, suppress_origin=True)) as conn:
        conn.send(wire({"action": action}))


def record_dual_spout(cat: dict, ffmpeg_exe: str, take_dir: Path) -> dict:
    ws_url = cat["runtime"]["websocket"]
    errors: list[BaseException] = []
    sinks: list[subprocess.Popen] = []
    workers: list[threading.Thread] = []
    queues: list[queue.Queue] = []
    sent: list[dict] = []
    free: queue.Queue = queue.Queue()
    for _ in range(10):
        free.put([bytearray(SIZE[0] * SIZE[1] * 4) for _ in range(2)])
    lock = threading.Lock()

    def drain(proc, pending, idx):
        try:
            while (packet := pending.get()) is not None:
                pair_buf, done = packet
                proc.stdin.write(pair_buf[idx])
                with lock:
                    done.append(idx)
                    if len(done) == 2:
                        free.put(pair_buf)
        except BaseException as exc:
            errors.append(exc)

    ws_send(ws_url, "factory.safe_init")
    ws_send(ws_url, "factory.reset")
    time.sleep(0.8)

    total_frames = round((LEAD + DURATION + TAIL) * FPS)
    with SpoutPair() as pair:
        for idx, key in enumerate(("medium", "full")):
            cmd = [
                ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1920x1080", "-r", str(FPS),
                "-i", "pipe:0", "-an",
                "-c:v", "utvideo", "-pix_fmt", "rgba",
                str(take_dir / f"{key}.mkv"),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=-1)
            q: queue.Queue = queue.Queue()
            th = threading.Thread(target=drain, args=(proc, q, idx), daemon=True)
            sinks.append(proc)
            queues.append(q)
            workers.append(th)
            th.start()

        try:
            zero = time.perf_counter() + 0.6

            def cues_worker():
                try:
                    t0 = zero + LEAD
                    timeline: list[tuple[float, str, str, str, str]] = [
                        (at, action, label_txt, clip, expr_name)
                        for at, action, label_txt, clip, _, expr_name in BEATS
                    ]
                    for at, expr_action, expr_name in EXPRESSION_CUES:
                        timeline.append((at, expr_action, f"EXPR / {expr_name}", "", expr_name))
                    timeline.sort(key=lambda item: item[0])
                    for at, action, label_txt, clip, expr_name in timeline:
                        target = t0 + at
                        while (rem := target - time.perf_counter()) > 0:
                            time.sleep(min(rem, 0.05))
                        ws_send(ws_url, f"factory.{action}")
                        if action == "turntable":
                            ws_send(ws_url, "factory.spin360")
                        sent.append({
                            "time": at,
                            "action": action,
                            "label": label_txt,
                            "clip": clip,
                            "expression": expr_name,
                            "sentAt": round(time.perf_counter() - t0, 4),
                        })
                except BaseException as exc:
                    errors.append(exc)

            dispatch = threading.Thread(target=cues_worker, daemon=True)
            dispatch.start()

            for i in range(total_frames):
                target = zero + i / FPS
                buf = free.get(timeout=4)
                rem = target - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)
                if errors or any(p.poll() is not None for p in sinks):
                    raise RuntimeError(f"Capture aborted: {errors}")
                pair.grab(buf)
                pkt = (buf, [])
                for q in queues:
                    q.put(pkt)
        finally:
            for q in queues:
                q.put(None)
            for th in workers:
                th.join(10)
            for proc in sinks:
                proc.stdin.close()
                if proc.wait(timeout=20) != 0:
                    errors.append(RuntimeError("FFmpeg raw capture encode failed"))
            dispatch.join(timeout=5)

    if errors:
        raise RuntimeError(f"Recording failed: {errors}")
    return {"duration": DURATION, "fps": FPS, "lead": LEAD, "cues": sent}


@lru_cache(maxsize=2)
def studio_stage() -> Image.Image:
    im = Image.new("RGB", SIZE, STUDIO_INK)
    d = ImageDraw.Draw(im)
    d.rectangle((MAIN[2], 0, FULL[0] - 1, SIZE[1] - 1), fill=STUDIO_DIVIDER)
    return im


@lru_cache(maxsize=8)
def studio_backdrop(size: tuple[int, int], kind: str) -> Image.Image:
    w, h = size
    y, x = np.ogrid[0:h, 0:w]
    dist2 = ((x / w - 0.50) ** 2 * 2.0) + ((y / h - 0.46) ** 2 * 1.7)
    glow = np.exp(-dist2 * 1.35)
    edge = np.array((58, 62, 82), dtype=np.float32)
    center = np.array((162, 166, 184), dtype=np.float32)
    rgb = edge + glow[:, :, None] * (center - edge)
    if kind == "full":
        floor_y = y / h - 0.90
        shadow = np.exp(-(((x / w - 0.50) ** 2 * 20.0) + (floor_y ** 2 * 220.0)))
        rgb *= 1.0 - 0.22 * shadow[:, :, None]
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))


def composite_alpha_over(fg_rgba: Image.Image, bg_rgb: Image.Image) -> Image.Image:
    """Composite true Unity RGBA alpha cleanly over the studio backdrop (zero chroma-key spill on any color)."""
    bg = bg_rgb.convert("RGBA")
    return Image.alpha_composite(bg, fg_rgba.convert("RGBA")).convert("RGB")


def compose_showcase(take_dir: Path, mp4_out: Path, ffmpeg_exe: str) -> None:
    mp4_out.parent.mkdir(parents=True, exist_ok=True)
    if mp4_out.exists():
        mp4_out.unlink()

    def open_reader(mkv_path: Path) -> subprocess.Popen:
        cmd = [
            ffmpeg_exe, "-hide_banner", "-loglevel", "error",
            "-ss", str(LEAD), "-i", str(mkv_path),
            "-t", str(DURATION), "-r", str(FPS),
            "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1",
        ]
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=SIZE[0] * SIZE[1] * 4 * 2)

    enc_cmd = [
        ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS),
        "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_out),
    ]

    frame_bytes = SIZE[0] * SIZE[1] * 4
    main_size = (MAIN[2] - MAIN[0], MAIN[3] - MAIN[1])
    full_size = (FULL[2] - FULL[0], FULL[3] - FULL[1])
    bg_hero = studio_backdrop(main_size, "hero")
    bg_full = studio_backdrop(full_size, "full")
    stage = studio_stage()

    total = round(DURATION * FPS)
    with ExitStack() as stack:
        p_med = stack.enter_context(open_reader(take_dir / "medium.mkv"))
        p_full = stack.enter_context(open_reader(take_dir / "full.mkv"))
        enc = stack.enter_context(subprocess.Popen(enc_cmd, stdin=subprocess.PIPE))
        try:
            for _ in range(total):
                raw_m = p_med.stdout.read(frame_bytes)
                raw_f = p_full.stdout.read(frame_bytes)
                if len(raw_m) != frame_bytes or len(raw_f) != frame_bytes:
                    break
                im_m = Image.frombytes("RGBA", SIZE, raw_m)
                im_f = Image.frombytes("RGBA", SIZE, raw_f)
                fit_m = ImageOps.fit(im_m, main_size, Image.Resampling.LANCZOS, centering=(0.50, 0.50))
                fit_f = ImageOps.fit(im_f, full_size, Image.Resampling.LANCZOS, centering=(0.50, 0.50))
                shot = stage.copy()
                shot.paste(composite_alpha_over(fit_m, bg_hero), MAIN[:2])
                shot.paste(composite_alpha_over(fit_f, bg_full), FULL[:2])
                enc.stdin.write(shot.tobytes())
        finally:
            enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError(f"FFmpeg MP4 compose failed: {enc.returncode}")


def extract_review_sheets(mp4_path: Path, review_dir: Path, ffmpeg_exe: str) -> dict:
    review_dir.mkdir(parents=True, exist_ok=True)
    times = (
        0.5, 2.2, 4.0, 5.8,
        7.8, 9.2, 10.6, 12.0,
        13.5, 16.2, 18.6, 19.6,
        20.6, 21.8, 23.2, 26.2,
    )
    ids = [round(t * FPS) for t in times]
    vf = "select=" + "+".join(f"eq(n\\,{i})" for i in ids)
    cmd = [
        ffmpeg_exe, "-v", "error", "-i", str(mp4_path), "-vf", vf,
        "-fps_mode", "passthrough", "-frames:v", str(len(times)),
        "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    frames = []
    board = Image.new("RGB", (4 * 400, 4 * 246), STUDIO_LABEL_BG)
    d = ImageDraw.Draw(board)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for idx, t in enumerate(times):
            raw = proc.stdout.read(SIZE[0] * SIZE[1] * 3)
            if len(raw) != SIZE[0] * SIZE[1] * 3:
                raise EOFError(f"Short frame at t={t}")
            im = Image.frombytes("RGB", SIZE, raw)
            frames.append((t, im))
            x = (idx % 4) * 400
            y = (idx // 4) * 246
            board.paste(im.resize((400, 225), Image.Resampling.LANCZOS), (x, y))
            d.text((x + 8, y + 228), f"t = {t:05.2f} s", fill=STUDIO_PALE)
        if proc.wait() != 0:
            raise RuntimeError("Contact sheet extraction failed")
    contact_path = review_dir / "showcase_contact_sheet.png"
    board.save(contact_path, compress_level=3)

    # Also build a tight 4-frame dance/physics swing strip (t=18.6, 19.6, 20.6, 21.8s)
    dance_frames = [im for t, im in frames if t in (18.6, 19.6, 20.6, 21.8)]
    strip = Image.new("RGB", (1600, 480), STUDIO_LABEL_BG)
    sd = ImageDraw.Draw(strip)
    for i, (t, im) in enumerate(zip((18.6, 19.6, 20.6, 21.8), dance_frames)):
        # Crop left hero pane to clearly inspect ear/wing/sleeve/skirt physics bounce
        tile = im.crop((60, 20, 1020, 1060)).resize((400, 433), Image.Resampling.LANCZOS)
        strip.paste(tile, (i * 400, 0))
        sd.text((i * 400 + 12, 444), f"Dance Physics t={t:05.2f}s", fill=STUDIO_PALE)
    strip_path = review_dir / "showcase_physics_strip.png"
    strip.save(strip_path, compress_level=3)
    return {"contact_sheet": str(contact_path), "physics_strip": str(strip_path)}


def close_owned_warudo(proc: subprocess.Popen | None) -> None:
    """Retire only the player handle returned by launch_warudo."""
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def close_warudo_cleanly(proc) -> None:
    # The original dual-camera CLI retains its legacy full desktop shutdown.
    close_owned_warudo(proc)
    subprocess.run(
        [
            "powershell", "-NoProfile", "-Command",
            "Get-Process -Name 'Warudo','Warudo Editor','warudo-client-electron' -ErrorAction SilentlyContinue | ForEach-Object { $_.CloseMainWindow() | Out-Null }; Start-Sleep -Milliseconds 1200; Get-Process -Name 'Warudo','Warudo Editor','warudo-client-electron' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--vrm", type=Path, default=None, help="Path to VRM 1.0 file (defaults to characters/<slug>/<slug>.vrm)")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--warudo", type=Path, default=WARUDO)
    args = ap.parse_args()
    args.warudo = warudo_root(args.warudo)

    slug = args.slug
    vrm_src = args.vrm or (PROJECT_ROOT / "characters" / slug / f"{slug}.vrm")
    if not vrm_src.is_file():
        raise FileNotFoundError(f"Missing VRM: {vrm_src}")

    cat = load_catalog()
    scene_name = f"Factory-{slug}-Showcase"
    vrm_filename = f"{slug}.vrm"

    # Auto-detect sleeve padding & expression library from character_spec.json
    spec_path = PROJECT_ROOT / "characters" / slug / "character_spec.json"
    spec_data = None
    arm_padding = 0.040
    if spec_path.is_file():
        spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
        outfit_m = next((m for m in spec_data.get("modules", []) if m.get("name") == "outfit_body"), {})
        if not bool((outfit_m.get("skin_strip") or {}).get("strip_forearm", True)):
            arm_padding = 0.055

    scene_obj = build_showcase_scene(cat, args.warudo, slug, scene_name, vrm_filename, arm_padding=arm_padding, spec_data=spec_data)
    scene_text = json.dumps(scene_obj, ensure_ascii=False, indent=2) + "\n"
    install_warudo_scene(args.warudo, vrm_src, vrm_filename, scene_name, scene_text)

    out_dir = PROJECT_ROOT / "characters" / slug / "showcase"
    take_dir = out_dir / "take_live"
    if take_dir.exists():
        shutil.rmtree(take_dir)
    take_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{scene_name}.json").write_text(scene_text, encoding="utf-8")

    # 2. Launch Warudo, open scene, wait for live Spout feeds, capture 28s physics choreography, close Warudo
    warudo_proc = None
    try:
        close_warudo_cleanly(None)
        print(f"[stage4] Launching Warudo for {scene_name}...", flush=True)
        warudo_proc = launch_warudo(args.warudo, SIZE)
        print("[stage4] Waiting for Warudo to auto-load scene & publish Spout senders...", flush=True)
        time.sleep(4.0)
        senders = wait_for_spout_senders(timeout=90.0)
        print(f"[stage4] Spout senders live: {senders}", flush=True)
        # Allow VRM 1.0 SpringBones & shaders to settle cleanly
        time.sleep(3.5)
        print("[stage4] Recording 28s dual-Spout physics showcase...", flush=True)
        cap_meta = record_dual_spout(cat, args.ffmpeg, take_dir)
    finally:
        print("[stage4] Closing Warudo cleanly...", flush=True)
        close_warudo_cleanly(warudo_proc)

    # 3. Compose 1920x1080 30fps studio MP4 and extract visual QA review sheets
    mp4_local = out_dir / f"{slug}-Physics-Showcase.mp4"
    print(f"[stage4] Compositing MP4 -> {mp4_local}...", flush=True)
    compose_showcase(take_dir, mp4_local, args.ffmpeg)
    sheets = extract_review_sheets(mp4_local, out_dir, args.ffmpeg)

    # 4. Copy MP4 & contact sheet to Deliverables
    deliv_dir = DELIVERABLES_ROOT / slug
    deliv_dir.mkdir(parents=True, exist_ok=True)
    deliv_mp4 = deliv_dir / mp4_local.name
    shutil.copy2(mp4_local, deliv_mp4)
    shutil.copy2(Path(sheets["contact_sheet"]), deliv_dir / "showcase_contact_sheet.png")
    shutil.copy2(Path(sheets["physics_strip"]), deliv_dir / "showcase_physics_strip.png")

    report = {
        "slug": slug,
        "scene": scene_name,
        "mp4_local": str(mp4_local),
        "mp4_deliverable": str(deliv_mp4),
        "mp4_bytes": deliv_mp4.stat().st_size,
        "duration_s": DURATION,
        "fps": FPS,
        "resolution": "1920x1080",
        "contact_sheet": sheets["contact_sheet"],
        "physics_strip": sheets["physics_strip"],
        "cues": cap_meta["cues"],
    }
    (out_dir / "showcase_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
