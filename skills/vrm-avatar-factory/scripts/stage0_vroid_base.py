"""Run native vroid-ctl Stage 0 and audit its exported VRM.

The Rust CLI owns model-token threading, transparent innerwear replacement,
PNG alpha verification, review capture, save/export, and declarative audit.

Usage:
  python tools/stage0_vroid_base.py --spec character_spec.json --workdir characters/c2-sky-bunny
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ensure_workdir,
    load_env,
    load_spec,
    run_command,
    slug_from_spec,
    stitch_contact_sheet,
    write_json,
)


BODY_ALPHA_SCRIPT = r'''
import io
import json
import struct
import sys
from pathlib import Path
from PIL import Image

path = Path(sys.argv[1])
payload = path.read_bytes()
position = 12
json_length, json_type = struct.unpack_from("<II", payload, position)
position += 8
if json_type != 0x4E4F534A:
    raise RuntimeError("GLB JSON chunk missing")
document = json.loads(payload[position:position + json_length].decode("utf-8"))
position += json_length
bin_length, bin_type = struct.unpack_from("<II", payload, position)
position += 8
if bin_type != 0x004E4942:
    raise RuntimeError("GLB BIN chunk missing")
binary = payload[position:position + bin_length]
views = document.get("bufferViews", [])
images = document.get("images", [])
textures = document.get("textures", [])
materials = document.get("materials", [])
reports = []
for material in materials:
    name = str(material.get("name") or "")
    lowered = name.lower()
    if "body" not in lowered or "skin" not in lowered:
        continue
    pbr = material.get("pbrMetallicRoughness", {})
    texture_index = pbr.get("baseColorTexture", {}).get("index")
    if texture_index is None:
        reports.append({"material": name, "passed": False, "reason": "no base color texture"})
        continue
    image_index = textures[texture_index].get("source")
    image = images[image_index]
    view = views[image["bufferView"]]
    start = int(view.get("byteOffset", 0))
    encoded = binary[start:start + int(view["byteLength"])]
    rgba = Image.open(io.BytesIO(encoded)).convert("RGBA")
    alpha = rgba.getchannel("A")
    alpha_min, alpha_max = alpha.getextrema()
    values = list(alpha.getdata())
    non_zero = sum(1 for value in values if value > 0)
    opaque = sum(1 for value in values if value == 255)
    alpha_mode = str(material.get("alphaMode") or "OPAQUE")
    passed = alpha_max == 255 and non_zero > 0 and alpha_mode in {"OPAQUE", "MASK", "BLEND"}
    reports.append({
        "material": name,
        "image_index": image_index,
        "alpha_mode": alpha_mode,
        "alpha_min": alpha_min,
        "alpha_max": alpha_max,
        "non_zero_alpha_ratio": non_zero / max(1, len(values)),
        "opaque_alpha_ratio": opaque / max(1, len(values)),
        "fully_opaque": alpha_min == 255 and alpha_max == 255,
        "passed": passed,
    })
result = {"passed": bool(reports) and all(item.get("passed") for item in reports), "materials": reports}
print(json.dumps(result, ensure_ascii=True))
if not result["passed"]:
    raise SystemExit(2)
'''


def native_spec(spec: dict[str, Any], workdir: Path) -> dict[str, Any]:
    slug = slug_from_spec(spec)
    vroid_dir = workdir / "vroid"
    vroid_dir.mkdir(parents=True, exist_ok=True)
    presets = [
        {"action": "clear_preset", "preset_id": preset}
        for preset in spec.get("clear_presets", [])
    ]
    presets.extend(
        {"action": "apply", "preset_id": preset}
        for preset in spec.get("apply_presets", [])
    )
    # Innerwear transparency is a post-spec native step. vroid-ctl exposes a
    # shared AdditionalClothingSkinAlphaMask under the same slot name; asking
    # the declarative workflow to replace the whole slot also clears the Body
    # alpha mask. The post-step resolves the actual transferable IDs first.
    params = spec.get("params", {})
    if isinstance(params, dict) and "changes" not in params:
        params = {"domain": "face", "changes": params}
    review = dict(spec.get("vroid_review", {}))
    review.setdefault("path", str(vroid_dir / "stage0_vroid_review.png"))
    review.setdefault("views", ["full_front", "full_three_quarter", "full_side", "full_back"])
    review.setdefault("tile_size", 768)
    review.setdefault("ortho", True)
    return {
        "source": {"create": spec["gender"], "force": True},
        "presets": presets,
        "allow_overdrive": bool(spec.get("allow_overdrive", False)),
        "params": params,
        "height_cm": spec["height_cm"],
        "tolerance_cm": spec.get("height_tolerance_cm", 0.08),
        "colors": spec.get("colors", {}),
        "save_vroid": {"path": str(vroid_dir / f"{slug}_base.vroid"), "overwrite": True},
        "review": review,
        "export_vrm": {
            "path": str(workdir / f"{slug}_base.vrm"),
            "version": 1,
            "hair_combination": False,
            "overwrite": True,
        },
    }


def resolve_innerwear_ids(vroid: Path, slots: list[str], expected_model: str | None, workdir: Path, log_dir: Path) -> dict[str, str]:
    args = [vroid, "--json", "--auto-launch", "textures", "--unlock"]
    if expected_model:
        args += ["--expected-model", expected_model]
    result = run_command(args, cwd=workdir, log_dir=log_dir, name="textures")
    payload = result.last_json()
    entries = payload.get("textures", []) if isinstance(payload, dict) else []
    resolved: dict[str, str] = {}
    for slot in slots:
        matches = [
            item for item in entries
            if item.get("slot") == slot and item.get("transferable_type") == slot and item.get("transferable_id")
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"expected exactly one actual editable {slot} texture layer, found {len(matches)}; "
                "do not target AdditionalClothingSkinAlphaMask"
            )
        resolved[slot] = str(matches[0]["transferable_id"])
    write_json(workdir / "stage0_innerwear_texture_ids.json", resolved)
    return resolved


def refresh_native_outputs(
    vroid: Path,
    spec: dict[str, Any],
    workdir: Path,
    log_dir: Path,
    expected_model: str | None,
    exported_vrm: Path,
) -> dict[str, Any]:
    slug = slug_from_spec(spec)
    slots = list(spec.get("innerwear_slots", ["InnerTop", "InnerBottom"]))
    resolved = resolve_innerwear_ids(vroid, slots, expected_model, workdir, log_dir)
    category_arg = ",".join(resolved[slot] for slot in slots)
    transparent_args = [
        vroid, "--json", "--auto-launch", "transparent-texture",
        "-c", category_arg, "--unlock", "--verify",
    ]
    if expected_model:
        transparent_args += ["--expected-model", expected_model]
    transparent = run_command(transparent_args, cwd=workdir, log_dir=log_dir, name="transparent_texture")

    vroid_path = workdir / "vroid" / f"{slug}_base.vroid"
    save_args = [vroid, "--json", "--auto-launch", "save", vroid_path]
    if expected_model:
        save_args += ["--expected-model", expected_model]
    save = run_command(save_args, cwd=workdir, log_dir=log_dir, name="refresh_save")

    review = dict(spec.get("vroid_review", {}))
    review_path = Path(review.get("path") or workdir / "stage0_vroid_review.png")
    review_args = [
        vroid, "--json", "--auto-launch", "review",
        "--out", review_path,
        "--views", ",".join(review.get("views", ["full_front", "full_three_quarter", "full_side", "full_back"])),
        "--tile-size", str(review.get("tile_size", 768)),
    ]
    if review.get("ortho", True):
        review_args.append("--ortho")
    if review.get("zoom") is not None:
        review_args += ["--zoom", str(review["zoom"])]
    if review.get("fov") is not None:
        review_args += ["--fov", str(review["fov"])]
    if expected_model:
        review_args += ["--expected-model", expected_model]
    refreshed_review = run_command(review_args, cwd=workdir, log_dir=log_dir, name="refresh_review")

    export_args = [
        vroid, "--json", "--auto-launch", "export-vrm", exported_vrm,
        "--vrm-version", "1",
    ]
    if expected_model:
        export_args += ["--expected-model", expected_model]
    refreshed_export = run_command(export_args, cwd=workdir, log_dir=log_dir, name="refresh_export")
    return {
        "slots": slots,
        "transferable_ids": resolved,
        "transparent_texture": transparent.last_json(),
        "save": save.last_json(),
        "review": refreshed_review.last_json(),
        "export": refreshed_export.last_json(),
    }


def inspect_body_material(env_python: Path, vrm_path: Path, workdir: Path, log_dir: Path) -> dict[str, Any]:
    result = run_command(
        [env_python, "-c", BODY_ALPHA_SCRIPT, vrm_path],
        cwd=workdir,
        log_dir=log_dir,
        name="body_alpha",
        check=False,
    )
    try:
        report = result.last_json()
    except ValueError as exc:
        raise RuntimeError(f"Body material alpha inspection returned no JSON: {result.stderr}") from exc
    if not result.ok or not report.get("passed"):
        raise RuntimeError(f"VRM Body material opacity check failed: {report}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--env", type=Path, default=None)
    parser.add_argument("--skip-blender-audit", action="store_true")
    parser.add_argument("--direct-transparent", action="store_true", help="accepted for compatibility; innerwear replacement is always resolved post-spec")
    parser.add_argument("--quit-after", action="store_true", help="cleanly quit only the connected VRoid PID")
    args = parser.parse_args()
    spec = load_spec(args.spec)
    workdir = ensure_workdir(args.workdir)
    env = load_env(args.env) if args.env else load_env()
    slug = slug_from_spec(spec)
    generated = native_spec(spec, workdir)
    native_spec_path = workdir / "vroid_spec.json"
    write_json(native_spec_path, generated)
    log_dir = workdir / "logs" / "stage0"
    vroid = env["vroid_ctl"]

    command = [vroid, "--json", "--auto-launch", "spec", "--file", native_spec_path]
    result = run_command(command, cwd=workdir, log_dir=log_dir, name="spec", check=False)
    try:
        spec_result = result.last_json()
    except ValueError:
        spec_result = {"raw_stdout": result.stdout}
    write_json(workdir / "stage0_spec_result.json", spec_result)
    if not result.ok:
        raise subprocess.CalledProcessError(result.returncode, command, result.stdout, result.stderr)

    exported_vrm = workdir / f"{slug}_base.vrm"
    expected_model = spec_result.get("model_token") if isinstance(spec_result, dict) else None

    # Optional declarative face sculpting parameters (applied in addition to body params)
    face_params = spec.get("face_params")
    if isinstance(face_params, dict) and face_params.get("changes"):
        face_params_path = workdir / "vroid_face_params.json"
        write_json(face_params_path, face_params["changes"])
        set_args = [
            vroid, "--json", "--auto-launch", "set",
            "--domain", str(face_params.get("domain", "face")),
            "--file", face_params_path,
        ]
        if bool(spec.get("allow_overdrive", False)):
            set_args.append("--overdrive")
        if expected_model:
            set_args += ["--expected-model", expected_model]
        run_command(set_args, cwd=workdir, log_dir=log_dir, name="face_params")

    post_colors = spec.get("post_colors")
    if isinstance(post_colors, dict) and post_colors:
        post_colors_path = workdir / "vroid_post_colors.json"
        write_json(post_colors_path, post_colors)
        col_args = [vroid, "--json", "--auto-launch", "set-color", "--file", post_colors_path]
        if expected_model:
            col_args += ["--expected-model", expected_model]
        run_command(col_args, cwd=workdir, log_dir=log_dir, name="post_colors")

    postprocess = refresh_native_outputs(vroid, spec, workdir, log_dir, expected_model, exported_vrm)
    write_json(workdir / "stage0_postprocess.json", postprocess)
    innerwear_ids = postprocess["transferable_ids"]
    audit_config = dict(spec.get("vroid_audit", {}))
    audit_categories = ",".join(innerwear_ids.values())
    audit_args = [
        vroid, "--json", "--auto-launch", "audit", "--vrm-path", exported_vrm,
        "--categories", audit_categories,
        "--assert-transparent", audit_categories,
        "--expected-height-cm", str(audit_config.get("expected_height_cm", spec["height_cm"])),
        "--height-tolerance-cm", str(audit_config.get("height_tolerance_cm", spec.get("height_tolerance_cm", 0.08))),
        "--assert-vrm-t-pose",
    ]
    skin_hex = audit_config.get("expected_skin_hex") or spec.get("skin_hex") or spec.get("colors", {}).get("colors/FaceSkin/MainColor")
    if skin_hex:
        audit_args += ["--expected-skin-hex", skin_hex, "--skin-channel-tolerance", str(audit_config.get("skin_channel_tolerance", spec.get("skin_channel_tolerance", 2)))]
    if expected_model:
        audit_args += ["--expected-model", expected_model]
    audit = run_command(audit_args, cwd=workdir, log_dir=log_dir, name="audit", check=False)
    try:
        audit_result = audit.last_json()
    except ValueError:
        audit_result = {"raw_stdout": audit.stdout}
    body_material = inspect_body_material(env["python"], exported_vrm, workdir, log_dir)
    audit_result["innerwear_assertions"] = {
        "slots": list(innerwear_ids),
        "transferable_ids": innerwear_ids,
        "native_categories": list(innerwear_ids.values()),
    }
    audit_result["body_material_opacity"] = body_material
    if not body_material.get("passed"):
        audit_result.setdefault("failures", []).append("VRM Body material has no visible opaque alpha pixels")
        audit_result["passed"] = False
    write_json(workdir / "stage0_native_audit.json", audit_result)
    if not audit.ok or not audit_result.get("passed", False):
        raise subprocess.CalledProcessError(audit.returncode, audit_args, audit.stdout, audit.stderr)

    if not args.skip_blender_audit:
        blender_script = Path(__file__).with_name("stage0_audit_base.py")
        views_outdir = workdir / "stage0_views"
        blender_args = [
            env["blender"], "--background", "--factory-startup", "--python-exit-code", "1", "--python", blender_script,
            "--", "--vrm", exported_vrm, "--outdir", workdir / "stage0_audit",
            "--views-outdir", views_outdir,
        ]
        run_command(blender_args, cwd=workdir, log_dir=log_dir, name="blender_audit", timeout=900)
        blender_report_path = workdir / "stage0_audit" / "stage0_base_audit.json"
        blender_report = json.loads(blender_report_path.read_text(encoding="utf-8"))
        if not blender_report.get("passed", False):
            raise RuntimeError(f"Stage 0 Blender audit failed: {blender_report}")
        tiles = [workdir / "stage0_audit" / f"stage0_base_{view}.png" for view in ("front", "three_quarter", "side", "back")]
        stitch_contact_sheet(tiles, workdir / "stage0_base_4view.png", labels=["Front", "3/4", "Side", "Back"], columns=2, tile_size=(1024, 1024))

    if args.quit_after:
        quit_args = [vroid, "--json", "quit", "--discard"]
        if expected_model:
            quit_args += ["--expected-model", expected_model]
        run_command(quit_args, cwd=workdir, log_dir=log_dir, name="quit", check=False, timeout=90)
    print(json.dumps({
        "ok": True,
        "slug": slug,
        "workdir": str(workdir),
        "base_vroid": str(workdir / "vroid" / f"{slug}_base.vroid"),
        "base_vrm": str(exported_vrm),
        "native_audit": str(workdir / "stage0_native_audit.json"),
        "blender_audit": None if args.skip_blender_audit else str(workdir / "stage0_audit" / "stage0_base_audit.json"),
        "stage0_views_dir": None if args.skip_blender_audit else str(workdir / "stage0_views"),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
