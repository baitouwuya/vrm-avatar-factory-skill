"""Resumable Tripo Stage 1 pixel-locked T-pose turnaround and P2/PBR module generation.

Proven 3-step workflow (zero multi-panel grids fed to 3D generators):
  (a) char_tpose_{front,left,back,right}.png (2048x2048 via chat_image_2.5_sunburst):
      Dresses Stage 0 base_body_{front,left,back,right}.png in the character's design sheet
      while locking pixel-for-pixel T-pose arms, shoulders, waist, knees, ankles, and feet.
  (b) headless_outfit_tpose_{front,left,back,right}.png:
      Local edit erasing ONLY head/hood/mask/ears and detachable back accessories (e.g. wings)
      while keeping the entire intact clothed T-pose mannequin body (bare arms, hands/fingers,
      bodice, sleeves, bracelets, skirt, bare thighs/tights, socks, boots).
      Feeds those 4 separate single-view PNGs to Tripo multiview-to-model (P2 + Smart UV + PBR).
  (c) Standalone accessories (hood_mask, wings, props):
      Generates ONE single centered orthographic PNG per module (NEVER a multi-view grid)
      and feeds it to Tripo image-to-model (P2 + Smart UV + PBR).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ensure_workdir,
    load_env,
    load_json,
    load_spec,
    run_command,
    slug_from_spec,
    stitch_contact_sheet,
    write_json,
)


VIEWS = ("front", "left", "back", "right")
FRAME_CLAUSE = (
    "Exact orthographic product view, uniform flat light gray background, soft studio figure shading, "
    "no drop shadow, no stand, no pedestal, no text. Keep ear tips, fingertips and soles inside frame."
)
AVATAR_ONLY_CLAUSE = (
    "Avatar-only focus: completely omit all handheld items, weapons, books, staffs, bags, "
    "floating pets/companions/mascots, and detached floating sparkles/VFX; keep both hands completely empty and open."
)
MAX_PROMPT_CHARS = 1800


def tripo_command(env: dict[str, Any], args: list[Any]) -> list[Any]:
    return [env["node"], env["tripo_cli"], "--json", "--yes", "--no-open", *args]


def output_from_result(result: dict[str, Any], directory: Path, suffixes: tuple[str, ...]) -> Path | None:
    for key in ("model_file", "file", "generated_image", "image_file"):
        value = result.get(key)
        if value and Path(value).is_file():
            return Path(value)
    output_dir = result.get("output_dir")
    if output_dir:
        root = Path(output_dir)
        for suffix in suffixes:
            candidates = sorted(root.rglob(f"*{suffix}"), key=lambda p: p.stat().st_mtime, reverse=True)
            if candidates:
                return candidates[0]
    for suffix in suffixes:
        candidates = sorted(directory.rglob(f"*{suffix}"), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            return candidates[0]
    return None


def run_step(
    env: dict[str, Any],
    directory: Path,
    name: str,
    args: list[Any],
    *,
    reuse: bool,
    dry_run: bool = False,
    suffixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if reuse and result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8-sig"))
        ok_status = result.get("status") in {"success", "succeeded", "completed"} or bool(
            result.get("task_id") or result.get("file_token") or result.get("token")
        )
        has_output = True
        if suffixes:
            out_file = output_from_result(result, directory, suffixes)
            has_output = bool(out_file and out_file.is_file())
        if ok_status and has_output:
            result["reused"] = True
            return result
    if dry_run:
        result = {"status": "dry_run", "args": [str(value) for value in args], "directory": str(directory)}
        write_json(result_path, result)
        return result
    command = tripo_command(env, args)
    completed = run_command(command, cwd=directory, log_dir=directory, name=name, timeout=3600)
    result = completed.last_json()
    write_json(result_path, result)
    if not completed.ok:
        raise subprocess.CalledProcessError(completed.returncode, command, completed.stdout, completed.stderr)
    return result


def turnaround_mode_of(module: dict[str, Any]) -> str:
    explicit = module.get("turnaround_mode")
    if explicit:
        return str(explicit)
    return "pixel_locked_tpose" if module.get("operation", "multiview-to-model") == "multiview-to-model" else "single_ortho"


def resolve_design_ref(spec: dict[str, Any], key: str) -> Path | None:
    views = spec.get("design_views") or {}
    val = views.get(key) or spec.get("design_sheet")
    if val:
        p = Path(val).resolve()
        if p.is_file():
            return p
    return None


def require_stage0_views(workdir: Path) -> dict[str, Path]:
    views_dir = workdir / "stage0_views"
    missing = [v for v in VIEWS if not (views_dir / f"base_body_{v}.png").is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing Stage 0 orthographic views in {views_dir}: {missing}. "
            "Run tools/stage0_audit_base.py (or stage0_vroid_base.py) first."
        )
    return {v: (views_dir / f"base_body_{v}.png").resolve() for v in VIEWS}


def check_prompt_limit(label: str, prompt: str) -> str:
    prompt = " ".join(prompt.split())
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"Prompt for '{label}' is {len(prompt)} chars (Tripo limit is {MAX_PROMPT_CHARS})")
    return prompt


def build_char_prompt(view: str, spec: dict[str, Any], module: dict[str, Any], note: str = "") -> str:
    design = str(module.get("design_description") or spec.get("design_description") or "").strip()
    back_details = str(module.get("back_details") or spec.get("back_details") or design).strip()
    hide_head = bool((spec.get("fit_overrides") or {}).get("hide_base_head", True))
    if view == "front":
        head_clause = (
            "Hood encloses head; ears rise into empty space above it. "
            if hide_head
            else "Anime hair frames the real anime face cleanly; keep any hood resting down behind the neck if worn down in image[2]. "
        )
        prompt = (
            "Dress image[1] in the exact collectible figure costume of image[2] (full design sheet in image[3]), "
            "true FRONT T-pose. Copy the outfit, colors, and materials, NOT the pose. "
            "Lock image[1] central axis, scale, head center, shoulders, waist, knees, ankles, feet spacing, "
            "arm lengths and fingertip coordinates. Arms held perfectly horizontal "
            "at the same height with flat open palms down; straight forward legs at original spacing with distinct footwear. "
            f"{head_clause}{AVATAR_ONLY_CLAUSE} "
            f"{design} {FRAME_CLAUSE}"
        )
    elif view in ("left", "right"):
        side_head = (
            "Follow image[1]'s sleek compact skull depth closely (NEVER bloat the back of the head into a huge rear sphere). "
            if not hide_head
            else ""
        )
        prompt = (
            f"Dress image[1]'s locked {view.upper()} 90-degree T-pose side registration in the exact same costume as "
            "front master image[2]; image[3] is the full design sheet reference. "
            f"Exact {view.upper()} 90-degree side view, face toward the {view} canvas edge. "
            "Near arm points straight toward camera (foreshortened into a small palm-down hand-on-arm profile at the sleeve, "
            "never hanging down); far arm is occluded. Lock image[1] landmarks and canvas registration; match section heights "
            f"to image[2]. {side_head}{AVATAR_ONLY_CLAUSE} Never mirror asymmetric ornaments. "
            f"{design} {FRAME_CLAUSE}"
        )
    else:  # back (uses clothed char_tpose_{front,left,right} + design_back to avoid bare-back safety filter)
        back_no_face = (
            "Do NOT turn the head or show the face mask, front collar bow, or front waist bow. "
            if hide_head
            else "Do NOT turn the head or show the face or front chest details. "
        )
        prompt = (
            "Create one exact 180-degree BACK orthographic view of the same fully dressed T-pose collectible figure "
            "in image[1]. Image[2] is her left profile, image[3] is her right profile, and image[4] is the authoritative "
            "rear costume design reference. Preserve image[1]'s exact front master pixel registration: centerline, scale, "
            "horizontal shoulder and open palms-down arm height, arm span, finger positions, waist, hem, "
            "thigh/knee spacing, and separated footwear heels. "
            f"{back_no_face}{AVATAR_ONLY_CLAUSE} "
            f"{back_details} {FRAME_CLAUSE}"
        )
    if note:
        prompt = f"{prompt} Revision: {note}"
    return check_prompt_limit(f"char_tpose_{view}", prompt)


def build_headless_prompt(view: str, spec: dict[str, Any], module: dict[str, Any], note: str = "") -> str:
    remove_desc = str(
        module.get("headless_remove_description")
        or "the anime head, face, and hair above the collar neckline"
    ).strip()
    keep_desc = str(
        module.get("headless_keep_description")
        or "the entire intact clothed T-pose clothing display mannequin from image[1] including sleeves, top/hoodie, "
           "shorts/skirt, open palms-down hands in horizontal T-pose, legs, socks, and footwear"
    ).strip()
    rear_keep = str(module.get("headless_rear_keep") or "").strip()

    if view == "front":
        prompt = (
            "Fashion retail headless clothing mannequin edit of image[1] with exact pixel-for-pixel registration. "
            f"Remove ONLY {remove_desc} so the outfit is displayed on a clean headless store mannequin form "
            "with a smooth sealed flat mannequin collar cap just above the neckline. Fill the removed upper area with "
            "the exact same uniform flat light gray background; do NOT crop, recenter, rescale, or shift the figure. "
            f"Keep the ENTIRE intact clothed T-pose mannequin body untouched: {keep_desc}. "
            f"Keep both arms, hands, and legs completely intact. No head, no face, no hair. {FRAME_CLAUSE}"
        )
    else:
        if view in ("left", "right"):
            proj = (
                f"Exact {view.upper()} 90-degree side view, front toward the {view} edge; near arm points straight toward "
                "camera in foreshortened profile, never hanging down. "
            )
            tail_clause = f"Keep {rear_keep} visible in profile if present in image[1]. " if rear_keep else ""
        else:
            proj = "Exact 180-degree back view: no front graphics or face; both arms horizontal; separated heels. "
            tail_clause = f"Keep {rear_keep} intact and clearly visible on the back. " if rear_keep else ""
        prompt = (
            "Create ONE exact orthographic view matching image[1]'s authoritative headless retail mannequin subject, "
            "outfit, hood/collar structure, materials, lighting, and uniform flat light gray background, while locking "
            "exact 1:1 pixel-for-pixel figure scale, top/neckline/shoulder/hem/sole Y-coordinates, and pose geometry to image[2]. "
            f"Remove ONLY {remove_desc} from image[2]; leave the exact same smooth sealed flat mannequin collar cap as image[1]. "
            "Do NOT crop, zoom, recenter, rescale, or shift relative to image[2]. "
            f"Keep the ENTIRE intact clothed T-pose mannequin body consistent with image[1] and image[2]: {keep_desc}. "
            f"{tail_clause}{proj}Keep both arms, hands, and legs completely intact. No head, no face, no hair. {FRAME_CLAUSE}"
        )
    if note:
        prompt = f"{prompt} Revision: {note}"
    return check_prompt_limit(f"headless_outfit_tpose_{view}", prompt)


def build_headless_side_prompt(view: str, spec: dict[str, Any], module: dict[str, Any], note: str = "") -> str:
    """Synthesize a headless SIDE view from the already-clean headless FRONT image.

    Local 'remove the head' edits on hooded characters keep a hood/collar cowl fused with the
    foreshortened near hand. Re-projecting the clean headless front keeps the neckline clean.
    """
    side = "LEFT" if view == "left" else "RIGHT"
    prompt = (
        "Use image[1] (headless retail clothing mannequin FRONT view of this finished outfit) as the authoritative subject, "
        "garment, hood/collar structure, color, and uniform flat light-gray background master. "
        f"Create ONE exact 90-degree {side} SIDE view of that same headless store display mannequin, strictly locking the exact "
        "figure height, canvas framing, neckline/shoulder/hem/sole Y-coordinates, and silhouette scale to image[2] "
        "(do NOT zoom in or enlarge relative to image[2]!). Identical outfit, draped hood/collar, colors and materials as image[1], "
        f"identical smooth sealed flat mannequin collar cap above the neckline, body front toward the {side.lower()} canvas edge. "
        "image[3] is the design reference. Show NO head, NO face, and NO hair anywhere. "
        "The near arm points straight toward the camera as a short foreshortened palm-down hand at shoulder height; "
        "the far arm is hidden behind the body. "
        "Exact orthographic product view, uniform flat light gray background, soft studio figure shading, no drop "
        "shadow, no stand, no pedestal, no text. Keep fingertips and soles inside frame."
    )
    if note:
        prompt = f"{prompt} Revision: {note}"
    return check_prompt_limit(f"headless_outfit_tpose_{view}", prompt)


def prepare_upload_refs(step_dir: Path, inputs: list[Path], max_side: int = 1280, max_bytes: int = 600_000) -> list[Path]:
    """Compress oversized reference PNGs into high-quality JPEGs for Tripo /v3/files upload reliability."""
    from PIL import Image

    staged: list[Path] = []
    ref_dir = step_dir / "_upload_refs"
    for idx, src in enumerate(inputs):
        if src.stat().st_size <= max_bytes:
            staged.append(src)
            continue
        ref_dir.mkdir(parents=True, exist_ok=True)
        dst = ref_dir / f"ref_{idx}_{src.stem}.jpg"
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            if max(rgb.size) > max_side:
                rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            rgb.save(dst, format="JPEG", quality=92, optimize=True)
        staged.append(dst)
    return staged


def generate_image_step(
    env: dict[str, Any],
    step_dir: Path,
    target_png: Path,
    inputs: list[Path],
    prompt: str,
    job_name: str,
    module: dict[str, Any],
    *,
    reuse: bool,
    dry_run: bool,
) -> dict[str, Any]:
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing image-to-image inputs for {job_name}: {missing}")
    upload_inputs = inputs if dry_run else prepare_upload_refs(step_dir, inputs)
    result = run_step(
        env,
        step_dir,
        job_name,
        [
            "generate",
            "image-to-image",
            *upload_inputs,
            "--model",
            module.get("turnaround_model", "chat_image_2.5_sunburst"),
            "-p",
            f"size={module.get('turnaround_size', '2048x2048')}",
            "-p",
            f"quality={module.get('turnaround_quality', 'high')}",
            "--name",
            job_name,
            "--prompt",
            prompt,
        ],
        reuse=reuse,
        dry_run=dry_run,
        suffixes=(".png", ".jpg", ".jpeg"),
    )
    if not dry_run:
        image = output_from_result(result, step_dir, (".png", ".jpg", ".jpeg"))
        if not image or not image.is_file():
            raise RuntimeError(f"Tripo image-to-image produced no image in {step_dir}: {result}")
        target_png.parent.mkdir(parents=True, exist_ok=True)
        if image.resolve() != target_png.resolve():
            shutil.copy2(image, target_png)
    return result


def run_pixel_locked_turnaround(
    args: argparse.Namespace,
    spec: dict[str, Any],
    module: dict[str, Any],
    env: dict[str, Any],
    workdir: Path,
) -> dict[str, Any]:
    slug = slug_from_spec(spec)
    base_views = require_stage0_views(workdir)
    design_front = resolve_design_ref(spec, "front")
    design_back = resolve_design_ref(spec, "back")
    design_sheet = Path(spec["design_sheet"]).resolve() if spec.get("design_sheet") else design_front
    if not design_front or not design_sheet or not design_sheet.is_file():
        raise FileNotFoundError("character_spec.json must provide valid design_sheet / design_views.front paths")
    design_back = design_back or design_sheet

    tpose_dir = workdir / "stage1" / "tpose"
    tpose_dir.mkdir(parents=True, exist_ok=True)
    mod_turn_dir = workdir / "stage1" / module["name"] / "turnaround"
    mod_turn_dir.mkdir(parents=True, exist_ok=True)

    selected_views = tuple(args.views) if args.views else VIEWS
    step_filter = args.step  # "all" | "char" | "headless"
    take_suffix = f"-{args.take}" if args.take else ""
    summary: dict[str, Any] = {"mode": "pixel_locked_tpose", "char": {}, "headless": {}}

    # Step 1A: Clothed T-pose character (front first, then left/back/right in parallel)
    if step_filter in ("all", "char"):
        if "front" in selected_views:
            char_front_png = tpose_dir / "char_tpose_front.png"
            inputs = [base_views["front"], design_front, design_sheet]
            prompt = build_char_prompt("front", spec, module, note=args.note)
            summary["char"]["front"] = generate_image_step(
                env,
                tpose_dir / f"char_tpose_front{take_suffix}",
                char_front_png,
                inputs,
                prompt,
                f"{slug}-char-tpose-front{take_suffix}",
                module,
                reuse=args.reuse_existing,
                dry_run=args.dry_run,
            )

        char_front_png = tpose_dir / "char_tpose_front.png"
        side_views = [v for v in ("left", "right") if v in selected_views]
        if side_views and not args.dry_run and not char_front_png.is_file():
            raise FileNotFoundError(f"char_tpose_front.png must exist before generating {side_views}: {char_front_png}")

        def _do_char_side(v: str) -> tuple[str, dict[str, Any]]:
            inputs = [base_views[v], char_front_png, design_sheet]
            prompt = build_char_prompt(v, spec, module, note=args.note)
            res = generate_image_step(
                env,
                tpose_dir / f"char_tpose_{v}{take_suffix}",
                tpose_dir / f"char_tpose_{v}.png",
                inputs,
                prompt,
                f"{slug}-char-tpose-{v}{take_suffix}",
                module,
                reuse=args.reuse_existing,
                dry_run=args.dry_run,
            )
            return v, res

        if side_views:
            with ThreadPoolExecutor(max_workers=len(side_views)) as pool:
                for v, res in pool.map(_do_char_side, side_views):
                    summary["char"][v] = res

        if "back" in selected_views:
            # Always feed clothed front/left/right + design_back (never nude base_body_back which triggers Tripo policy 2008)
            char_left_png = tpose_dir / "char_tpose_left.png"
            char_right_png = tpose_dir / "char_tpose_right.png"
            back_inputs = [char_front_png, char_left_png, char_right_png, design_back]
            if not args.dry_run:
                missing_b = [str(p) for p in back_inputs if not p.is_file()]
                if missing_b:
                    raise FileNotFoundError(f"Missing inputs before char_tpose_back: {missing_b}")
            prompt = build_char_prompt("back", spec, module, note=args.note)
            summary["char"]["back"] = generate_image_step(
                env,
                tpose_dir / f"char_tpose_back{take_suffix}",
                tpose_dir / "char_tpose_back.png",
                back_inputs,
                prompt,
                f"{slug}-char-tpose-back{take_suffix}",
                module,
                reuse=args.reuse_existing,
                dry_run=args.dry_run,
            )

        char_tiles = [tpose_dir / f"char_tpose_{v}.png" for v in VIEWS if (tpose_dir / f"char_tpose_{v}.png").is_file()]
        if len(char_tiles) == 4 and not args.dry_run:
            stitch_contact_sheet(
                char_tiles,
                tpose_dir / "char_tpose_4view.png",
                labels=["Char Front", "Char Left", "Char Back", "Char Right"],
                columns=4,
                tile_size=(768, 768),
            )

    # Step 1B: Headless clothed T-pose mannequin body (front first, then left/back/right in parallel)
    if step_filter in ("all", "headless"):
        if "front" in selected_views:
            char_front_png = tpose_dir / "char_tpose_front.png"
            if not args.dry_run and not char_front_png.is_file():
                raise FileNotFoundError(f"Missing {char_front_png} before headless front edit")
            prompt = build_headless_prompt("front", spec, module, note=args.note)
            summary["headless"]["front"] = generate_image_step(
                env,
                tpose_dir / f"headless_outfit_tpose_front{take_suffix}",
                tpose_dir / "headless_outfit_tpose_front.png",
                [char_front_png],
                prompt,
                f"{slug}-headless-tpose-front{take_suffix}",
                module,
                reuse=args.reuse_existing,
                dry_run=args.dry_run,
            )

        headless_front_png = tpose_dir / "headless_outfit_tpose_front.png"
        other_views = [v for v in ("left", "back", "right") if v in selected_views]
        if other_views and not args.dry_run and not headless_front_png.is_file():
            raise FileNotFoundError(f"Missing {headless_front_png} before headless {other_views}")

        side_from_front = bool(module.get("headless_side_from_front", False))

        def _do_headless_view(v: str) -> tuple[str, dict[str, Any]]:
            char_v = tpose_dir / f"char_tpose_{v}.png"
            if side_from_front and v in ("left", "right"):
                design_sheet = Path(spec["design_sheet"]).resolve() if spec.get("design_sheet") else None
                inputs = [headless_front_png, char_v]
                if design_sheet and design_sheet.is_file():
                    inputs.append(design_sheet)
                prompt = build_headless_side_prompt(v, spec, module, note=args.note)
            else:
                # Master headless front as image[1] for consistent garment/hood/collar/bg;
                # clothed view as image[2] for exact 1:1 pose & pixel-scale registration!
                inputs = [headless_front_png, char_v]
                prompt = build_headless_prompt(v, spec, module, note=args.note)
            res = generate_image_step(
                env,
                tpose_dir / f"headless_outfit_tpose_{v}{take_suffix}",
                tpose_dir / f"headless_outfit_tpose_{v}.png",
                inputs,
                prompt,
                f"{slug}-headless-tpose-{v}{take_suffix}",
                module,
                reuse=args.reuse_existing,
                dry_run=args.dry_run,
            )
            return v, res

        if other_views:
            with ThreadPoolExecutor(max_workers=min(2, len(other_views))) as pool:
                for v, res in pool.map(_do_headless_view, other_views):
                    summary["headless"][v] = res

        headless_tiles = [
            tpose_dir / f"headless_outfit_tpose_{v}.png"
            for v in VIEWS
            if (tpose_dir / f"headless_outfit_tpose_{v}.png").is_file()
        ]
        if len(headless_tiles) == 4 and not args.dry_run:
            # Mirror individual headless single-view PNGs into module turnaround dir (never cropped from a grid)
            for v in VIEWS:
                shutil.copy2(tpose_dir / f"headless_outfit_tpose_{v}.png", mod_turn_dir / f"headless_outfit_tpose_{v}.png")
            board = stitch_contact_sheet(
                headless_tiles,
                tpose_dir / "headless_outfit_tpose_4view.png",
                labels=["Headless Front", "Headless Left", "Headless Back", "Headless Right"],
                columns=4,
                tile_size=(768, 768),
            )
            shutil.copy2(board, mod_turn_dir / "turnaround.png")

    write_json(mod_turn_dir / "manifest.json", summary)
    return summary


def resolve_single_ortho_inputs(spec: dict[str, Any], module: dict[str, Any], workdir: Path) -> list[Path]:
    explicit = module.get("turnaround_inputs") or module.get("inputs")
    if explicit:
        return [Path(p).resolve() for p in explicit if Path(p).is_file()]
    tpose_dir = workdir / "stage1" / "tpose"
    source = str(module.get("turnaround_ref_source") or "").lower()
    design_front = resolve_design_ref(spec, "front")
    design_back = resolve_design_ref(spec, "back")
    design_sheet = Path(spec["design_sheet"]).resolve() if spec.get("design_sheet") else None
    refs: list[Path] = []
    if source == "char_tpose_back":
        if design_back:
            refs.append(design_back)
        char_back = tpose_dir / "char_tpose_back.png"
        if char_back.is_file():
            refs.append(char_back)
        elif design_sheet and design_sheet not in refs:
            refs.append(design_sheet)
    elif source == "char_tpose_front":
        char_front = tpose_dir / "char_tpose_front.png"
        if char_front.is_file():
            refs.append(char_front)
        if design_front:
            refs.append(design_front)
        elif design_sheet and design_sheet not in refs:
            refs.append(design_sheet)
    elif source == "design_back":
        if design_back:
            refs.append(design_back)
        if design_sheet and design_sheet not in refs:
            refs.append(design_sheet)
    else:
        if design_front:
            refs.append(design_front)
        if design_sheet and design_sheet not in refs:
            refs.append(design_sheet)
    return refs


def run_single_ortho_turnaround(
    args: argparse.Namespace,
    spec: dict[str, Any],
    module: dict[str, Any],
    env: dict[str, Any],
    workdir: Path,
) -> dict[str, Any]:
    name = module["name"]
    slug = slug_from_spec(spec)
    turn_dir = workdir / "stage1" / name / "turnaround"
    turn_dir.mkdir(parents=True, exist_ok=True)
    take_suffix = f"-{args.take}" if args.take else ""
    step_dir = turn_dir / f"ortho{take_suffix}" if take_suffix else turn_dir

    refs = resolve_single_ortho_inputs(spec, module, workdir)
    if not refs:
        raise FileNotFoundError(f"no single-ortho turnaround inputs found for module '{name}'")
    prompt = str(
        module.get("turnaround_prompt")
        or module.get("prompt")
        or (
            f"Isolate ONLY the standalone '{name}' accessory from image[1]. "
            "ONE single centered straight-on orthographic product view on uniform flat light-gray background. "
            "NO multi-view grid, NO side or top insets, NO body, NO mannequin, NO straps, NO stand, NO shadow, NO text."
        )
    )
    if args.note:
        prompt = f"{prompt} Revision: {args.note}"
    prompt = check_prompt_limit(f"{name}_ortho", prompt)

    ortho_png = turn_dir / "ortho.png"
    res = generate_image_step(
        env,
        step_dir,
        ortho_png,
        refs,
        prompt,
        f"{slug}-{name}-ortho{take_suffix}",
        module,
        reuse=args.reuse_existing,
        dry_run=args.dry_run,
    )
    if not args.dry_run and ortho_png.is_file():
        shutil.copy2(ortho_png, turn_dir / "turnaround.png")
    manifest = {
        "mode": "single_ortho",
        "module": name,
        "inputs": [str(p) for p in refs],
        "ortho_image": str(ortho_png),
        "result": res,
    }
    write_json(turn_dir / "manifest.json", manifest)
    return manifest


def run_pixel_locked_head_turnaround(
    args: argparse.Namespace,
    spec: dict[str, Any],
    module: dict[str, Any],
    env: dict[str, Any],
    workdir: Path,
) -> dict[str, Any]:
    """Generate 4 pixel-locked orthographic head/hair/ears views from char_tpose_{front,left,back,right}.png."""
    from PIL import Image

    name = module["name"]
    slug = slug_from_spec(spec)
    tpose_dir = workdir / "stage1" / "tpose"
    turn_dir = workdir / "stage1" / name / "turnaround"
    turn_dir.mkdir(parents=True, exist_ok=True)

    missing = [v for v in VIEWS if not (tpose_dir / f"char_tpose_{v}.png").is_file()]
    if missing and not args.dry_run:
        raise FileNotFoundError(f"Missing char_tpose views before pixel_locked_head '{name}': {missing}")

    # Deterministic matched square crop around upper head/hair/braids/ears across all 4 views
    y_frac = module.get("head_crop_y_frac") or [0.0, 0.44]
    y0_f, y1_f = float(y_frac[0]), float(y_frac[1])
    crop_paths: dict[str, Path] = {}
    if not args.dry_run:
        for v in VIEWS:
            src = tpose_dir / f"char_tpose_{v}.png"
            dst = turn_dir / f"crop_{v}.png"
            with Image.open(src) as im:
                im = im.convert("RGB")
                w, h = im.size
                y0 = max(0, int(round(h * y0_f)))
                y1 = min(h, int(round(h * y1_f)))
                side = max(64, y1 - y0)
                x0 = max(0, (w - side) // 2)
                x1 = min(w, x0 + side)
                crop = im.crop((x0, y0, x1, y1))
                # Pad to exact square with sampled border light-gray if needed
                if crop.width != crop.height:
                    bg = im.getpixel((8, 8))
                    sq = max(crop.width, crop.height)
                    canvas = Image.new("RGB", (sq, sq), bg)
                    canvas.paste(crop, ((sq - crop.width) // 2, (sq - crop.height) // 2))
                    crop = canvas
                crop = crop.resize((1024, 1024), Image.Resampling.LANCZOS)
                crop.save(dst)
            crop_paths[v] = dst
    else:
        for v in VIEWS:
            crop_paths[v] = turn_dir / f"crop_{v}.png"

    wig_desc = str(
        module.get("head_wig_description")
        or "the complete anime hairstyle, bangs, side locks, back hair, braids, ears, and hair accessories"
    ).strip()
    face_color = str(module.get("mannequin_face_color") or "matte uniform bright cyan (#00D8D8)").strip()
    selected_views = tuple(args.views) if args.views else VIEWS
    take_suffix = f"-{args.take}" if args.take else ""
    summary: dict[str, Any] = {"mode": "pixel_locked_head", "module": name, "views": {}}

    def _head_prompt(view: str) -> str:
        if view == "front":
            p = (
                "Edit image[1] locally with exact pixel-for-pixel registration (do NOT crop, rescale, or shift). "
                "Isolate ONLY the full head/hairpiece: erase the jacket, high collar, neck, shoulders, arms, and body below the chin/hair hem, "
                "filling erased regions with the exact same uniform flat light-gray background. "
                f"Replace ONLY the exposed anime face skin inside the bangs/side-locks opening with a smooth featureless {face_color} mannequin head shell "
                "(no eyes, no eyebrows, no nose, no mouth — one crisp smooth ovoid mannequin face ending cleanly at the chin, with ZERO color bleed or tint spill onto any hair strand, bang tip, ear, or braid!). "
                f"Keep 100% of {wig_desc} untouched in exact position, silhouette, pure colors, and clean sculpted volume. "
                f"Exact orthographic FRONT view. {FRAME_CLAUSE}"
            )
        elif view in ("left", "right"):
            side_w = view.upper()
            p = (
                f"Use image[1] (authoritative FRONT hairpiece with {face_color} mannequin face) as the master reference for exact "
                "hair color, hair length, strand style, ear coverage, lighting, and uniform flat light-gray background. "
                f"Generate the exact {side_w} 90-degree orthographic side profile (face toward the {view} edge), strictly locking "
                "head height, crown/chin Y-coordinates, and framing scale to image[2] (do NOT zoom or shift!). "
                "Erase the clothing, collar, neck, shoulders, arms, and torso below the chin/hair hem into uniform flat light-gray background. "
                f"Replace ONLY the exposed cheek/jaw face skin with the exact same featureless {face_color} mannequin surface as image[1] (zero color bleed onto hair!). "
                "Keep back-of-head profile SLEEK and COMPACT (depth/head-height <= 1.22, NOT bloated behind the ears!). "
                "NEVER mirror a one-sided hair ornament onto the opposite side: match image[1]'s exact left/right asymmetry. "
                f"Keep 100% of {wig_desc} consistent with image[1] in pure colors and solid sculpted volume (NO floating thin wires or dots). "
                f"{FRAME_CLAUSE}"
            )
        else:
            p = (
                "Use image[1] (authoritative FRONT hairpiece) as the master reference for exact hair color, length, strand density, "
                "lighting, and uniform flat light-gray background. Generate the exact 180-degree BACK orthographic view strictly locking "
                "head height, crown/hem Y-coordinates, and framing scale to image[2] (do NOT zoom or shift!). "
                "Erase the clothing, collar, neck, shoulders, arms, and torso below the back hair hem into uniform flat light-gray background. "
                f"Keep 100% of the rear view of {wig_desc} consistent with image[1] in exact position, pure colors, and clean solid sculpted volume "
                "(NO face or cyan visible from behind, NO floating thin wires or dots). "
                f"{FRAME_CLAUSE}"
            )
        if args.note:
            p = f"{p} Revision: {args.note}"
        return check_prompt_limit(f"{name}_{view}", p)

    if "front" in selected_views:
        summary["views"]["front"] = generate_image_step(
            env,
            turn_dir / f"head_front{take_suffix}",
            turn_dir / "head_front.png",
            [crop_paths["front"]],
            _head_prompt("front"),
            f"{slug}-{name}-front{take_suffix}",
            module,
            reuse=args.reuse_existing,
            dry_run=args.dry_run,
        )

    front_png = turn_dir / "head_front.png"
    others = [v for v in ("left", "back", "right") if v in selected_views]
    if others and not args.dry_run and not front_png.is_file():
        raise FileNotFoundError(f"Missing {front_png} before generating {others}")

    def _do_other(v: str) -> tuple[str, dict[str, Any]]:
        # Master front hairpiece as image[1] for consistent color/length/ear-coverage/bg;
        # view crop as image[2] for exact 1:1 orthographic pose & crown/chin scale registration!
        res = generate_image_step(
            env,
            turn_dir / f"head_{v}{take_suffix}",
            turn_dir / f"head_{v}.png",
            [front_png, crop_paths[v]],
            _head_prompt(v),
            f"{slug}-{name}-{v}{take_suffix}",
            module,
            reuse=args.reuse_existing,
            dry_run=args.dry_run,
        )
        return v, res

    if others:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for v, res in pool.map(_do_other, others):
                summary["views"][v] = res

    tiles = [turn_dir / f"head_{v}.png" for v in VIEWS if (turn_dir / f"head_{v}.png").is_file()]
    if len(tiles) == 4 and not args.dry_run:
        board = stitch_contact_sheet(
            tiles,
            turn_dir / f"{name}_4view.png",
            labels=[f"{name} Front", f"{name} Left", f"{name} Back", f"{name} Right"],
            columns=4,
            tile_size=(768, 768),
        )
        shutil.copy2(board, turn_dir / "turnaround.png")
    write_json(turn_dir / "manifest.json", summary)
    return summary


def turnaround(args: argparse.Namespace, spec: dict[str, Any], env: dict[str, Any], workdir: Path) -> None:
    wanted = set(args.modules or [module["name"] for module in spec["modules"]])
    for module in spec["modules"]:
        name = module["name"]
        if name not in wanted:
            continue
        mode = turnaround_mode_of(module)
        if mode == "pixel_locked_tpose":
            run_pixel_locked_turnaround(args, spec, module, env, workdir)
        elif mode == "pixel_locked_head":
            run_pixel_locked_head_turnaround(args, spec, module, env, workdir)
        elif mode == "single_ortho":
            run_single_ortho_turnaround(args, spec, module, env, workdir)
        else:
            raise ValueError(f"Unknown turnaround_mode '{mode}' for module '{name}'")

    # Build lightweight turnaround summary board
    board_tiles: list[Path] = []
    labels: list[str] = []
    for module in spec["modules"]:
        name = module["name"]
        mode = turnaround_mode_of(module)
        if mode == "pixel_locked_tpose":
            for label, fname in (("Outfit Front", "headless_outfit_tpose_front.png"), ("Outfit Back", "headless_outfit_tpose_back.png")):
                p = workdir / "stage1" / "tpose" / fname
                if p.is_file():
                    board_tiles.append(p)
                    labels.append(label)
        else:
            for cand in (
                workdir / "stage1" / name / "turnaround" / "ortho.png",
                workdir / "stage1" / name / "turnaround" / "turnaround_view_01.png",
                workdir / "stage1" / name / "turnaround" / "turnaround.png",
            ):
                if cand.is_file():
                    board_tiles.append(cand)
                    labels.append(name)
                    break
    if board_tiles and not args.dry_run:
        stitch_contact_sheet(
            board_tiles,
            workdir / "stage1_turnaround_board.png",
            labels=labels,
            columns=min(4, len(board_tiles)),
            tile_size=(768, 768),
        )


def resolve_mesh_inputs(module: dict[str, Any], directory: Path, workdir: Path) -> tuple[str, list[Path]]:
    mode = turnaround_mode_of(module)
    if mode == "pixel_locked_tpose":
        tpose_dir = workdir / "stage1" / "tpose"
        paths = [tpose_dir / f"headless_outfit_tpose_{v}.png" for v in VIEWS]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing headless T-pose single-view PNGs for '{module['name']}': {missing}. "
                "Run `stage1_tripo_gen.py turnaround` first."
            )
        return "multiview-to-model", [p.resolve() for p in paths]
    if mode == "pixel_locked_head":
        turn_dir = directory / "turnaround"
        paths = [turn_dir / f"head_{v}.png" for v in VIEWS]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing pixel_locked_head PNGs for '{module['name']}': {missing}. "
                "Run `stage1_tripo_gen.py turnaround --modules {module['name']}` first."
            )
        return "multiview-to-model", [p.resolve() for p in paths]

    # Single centered orthographic accessory image (NEVER a multi-panel grid)
    for cand in (
        directory / "turnaround" / "ortho.png",
        directory / "turnaround" / "turnaround_view_01.png",
        directory / "turnaround" / "turnaround.png",
    ):
        if cand.is_file():
            return "image-to-model", [cand.resolve()]
    raise FileNotFoundError(
        f"Missing single orthographic image for '{module['name']}' under {directory / 'turnaround'}. "
        "Run `stage1_tripo_gen.py turnaround` first."
    )


def mesh(args: argparse.Namespace, spec: dict[str, Any], env: dict[str, Any], workdir: Path) -> None:
    wanted = set(args.modules or [module["name"] for module in spec["modules"]])
    report: dict[str, Any] = {"modules": {}, "reuse_existing": args.reuse_existing, "dry_run": args.dry_run}
    blender = env["blender"]
    review_script = Path(__file__).with_name("stage1_mesh_review.py")
    slug = slug_from_spec(spec)

    for module in spec["modules"]:
        name = module["name"]
        if name not in wanted:
            continue
        directory = workdir / "stage1" / name
        directory.mkdir(parents=True, exist_ok=True)

        # Fast-path full reuse if already completed on disk (e.g., verified hood_mask)
        existing_mod_res = directory / "module_result.json"
        if args.reuse_existing and existing_mod_res.is_file():
            cached = load_json(existing_mod_res)
            cached_model = Path(cached["model_file"]) if cached.get("model_file") else None
            if cached_model and cached_model.is_file():
                cached["reused"] = True
                report["modules"][name] = cached
                print(f"[stage1] reused completed module '{name}': {cached_model}", flush=True)
                continue

        operation, p2_input = resolve_mesh_inputs(module, directory, workdir)
        p2_upload = p2_input if args.dry_run else prepare_upload_refs(directory / "p2", p2_input, max_side=1536, max_bytes=800_000)
        p2_args: list[Any] = [
            "generate",
            operation,
            *p2_upload,
            "--model",
            module.get("geometry_model", "P2-20260801"),
            "-p",
            f"quad={'true' if module.get('quad', False) else 'false'}",
            "-p",
            f"face_limit={module.get('face_limit', 50000)}",
            "-p",
            "orientation=align_image",
            "-p",
            "texture=false",
            "-p",
            "pbr=false",
            "--name",
            f"{slug}-{name}-p2",
        ]
        if module.get("mesh_prompt"):
            p2_args += ["--prompt", str(module["mesh_prompt"])]

        p2 = run_step(
            env,
            directory / "p2",
            "p2",
            p2_args,
            reuse=args.reuse_existing,
            dry_run=args.dry_run,
            suffixes=(".glb", ".fbx", ".gltf"),
        )
        p2_task = p2.get("task_id") or p2.get("id")
        if not p2_task:
            if args.dry_run:
                report["modules"][name] = {"mesh_inputs": [str(p) for p in p2_input], "p2": p2, "status": "dry_run"}
                write_json(directory / "module_result.json", report["modules"][name])
                continue
            raise RuntimeError(f"Tripo P2 result has no task_id for {name}: {p2}")

        if getattr(args, "p2_only", False):
            p2_model_file = output_from_result(p2, directory / "p2", (".glb", ".fbx", ".gltf"))
            clay_review = None
            if p2_model_file and p2_model_file.is_file() and not args.dry_run:
                p2_review_dir = directory / "p2_review"
                review_yaw = float((module.get("rotation_deg") or [0.0, 0.0, -90.0])[2])
                run_command(
                    [
                        blender,
                        "--background",
                        "--factory-startup",
                        "--python",
                        review_script,
                        "--",
                        "--mesh",
                        p2_model_file,
                        "--outdir",
                        p2_review_dir,
                        "--yaw-deg",
                        str(review_yaw),
                    ],
                    cwd=workdir,
                    log_dir=p2_review_dir / "logs",
                    name="blender_p2_clay_review",
                    timeout=900,
                )
                clay_tiles = [p2_review_dir / f"clay_{view}.png" for view in ("front", "three_quarter", "side", "back")]
                existing_clay_tiles = [t for t in clay_tiles if t.is_file()]
                if existing_clay_tiles:
                    clay_review = stitch_contact_sheet(
                        existing_clay_tiles,
                        directory / f"stage1_p2_{name}_clay.png",
                        labels=[f"{name} Clay {v}" for v in ("Front", "3/4", "Side", "Back")][: len(existing_clay_tiles)],
                        columns=min(4, len(existing_clay_tiles)),
                        tile_size=(768, 768),
                    )
            report["modules"][name] = {
                "operation": operation,
                "p2_only": True,
                "geometry_model": module.get("geometry_model", "P2-20260801"),
                "mesh_inputs": [str(path) for path in p2_input],
                "p2": p2,
                "p2_model_file": str(p2_model_file) if p2_model_file else None,
                "clay_review": str(clay_review) if clay_review else None,
            }
            write_json(directory / "p2_clay_result.json", report["modules"][name])
            continue

        uv = run_step(
            env,
            directory / "smart_uv",
            "smart_uv",
            ["mesh", "uv", p2_task, "--no-bake", "--name", f"{slug}-{name}-uv"],
            reuse=args.reuse_existing,
            dry_run=args.dry_run,
            suffixes=(".glb", ".fbx", ".gltf"),
        )
        uv_task = uv.get("task_id") or uv.get("id")
        if not uv_task:
            if args.dry_run:
                report["modules"][name] = {"mesh_inputs": [str(p) for p in p2_input], "p2": p2, "smart_uv": uv, "status": "dry_run"}
                write_json(directory / "module_result.json", report["modules"][name])
                continue
            raise RuntimeError(f"Tripo Smart UV result has no task_id for {name}: {uv}")

        upload = run_step(
            env,
            directory / "texture_reference",
            "texture_reference",
            ["files", "upload", p2_upload[0]],
            reuse=args.reuse_existing,
            dry_run=args.dry_run,
        )
        file_token = upload.get("file_token") or upload.get("token")
        texture_quality = str(module.get("texture_resolution", module.get("texture_quality", "8K"))).upper()
        quality = module.get("texture_quality_api") or ("extreme" if texture_quality == "8K" else "detailed")
        texture_prompt = json.dumps({"image": file_token}, separators=(",", ":")) if file_token else "{}"
        textured = run_step(
            env,
            directory / "texture",
            "texture",
            [
                "model",
                "texture",
                uv_task,
                "--model",
                module.get("texture_model", "v3.5-20260815"),
                "--texture-quality",
                quality,
                "--texture-alignment",
                "original_image",
                "-p",
                f"texture_prompt={texture_prompt}",
                "-p",
                "delight=true",
                "-p",
                "pbr=true",
                "-p",
                "bake=false",
                "--name",
                f"{slug}-{name}-{texture_quality.lower()}",
            ],
            reuse=args.reuse_existing,
            dry_run=args.dry_run,
            suffixes=(".glb", ".fbx", ".gltf"),
        )
        model_file = output_from_result(textured, directory / "texture", (".glb", ".fbx", ".gltf"))
        review = None
        if model_file and model_file.is_file() and not args.dry_run:
            review_dir = directory / "review"
            review_yaw = float((module.get("rotation_deg") or [0.0, 0.0, -90.0])[2])
            run_command(
                [
                    blender,
                    "--background",
                    "--factory-startup",
                    "--python",
                    review_script,
                    "--",
                    "--mesh",
                    model_file,
                    "--outdir",
                    review_dir,
                    "--yaw-deg",
                    str(review_yaw),
                ],
                cwd=workdir,
                log_dir=review_dir / "logs",
                name="blender_review",
                timeout=900,
            )
            tiles = [review_dir / f"{mode}_{view}.png" for mode in ("textured", "clay") for view in ("front", "three_quarter", "side", "back")]
            review = stitch_contact_sheet(
                tiles,
                directory / f"stage1_mesh_{name}_review.png",
                labels=[f"Textured {v}" for v in ("Front", "3/4", "Side", "Back")]
                + [f"Clay {v}" for v in ("Front", "3/4", "Side", "Back")],
                columns=4,
                tile_size=(768, 768),
            )
        report["modules"][name] = {
            "operation": operation,
            "mesh_inputs": [str(path) for path in p2_input],
            "p2": p2,
            "smart_uv": uv,
            "texture_reference": upload,
            "texture": textured,
            "model_file": str(model_file) if model_file else None,
            "review": str(review) if review else None,
        }
        write_json(directory / "module_result.json", report["modules"][name])

    existing_report = load_json(workdir / "stage1_report.json", default={"modules": {}})
    merged_modules = dict(existing_report.get("modules", {}))
    merged_modules.update(report["modules"])
    write_json(workdir / "stage1_report.json", {"modules": merged_modules})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd_name in ("turnaround", "mesh"):
        command = sub.add_parser(cmd_name)
        command.add_argument("--spec", type=Path, required=True)
        command.add_argument("--workdir", type=Path, required=True)
        command.add_argument("--env", type=Path, default=None)
        command.add_argument("--reuse-existing", action="store_true")
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--modules", nargs="+")
        if cmd_name == "turnaround":
            command.add_argument("--step", choices=("all", "char", "headless"), default="all", help="for pixel_locked_tpose modules")
            command.add_argument("--views", nargs="+", choices=VIEWS, help="subset of views to generate/regenerate")
            command.add_argument("--take", default="", help="optional retry suffix (e.g. b, c) so attempts never collide")
            command.add_argument("--note", default="", help="optional targeted visual revision instruction")
        if cmd_name == "mesh":
            command.add_argument("--p2-only", action="store_true", help="stop after P2 clay geometry + Blender clay review board before Smart UV / PBR")
    args = parser.parse_args()
    spec = load_spec(args.spec)
    workdir = ensure_workdir(args.workdir)
    env = load_env(args.env) if args.env else load_env()
    if args.command == "turnaround":
        turnaround(args, spec, env, workdir)
    else:
        mesh(args, spec, env, workdir)
    print(json.dumps({"ok": True, "command": args.command, "workdir": str(workdir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
