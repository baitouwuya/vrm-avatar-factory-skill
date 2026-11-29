#!/usr/bin/env python3
"""Stage 0A/0B: T-Pose-First Design Reference Generator, Proportion Solver & VRoid Sculpt Matcher.

Workflow ("先生成原比例 T-pose，再照着 T-pose 捏 VRoid 素体"):
  1. `--mode generate`:
     Generates ONE clean centered straight-on orthographic FRONT T-pose image
     (`inputs/design_tpose_ref.png`) directly from the user's design sheet / outfit refs,
     faithfully preserving the design sheet's OWN head-to-body ratio, leg length, and silhouette.
     Measures key vertical landmarks on the T-pose foreground (crown excluding tall ears,
     chin/neck, shoulder/T-pose arm line, crotch/leg split, sole) and solves recommended
     VRoid `body/WholeBody/*` sliders (`003`, `011`, `016`, `019`, `021`, `022`, `height_cm`).
     Saves `inputs/tpose_proportion_fit.json` and annotated `inputs/design_tpose_measured.png`.
  2. `--mode compare`:
     Aligns `inputs/design_tpose_ref.png` against sculpted `stage0_views/base_body_front.png`
     by sole-to-crown framing and outputs 3-panel `stage0_tpose_match_review.png`
     ([Design T-Pose | VRoid Base with horizontal alignment guides | 50/50 Overlay]).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

from common import load_env, load_json, write_json  # noqa: E402
from stage1_tripo_gen import FRAME_CLAUSE, check_prompt_limit, generate_image_step  # noqa: E402


def _foreground_mask(im: Image.Image) -> np.ndarray:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    border = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]],
        axis=0,
    )
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg[None, None, :], axis=2)
    return dist > 16.0


def _clean_row_spans(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row (width, x_min, x_max) of foreground pixels."""
    h, w = mask.shape
    widths = np.zeros(h, dtype=np.float32)
    xmins = np.full(h, w, dtype=np.float32)
    xmaxs = np.full(h, -1, dtype=np.float32)
    for y in range(h):
        xs = np.flatnonzero(mask[y])
        if xs.size >= 4:
            xmins[y] = float(xs[0])
            xmaxs[y] = float(xs[-1])
            widths[y] = float(xs[-1] - xs[0] + 1)
    return widths, xmins, xmaxs


def measure_tpose_proportions(tpose_path: Path, has_tall_ears: bool = True) -> dict[str, Any]:
    """Measure head-to-body ratio, shoulder height, leg length ratio, and solve VRoid sliders."""
    im = Image.open(tpose_path).convert("RGB")
    mask = _foreground_mask(im)
    h, w = mask.shape
    ys = np.flatnonzero(mask.any(axis=1))
    if ys.size < 40:
        raise RuntimeError(f"Foreground too small in {tpose_path}")

    top_all = int(ys[0])
    sole_y = int(ys[-1])
    total_all = max(sole_y - top_all, 1)
    widths, xmins, xmaxs = _clean_row_spans(mask)
    cx = float(np.median(0.5 * (xmins[ys] + xmaxs[ys])))

    # 1. Shoulder / T-pose arms line: row with maximum horizontal span in upper 18%..55%
    arm_lo = top_all + int(total_all * 0.16)
    arm_hi = top_all + int(total_all * 0.56)
    arm_band_w = widths[arm_lo:arm_hi]
    shoulder_y = arm_lo + int(np.argmax(arm_band_w)) if arm_band_w.size else top_all + int(total_all * 0.32)
    arm_span_px = float(widths[shoulder_y])

    # 2. Crown Y (exclude tall bunny/animal ears where center strip near cx is empty!)
    crown_y = top_all
    if has_tall_ears:
        center_half = max(6, int(arm_span_px * 0.040))
        c0, c1 = max(0, int(cx) - center_half), min(w, int(cx) + center_half)
        # First row from top where center band is solidly occupied for 5 consecutive rows (true hair dome, below ear V-notch)
        for y in range(top_all, max(top_all + 1, shoulder_y - 5)):
            if all(mask[yy, c0:c1].mean() > 0.72 and widths[yy] > arm_span_px * 0.14 for yy in range(y, y + 5)):
                crown_y = y
                break

    body_h = max(sole_y - crown_y, 1)

    # 3. Chin / Neck line: scan center column from crown + 10% to shoulder_y - 3%.
    #    Detect chin reliably even when a character wears a dark high collar (which sits below chin)
    #    or has wide side braids (which hide narrow neck width higher up).
    arr = np.asarray(im, dtype=np.float32)
    nk_lo = min(shoulder_y - 4, crown_y + int(body_h * 0.10))
    nk_hi = max(nk_lo + 4, shoulder_y - int(body_h * 0.03))
    c_strip0 = max(0, int(cx) - max(4, int(arm_span_px * 0.015)))
    c_strip1 = min(w, int(cx) + max(4, int(arm_span_px * 0.015)))
    center_rgb = arr[nk_lo:nk_hi, c_strip0:c_strip1, :].mean(axis=1)
    # Warm pale anime skin rows near center column (high brightness & R >= B)
    is_skin_row = (center_rgb[:, 0] > 165.0) & (center_rgb[:, 1] > 135.0) & (center_rgb[:, 0] >= center_rgb[:, 2] - 8.0)
    # Find last skin row in the upper face block (before collar/clothing drop)
    chin_y = None
    skin_idxs = np.flatnonzero(is_skin_row)
    if skin_idxs.size >= 8:
        # Stop at first sustained (>=4 row) non-skin collar/neck-shadow transition after face skin starts
        first_skin = int(skin_idxs[0])
        non_skin_run = 0
        for idx in range(first_skin, len(is_skin_row)):
            if not is_skin_row[idx]:
                non_skin_run += 1
                if non_skin_run >= 4:
                    chin_y = nk_lo + idx - non_skin_run + 1
                    break
            else:
                non_skin_run = 0
    if chin_y is None:
        neck_slice = widths[nk_lo:nk_hi]
        if neck_slice.size > 0 and neck_slice.max() > 0:
            valid = np.where(neck_slice > 0, neck_slice, 1e9)
            chin_y = nk_lo + int(np.argmin(valid))
        else:
            chin_y = crown_y + int(body_h * 0.16)
    neck_y = int(chin_y)

    head_h = max(neck_y - crown_y, int(body_h * 0.11))
    # Head ratio WITH hair crown; bare VRoid skull sits ~1.5% below hair crown (~7.0 bare heads for 6.5 hair-heads)
    raw_heads = body_h / float(head_h)
    effective_heads = float(np.clip(raw_heads, 4.2, 7.6))
    neck_drop_frac = float(max(0, shoulder_y - neck_y)) / float(body_h)

    # 4. Crotch / leg split: scan upward from sole - 12% to find where gap between left & right legs closes
    crotch_y = crown_y + int(body_h * 0.50)
    leg_c0, leg_c1 = max(0, int(cx) - max(4, int(arm_span_px * 0.015))), min(w, int(cx) + max(4, int(arm_span_px * 0.015)))
    scan_bot = sole_y - int(body_h * 0.10)
    scan_top = crown_y + int(body_h * 0.42)
    seen_leg_gap = False
    for y in range(scan_bot, scan_top, -1):
        center_fill = float(mask[y, leg_c0:leg_c1].mean())
        if center_fill < 0.25:
            seen_leg_gap = True
        elif seen_leg_gap and center_fill > 0.65:
            crotch_y = y
            break
    leg_visible_frac = float(sole_y - crotch_y) / float(body_h)
    inferred_leg_frac = float(np.clip(0.41 + 0.018 * (effective_heads - 3.5), 0.45, 0.54))
    if 0.42 <= leg_visible_frac <= 0.56:
        leg_frac = 0.65 * leg_visible_frac + 0.35 * inferred_leg_frac
    else:
        leg_frac = inferred_leg_frac

    # 5. Solve VRoid body/WholeBody sliders smoothly across 3.0..7.0 hair-head ratios
    # Verified VRoid Studio anchors:
    #   <=4.4 heads (chibi_super_4head): height=126cm, 003=+1.00, 004=+0.24, 006=-0.50, 019=-0.45, 021=-0.95 (+ Stage 2 chibi_reproportion for true 3.2-4.0 heads!)
    #   4.8 heads (doll_chibi_5head): height=142cm, 003=+0.65, 006=-0.22, 019=-0.12, 021=-0.55
    #   6.0 heads (anime_teen_6head): height=152cm, 003=+0.05, 006=+0.15, 019=-0.18, 021=-0.05
    #   6.6+ heads (slender_anime_65head): height=158cm, 003=-0.42, 006=+0.48, 019=-0.18, 021=+0.08
    is_super_chibi = effective_heads < 4.55
    if is_super_chibi:
        tc = float(np.clip((effective_heads - 3.2) / (4.55 - 3.2), 0.0, 1.0))
        head_003 = round(float(1.00 * (1.0 - tc) + 0.72 * tc), 2)
        head_004 = round(float(0.24 * (1.0 - tc) + 0.12 * tc), 2)
        neck_006 = round(float(np.clip(-0.50 * (1.0 - tc) + (-0.28) * tc, -0.55, -0.20)), 2)
        shoulder_011 = round(float(-0.48 * (1.0 - tc) + (-0.36) * tc), 2)
        arm_ratio = arm_span_px / float(body_h)
        arm_016 = round(float(np.clip(-0.45 * (1.0 - tc) + (-0.24) * tc, -0.55, -0.15)), 2)
        torso_019 = round(float(-0.45 * (1.0 - tc) + (-0.18) * tc), 2)
        leg_021 = round(float(np.clip(-0.95 * (1.0 - tc) + (-0.65) * tc, -1.00, -0.55)), 2)
        foot_022 = round(float(0.35 * (1.0 - tc) + 0.20 * tc), 2)
        height_cm = round(float(126.0 + 12.0 * tc), 1)
        closest_preset = "chibi_super_4head"
        # Compute Stage 2 chibi_reproportion to bridge VRoid's ~4.4-head floor down to exact 3.0-4.2 head Q-version proportions
        vroid_floor_heads = 4.60
        target_heads = float(np.clip(effective_heads, 3.0, 4.45))
        ratio_boost = vroid_floor_heads / max(target_heads, 2.8)
        rec_head_scale = round(float(np.clip(1.0 + (ratio_boost - 1.0) * 0.65, 1.08, 1.36)), 3)
        rec_leg_scale = round(float(np.clip(1.0 / (1.0 + (ratio_boost - 1.0) * 0.55), 0.76, 0.94)), 3)
        rec_torso_scale = round(float(np.clip(1.0 / (1.0 + (ratio_boost - 1.0) * 0.35), 0.82, 0.96)), 3)
        rec_arm_scale = round(float(np.clip(1.0 / (1.0 + (ratio_boost - 1.0) * 0.40), 0.80, 0.95)), 3)
        recommended_chibi_reproportion = {
            "enabled": bool(target_heads < 4.50),
            "target_head_ratio": round(target_heads, 2),
            "head_scale": rec_head_scale,
            "head_width_scale": round(float(np.clip(1.0 + (rec_head_scale - 1.0) * 0.22, 1.0, 1.08)), 3),
            "torso_z_scale": rec_torso_scale,
            "leg_z_scale": rec_leg_scale,
            "arm_len_scale": rec_arm_scale,
        }
    else:
        t = float(np.clip((effective_heads - 4.8) / (6.6 - 4.8), 0.0, 1.0))
        head_003 = round(float(0.65 * (1.0 - t) + (-0.42) * t), 2)
        head_004 = round(float(0.08 * (1.0 - t) + (-0.06) * t), 2)
        neck_006 = round(float(np.clip(-0.22 * (1.0 - t) + 0.48 * t + (neck_drop_frac - 0.065) * 4.0, -0.35, 0.70)), 2)
        shoulder_011 = round(float(-0.32 * (1.0 - t) + (-0.22) * t), 2)
        arm_ratio = arm_span_px / float(body_h)
        arm_016 = round(float(np.clip(-0.18 * (1.0 - t) + 0.32 * t + (arm_ratio - 0.90) * 1.5, -0.35, 0.65)), 2)
        torso_019 = round(float(-0.12 * (1.0 - t) + (-0.18) * t), 2)
        leg_021_base = -0.55 * (1.0 - t) + 0.08 * t
        leg_021 = round(float(np.clip(leg_021_base + (leg_frac - 0.50) * 1.4, -0.65, 0.30)), 2)
        foot_022 = round(float(0.15 * (1.0 - t) + (-0.04) * t), 2)
        height_cm = round(float(142.0 + 16.0 * t), 1)
        closest_preset = (
            "doll_chibi_5head"
            if effective_heads <= 5.45
            else ("anime_teen_6head" if effective_heads <= 6.25 else "slender_anime_65head")
        )
        recommended_chibi_reproportion = {"enabled": False}

    vroid_params = {
        "domain": "body",
        "changes": [
            {"id": "body/WholeBody/003", "value": head_003},
            {"id": "body/WholeBody/004", "value": head_004},
            {"id": "body/WholeBody/006", "value": neck_006},
            {"id": "body/WholeBody/007", "value": -18 if is_super_chibi else -16},
            {"id": "body/WholeBody/008", "value": -16 if is_super_chibi else -15},
            {"id": "body/WholeBody/011", "value": shoulder_011},
            {"id": "body/WholeBody/012", "value": -0.70 if is_super_chibi else -0.50},
            {"id": "body/WholeBody/013", "value": 0.05 if is_super_chibi else 0.15},
            {"id": "body/WholeBody/016", "value": arm_016},
            {"id": "body/WholeBody/017", "value": -0.15 if is_super_chibi else -0.30},
            {"id": "body/WholeBody/018", "value": 0.12 if is_super_chibi else -0.14},
            {"id": "body/WholeBody/019", "value": torso_019},
            {"id": "body/WholeBody/020", "value": -0.15 if is_super_chibi else -0.20},
            {"id": "body/WholeBody/021", "value": leg_021},
            {"id": "body/WholeBody/022", "value": foot_022},
        ],
    }

    lm_dict = {
        "top_all": top_all,
        "crown_y": crown_y,
        "neck_y": neck_y,
        "shoulder_y": shoulder_y,
        "crotch_y": crotch_y,
        "sole_y": sole_y,
        "body_h": body_h,
        "arm_span_px": round(arm_span_px, 1),
    }
    face_match = measure_face_from_image(tpose_path, lm_dict)
    return {
        "image_size": [w, h],
        "landmarks_px": lm_dict,
        "ratios": {
            "raw_head_ratio": round(raw_heads, 2),
            "effective_head_ratio": round(effective_heads, 2),
            "leg_visible_frac": round(leg_visible_frac, 3),
            "solved_leg_frac": round(leg_frac, 3),
            "arm_span_over_height": round(arm_span_px / float(body_h), 3),
        },
        "closest_preset": closest_preset,
        "recommended_face_preset": "chibi_qversion_face" if is_super_chibi else "anime_cute_face",
        "recommended_height_cm": height_cm,
        "recommended_vroid_params": vroid_params,
        "recommended_chibi_reproportion": recommended_chibi_reproportion,
        "face_analysis": face_match,
    }


def _rgb_to_hex(rgb: np.ndarray | tuple[float, float, float]) -> str:
    r, g, b = [int(np.clip(round(float(c)), 0, 255)) for c in rgb]
    return f"#{r:02X}{g:02X}{b:02X}"


def measure_face_from_image(tpose_path: Path, landmarks_px: dict[str, Any]) -> dict[str, Any]:
    """Measure exact 2D anime/chibi face ratios & eye colors directly from the source front image
    so Stage 0B VRoid sliders & Stage 2 face_sculpt align mathematically to the ORIGINAL 2D ART
    instead of guessing hardcoded numbers!"""
    im = Image.open(tpose_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    h, w, _ = arr.shape
    crown_y = int(landmarks_px.get("crown_y", int(h * 0.08)))
    neck_y = int(landmarks_px.get("neck_y", int(h * 0.34)))
    head_h = max(neck_y - crown_y, 24)
    y0 = max(0, crown_y)
    y1 = min(h, neck_y + int(0.18 * head_h))
    # Horizontal search window centered on foreground head
    fg = _foreground_mask(im)
    head_fg = fg[y0:y1, :]
    xs_fg = np.flatnonzero(head_fg.any(axis=0))
    if xs_fg.size < 20:
        return {"detected": False}
    hcx = int(round(0.5 * (int(xs_fg[0]) + int(xs_fg[-1]))))
    hw_fg = max(int(xs_fg[-1]) - int(xs_fg[0]), 24)
    x0 = max(0, hcx - int(0.45 * hw_fg))
    x1 = min(w, hcx + int(0.45 * hw_fg))
    roi = arr[y0:y1, x0:x1]  # (rh, rw, 3)
    rh, rw, _ = roi.shape

    # 1. Segment warm pale anime skin inside head ROI & isolate strictly the single central FACE connected component
    #    (completely ignores T-pose arms/hands/chest/neck skin outside the face!)
    r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / np.maximum(cmax, 1.0)
    skin_m = (
        (r > 185)
        & (g > 155)
        & (b > 135)
        & (r >= g - 4)
        & (r >= b + 4)
        & (sat < 0.36)
        & fg[y0:y1, x0:x1]
    )
    if int(skin_m.sum()) < 80:
        return {"detected": False, "reason": "insufficient_skin_pixels"}

    # Sample dominant hair RGB from upper 25% of head ROI (non-skin foreground) so bangs are NEVER mistaken for eyes!
    top_band = fg[y0 : min(y1, y0 + max(int(0.28 * head_h), 12)), x0:x1] & (~skin_m[: max(int(0.28 * head_h), 12), :])
    hair_rgb = np.median(roi[: top_band.shape[0], :][top_band], axis=0) if int(top_band.sum()) >= 30 else np.array([120.0, 120.0, 160.0], dtype=np.float32)

    # Downsample mask to ~128px max side for instant connected-component flood-fill of the central face skin blob
    scale_cc = max(1, int(math.ceil(max(rh, rw) / 128.0)))
    sm_ds = skin_m[::scale_cc, ::scale_cc]
    dh, dw = sm_ds.shape
    visited = np.zeros((dh, dw), dtype=bool)
    best_comp = None
    best_score = -1.0
    cx_ds = dw * 0.5
    cy_ds = dh * 0.62
    for yy in range(dh):
        for xx in range(dw):
            if not sm_ds[yy, xx] or visited[yy, xx]:
                continue
            stack = [(yy, xx)]
            visited[yy, xx] = True
            pts_c = []
            while stack:
                cy0, cx0 = stack.pop()
                pts_c.append((cy0, cx0))
                for dy_c, dx_c in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy0 + dy_c, cx0 + dx_c
                    if 0 <= ny < dh and 0 <= nx < dw and sm_ds[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            if len(pts_c) < 12:
                continue
            arr_c = np.array(pts_c, dtype=np.float32)
            dist_center = math.hypot(float(arr_c[:, 1].mean()) - cx_ds, (float(arr_c[:, 0].mean()) - cy_ds) * 0.8)
            score = len(pts_c) / (1.0 + (dist_center / max(dw * 0.25, 4.0)) ** 2)
            if score > best_score:
                best_score = score
                best_comp = arr_c
    if best_comp is None:
        return {"detected": False, "reason": "no_face_component"}

    # Full-res bbox of the isolated face skin blob
    face_y_min = max(0, int(best_comp[:, 0].min() * scale_cc))
    face_chin_y = min(rh - 1, int((best_comp[:, 0].max() + 1) * scale_cc))
    face_x_min = max(0, int(best_comp[:, 1].min() * scale_cc))
    face_x_max = min(rw - 1, int((best_comp[:, 1].max() + 1) * scale_cc))
    face_cx_roi = int(round(0.5 * (face_x_min + face_x_max)))
    face_w_px = max(face_x_max - face_x_min, 16)
    face_h_skin = max(face_chin_y - face_y_min, 16)
    chin_y_abs = y0 + face_chin_y
    true_head_h = max(chin_y_abs - crown_y, 24)

    # 2. Detect Left & Right eyes strictly inside the face skin blob (excluding hair_rgb bangs!)
    ey_lo = max(face_y_min, int(face_y_min + 0.05 * face_h_skin))
    ey_hi = min(rh, int(face_chin_y - 0.18 * face_h_skin))
    non_skin = (~skin_m) & fg[y0:y1, x0:x1]
    hair_dist = np.linalg.norm(roi - hair_rgb[None, None, :], axis=2)
    # Exclude hair color AND exclude pixels far above/outside face
    is_eye_pix = non_skin & (hair_dist > 68.0) & ((cmax < 210) | (sat > 0.34))
    eye_boxes = []
    eye_hexes = []
    for ex0, ex1 in (
        (max(face_x_min + int(0.06 * face_w_px), 0), max(face_cx_roi - int(0.08 * face_w_px), 1)),
        (min(face_cx_roi + int(0.08 * face_w_px), rw - 1), min(face_x_max - int(0.06 * face_w_px), rw)),
    ):
        if ex1 <= ex0 + 4 or ey_hi <= ey_lo + 4:
            continue
        sub = is_eye_pix[ey_lo:ey_hi, ex0:ex1]
        sub_rgb = roi[ey_lo:ey_hi, ex0:ex1]
        sub_sat = sat[ey_lo:ey_hi, ex0:ex1]
        sub_cmax = cmax[ey_lo:ey_hi, ex0:ex1]
        ys_e, xs_e = np.nonzero(sub)
        if ys_e.size < 10:
            continue
        eb_y0 = ey_lo + int(np.percentile(ys_e, 8))
        eb_y1 = ey_lo + int(np.percentile(ys_e, 92))
        eye_boxes.append((eb_y0, eb_y1))
        # Vivid chromatic iris pixels (excluding black pupil/eyelash, white sclera, and hair color!)
        iris_m = sub & (sub_sat > 0.34) & (sub_cmax > 90) & (sub_cmax < 248)
        if int(iris_m.sum()) >= 6:
            med_rgb = np.median(sub_rgb[iris_m], axis=0)
            eye_hexes.append(_rgb_to_hex(med_rgb))
        else:
            eye_hexes.append(None)

    if len(eye_boxes) >= 1:
        eye_top_roi = int(round(float(np.mean([b[0] for b in eye_boxes]))))
        eye_bot_roi = int(round(float(np.mean([b[1] for b in eye_boxes]))))
        eye_h_px = max(eye_bot_roi - eye_top_roi, 8)
    else:
        eye_h_px = max(int(0.18 * true_head_h), 8)
        eye_bot_roi = int(face_chin_y - 0.28 * true_head_h)
        eye_top_roi = eye_bot_roi - eye_h_px

    eye_h_over_head = float(eye_h_px) / float(true_head_h)
    chin_gap_px = max(face_chin_y - eye_bot_roi, 4)
    chin_gap_over_eye_h = float(chin_gap_px) / float(eye_h_px)
    eye_center_y_frac = float((y0 + 0.5 * (eye_top_roi + eye_bot_roi)) - crown_y) / float(true_head_h)

    # 3. Measure jawline width ratio (lower jaw @ 78% of eye_bot..chin vs cheek @ eye_bot)
    jaw_row = min(rh - 1, int(eye_bot_roi + 0.65 * chin_gap_px))
    cheek_row = min(rh - 1, int(eye_bot_roi + 0.15 * chin_gap_px))
    jaw_xs = np.flatnonzero(skin_m[max(0, jaw_row - 2) : min(rh, jaw_row + 3), :].any(axis=0))
    cheek_xs = np.flatnonzero(skin_m[max(0, cheek_row - 2) : min(rh, cheek_row + 3), :].any(axis=0))
    jaw_w = float(jaw_xs[-1] - jaw_xs[0]) if jaw_xs.size >= 4 else float(face_w_px * 0.72)
    cheek_w = float(cheek_xs[-1] - cheek_xs[0]) if cheek_xs.size >= 4 else float(face_w_px)
    jaw_roundness = float(np.clip(jaw_w / max(cheek_w, 8.0), 0.45, 0.98))

    # 4. Detect open coral/pink smiling mouth below eyes
    m_y0 = min(rh - 1, eye_bot_roi + int(0.10 * chin_gap_px))
    m_y1 = min(rh, face_chin_y - int(0.12 * chin_gap_px))
    m_x0 = max(0, face_cx_roi - int(0.24 * face_w_px))
    m_x1 = min(rw, face_cx_roi + int(0.24 * face_w_px))
    mouth_open_pixels = 0
    if m_y1 > m_y0 + 2 and m_x1 > m_x0 + 2:
        m_roi = roi[m_y0:m_y1, m_x0:m_x1]
        mr, mg, mb = m_roi[:, :, 0], m_roi[:, :, 1], m_roi[:, :, 2]
        mouth_m = (mr > 145) & ((mr - mg) > 26) & ((mr - mb) > 18) & (mg < 185)
        mouth_open_pixels = int(mouth_m.sum())
    mouth_area = max((m_y1 - m_y0) * (m_x1 - m_x0), 1)
    mouth_open_frac = float(mouth_open_pixels) / float(mouth_area)
    rec_resting = "open_happy" if mouth_open_frac >= 0.035 else "cute_smile"

    # 5. Heterochromia detection (NOTE: viewer's LEFT = anatomical RIGHT; viewer's RIGHT = anatomical LEFT!)
    viewer_left_hex = eye_hexes[0] if len(eye_hexes) >= 1 else None
    viewer_right_hex = eye_hexes[1] if len(eye_hexes) >= 2 else None
    is_hetero = False
    if viewer_left_hex and viewer_right_hex:
        c1 = np.array([int(viewer_left_hex[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255.0
        c2 = np.array([int(viewer_right_hex[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255.0
        is_hetero = float(np.linalg.norm(c1 - c2)) > 0.22

    # 6. Emit target-ratio-driven Stage 2 face_sculpt config directly matched to this 2D image!
    face_w_over_head_h = float(face_w_px) / float(true_head_h)
    face_sculpt_rec = {
        "enabled": bool(eye_h_over_head >= 0.175 or chin_gap_over_eye_h <= 1.35 or face_w_over_head_h <= 0.56),
        "target_eye_h_over_head": round(float(np.clip(eye_h_over_head, 0.14, 0.24)), 3),
        "target_chin_gap_over_eye_h": round(float(np.clip(chin_gap_over_eye_h, 0.78, 1.55)), 3),
        "target_face_w_over_head_h": round(float(np.clip(face_w_over_head_h, 0.42, 0.62)), 3),
        "jaw_taper": round(float(np.clip(0.88 + 0.06 * jaw_roundness, 0.88, 0.94)), 3),
        "chin_round_lift": 0.005,
        "resting_expression": rec_resting,
    }
    return {
        "detected": True,
        "head_h_px": int(true_head_h),
        "face_w_px": int(face_w_px),
        "eye_h_px": int(eye_h_px),
        "chin_gap_px": int(chin_gap_px),
        "face_w_over_head_h": round(face_w_over_head_h, 3),
        "eye_h_over_head": round(eye_h_over_head, 3),
        "chin_gap_over_eye_h": round(chin_gap_over_eye_h, 3),
        "eye_center_y_frac": round(eye_center_y_frac, 3),
        "jaw_roundness": round(jaw_roundness, 3),
        "mouth_open_frac": round(mouth_open_frac, 4),
        "recommended_resting_expression": rec_resting,
        "detected_eyes": {
            "anatomical_left_hex": viewer_right_hex,
            "anatomical_right_hex": viewer_left_hex,
            "is_heterochromia": is_hetero,
        },
        "recommended_face_sculpt": face_sculpt_rec,
    }


def render_face_match_board(ref_image: Path, rendered_front: Path, out_path: Path) -> dict[str, Any]:
    """Create 3-panel Face Alignment Audit Board: [Original 2D Face | 3D VRM Front Face | Red/Cyan Overlay].
    Locks BOTH crops strictly onto the measured face skin blob (eye-center & chin) so even 2D art with
    dark/gradient backgrounds overlays pixel-for-pixel at identical scale against the 3D VRM front render!"""
    S = 512

    def crop_head_locked(p: Path) -> tuple[Image.Image, dict[str, int]]:
        im = Image.open(p).convert("RGB")
        w_im, h_im = im.size
        arr = np.asarray(im, dtype=np.float32)
        fit = measure_tpose_proportions(p, has_tall_ears=True)
        lm = fit["landmarks_px"]
        # Use upper 55% of image to locate the central face skin blob (immune to dark/vignette backgrounds!)
        y_search_hi = min(h_im, max(int(lm["neck_y"] + 0.18 * max(lm["neck_y"] - lm["crown_y"], 32)), int(h_im * 0.45)))
        roi = arr[:y_search_hi, :, :]
        r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        sat = (cmax - cmin) / np.maximum(cmax, 1.0)
        skin = (r > 180) & (g > 150) & (b > 130) & (r >= g - 4) & (r >= b + 4) & (sat < 0.36)
        # Keep largest central connected skin blob = FACE
        sc = max(1, int(math.ceil(max(y_search_hi, w_im) / 160.0)))
        sm = skin[::sc, ::sc]
        dh, dw = sm.shape
        vis = np.zeros((dh, dw), dtype=bool)
        best = None
        best_sc = -1.0
        for yy in range(dh):
            for xx in range(dw):
                if not sm[yy, xx] or vis[yy, xx]:
                    continue
                stk = [(yy, xx)]
                vis[yy, xx] = True
                pts = []
                while stk:
                    cy0, cx0 = stk.pop()
                    pts.append((cy0, cx0))
                    for dy0, dx0 in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = cy0 + dy0, cx0 + dx0
                        if 0 <= ny < dh and 0 <= nx < dw and sm[ny, nx] and not vis[ny, nx]:
                            vis[ny, nx] = True
                            stk.append((ny, nx))
                if len(pts) < 10:
                    continue
                ac = np.array(pts, dtype=np.float32)
                dist = math.hypot(float(ac[:, 1].mean()) - dw * 0.5, (float(ac[:, 0].mean()) - dh * 0.55) * 0.6)
                score = len(pts) / (1.0 + (dist / max(dw * 0.18, 4.0)) ** 2)
                if score > best_sc:
                    best_sc = score
                    best = ac
        if best is not None:
            fy0 = int(best[:, 0].min() * sc)
            fy1 = int((best[:, 0].max() + 1) * sc)
            fx0 = int(best[:, 1].min() * sc)
            fx1 = int((best[:, 1].max() + 1) * sc)
            cx = int(round(0.5 * (fx0 + fx1)))
            chin_y = fy1
            # Normalize strictly by TRUE HEAD HEIGHT (hair crown to chin — NOT face_w!) so face-width errors
            # are 100% visible in the Red/Cyan overlay instead of hidden by shrinking the 3D hair/ears!
            # Find hair top along central column (excluding dark/uniform border background)
            bg_ref = np.median(np.vstack([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]]), axis=0)
            col_slice = arr[:chin_y, max(0, cx - int(0.18 * (fx1 - fx0))) : min(w_im, cx + int(0.18 * (fx1 - fx0))), :]
            # Detect hair-crown top (bright/saturated hair pixels distinct from dark/gray background)
            bg_diff = np.linalg.norm(col_slice - bg_ref[None, None, :], axis=2)
            row_fg = (bg_diff > 28.0).mean(axis=1) > 0.20
            ys_crown = np.flatnonzero(row_fg)
            crown_y = int(ys_crown[0]) if ys_crown.size >= 10 else int(lm["crown_y"])
            head_h_true = max(chin_y - crown_y, int((fx1 - fx0) * 1.15), 40)
            box_h = int(round(head_h_true / 0.62))
            y_top = int(round(chin_y - 0.80 * box_h))
        else:
            crown_y = int(lm["crown_y"])
            neck_y = int(lm["neck_y"])
            hh = max(neck_y - crown_y, 32)
            cx = w_im // 2
            box_h = int(round(hh / 0.58))
            y_top = int(round(crown_y - 0.22 * box_h))
        x_left = cx - box_h // 2
        canvas = Image.new("RGB", (box_h, box_h), (82, 85, 92))
        src_x0, src_y0 = max(0, x_left), max(0, y_top)
        src_x1, src_y1 = min(w_im, x_left + box_h), min(h_im, y_top + box_h)
        if src_x1 > src_x0 and src_y1 > src_y0:
            crop = im.crop((src_x0, src_y0, src_x1, src_y1))
            canvas.paste(crop, (src_x0 - x_left, src_y0 - y_top))
        return canvas.resize((S, S), Image.Resampling.LANCZOS), {"crown_y": int(0.24 * S), "chin_y": int(0.80 * S)}

    im_ref, g_ref = crop_head_locked(ref_image)
    im_vrm, g_vrm = crop_head_locked(rendered_front)

    # Red (2D Reference) vs Cyan (3D VRM) alignment overlay
    a_ref = np.asarray(im_ref, dtype=np.float32)
    a_vrm = np.asarray(im_vrm, dtype=np.float32)
    l_ref = 0.299 * a_ref[:, :, 0] + 0.587 * a_ref[:, :, 1] + 0.114 * a_ref[:, :, 2]
    l_vrm = 0.299 * a_vrm[:, :, 0] + 0.587 * a_vrm[:, :, 1] + 0.114 * a_vrm[:, :, 2]
    ov = np.stack([l_ref, l_vrm, l_vrm], axis=-1)
    im_ov = Image.fromarray(np.clip(ov, 0, 255).astype(np.uint8))

    header = 44
    board = Image.new("RGB", (S * 3, S + header), (22, 24, 30))
    draw = ImageDraw.Draw(board)
    panels = [
        (im_ref, "1. Original 2D Art Face"),
        (im_vrm, "2. 3D VRM Front Face"),
        (im_ov, "3. Overlay (Red=2D Art | Cyan=3D VRM)"),
    ]
    for idx, (pim, title) in enumerate(panels):
        ox = idx * S
        board.paste(pim, (ox, header))
        draw.text((ox + 12, 14), title, fill=(240, 242, 248))
        # Subtle alignment guides at Crown, Eye-mid, and Chin
        for gy, col in ((g_ref["crown_y"], (255, 100, 120)), (int(0.56 * S), (90, 210, 255)), (g_ref["chin_y"], (255, 200, 80))):
            draw.line([(ox, header + gy), (ox + S, header + gy)], fill=col, width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path)
    return {"output": str(out_path), "size": [S * 3, S + header]}


def draw_measured_preview(tpose_path: Path, fit: dict[str, Any], out_path: Path) -> None:
    im = Image.open(tpose_path).convert("RGB")
    draw = ImageDraw.Draw(im)
    w, _ = im.size
    lm = fit["landmarks_px"]
    lines = [
        ("CROWN", lm["crown_y"], (220, 40, 90)),
        ("NECK/CHIN", lm["neck_y"], (230, 130, 20)),
        ("SHOULDER/T-ARM", lm["shoulder_y"], (30, 150, 220)),
        ("CROTCH/HIP", lm["crotch_y"], (40, 170, 90)),
        ("SOLE", lm["sole_y"], (130, 60, 210)),
    ]
    for label, y, col in lines:
        draw.line([(0, y), (w, y)], fill=col, width=3)
        draw.rectangle([16, max(4, y - 26), 270, max(30, y - 2)], fill=col)
        draw.text((24, max(8, y - 22)), f"{label} (y={y})", fill=(255, 255, 255))
    summary = (
        f"Heads~{fit['ratios']['effective_head_ratio']} | "
        f"Preset={fit['closest_preset']} | H={fit['recommended_height_cm']}cm"
    )
    draw.rectangle([16, 16, 680, 56], fill=(24, 24, 34))
    draw.text((28, 28), summary, fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)


def render_tpose_match_review(design_tpose: Path, base_front: Path, out_path: Path) -> dict[str, Any]:
    """Create 3-panel visual alignment sheet: [Design T-Pose | VRoid Base | 50/50 Overlay].

    Aligns VRoid's BALD skull top ~1.5% below the design's HAIR crown so bare skull sits
    inside the hair dome instead of towering over it, and draws explicit measured landmark guides.
    """
    H = 1024
    W = 768
    target_hair_crown = 220
    target_sole = 960
    bare_skull_inset_frac = 0.015
    target_bare_crown = target_hair_crown + int(round((target_sole - target_hair_crown) * bare_skull_inset_frac))

    design_fit = measure_tpose_proportions(design_tpose, has_tall_ears=True)
    d_lm = design_fit["landmarks_px"]

    def crop_normalize(p: Path, has_ears: bool, t_crown: int, explicit_crown: int | None = None, explicit_sole: int | None = None) -> tuple[Image.Image, dict[str, int]]:
        im = Image.open(p).convert("RGB")
        mask = _foreground_mask(im)
        ys = np.flatnonzero(mask.any(axis=1))
        xs = np.flatnonzero(mask.any(axis=0))
        if ys.size < 20 or xs.size < 20:
            return im.resize((W, H), Image.Resampling.LANCZOS), {"crown": t_crown, "sole": target_sole}
        top_all = int(ys[0])
        sole_y = explicit_sole if explicit_sole is not None else int(ys[-1])
        widths, xmins, xmaxs = _clean_row_spans(mask)
        cx = float(np.median(0.5 * (xmins[ys] + xmaxs[ys])))
        crown_y = explicit_crown if explicit_crown is not None else top_all
        if explicit_crown is None and has_ears:
            arm_lo = top_all + int((sole_y - top_all) * 0.16)
            arm_hi = top_all + int((sole_y - top_all) * 0.56)
            sh_y = arm_lo + int(np.argmax(widths[arm_lo:arm_hi])) if arm_hi > arm_lo else top_all + int((sole_y - top_all) * 0.32)
            span = max(float(widths[sh_y]), 40.0)
            c0, c1 = max(0, int(cx) - max(6, int(span * 0.040))), min(im.width, int(cx) + max(6, int(span * 0.040)))
            for y in range(top_all, max(top_all + 1, sh_y - 5)):
                if all(mask[yy, c0:c1].mean() > 0.72 and widths[yy] > span * 0.14 for yy in range(y, y + 5)):
                    crown_y = y
                    break

        body_h = max(sole_y - crown_y, 1)
        scale = float(target_sole - t_crown) / float(body_h)
        new_w = max(1, int(round(im.width * scale)))
        new_h = max(1, int(round(im.height * scale)))
        scaled = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (W, H), (236, 236, 240))
        paste_x = int(round(W * 0.5 - cx * scale))
        paste_y = int(round(target_sole - sole_y * scale))
        canvas.paste(scaled, (paste_x, paste_y))
        return canvas, {"crown": t_crown, "sole": target_sole}

    p_design, _ = crop_normalize(
        design_tpose,
        has_ears=True,
        t_crown=target_hair_crown,
        explicit_crown=int(d_lm["crown_y"]),
        explicit_sole=int(d_lm["sole_y"]),
    )
    p_base, _ = crop_normalize(base_front, has_ears=False, t_crown=target_bare_crown)
    p_overlay = Image.blend(p_design, p_base, 0.50)

    sheet = Image.new("RGB", (W * 3, H + 48), (24, 24, 32))
    sheet.paste(p_design, (0, 48))
    sheet.paste(p_base, (W, 48))
    sheet.paste(p_overlay, (W * 2, 48))
    draw = ImageDraw.Draw(sheet)

    titles = [
        f"1. DESIGN T-POSE ({design_fit['ratios']['effective_head_ratio']} Hair-Heads)",
        "2. VROID BALD BASE (Skull Inset -1.5%)",
        "3. 50/50 ALIGNMENT OVERLAY",
    ]
    for i, t in enumerate(titles):
        draw.text((i * W + 24, 14), t, fill=(245, 245, 250))

    # Draw explicit measured horizontal guides: HAIR_CROWN, BARE_SKULL, CHIN, SHOULDER_ARM, CROTCH, SOLE
    c_y, s_y = target_hair_crown + 48, target_sole + 48
    d_body_h = max(float(d_lm["body_h"]), 1.0)
    chin_frac = float(d_lm["neck_y"] - d_lm["crown_y"]) / d_body_h
    sh_frac = float(d_lm["shoulder_y"] - d_lm["crown_y"]) / d_body_h
    cr_frac = float(d_lm["crotch_y"] - d_lm["crown_y"]) / d_body_h
    guide_specs = [
        ("HAIR_CROWN", 0.0, (220, 45, 95)),
        ("BARE_SKULL", bare_skull_inset_frac, (240, 120, 165)),
        ("CHIN", chin_frac, (235, 145, 25)),
        ("SHOULDER_ARM", sh_frac, (35, 155, 225)),
        ("CROTCH", cr_frac, (45, 175, 95)),
        ("SOLE", 1.0, (145, 70, 215)),
    ]
    for label, frac, col in guide_specs:
        y = int(round(c_y + (s_y - c_y) * frac))
        draw.line([(0, y), (W * 3, y)], fill=col, width=2)
        draw.rectangle([8, max(50, y - 16), 130, max(66, y - 1)], fill=col)
        draw.text((12, max(52, y - 14)), label, fill=(255, 255, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return {
        "ok": True,
        "review_image": str(out_path),
        "design_tpose": str(design_tpose),
        "base_front": str(base_front),
        "design_ratios": design_fit["ratios"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0 T-pose reference generator, proportion solver & VRoid matcher.")
    parser.add_argument("--mode", choices=("generate", "measure", "compare"), required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--slug", default="avatar")
    parser.add_argument("--design-sheet", type=Path, default=None)
    parser.add_argument("--extra-refs", type=Path, nargs="*", default=[])
    parser.add_argument("--description", default="")
    parser.add_argument("--has-tall-ears", action="store_true", default=True)
    parser.add_argument("--no-tall-ears", dest="has_tall_ears", action="store_false")
    parser.add_argument("--reuse", action="store_true", default=True)
    parser.add_argument("--no-reuse", dest="reuse", action="store_false")
    args = parser.parse_args()

    workdir = args.workdir.resolve()
    inputs_dir = workdir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    tpose_png = inputs_dir / "design_tpose_ref.png"
    measured_png = inputs_dir / "design_tpose_measured.png"
    fit_json = inputs_dir / "tpose_proportion_fit.json"

    if args.mode == "compare":
        base_front = workdir / "stage0_views" / "base_body_front.png"
        if not tpose_png.is_file() or not base_front.is_file():
            raise FileNotFoundError(f"Need both {tpose_png} and {base_front}")
        out_png = workdir / "stage0_tpose_match_review.png"
        res = render_tpose_match_review(tpose_png, base_front, out_png)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "generate":
        env = load_env()
        spec_path = workdir / "character_spec.json"
        spec = load_json(spec_path, {}) if spec_path.is_file() else {}
        ds = args.design_sheet or (Path(spec["design_sheet"]) if spec.get("design_sheet") else None)
        if not ds or not ds.is_file():
            raise FileNotFoundError(f"Valid --design-sheet is required (got: {ds})")
        refs = [ds.resolve(), *[p.resolve() for p in args.extra_refs if p.is_file()]]
        desc = (args.description or spec.get("design_description") or "").strip()
        prompt = check_prompt_limit(
            "design_tpose_ref",
            (
                "Create ONE single centered straight-on orthographic FRONT full-body T-POSE turnaround image of the exact character in image[1]"
                + (" wearing the outfit/details from the reference image(s)" if len(refs) > 1 else "")
                + ". PRESERVE the EXACT head-to-body ratio, leg length, torso length, and stylized proportions of image[1] — do NOT stretch the legs or shrink the head. "
                "Pose strictly in symmetrical horizontal T-POSE: both arms straight out horizontally at 90 degrees, palms facing down with all five fingers relaxed and straight, legs straight standing side-by-side with a small clean gap between boots/feet, looking straight forward. "
                "AVATAR-ONLY FOCUS: completely remove ALL handheld items, weapons, axes, books, staffs, bags, floating companions/pets/mascots, detached floating stars/sparkles/magic VFX, and background props from image[1]; keep BOTH hands completely empty and open, focusing strictly on the avatar's own body, hair, and wearable outfit. "
                + (f"Design details: {desc} " if desc else "")
                + FRAME_CLAUSE
                + " ONE single centered character ONLY: no multi-view grid, no side or back views, no extra panels, no text."
            ),
        )
        step_dir = inputs_dir / "tpose_ref_gen"
        generate_image_step(
            env,
            step_dir,
            tpose_png,
            refs,
            prompt,
            f"{args.slug}_design_tpose_ref",
            {"turnaround_model": "chat_image_2.5_sunburst", "turnaround_size": "2048x2048", "turnaround_quality": "high"},
            reuse=args.reuse,
            dry_run=False,
        )

    if not tpose_png.is_file():
        raise FileNotFoundError(f"Missing {tpose_png}")

    fit = measure_tpose_proportions(tpose_png, has_tall_ears=args.has_tall_ears)
    fit["design_tpose_ref"] = str(tpose_png)
    fit["measured_preview"] = str(measured_png)
    draw_measured_preview(tpose_png, fit, measured_png)
    write_json(fit_json, fit)

    # If Stage 0 base_body_front.png already exists, also generate comparison immediately!
    compare_img = None
    base_front = workdir / "stage0_views" / "base_body_front.png"
    if base_front.is_file():
        out_png = workdir / "stage0_tpose_match_review.png"
        render_tpose_match_review(tpose_png, base_front, out_png)
        compare_img = str(out_png)
        fit["tpose_match_review"] = compare_img

    print(json.dumps(fit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
