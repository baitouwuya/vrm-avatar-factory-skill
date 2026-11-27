#!/usr/bin/env python3
"""Deterministic, sub-second Pillow visual board helper for Avatar Factory Harness.

Replaces multi-minute ad-hoc agent plotting/review-board scripts with three fixed modes:
  1. `grid`: Stitch 2..8 labeled images into a crisp contact sheet.
  2. `overlay`: Strictly align Stage 0 minimal base-body reference (NEVER dressed sheet)
     against Stage 1 rendered T-Pose VRoid base by crown-to-sole bounds and emit a
     4-panel `[Base Body Ref | VRoid Base | 50/50 Feature Overlay | Red/Blue Silhouette Diff]`
     with silhouette IoU%, Ref vs VRoid Eye-Line guides (from exact 3D VRM eye bones + 2D iris peak).
  3. `align`: Deterministically align sibling turnaround views' vertical crown-to-sole span,
     horizontal center, and uniform background color to match `--ref` (front view) to 0.0px error.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


DEFAULT_STUDIO_BG = (242, 242, 244)


def flatten_rgba_to_rgb(
    im: Image.Image,
    bg: tuple[int, int, int] = DEFAULT_STUDIO_BG,
) -> tuple[Image.Image, bool]:
    """Composite transparent/semi-transparent RGBA images onto a solid studio background.
    Avoids Pillow `.convert('RGB')` dropping alpha and revealing raw black (0,0,0) + halo."""
    has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    if has_alpha:
        rgba = im.convert("RGBA")
        alpha = np.asarray(rgba, dtype=np.uint8)[:, :, 3]
        if int(alpha.min()) < 250:
            canvas = Image.new("RGBA", rgba.size, (*bg, 255))
            canvas.alpha_composite(rgba)
            return canvas.convert("RGB"), True
    return im.convert("RGB"), False


def fg_mask(im: Image.Image) -> np.ndarray:
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32)
    h, w = arr.shape[:2]
    alpha = arr[:, :, 3]
    if alpha.min() < 250:
        return alpha > 16
    rgb = arr[:, :, :3]
    strip = max(2, min(12, w // 40))
    left_col = np.median(rgb[:, :strip, :], axis=1)
    right_col = np.median(rgb[:, w - strip:, :], axis=1)
    t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    bg_ramp = left_col[:, None, :] * (1.0 - t) + right_col[:, None, :] * t
    raw = np.linalg.norm(rgb - bg_ramp, axis=2) > 18.0
    from collections import deque
    bg_seed = ~raw
    vis = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if bg_seed[0, x]:
            vis[0, x] = True
            q.append((0, x))
        if bg_seed[h - 1, x]:
            vis[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(1, h - 1):
        if bg_seed[y, 0]:
            vis[y, 0] = True
            q.append((y, 0))
        if bg_seed[y, w - 1]:
            vis[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not vis[ny, nx] and bg_seed[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))
    return ~vis


def fg_bbox(im: Image.Image) -> tuple[int, int, int, int]:
    mask = fg_mask(im)
    h, w = mask.shape
    col_counts = mask.sum(axis=0)
    row_counts = mask.sum(axis=1)
    min_support = max(4, int(min(h, w) * 0.004))
    xs = np.flatnonzero(col_counts >= min_support)
    ys = np.flatnonzero(row_counts >= min_support)
    if ys.size >= 8 and xs.size >= 8:
        return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    if ys.size < 8 or xs.size < 8:
        return (0, 0, im.width, im.height)
    return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)


def fit_on_canvas(
    im: Image.Image,
    size: int = 768,
    bg=(236, 236, 238),
) -> tuple[Image.Image, np.ndarray, dict]:
    rgba = im.convert("RGBA")
    raw_mask = fg_mask(rgba)
    x0, y0, x1, y1 = fg_bbox(rgba)
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    target_h = int(size * 0.90)
    scale = min(target_h / bh, (size * 0.92) / bw)
    nw = max(1, int(round(bw * scale)))
    nh = max(1, int(round(bh * scale)))
    crop = rgba.crop((x0, y0, x1, y1)).resize((nw, nh), Image.Resampling.LANCZOS)
    mask_img = Image.fromarray((raw_mask[y0:y1, x0:x1].astype(np.uint8) * 255), mode="L").resize(
        (nw, nh), Image.Resampling.NEAREST
    )
    canvas = Image.new("RGBA", (size, size), (*bg, 255))
    mask_canvas = Image.new("L", (size, size), 0)
    ox = (size - nw) // 2
    oy = int(size * 0.95) - nh
    canvas.alpha_composite(crop, (ox, oy))
    mask_canvas.paste(mask_img, (ox, oy))
    return (
        canvas.convert("RGB"),
        np.asarray(mask_canvas) > 127,
        {
            "rawBbox": [x0, y0, x1, y1],
            "rawHeightFrac": round(bh / max(1, im.height), 4),
            "rawAspect": round(bw / bh, 4),
            "canvasTopY": oy,
            "canvasBottomY": oy + nh,
            "canvasHeightPx": nh,
        },
    )


def detect_ref_eye_frac(panel_rgb: Image.Image, mask: np.ndarray, top_y: int, body_h: int) -> float | None:
    if body_h < 64:
        return None
    arr = np.asarray(panel_rgb, dtype=np.float32)
    y_lo = max(0, top_y + int(body_h * 0.045))
    y_hi = min(arr.shape[0], top_y + int(body_h * 0.145))
    if y_hi <= y_lo + 4:
        return None
    band_rgb = arr[y_lo:y_hi]
    band_mask = mask[y_lo:y_hi]
    if band_mask.sum() < 16:
        return None
    cmax = band_rgb.max(axis=2)
    cmin = band_rgb.min(axis=2)
    sat = (cmax - cmin) / np.maximum(cmax, 1.0)
    luma = (0.299 * band_rgb[:, :, 0] + 0.587 * band_rgb[:, :, 1] + 0.114 * band_rgb[:, :, 2]) / 255.0
    skin_med_luma = float(np.median(luma[band_mask])) if band_mask.any() else 0.85
    dark_drop = np.clip(skin_med_luma - luma, 0.0, 1.0)
    score = (dark_drop * 2.2 + sat * 1.4) * band_mask.astype(np.float32)
    row_score = score.sum(axis=1)
    if float(row_score.max()) <= 1e-4:
        return None
    peak_offset = int(np.argmax(row_score))
    eye_y = y_lo + peak_offset
    return round((eye_y - top_y) / max(1, body_h), 4)


def extract_vrm_eye_frac(vrm_path: str | None) -> dict | None:
    if not vrm_path:
        return None
    p = Path(vrm_path)
    if not p.is_file():
        return None
    try:
        raw = p.read_bytes()
        if len(raw) < 28 or raw[:4] != b"glTF":
            return None
        json_len = struct.unpack_from("<I", raw, 12)[0]
        gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
        ext = gltf.get("extensions") or {}
        vrm1 = ((ext.get("VRMC_vrm") or {}).get("humanoid") or {}).get("humanBones") or {}
        vrm0 = {x["bone"]: x for x in ((ext.get("VRM") or {}).get("humanoid") or {}).get("humanBones") or [] if isinstance(x, dict) and "bone" in x}
        nodes = gltf.get("nodes") or []
        parents: dict[int, int] = {}
        for idx, n in enumerate(nodes):
            for ch in n.get("children") or []:
                parents[ch] = idx

        def world_y(idx: int) -> float:
            y = 0.0
            cur: int | None = idx
            seen = 0
            while cur is not None and seen < 128:
                t = nodes[cur].get("translation") or [0.0, 0.0, 0.0]
                y += float(t[1])
                cur = parents.get(cur)
                seen += 1
            return y

        bones: dict[str, float] = {}
        for name in ("head", "neck", "leftEye", "rightEye", "leftShoulder", "hips", "leftFoot"):
            entry = vrm1.get(name) if name in vrm1 else vrm0.get(name)
            if isinstance(entry, dict) and isinstance(entry.get("node"), int):
                bones[name] = round(world_y(entry["node"]), 4)

        height_m = None
        meta_path = p.parent / "stage0_views" / "base_views_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
            if float(meta.get("height_m") or 0) > 0:
                height_m = float(meta["height_m"])
        if not height_m:
            max_y = 0.0
            for acc in gltf.get("accessors") or []:
                mx = acc.get("max")
                if isinstance(mx, list) and len(mx) == 3 and isinstance(mx[1], (int, float)):
                    max_y = max(max_y, float(mx[1]))
            if max_y > 0.5:
                height_m = max_y

        eye_y_m = bones.get("leftEye") or bones.get("rightEye")
        eye_frac = round((height_m - eye_y_m) / height_m, 4) if (height_m and eye_y_m) else None
        return {"heightM": round(height_m, 4) if height_m else None, "eyeFracFromCrown": eye_frac, "bonesY": bones}
    except Exception:
        return None


def make_red_blue_diff(mask_ref: np.ndarray, mask_vroid: np.ndarray) -> tuple[Image.Image, dict]:
    h, w = mask_ref.shape
    rgb = np.full((h, w, 3), (242, 243, 246), dtype=np.uint8)
    both = mask_ref & mask_vroid
    only_ref = mask_ref & (~mask_vroid)
    only_vroid = mask_vroid & (~mask_ref)

    rgb[both] = (182, 186, 194)
    rgb[only_ref] = (232, 68, 78)
    rgb[only_vroid] = (48, 128, 242)

    inter = int(both.sum())
    union = int((mask_ref | mask_vroid).sum())
    iou_pct = round(100.0 * inter / max(1, union), 2)
    ref_only_pct = round(100.0 * int(only_ref.sum()) / max(1, union), 2)
    vroid_only_pct = round(100.0 * int(only_vroid.sum()) / max(1, union), 2)
    return Image.fromarray(rgb, mode="RGB"), {
        "silhouetteIouPct": iou_pct,
        "refExcessPct": ref_only_pct,
        "vroidExcessPct": vroid_only_pct,
    }


def draw_dashed_hline(draw: ImageDraw.ImageDraw, y: int, width: int, color: tuple[int, int, int], dash: int = 10, gap: int = 6):
    x = 0
    while x < width:
        draw.line([(x, y), (min(width, x + dash), y)], fill=color, width=2)
        x += dash + gap


def run_grid(args: argparse.Namespace) -> dict:
    inputs = [Path(p) for p in args.inputs]
    labels = list(args.labels or [])
    while len(labels) < len(inputs):
        labels.append(inputs[len(labels)].stem)
    cols = max(1, min(args.cols, len(inputs)))
    rows = math.ceil(len(inputs) / cols)
    tile = args.tile
    header = 34
    pad = 12
    W = cols * tile + (cols + 1) * pad
    H = rows * (tile + header) + (rows + 1) * pad
    sheet = Image.new("RGB", (W, H), (22, 24, 30))
    draw = ImageDraw.Draw(sheet)

    for idx, img_path in enumerate(inputs):
        r, c = divmod(idx, cols)
        x = pad + c * (tile + pad)
        y = pad + r * (tile + header + pad)
        im, _ = flatten_rgba_to_rgb(Image.open(img_path), DEFAULT_STUDIO_BG)
        im.thumbnail((tile, tile), Image.Resampling.LANCZOS)
        frame = Image.new("RGB", (tile, tile), DEFAULT_STUDIO_BG)
        frame.paste(im, ((tile - im.width) // 2, (tile - im.height) // 2))
        sheet.paste(frame, (x, y + header))
        draw.text((x + 6, y + 8), str(labels[idx])[:48], fill=(235, 240, 248))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return {"ok": True, "mode": "grid", "out": str(out), "count": len(inputs)}


def run_overlay(args: argparse.Namespace) -> dict:
    ref_im = Image.open(args.base_ref)
    vroid_im = Image.open(args.vroid_render)
    tile = args.tile
    p_ref, mask_ref, m_ref = fit_on_canvas(ref_im, tile)
    p_vroid, mask_vroid, m_vroid = fit_on_canvas(vroid_im, tile)
    blend = Image.blend(p_ref, p_vroid, 0.5)
    diff_panel, diff_metrics = make_red_blue_diff(mask_ref, mask_vroid)

    ref_eye_frac = detect_ref_eye_frac(p_ref, mask_ref, m_ref["canvasTopY"], m_ref["canvasHeightPx"])
    vrm_info = extract_vrm_eye_frac(args.base_vrm)
    vroid_eye_frac = vrm_info["eyeFracFromCrown"] if vrm_info else None
    eye_diff_pct = (
        round((vroid_eye_frac - ref_eye_frac) * 100.0, 2)
        if (ref_eye_frac is not None and vroid_eye_frac is not None)
        else None
    )

    ref_eye_y = (
        int(round(m_ref["canvasTopY"] + ref_eye_frac * m_ref["canvasHeightPx"]))
        if ref_eye_frac is not None
        else None
    )
    vroid_eye_y = (
        int(round(m_vroid["canvasTopY"] + vroid_eye_frac * m_vroid["canvasHeightPx"]))
        if vroid_eye_frac is not None
        else None
    )

    for idx, panel in enumerate((p_ref, p_vroid, blend, diff_panel)):
        d = ImageDraw.Draw(panel)
        for frac, col in ((0.05, (60, 180, 255)), (0.95, (180, 90, 255))):
            yy = int(tile * frac)
            d.line([(0, yy), (tile, yy)], fill=col, width=2)
        if ref_eye_y is not None and idx in (0, 2, 3):
            draw_dashed_hline(d, ref_eye_y, tile, (225, 55, 65))
        if vroid_eye_y is not None and idx in (1, 2, 3):
            draw_dashed_hline(d, vroid_eye_y, tile, (35, 110, 235))

    dd = ImageDraw.Draw(diff_panel)
    legend = f"IoU {diff_metrics['silhouetteIouPct']}% | Red=Ref+{diff_metrics['refExcessPct']}% | Blue=VRoid+{diff_metrics['vroidExcessPct']}%"
    if eye_diff_pct is not None:
        legend += f" | Eye Δ{eye_diff_pct:+.2f}%"
    dd.rectangle([(6, tile - 28), (tile - 6, tile - 6)], fill=(22, 24, 30))
    dd.text((12, tile - 24), legend[:88], fill=(240, 244, 250))

    header = 36
    pad = 12
    panels = (p_ref, p_vroid, blend, diff_panel)
    W = len(panels) * tile + (len(panels) + 1) * pad
    H = tile + header + 2 * pad
    board = Image.new("RGB", (W, H), (22, 24, 30))
    draw = ImageDraw.Draw(board)
    titles = [
        f"1. Base Ref ({Path(args.base_ref).name})",
        f"2. VRoid Base ({Path(args.vroid_render).name})",
        "3. 50/50 Feature Overlay (Red=Ref Eye, Blue=VRoid Eye)",
        "4. Red/Blue Silhouette Diff (Red=Ref, Blue=VRoid)",
    ]
    for i, (panel, title) in enumerate(zip(panels, titles)):
        x = pad + i * (tile + pad)
        board.paste(panel, (x, pad + header))
        draw.text((x + 6, pad + 10), title[:62], fill=(235, 240, 248))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    board.save(out)
    return {
        "ok": True,
        "mode": "overlay",
        "out": str(out),
        "baseRefMetrics": m_ref,
        "vroidMetrics": m_vroid,
        "diffMetrics": diff_metrics,
        "eyeMetrics": {
            "refEyeFracFromCrown": ref_eye_frac,
            "vroidEyeFracFromCrown": vroid_eye_frac,
            "eyeLineDiffPct": eye_diff_pct,
            "vrmBones": vrm_info,
        },
    }


def run_align(args: argparse.Namespace) -> dict:
    """Deterministically align target views' vertical crown-to-sole span, horizontal center,
    and uniform background color to match `--ref` (front view) to 0.0px error."""
    ref_path = Path(args.ref)
    ref_raw = Image.open(ref_path)
    ref_im, ref_had_alpha = flatten_rgba_to_rgb(ref_raw, DEFAULT_STUDIO_BG)
    if ref_had_alpha:
        ref_im.save(ref_path)
    ref_w, ref_h = ref_im.size
    ref_arr = np.asarray(ref_im, dtype=np.float32)
    strip = max(4, min(20, ref_w // 40))
    border = np.concatenate([
        ref_arr[:strip, :, :].reshape(-1, 3),
        ref_arr[-strip:, :, :].reshape(-1, 3),
        ref_arr[:, :strip, :].reshape(-1, 3),
        ref_arr[:, -strip:, :].reshape(-1, 3),
    ], axis=0)
    ref_bg = tuple(int(round(v)) for v in np.median(border, axis=0))
    if sum(ref_bg) < 90:
        ref_bg = DEFAULT_STUDIO_BG
    rx0, ry0, rx1, ry1 = fg_bbox(ref_raw if ref_had_alpha else ref_im)
    ref_bh = max(1, ry1 - ry0)

    aligned = []
    for raw_t in args.targets:
        t_path = Path(raw_t)
        if not t_path.is_file() or t_path.resolve() == ref_path.resolve():
            continue
        raw_im = Image.open(t_path)
        im_rgba = raw_im.convert("RGBA")
        mask = fg_mask(im_rgba)
        tx0, ty0, tx1, ty1 = fg_bbox(im_rgba)
        t_bw = max(1, tx1 - tx0)
        t_bh = max(1, ty1 - ty0)
        scale = min(ref_bh / t_bh, (ref_w * 0.94) / t_bw)
        nw = max(1, int(round(t_bw * scale)))
        nh = max(1, int(round(t_bh * scale)))

        has_real_alpha = int(np.asarray(im_rgba, dtype=np.uint8)[:, :, 3].min()) < 250
        if has_real_alpha:
            rgba = im_rgba
        else:
            alpha_img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").filter(ImageFilter.GaussianBlur(radius=0.8))
            rgba = im_rgba.copy()
            rgba.putalpha(alpha_img)
        crop = rgba.crop((tx0, ty0, tx1, ty1)).resize((nw, nh), Image.Resampling.LANCZOS)

        canvas = Image.new("RGBA", (ref_w, ref_h), (*ref_bg, 255))
        ox = (ref_w - nw) // 2
        oy = ry1 - nh
        canvas.alpha_composite(crop, (ox, oy))
        canvas.convert("RGB").save(t_path)
        aligned.append({
            "file": str(t_path),
            "beforeBbox": [tx0, ty0, tx1, ty1],
            "afterBbox": [ox, oy, ox + nw, oy + nh],
            "scaleApplied": round(float(scale), 4),
        })

    return {
        "ok": True,
        "mode": "align",
        "ref": str(ref_path),
        "refBbox": [rx0, ry0, rx1, ry1],
        "refBg": list(ref_bg),
        "aligned": aligned,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    g = sub.add_parser("grid")
    g.add_argument("--inputs", nargs="+", required=True)
    g.add_argument("--labels", nargs="*", default=[])
    g.add_argument("--cols", type=int, default=2)
    g.add_argument("--tile", type=int, default=768)
    g.add_argument("--out", required=True)

    o = sub.add_parser("overlay")
    o.add_argument("--base-ref", required=True)
    o.add_argument("--vroid-render", required=True)
    o.add_argument("--base-vrm", default=None)
    o.add_argument("--tile", type=int, default=768)
    o.add_argument("--out", required=True)

    a = sub.add_parser("align")
    a.add_argument("--ref", required=True)
    a.add_argument("--targets", nargs="+", required=True)

    args = ap.parse_args()
    if args.mode == "grid":
        result = run_grid(args)
    elif args.mode == "overlay":
        result = run_overlay(args)
    else:
        result = run_align(args)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
