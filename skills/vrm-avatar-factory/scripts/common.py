"""Shared orchestration helpers for the VRM avatar factory.

This module intentionally has no Blender dependency. Blender-side scripts use
small local helpers because Blender's embedded Python does not ship Pillow.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from PIL import Image, ImageDraw, ImageFont
except ModuleNotFoundError:  # Blender's embedded Python does not ship Pillow.
    Image = ImageDraw = ImageFont = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / "config" / "env.json"


def load_env(path: Path | str = ENV_PATH) -> dict[str, Any]:
    """Load and normalize the checked-in host paths."""
    env_path = Path(path)
    if not env_path.is_file():
        probe_script = PROJECT_ROOT / "scripts" / "env_check.py"
        raise FileNotFoundError(
            f"Host environment config not found: {env_path}\n"
            f"Run first-time probe/bootstrap first:\n"
            f"  python \"{probe_script}\" --route full_new --bootstrap\n"
            f"(or without --bootstrap for a read-only check; use --route reoutfit or --route qa_only if skipping VRoid)."
        )
    raw = json.loads(env_path.read_text(encoding="utf-8"))
    raw.setdefault("project_root", str(PROJECT_ROOT).replace("\\", "/"))
    for key, value in list(raw.items()):
        if key in {"project_root", "blender", "vroid_studio", "vroid_ctl", "node", "tripo_cli", "python", "warudo", "ffmpeg", "ffprobe"}:
            raw[key] = Path(value) if value else ""
    raw["project_root"] = Path(raw["project_root"])
    return raw


def load_json(path: Path | str, default: Any = None) -> Any:
    p = Path(path)
    if not p.is_file():
        if default is not None:
            return default
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8-sig"))


def write_json(path: Path | str, value: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return p


def slug_from_spec(spec: Mapping[str, Any]) -> str:
    return str(spec.get("slug") or spec.get("id") or "avatar").strip()


def validate_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate only the stable contract; preserve optional project fields."""
    required = ("slug", "gender", "height_cm", "modules")
    missing = [key for key in required if key not in spec]
    if missing:
        raise ValueError(f"character spec missing required keys: {', '.join(missing)}")
    gender = str(spec["gender"]).lower()
    if gender not in {"female", "male", "f00", "m00"}:
        raise ValueError("spec.gender must be female, male, F00, or M00")
    if float(spec["height_cm"]) <= 0:
        raise ValueError("spec.height_cm must be positive")
    if not isinstance(spec["modules"], list):
        raise ValueError("spec.modules must be a list")
    normalized = dict(spec)
    normalized["gender"] = "female" if gender in {"female", "f00"} else "male"
    normalized["height_cm"] = float(spec["height_cm"])
    normalized.setdefault("params", {})
    normalized.setdefault("colors", {})
    normalized.setdefault("clear_presets", [])
    normalized.setdefault("innerwear_slots", ["InnerTop", "InnerBottom"])
    normalized.setdefault("fit_overrides", {})
    normalized.setdefault("physics_spec", {})
    return normalized


def load_spec(path: Path | str) -> dict[str, Any]:
    return validate_spec(load_json(path))


def ensure_workdir(path: Path | str) -> Path:
    p = Path(path).resolve()
    p.mkdir(parents=True, exist_ok=True)
    (p / "logs").mkdir(exist_ok=True)
    return p


def quote_command(args: Sequence[Any]) -> str:
    return " ".join(shlex.quote(str(arg)) for arg in args)


@dataclass
class CommandResult:
    args: list[str]
    returncode: int
    stdout: str
    stderr: str
    started_at: float
    finished_at: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def combined(self) -> str:
        return (self.stdout + "\n" + self.stderr).strip()

    def json_lines(self) -> list[Any]:
        values: list[Any] = []
        for line in self.stdout.splitlines():
            try:
                values.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return values

    def last_json(self) -> Any:
        text = self.stdout.strip()
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
        values = self.json_lines()
        if not values:
            raise ValueError(f"command returned no JSON: {quote_command(self.args)}\n{self.stdout}")
        return values[-1]


def run_command(
    args: Sequence[Any],
    *,
    cwd: Path | str | None = None,
    log_dir: Path | str | None = None,
    name: str | None = None,
    check: bool = True,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> CommandResult:
    """Run a command and persist exact argv/stdout/stderr when a log dir is supplied."""
    argv = [str(arg) for arg in args]
    started = time.time()
    proc = subprocess.run(
        argv,
        cwd=str(cwd) if cwd else None,
        env=dict(os.environ, **(dict(env) if env else {})),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    finished = time.time()
    result = CommandResult(argv, proc.returncode, proc.stdout, proc.stderr, started, finished)
    if log_dir:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        stem = name or "command"
        write_json(directory / f"{stem}.command.json", {
            "args": argv,
            "command": quote_command(argv),
            "cwd": str(Path(cwd).resolve()) if cwd else None,
            "returncode": result.returncode,
            "started_at": started,
            "finished_at": finished,
            "duration_seconds": round(finished - started, 3),
        })
        (directory / f"{stem}.stdout.log").write_text(result.stdout, encoding="utf-8")
        (directory / f"{stem}.stderr.log").write_text(result.stderr, encoding="utf-8")
    if check and not result.ok:
        raise subprocess.CalledProcessError(result.returncode, argv, result.stdout, result.stderr)
    return result


def _font(size: int) -> ImageFont.ImageFont:
    _require_pillow()
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def stitch_contact_sheet(
    tiles: Sequence[Path | str],
    output: Path | str,
    *,
    labels: Sequence[str] | None = None,
    columns: int = 2,
    tile_size: tuple[int, int] | None = None,
    background: tuple[int, int, int] = (238, 240, 244),
    label_height: int = 42,
) -> Path:
    """Stitch PNG/JPEG tiles into a labeled, deterministic review board."""
    if Image is None:
        output_path = Path(output)
        manifest_path = output_path.with_suffix(".manifest.json")
        write_json(manifest_path, {
            "output": str(output_path),
            "tiles": [str(Path(tile)) for tile in tiles],
            "labels": list(labels) if labels is not None else None,
            "columns": columns,
            "tile_size": list(tile_size) if tile_size else None,
        })
        shared_python = load_env().get("python")
        if not shared_python or not Path(shared_python).is_file():
            raise RuntimeError("Pillow is required for external contact-sheet utilities; configured shared Python is unavailable")
        result = subprocess.run(
            [str(shared_python), str(PROJECT_ROOT / "tools" / "stitch_contact_sheet.py"), "--manifest", str(manifest_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode:
            raise RuntimeError(f"contact-sheet helper failed: {result.stderr or result.stdout}")
        return output_path
    _require_pillow()
    if not tiles:
        raise ValueError("cannot stitch an empty contact sheet")
    images = [Image.open(Path(tile)).convert("RGB") for tile in tiles]
    if tile_size:
        images = [image.copy() for image in images]
        for i, image in enumerate(images):
            image.thumbnail(tile_size, Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", tile_size, background)
            canvas.paste(image, ((tile_size[0] - image.width) // 2, (tile_size[1] - image.height) // 2))
            images[i] = canvas
    else:
        width = max(image.width for image in images)
        height = max(image.height for image in images)
        tile_size = (width, height)
    columns = max(1, int(columns))
    rows = (len(images) + columns - 1) // columns
    cell_w, cell_h = tile_size
    sheet = Image.new("RGB", (columns * cell_w, rows * (cell_h + label_height)), background)
    draw = ImageDraw.Draw(sheet)
    font = _font(max(14, min(28, cell_w // 28)))
    labels = list(labels or [Path(tile).stem for tile in tiles])
    for index, image in enumerate(images):
        x = (index % columns) * cell_w
        y = (index // columns) * (cell_h + label_height)
        sheet.paste(image, (x, y + label_height))
        draw.rectangle((x, y, x + cell_w, y + label_height), fill=(29, 36, 48))
        draw.text((x + 14, y + 10), labels[index], fill=(248, 250, 255), font=font)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep contact sheets crisp yet lightweight (<=1600px, <450 KB) to prevent agent image-context bloat
    max_width = 1600
    if sheet.width > max_width:
        new_h = max(1, int(round(sheet.height * (max_width / sheet.width))))
        sheet = sheet.resize((max_width, new_h), Image.Resampling.LANCZOS)
    sheet.save(out, "PNG", optimize=True)
    if out.stat().st_size > 450_000:
        quantized = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        quantized.save(out, "PNG", optimize=True)
    for target_w, colors in ((1400, 192), (1280, 160), (1152, 128)):
        if out.stat().st_size <= 450_000:
            break
        if sheet.width > target_w:
            nh = max(1, int(round(sheet.height * (target_w / sheet.width))))
            scaled = sheet.resize((target_w, nh), Image.Resampling.LANCZOS)
        else:
            scaled = sheet
        quantized = scaled.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        quantized.save(out, "PNG", optimize=True)
    for image in images:
        image.close()
    return out


def _require_pillow() -> None:
    if Image is None:
        raise RuntimeError("Pillow is required for external contact-sheet utilities; use the configured shared Python")


def add_common_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--env", type=Path, default=ENV_PATH, help="path to config/env.json")
    return parser
