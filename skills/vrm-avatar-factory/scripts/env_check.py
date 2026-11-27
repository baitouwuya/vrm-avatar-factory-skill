#!/usr/bin/env python3
"""One-shot host environment probe for the vrm-avatar-factory skill.

Detects Blender, vrm-ctl/vroid-ctl, Node.js, tripo-cli, Python (with Pillow/NumPy),
FFmpeg, and Warudo ONCE, then writes `skills/vrm-avatar-factory/config/env.json`
so downstream scripts never repeat environment discovery.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_OUT = SKILL_ROOT / "config" / "env.json"


def _first_existing(candidates: list[str | Path | None]) -> str | None:
    for item in candidates:
        if not item:
            continue
        p = Path(str(item)).expanduser()
        if p.is_file() or p.is_dir():
            return str(p.resolve()).replace("\\", "/")
    return None


def _probe_version(cmd: list[str]) -> str | None:
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        out = (cp.stdout or cp.stderr or "").strip().splitlines()
        return out[0].strip() if out else None
    except Exception:
        return None


def probe_host() -> dict:
    blender = _first_existing([
        os.environ.get("BLENDER_PATH"),
        shutil.which("blender"),
        r"C:\Programs\Blender\blender-5.3.0-windows-x64\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ])

    vroid_ctl = _first_existing([
        os.environ.get("VRM_CTL_PATH"),
        os.environ.get("VROID_CTL_PATH"),
        shutil.which("vrm-ctl"),
        shutil.which("vroid-ctl"),
    ])

    node = _first_existing([
        os.environ.get("NODE_PATH"),
        shutil.which("node"),
        r"C:\Programs\Node.js\current\node.exe",
        r"C:\Program Files\nodejs\node.exe",
    ])

    tripo_cli = _first_existing([
        os.environ.get("TRIPO_CLI_JS"),
        shutil.which("tripo"),
        r"D:\Environments\Node\global\node_modules\tripo-cli\dist\cli.js",
        Path.home() / "AppData/Roaming/npm/node_modules/tripo-cli/dist/cli.js",
        "/usr/local/lib/node_modules/tripo-cli/dist/cli.js",
    ])

    warudo = _first_existing([
        os.environ.get("WARUDO_ROOT"),
        r"C:\Programs\Steam\steamapps\common\Warudo",
        r"C:\Program Files (x86)\Steam\steamapps\common\Warudo",
    ])

    ffmpeg = _first_existing([os.environ.get("FFMPEG_PATH"), shutil.which("ffmpeg")])
    python_exe = str(Path(sys.executable).resolve()).replace("\\", "/")

    pillow_ok = True
    numpy_ok = True
    try:
        import PIL  # noqa: F401
    except Exception:
        pillow_ok = False
    try:
        import numpy  # noqa: F401
    except Exception:
        numpy_ok = False

    env_data = {
        "project_root": str(SKILL_ROOT.resolve()).replace("\\", "/"),
        "blender": blender or "",
        "vroid_ctl": vroid_ctl or "",
        "node": node or "",
        "tripo_cli": tripo_cli or "",
        "python": python_exe,
        "warudo": warudo or "",
        "ffmpeg": ffmpeg or "",
        "checks": {
            "python_pillow": pillow_ok,
            "python_numpy": numpy_ok,
            "blender_version": _probe_version([blender, "--version"]) if blender else None,
            "node_version": _probe_version([node, "--version"]) if node else None,
            "vroid_ctl_version": _probe_version([vroid_ctl, "--version"]) if vroid_ctl else None,
        },
    }
    return env_data


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe local VRM Avatar Factory toolchain and write config/env.json.")
    parser.add_argument("--out", type=Path, default=DEFAULT_ENV_OUT, help="Destination env.json path.")
    parser.add_argument("--dry-run", action="store_true", help="Print detected paths without writing env.json.")
    args = parser.parse_args()

    data = probe_host()
    required_missing = [k for k in ("blender", "node", "python") if not data.get(k)]
    if not data["checks"]["python_pillow"] or not data["checks"]["python_numpy"]:
        required_missing.append("pillow/numpy")

    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "ok": len(required_missing) == 0,
        "env_file": str(args.out.resolve()).replace("\\", "/"),
        "required_missing": required_missing,
        "optional_missing": [k for k in ("vroid_ctl", "tripo_cli", "warudo", "ffmpeg") if not data.get(k)],
        "detected": data,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
