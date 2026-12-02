#!/usr/bin/env python3
"""One-shot host environment probe and first-run bootstrap for vrm-avatar-factory.

Detects Python (Pillow/NumPy + optional Stage 4 capture packages), Blender,
VRM Add-on for Blender, Node.js, tripo-cli (+ Tripo auth status), VRoid Studio,
vrm-ctl/vroid-ctl, Warudo, and FFmpeg/ffprobe ONCE, then writes
`skills/vrm-avatar-factory/config/env.json`.

First-run onboarding modes:
  - Default (probe only): detect installed tools, write config/env.json, report
    missing items split into `auto_installable` vs `manual_required`.
  - `--install-silent`: silently install missing CLI/package tools that support
    unattended installation (Pillow/NumPy, VRM Add-on for Blender once Blender
    is installed, Node.js, tripo-cli, FFmpeg, and prebuilt vrm-ctl from GitHub
    Releases). NEVER auto-downloads Blender, VRoid Studio, or Warudo.
  - `--open-manual`: open Steam client deep links (`steam://store/<appid>`) or
    download pages for missing manual GUI apps (Blender, VRoid Studio, Warudo, etc.).
  - `--bootstrap`: shorthand for `--install-silent --open-manual`.

Stdout is always valid JSON; human-readable onboarding instructions go to stderr.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import webbrowser
import zipfile
from pathlib import Path
from typing import Any

SKILL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_OUT = SKILL_ROOT / "config" / "env.json"

VRM_ADDON_RELEASES_API = (
    "https://api.github.com/repos/saturday06/VRM-Addon-for-Blender/releases/latest"
)
VRM_CTL_RELEASES_API = (
    "https://api.github.com/repos/baitouwuya/vrm-ctl/releases/latest"
)

TOOL_CATALOG: dict[str, dict[str, Any]] = {
    "python_core": {
        "label": "Python packages (Pillow, NumPy)",
        "install_mode": "silent",
        "purpose": "Orchestration, image grids, overlays, proportion solver, and texture checks",
        "manual_url": "https://pypi.org/project/pillow/",
        "manual_hint": "Run: python -m pip install --upgrade pillow numpy",
    },
    "blender": {
        "label": "Blender (4.2+ / 5.x)",
        "install_mode": "manual_steam",
        "steam_appid": "365670",
        "steam_uri": "steam://store/365670",
        "steam_web_url": "https://store.steampowered.com/app/365670/",
        "manual_url": "https://store.steampowered.com/app/365670/",
        "fallback_url": "https://www.blender.org/download/",
        "purpose": "Headless fitting, stripping, rigging, SpringBone, MToon 1.0 & fresh-import QA",
        "manual_hint": "Please install Blender 4.2+ (5.3 recommended) yourself via Steam or blender.org (not auto-downloaded). If installed in a custom path, set BLENDER_PATH.",
    },
    "vrm_addon": {
        "label": "VRM Add-on for Blender (saturday06)",
        "install_mode": "silent",
        "purpose": "VRM 1.0 Humanoid, MToon 1.0 & SpringBone import/export inside Blender",
        "manual_url": "https://extensions.blender.org/add-ons/vrm/",
        "fallback_url": "https://github.com/saturday06/VRM-Addon-for-Blender/releases",
        "manual_hint": "Blender Preferences -> Get Extensions -> install 'VRM format', or install Extension ZIP from GitHub Releases",
    },
    "node": {
        "label": "Node.js (LTS 20+)",
        "install_mode": "silent",
        "purpose": "Runtime for tripo-cli 2D turnaround & 3D generation",
        "manual_url": "https://nodejs.org/",
        "manual_hint": "Install Node.js LTS 20+ or set NODE_PATH",
    },
    "tripo_cli": {
        "label": "tripo-cli (npm)",
        "install_mode": "silent",
        "purpose": "Pixel-locked turnaround, Tripo P2 clay, Smart UV & 4K/8K PBR texturing",
        "manual_url": "https://github.com/vast-enterprise/Tripo-API-CLI",
        "manual_hint": "Run: npm install -g tripo-cli (or set TRIPO_CLI_JS)",
    },
    "tripo_auth": {
        "label": "Tripo API credentials",
        "install_mode": "manual",
        "purpose": "Authenticate tripo-cli before Stage 0A/1A/1B generation",
        "manual_url": "https://platform.tripo3d.ai/api-keys",
        "manual_hint": "Set TRIPO_API_KEY env var or run `tripo login`",
    },
    "vroid_studio": {
        "label": "VRoid Studio",
        "install_mode": "manual_steam",
        "steam_appid": "1486350",
        "steam_uri": "steam://store/1486350",
        "steam_web_url": "https://store.steampowered.com/app/1486350/",
        "manual_url": "https://store.steampowered.com/app/1486350/",
        "fallback_url": "https://vroid.com/studio",
        "purpose": "Base avatar sculpting, face/eye textures & 52 BlendShapes (Full-New route only)",
        "manual_hint": "Please install VRoid Studio yourself via Steam (not auto-downloaded; official site can be slow). If installed in a custom path, set VROID_STUDIO_EXE.",
    },
    "vroid_ctl": {
        "label": "vrm-ctl (VRoid Studio CLI/MCP bridge)",
        "install_mode": "silent",
        "purpose": "Declarative VRoid Studio sculpting, transparent innerwear & VRM export (Full-New route only)",
        "manual_url": "https://github.com/baitouwuya/vrm-ctl/releases",
        "fallback_url": "https://github.com/baitouwuya/vrm-ctl",
        "manual_hint": "Run with `--bootstrap` to auto-download the prebuilt Windows/macOS binary from GitHub Releases (SHA-256 verified), or download manually and set VRM_CTL_PATH.",
    },
    "warudo": {
        "label": "Warudo (Steam)",
        "install_mode": "manual_steam",
        "steam_appid": "2079120",
        "steam_uri": "steam://store/2079120",
        "steam_web_url": "https://store.steampowered.com/app/2079120/",
        "manual_url": "https://store.steampowered.com/app/2079120/",
        "fallback_url": "https://warudo.app/",
        "purpose": "Optional Stage 4 UniVRM 1.0 live studio shading & showcase recording",
        "manual_hint": "Please install Warudo yourself via Steam (not auto-downloaded). If installed in a custom path, set WARUDO_ROOT.",
    },
    "ffmpeg": {
        "label": "FFmpeg + ffprobe",
        "install_mode": "silent",
        "purpose": "Optional Stage 4 MP4 showcase encoding & video verification",
        "manual_url": "https://ffmpeg.org/download.html",
        "manual_hint": "Install FFmpeg (with ffprobe) or set FFMPEG_PATH",
    },
    "python_stage4": {
        "label": "Python Stage 4 capture packages (glfw, SpoutGL, websocket-client)",
        "install_mode": "silent",
        "purpose": "Optional Stage 4 Spout RGBA capture & Warudo WebSocket orchestration",
        "manual_url": "https://pypi.org/project/SpoutGL/",
        "manual_hint": "Run: python -m pip install --upgrade glfw SpoutGL websocket-client",
    },
}

ROUTE_REQUIRED_TOOLS: dict[str, tuple[str, ...]] = {
    "full_new": (
        "python_core",
        "blender",
        "vrm_addon",
        "node",
        "tripo_cli",
        "vroid_studio",
        "vroid_ctl",
    ),
    "reoutfit": (
        "python_core",
        "blender",
        "vrm_addon",
        "node",
        "tripo_cli",
    ),
    "qa_only": (
        "python_core",
        "blender",
        "vrm_addon",
    ),
}

STAGE4_TOOLS: tuple[str, ...] = ("warudo", "ffmpeg", "python_stage4")


def _default_vrm_ctl_install_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData/Local"))
        return base / "vrm-ctl" / "vrm-ctl.exe"
    return Path.home() / ".local" / "bin" / "vrm-ctl"


def _norm(p: str | Path) -> str:
    return str(Path(p).resolve()).replace("\\", "/")


def _first_existing(candidates: list[str | Path | None]) -> str | None:
    for item in candidates:
        if not item:
            continue
        p = Path(str(item)).expanduser()
        if p.is_file() or p.is_dir():
            return _norm(p)
    return None


def _probe_version(cmd: list[str], timeout: int = 12) -> str | None:
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        out = (cp.stdout or cp.stderr or "").strip().splitlines()
        return out[0].strip() if out else None
    except Exception:
        return None


def _refresh_windows_path() -> None:
    """Reload Machine + User PATH from the Windows registry after silent installs."""
    if os.name != "nt":
        return
    try:
        import winreg  # type: ignore
    except Exception:
        return
    parts: list[str] = []
    for root, subkey in (
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        (winreg.HKEY_CURRENT_USER, r"Environment"),
    ):
        try:
            with winreg.OpenKey(root, subkey) as key:
                val, _ = winreg.QueryValueEx(key, "Path")
                if val:
                    parts.append(os.path.expandvars(str(val)))
        except Exception:
            pass
    if parts:
        current = os.environ.get("PATH", "")
        combined = ";".join([*parts, current])
        seen: set[str] = set()
        deduped: list[str] = []
        for entry in combined.split(";"):
            entry = entry.strip()
            key = entry.lower()
            if entry and key not in seen:
                seen.add(key)
                deduped.append(entry)
        os.environ["PATH"] = ";".join(deduped)


def _find_steam_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()

    def _add(p: str | Path | None) -> None:
        if not p:
            return
        path = Path(str(p)).expanduser()
        if path.is_dir():
            key = str(path.resolve()).lower()
            if key not in seen:
                seen.add(key)
                roots.append(path.resolve())

    if os.name == "nt":
        try:
            import winreg  # type: ignore

            for root, subkey, name in (
                (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath"),
            ):
                try:
                    with winreg.OpenKey(root, subkey) as key:
                        val, _ = winreg.QueryValueEx(key, name)
                        _add(val)
                except Exception:
                    pass
        except Exception:
            pass
        for candidate in (
            r"C:\Program Files (x86)\Steam",
            r"C:\Program Files\Steam",
            r"C:\Programs\Steam",
            r"D:\Steam",
            r"D:\SteamLibrary",
        ):
            _add(candidate)
    elif platform.system() == "Darwin":
        _add(Path.home() / "Library/Application Support/Steam")
    else:
        _add(Path.home() / ".local/share/Steam")
        _add(Path.home() / ".steam/steam")

    # Parse Steam's libraryfolders.vdf to discover multi-drive Steam libraries
    vdf_roots = list(roots)
    for steam_root in vdf_roots:
        vdf = steam_root / "steamapps" / "libraryfolders.vdf"
        if not vdf.is_file():
            continue
        try:
            text = vdf.read_text(encoding="utf-8", errors="ignore")
            for match in re.finditer(r'"path"\s+"([^"]+)"', text):
                raw_path = match.group(1).replace("\\\\", "\\")
                _add(raw_path)
        except Exception:
            pass
    return roots


def _has_steam_client(steam_roots: list[Path]) -> bool:
    if os.name == "nt":
        if shutil.which("steam"):
            return True
        for root in steam_roots:
            if (root / "steam.exe").is_file():
                return True
        return False
    if platform.system() == "Darwin":
        return Path("/Applications/Steam.app").exists()
    return bool(shutil.which("steam"))


def _probe_npm_global_root() -> Path | None:
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if not npm:
        return None
    try:
        cp = subprocess.run([npm, "root", "-g"], capture_output=True, text=True, timeout=10, check=False)
        out = (cp.stdout or "").strip().splitlines()
        if cp.returncode == 0 and out:
            p = Path(out[-1].strip())
            if p.is_dir():
                return p
    except Exception:
        pass
    return None


def _probe_blender_candidates(steam_roots: list[Path]) -> list[str | Path | None]:
    cands: list[str | Path | None] = [
        os.environ.get("BLENDER_PATH"),
        shutil.which("blender"),
    ]
    for sr in steam_roots:
        if os.name == "nt":
            cands.append(sr / "steamapps/common/Blender/blender.exe")
        elif platform.system() == "Darwin":
            cands.append(sr / "steamapps/common/Blender/Blender.app/Contents/MacOS/Blender")
        else:
            cands.append(sr / "steamapps/common/Blender/blender")
    if os.name == "nt":
        # Prefer newest installed Blender Foundation / C:\Programs\Blender version
        patterns = [
            r"C:\Program Files\Blender Foundation\Blender *\blender.exe",
            r"C:\Programs\Blender\blender-*\blender.exe",
            r"C:\Programs\Blender\blender.exe",
        ]
        found: list[str] = []
        for pat in patterns:
            found.extend(glob.glob(pat))
        found.sort(reverse=True)
        cands.extend(found)
    elif platform.system() == "Darwin":
        cands.append("/Applications/Blender.app/Contents/MacOS/Blender")
    else:
        cands.extend(["/usr/bin/blender", "/snap/bin/blender"])
    return cands


def _probe_vrm_addon(blender_path: str | None) -> dict[str, Any]:
    if not blender_path:
        return {"installed": False, "enabled": False, "modules": [], "reason": "blender_missing"}
    expr = (
        "import json, addon_utils, bpy; "
        "mods = [m.__name__ for m in addon_utils.modules() if 'vrm' in m.__name__.lower()]; "
        "has_op = hasattr(bpy.ops.import_scene, 'vrm') and hasattr(bpy.ops.export_scene, 'vrm'); "
        "print('__VRM_PROBE__' + json.dumps({'modules': mods, 'enabled': bool(has_op)}))"
    )
    try:
        cp = subprocess.run(
            [blender_path, "--background", "--python-expr", expr],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        for line in (cp.stdout or "").splitlines():
            if line.startswith("__VRM_PROBE__"):
                info = json.loads(line[len("__VRM_PROBE__") :])
                mods = list(info.get("modules") or [])
                enabled = bool(info.get("enabled"))
                return {
                    "installed": bool(mods) or enabled,
                    "enabled": enabled,
                    "modules": mods,
                }
        return {"installed": False, "enabled": False, "modules": [], "reason": "probe_no_marker"}
    except Exception as exc:
        return {"installed": False, "enabled": False, "modules": [], "reason": str(exc)}


def _probe_tripo_auth(node_path: str | None, tripo_cli: str | None) -> bool:
    if os.environ.get("TRIPO_API_KEY", "").strip():
        return True
    # Check common tripo-cli config locations without making a network request
    for cand in (
        Path.home() / ".tripo" / "config.json",
        Path.home() / ".config" / "tripo-cli" / "config.json",
        Path.home() / ".config" / "tripo" / "config.json",
        Path(os.environ.get("APPDATA", "")) / "tripo-cli" / "config.json",
    ):
        if cand.is_file():
            try:
                text = cand.read_text(encoding="utf-8", errors="ignore")
                if "api" in text.lower() or "token" in text.lower() or "key" in text.lower():
                    return True
            except Exception:
                pass
    if node_path and tripo_cli and tripo_cli.endswith(".js"):
        try:
            cp = subprocess.run(
                [node_path, tripo_cli, "whoami", "--json"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if cp.returncode == 0 and ("user" in cp.stdout.lower() or "balance" in cp.stdout.lower()):
                return True
        except Exception:
            pass
    return False


def _probe_python_imports(modules: tuple[str, ...]) -> dict[str, bool]:
    res: dict[str, bool] = {}
    for mod in modules:
        try:
            __import__(mod)
            res[mod] = True
        except Exception:
            res[mod] = False
    return res


def probe_host() -> dict[str, Any]:
    steam_roots = _find_steam_roots()
    has_steam = _has_steam_client(steam_roots)

    blender = _first_existing(_probe_blender_candidates(steam_roots))

    vroid_studio_cands: list[str | Path | None] = [
        os.environ.get("VROID_STUDIO_EXE"),
        os.environ.get("VROID_STUDIO_APP"),
    ]
    for sr in steam_roots:
        if os.name == "nt":
            vroid_studio_cands.extend([
                sr / "steamapps/common/VRoidStudio/VRoidStudio.exe",
                sr / "steamapps/common/VRoid Studio/VRoidStudio.exe",
            ])
        elif platform.system() == "Darwin":
            vroid_studio_cands.extend([
                sr / "steamapps/common/VRoidStudio/VRoidStudio.app",
                sr / "steamapps/common/VRoid Studio/VRoidStudio.app",
            ])
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        vroid_studio_cands.extend([
            Path(local_app) / "Programs/VRoidStudio/VRoidStudio.exe" if local_app else None,
            r"C:\Program Files\VRoidStudio\VRoidStudio.exe",
            r"C:\Program Files\VRoid Studio\VRoidStudio.exe",
            r"C:\Programs\VRoidStudio\VRoidStudio.exe",
            r"C:\Programs\VRoid Studio\VRoidStudio.exe",
        ])
    elif platform.system() == "Darwin":
        vroid_studio_cands.append("/Applications/VRoid Studio.app")
    vroid_studio = _first_existing(vroid_studio_cands)

    vroid_ctl = _first_existing([
        os.environ.get("VRM_CTL_PATH"),
        os.environ.get("VROID_CTL_PATH"),
        shutil.which("vrm-ctl"),
        shutil.which("vroid-ctl"),
        _default_vrm_ctl_install_path(),
        Path.home() / ".cargo/bin/vrm-ctl.exe",
        Path.home() / ".cargo/bin/vrm-ctl",
    ])

    node = _first_existing([
        os.environ.get("NODE_PATH"),
        shutil.which("node"),
        r"C:\Program Files\nodejs\node.exe",
        "/opt/homebrew/bin/node",
        "/usr/local/bin/node",
    ])

    npm_global_root = _probe_npm_global_root()
    tripo_cands: list[str | Path | None] = [
        os.environ.get("TRIPO_CLI_JS"),
        (npm_global_root / "tripo-cli/dist/cli.js") if npm_global_root else None,
        Path.home() / "AppData/Roaming/npm/node_modules/tripo-cli/dist/cli.js",
        "/usr/local/lib/node_modules/tripo-cli/dist/cli.js",
        "/opt/homebrew/lib/node_modules/tripo-cli/dist/cli.js",
        shutil.which("tripo"),
    ]
    tripo_cli = _first_existing(tripo_cands)

    warudo_cands: list[str | Path | None] = [os.environ.get("WARUDO_ROOT")]
    for sr in steam_roots:
        warudo_cands.append(sr / "steamapps/common/Warudo")
    warudo = _first_existing(warudo_cands)

    ffmpeg = _first_existing([os.environ.get("FFMPEG_PATH"), shutil.which("ffmpeg")])
    ffprobe_cands: list[str | Path | None] = [shutil.which("ffprobe")]
    if ffmpeg:
        ffprobe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
        ffprobe_cands.insert(0, Path(ffmpeg).parent / ffprobe_name)
    ffprobe = _first_existing(ffprobe_cands)

    python_exe = _norm(sys.executable)
    core_py = _probe_python_imports(("PIL", "numpy"))
    stage4_py = _probe_python_imports(("glfw", "SpoutGL", "websocket"))
    vrm_addon = _probe_vrm_addon(blender)
    tripo_auth = _probe_tripo_auth(node, tripo_cli) if tripo_cli else False

    env_data: dict[str, Any] = {
        "project_root": _norm(SKILL_ROOT),
        "blender": blender or "",
        "vroid_studio": vroid_studio or "",
        "vroid_ctl": vroid_ctl or "",
        "node": node or "",
        "tripo_cli": tripo_cli or "",
        "python": python_exe,
        "warudo": warudo or "",
        "ffmpeg": ffmpeg or "",
        "ffprobe": ffprobe or "",
        "checks": {
            "python_pillow": core_py["PIL"],
            "python_numpy": core_py["numpy"],
            "python_stage4_glfw": stage4_py["glfw"],
            "python_stage4_spoutgl": stage4_py["SpoutGL"],
            "python_stage4_websocket": stage4_py["websocket"],
            "blender_version": _probe_version([blender, "--version"]) if blender else None,
            "blender_vrm_addon": vrm_addon["enabled"],
            "blender_vrm_addon_modules": vrm_addon["modules"],
            "node_version": _probe_version([node, "--version"]) if node else None,
            "vroid_ctl_version": _probe_version([vroid_ctl, "--version"]) if vroid_ctl else None,
            "tripo_auth_detected": tripo_auth,
            "steam_client_detected": has_steam,
            "winget_available": bool(shutil.which("winget")),
            "brew_available": bool(shutil.which("brew")),
            "cargo_available": bool(shutil.which("cargo")),
            "npm_available": bool(shutil.which("npm") or shutil.which("npm.cmd")),
        },
    }
    return env_data


def _tool_is_ready(tool_key: str, data: dict[str, Any]) -> bool:
    checks = data["checks"]
    if tool_key == "python_core":
        return bool(checks["python_pillow"] and checks["python_numpy"])
    if tool_key == "python_stage4":
        return bool(
            checks["python_stage4_glfw"]
            and checks["python_stage4_spoutgl"]
            and checks["python_stage4_websocket"]
        )
    if tool_key == "vrm_addon":
        return bool(checks["blender_vrm_addon"])
    if tool_key == "tripo_auth":
        return bool(checks["tripo_auth_detected"])
    if tool_key == "ffmpeg":
        return bool(data.get("ffmpeg") and data.get("ffprobe"))
    return bool(data.get(tool_key))


def _can_silent_install(tool_key: str, data: dict[str, Any]) -> bool:
    info = TOOL_CATALOG[tool_key]
    mode = info["install_mode"]
    if mode in {"manual", "manual_steam"}:
        return False
    checks = data["checks"]
    if tool_key in {"python_core", "python_stage4"}:
        return True
    if tool_key in {"node", "ffmpeg"}:
        return bool((os.name == "nt" and checks["winget_available"]) or (platform.system() == "Darwin" and checks["brew_available"]))
    if tool_key == "vrm_addon":
        # Silent install is available once Blender itself has been installed by the user
        return bool(data.get("blender"))
    if tool_key == "tripo_cli":
        return bool(checks["npm_available"] or data.get("node")) or _can_silent_install("node", data)
    if tool_key == "vroid_ctl":
        return os.name == "nt" or platform.system() == "Darwin" or bool(checks["cargo_available"])
    return False


def _manual_target_url(tool_key: str, data: dict[str, Any]) -> str:
    info = TOOL_CATALOG[tool_key]
    if info["install_mode"] == "manual_steam":
        if data["checks"].get("steam_client_detected") and info.get("steam_uri"):
            return str(info["steam_uri"])
        return str(info.get("steam_web_url") or info["manual_url"])
    return str(info["manual_url"])


def _run_install_cmd(cmd: list[str], label: str, timeout: int = 600) -> dict[str, Any]:
    sys.stderr.write(f"[env_check] Installing {label}: {' '.join(cmd)}\n")
    sys.stderr.flush()
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        tail = "\n".join(((cp.stdout or "") + "\n" + (cp.stderr or "")).strip().splitlines()[-8:])
        return {
            "tool": label,
            "command": cmd,
            "ok": cp.returncode == 0,
            "returncode": cp.returncode,
            "output_tail": tail,
        }
    except Exception as exc:
        return {
            "tool": label,
            "command": cmd,
            "ok": False,
            "returncode": -1,
            "output_tail": str(exc),
        }


def _install_vrm_addon_silent(blender_path: str) -> dict[str, Any]:
    """Download latest saturday06 VRM Extension ZIP from GitHub Releases and install via Blender CLI."""
    try:
        req = urllib.request.Request(
            VRM_ADDON_RELEASES_API,
            headers={"User-Agent": "vrm-avatar-factory-env-check/1.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            release = json.loads(resp.read().decode("utf-8"))
        zip_asset = None
        for asset in release.get("assets", []):
            name = str(asset.get("name") or "")
            if "Extension" in name and name.endswith(".zip"):
                zip_asset = asset
                break
        if zip_asset and zip_asset.get("browser_download_url"):
            with tempfile.TemporaryDirectory(prefix="vrm_addon_") as tmp:
                zip_path = Path(tmp) / str(zip_asset["name"])
                sys.stderr.write(
                    f"[env_check] Downloading {zip_asset['name']} from GitHub Releases...\n"
                )
                sys.stderr.flush()
                urllib.request.urlretrieve(str(zip_asset["browser_download_url"]), str(zip_path))
                res = _run_install_cmd(
                    [
                        blender_path,
                        "--command",
                        "extension",
                        "install-file",
                        "-r",
                        "user_default",
                        "-e",
                        str(zip_path),
                    ],
                    "vrm_addon",
                    timeout=180,
                )
                if res["ok"]:
                    return res
    except Exception as exc:
        sys.stderr.write(f"[env_check] GitHub Extension fetch failed ({exc}); trying blender.org repo...\n")

    return _run_install_cmd(
        [blender_path, "--online-mode", "--command", "extension", "install", "-s", "-e", "vrm"],
        "vrm_addon",
        timeout=180,
    )


def _install_vrm_ctl_silent(dest_path: Path | None = None) -> dict[str, Any]:
    """Download prebuilt vrm-ctl binary from GitHub Releases (with SHA-256 check), fallback to cargo."""
    dest = dest_path or _default_vrm_ctl_install_path()
    is_win = os.name == "nt"
    is_mac = platform.system() == "Darwin"
    if is_win or is_mac:
        try:
            req = urllib.request.Request(
                VRM_CTL_RELEASES_API,
                headers={"User-Agent": "vrm-avatar-factory-env-check/1.0"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                release = json.loads(resp.read().decode("utf-8"))
            assets = release.get("assets", [])
            archive_asset = None
            for asset in assets:
                name = str(asset.get("name") or "")
                low = name.lower()
                if is_win and "windows" in low and low.endswith(".zip"):
                    archive_asset = asset
                    break
                if is_mac and "macos" in low and low.endswith(".tar.gz"):
                    archive_asset = asset
                    break
            if archive_asset and archive_asset.get("browser_download_url"):
                archive_name = str(archive_asset["name"])
                sha_asset = next(
                    (a for a in assets if str(a.get("name") or "") == f"{archive_name}.sha256"),
                    None,
                )
                with tempfile.TemporaryDirectory(prefix="vrm_ctl_") as tmp:
                    tmp_dir = Path(tmp)
                    archive_path = tmp_dir / archive_name
                    sys.stderr.write(f"[env_check] Downloading {archive_name} from GitHub Releases...\n")
                    sys.stderr.flush()
                    urllib.request.urlretrieve(str(archive_asset["browser_download_url"]), str(archive_path))

                    if sha_asset and sha_asset.get("browser_download_url"):
                        sha_req = urllib.request.Request(
                            str(sha_asset["browser_download_url"]),
                            headers={"User-Agent": "vrm-avatar-factory-env-check/1.0"},
                        )
                        with urllib.request.urlopen(sha_req, timeout=20) as sresp:
                            expected = sresp.read().decode("utf-8").strip().split()[0].lower()
                        actual = hashlib.sha256(archive_path.read_bytes()).hexdigest().lower()
                        if expected and actual != expected:
                            raise RuntimeError(
                                f"SHA-256 mismatch for {archive_name}: expected {expected}, got {actual}"
                            )

                    binary_name = "vrm-ctl.exe" if is_win else "vrm-ctl"
                    extracted_bin: Path | None = None
                    if archive_name.lower().endswith(".zip"):
                        with zipfile.ZipFile(archive_path) as zf:
                            for member in zf.infolist():
                                if Path(member.filename).name.lower() == binary_name:
                                    dest.parent.mkdir(parents=True, exist_ok=True)
                                    with zf.open(member) as src_f, dest.open("wb") as dst_f:
                                        shutil.copyfileobj(src_f, dst_f)
                                    extracted_bin = dest
                                    break
                    else:
                        with tarfile.open(archive_path, "r:gz") as tf:
                            for member in tf.getmembers():
                                if member.isfile() and Path(member.name).name == binary_name:
                                    src_f = tf.extractfile(member)
                                    if src_f is not None:
                                        dest.parent.mkdir(parents=True, exist_ok=True)
                                        with src_f, dest.open("wb") as dst_f:
                                            shutil.copyfileobj(src_f, dst_f)
                                        extracted_bin = dest
                                        break
                    if extracted_bin is None or not extracted_bin.is_file():
                        raise RuntimeError(f"{binary_name} not found inside {archive_name}")
                    if not is_win:
                        extracted_bin.chmod(extracted_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                    ver = _probe_version([str(extracted_bin), "--version"])
                    return {
                        "tool": "vroid_ctl",
                        "source": "github_release",
                        "tag": release.get("tag_name"),
                        "installed_path": _norm(extracted_bin),
                        "version": ver,
                        "ok": True,
                        "returncode": 0,
                        "output_tail": f"Installed {archive_name} -> {_norm(extracted_bin)} ({ver or 'ok'})",
                    }
        except Exception as exc:
            sys.stderr.write(f"[env_check] GitHub Release install for vrm-ctl failed ({exc}); checking cargo fallback...\n")

    cargo = shutil.which("cargo")
    if cargo:
        return _run_install_cmd(
            [
                cargo, "install", "--git",
                "https://github.com/baitouwuya/vrm-ctl.git",
                "vrm-ctl", "--locked",
            ],
            "vroid_ctl",
            timeout=900,
        )
    return {
        "tool": "vroid_ctl",
        "ok": False,
        "returncode": 1,
        "output_tail": "GitHub Release download failed and cargo is not available.",
    }


def _silent_install_missing(
    missing_tools: list[str],
    data: dict[str, Any],
    dry_run: bool,
) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    # Respect dependency order: python_core -> vrm_addon -> node -> tripo_cli -> ffmpeg -> vroid_ctl -> python_stage4
    # Blender, VRoid Studio, and Warudo are NEVER auto-downloaded.
    ordered = [
        t
        for t in (
            "python_core",
            "vrm_addon",
            "node",
            "tripo_cli",
            "ffmpeg",
            "vroid_ctl",
            "python_stage4",
        )
        if t in missing_tools
    ]
    for tool_key in ordered:
        # Never auto-download VRoid Studio or Warudo
        if TOOL_CATALOG[tool_key]["install_mode"] in {"manual", "manual_steam"}:
            continue
        if not _can_silent_install(tool_key, data):
            continue

        if dry_run:
            actions.append({"tool": tool_key, "action": "would_install_silent", "ok": True})
            continue

        if tool_key == "python_core":
            res = _run_install_cmd(
                [sys.executable, "-m", "pip", "install", "--upgrade", "pillow", "numpy"],
                tool_key,
            )
            actions.append(res)
        elif tool_key == "python_stage4":
            res = _run_install_cmd(
                [sys.executable, "-m", "pip", "install", "--upgrade", "glfw", "SpoutGL", "websocket-client"],
                tool_key,
            )
            actions.append(res)
        elif tool_key == "vrm_addon":
            blender_path = data.get("blender")
            if blender_path:
                res = _install_vrm_addon_silent(blender_path)
                actions.append(res)
            else:
                actions.append({"tool": tool_key, "ok": False, "output_tail": "blender still missing"})
        elif tool_key == "node":
            cmd = (
                [
                    "winget", "install", "--id", "OpenJS.NodeJS.LTS", "-e",
                    "--silent", "--accept-package-agreements", "--accept-source-agreements",
                ]
                if os.name == "nt"
                else ["brew", "install", "node"]
            )
            res = _run_install_cmd(cmd, tool_key)
            actions.append(res)
            _refresh_windows_path()
            data = probe_host()
        elif tool_key == "tripo_cli":
            npm = shutil.which("npm") or shutil.which("npm.cmd")
            if npm:
                res = _run_install_cmd([npm, "install", "-g", "tripo-cli"], tool_key)
                actions.append(res)
                _refresh_windows_path()
            else:
                actions.append({"tool": tool_key, "ok": False, "output_tail": "npm not found on PATH"})
        elif tool_key == "ffmpeg":
            cmd = (
                [
                    "winget", "install", "--id", "Gyan.FFmpeg", "-e",
                    "--silent", "--accept-package-agreements", "--accept-source-agreements",
                ]
                if os.name == "nt"
                else ["brew", "install", "ffmpeg"]
            )
            res = _run_install_cmd(cmd, tool_key)
            actions.append(res)
            _refresh_windows_path()
        elif tool_key == "vroid_ctl":
            res = _install_vrm_ctl_silent()
            actions.append(res)
            _refresh_windows_path()
    return actions


def _open_url_or_uri(target: str) -> bool:
    try:
        if os.name == "nt":
            os.startfile(target)  # type: ignore[attr-defined]
            return True
        if platform.system() == "Darwin":
            subprocess.Popen(["open", target])
            return True
        if shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", target])
            return True
        return bool(webbrowser.open(target))
    except Exception:
        try:
            return bool(webbrowser.open(target))
        except Exception:
            return False


def _open_manual_links(
    manual_tools: list[str],
    data: dict[str, Any],
    dry_run: bool,
) -> list[dict[str, Any]]:
    opened: list[dict[str, Any]] = []
    for tool_key in manual_tools:
        target = _manual_target_url(tool_key, data)
        if dry_run:
            opened.append({"tool": tool_key, "target": target, "action": "would_open"})
        else:
            ok = _open_url_or_uri(target)
            opened.append({"tool": tool_key, "target": target, "opened": ok})
    return opened


def _build_guide(tool_keys: list[str], data: dict[str, Any]) -> list[dict[str, Any]]:
    guide: list[dict[str, Any]] = []
    for k in tool_keys:
        info = TOOL_CATALOG[k]
        auto_ok = _can_silent_install(k, data)
        entry: dict[str, Any] = {
            "tool": k,
            "label": info["label"],
            "purpose": info["purpose"],
            "can_silent_install": auto_ok,
            "install_mode": info["install_mode"],
            "open_target": _manual_target_url(k, data),
            "manual_hint": info["manual_hint"],
        }
        if info.get("steam_uri"):
            entry["steam_uri"] = info["steam_uri"]
            entry["steam_web_url"] = info["steam_web_url"]
        if info.get("fallback_url"):
            entry["fallback_url"] = info["fallback_url"]
        guide.append(entry)
    return guide


def _print_human_summary(summary: dict[str, Any]) -> None:
    req_missing = summary["required_missing"]
    opt_missing = summary["optional_missing"]
    advisories = summary["advisories"]
    sys.stderr.write("\n=== VRM Avatar Factory · Host Environment Check ===\n")
    sys.stderr.write(f"Route: {summary['route']} | Stage 4 included: {summary['with_stage4']} | Ready: {summary['ok']}\n")
    if req_missing:
        sys.stderr.write("\n[Required Missing]\n")
        for item in summary["install_guide"]:
            if item["tool"] in req_missing:
                tag = "AUTO-SILENT" if item["can_silent_install"] else (
                    "STEAM (MANUAL)" if item["install_mode"] == "manual_steam" else "MANUAL"
                )
                sys.stderr.write(f"  - [{tag}] {item['label']}\n")
                sys.stderr.write(f"      Link: {item['open_target']}\n")
                sys.stderr.write(f"      How : {item['manual_hint']}\n")
    if advisories:
        sys.stderr.write("\n[Action Recommended]\n")
        for item in advisories:
            sys.stderr.write(f"  - {item['label']}: {item['manual_hint']} ({item['open_target']})\n")
    if opt_missing:
        sys.stderr.write("\n[Optional Missing (for other routes / Stage 4)]\n")
        for item in summary["optional_guide"]:
            tag = "STEAM (MANUAL)" if item["install_mode"] == "manual_steam" else "OPTIONAL"
            sys.stderr.write(f"  - [{tag}] {item['label']} -> {item['open_target']}\n")
    if req_missing:
        sys.stderr.write(
            "\nTip: Run with `--bootstrap` to silently install auto-installable tools "
            "and open Steam/download links for manual GUI apps (Blender, VRoid Studio & Warudo are never auto-downloaded).\n"
        )
    sys.stderr.write("===================================================\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Probe and optionally bootstrap the local VRM Avatar Factory toolchain."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_ENV_OUT, help="Destination env.json path.")
    parser.add_argument(
        "--route",
        choices=("full_new", "reoutfit", "qa_only"),
        default="reoutfit",
        help="Target workflow route used to classify required vs optional tools (default: reoutfit, where VRoid Studio and vrm-ctl are optional).",
    )
    parser.add_argument(
        "--with-stage4",
        action="store_true",
        help="Include optional Stage 4 Warudo recording tools (warudo, ffmpeg, python_stage4) in required checks.",
    )
    parser.add_argument(
        "--install-silent",
        action="store_true",
        help="Silently install missing unattended CLI/package tools (never auto-downloads Blender, VRoid Studio, or Warudo).",
    )
    parser.add_argument(
        "--open-manual",
        action="store_true",
        help="Open Steam deep links or download URLs for missing manual tools required by the chosen route.",
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="First-run onboarding shorthand for `--install-silent --open-manual`.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show probe & planned actions without modifying anything.")
    parser.add_argument("--json-only", action="store_true", help="Do not print human-readable checklist to stderr.")
    args = parser.parse_args()

    do_install = args.install_silent or args.bootstrap
    do_open = args.open_manual or args.bootstrap

    required_keys = list(ROUTE_REQUIRED_TOOLS[args.route])
    if args.with_stage4:
        for k in STAGE4_TOOLS:
            if k not in required_keys:
                required_keys.append(k)
    all_tool_keys = list(ROUTE_REQUIRED_TOOLS["full_new"]) + list(STAGE4_TOOLS)
    optional_keys = [k for k in all_tool_keys if k not in required_keys]

    data = probe_host()
    initial_missing_req = [k for k in required_keys if not _tool_is_ready(k, data)]

    install_actions: list[dict[str, Any]] = []
    if do_install and initial_missing_req:
        install_actions = _silent_install_missing(initial_missing_req, data, dry_run=args.dry_run)
        if not args.dry_run and install_actions:
            _refresh_windows_path()
            data = probe_host()

    required_missing = [k for k in required_keys if not _tool_is_ready(k, data)]
    optional_missing = [k for k in optional_keys if not _tool_is_ready(k, data)]

    auto_installable = [k for k in required_missing if _can_silent_install(k, data)]
    manual_required = [k for k in required_missing if k not in auto_installable]

    opened_manual: list[dict[str, Any]] = []
    if do_open and manual_required:
        opened_manual = _open_manual_links(manual_required, data, dry_run=args.dry_run)

    advisories: list[dict[str, Any]] = []
    if "tripo_cli" in required_keys and _tool_is_ready("tripo_cli", data) and not _tool_is_ready("tripo_auth", data):
        advisories.extend(_build_guide(["tripo_auth"], data))

    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "ok": len(required_missing) == 0,
        "route": args.route,
        "with_stage4": bool(args.with_stage4),
        "env_file": _norm(args.out),
        "required_missing": required_missing,
        "auto_installable": auto_installable,
        "manual_required": manual_required,
        "optional_missing": optional_missing,
        "advisories": advisories,
        "install_guide": _build_guide(required_missing, data),
        "optional_guide": _build_guide(optional_missing, data),
        "install_actions": install_actions,
        "opened_manual": opened_manual,
        "detected": data,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not args.json_only:
        _print_human_summary(summary)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
