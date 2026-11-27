# External Tools & Host Environment Setup

Run the bundled one-shot probe first to auto-detect installed binaries and write `skills/vrm-avatar-factory/config/env.json`:

```bash
python skills/vrm-avatar-factory/scripts/env_check.py
```

---

## Required & Optional Toolchain Matrix

| Tool | Stage | Requirement | Tested Version | Purpose | Official Link |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Python + Pillow & NumPy** | All | Required | Python 3.11+ | Orchestration, image grids, overlays, proportion solver | https://www.python.org/downloads/ |
| **Blender** | Stage 0C / 2 / 3 | Required | 5.3.0 (4.2+ compatible) | Headless fitting, stripping, rigging, SpringBone, MToon1 & QA | https://www.blender.org/download/ |
| **VRM Add-on for Blender** | Stage 0C / 2 / 3 | Required | v4.10.5 (`saturday06`) | VRM 1.0 Humanoid, MToon1 & SpringBone import/export | https://github.com/saturday06/VRM-Addon-for-Blender |
| **VRoid Studio** | Stage 0B | Required (Full-New) | Desktop / Steam | Base avatar sculpting, face/eye textures, 52 BlendShapes | https://vroid.com/studio |
| **vrm-ctl (`vroid-ctl`)** | Stage 0B | Required (Full-New) | v0.3.0 | Native Rust CLI/MCP bridge driving VRoid Studio declaratively | https://github.com/baitouwuya/vrm-ctl |
| **Node.js + `tripo-cli`** | Stage 0A / 1A / 1B | Required (3D Gen) | Node 20+ / `tripo-cli` 0.11.2 | Pixel-locked 2D turnaround, P2 clay, Smart UV & 4K/8K PBR | https://developers.tripo3d.ai/ · https://github.com/vast-enterprise/Tripo-API-CLI |
| **Warudo** | Stage 4 | Optional | Steam Desktop | Live UniVRM 1.0 studio shading, 3-point lighting & Spout capture | https://warudo.app/ |
| **FFmpeg** | Stage 4 | Optional | 6.x+ | Contact-sheet & showcase MP4 encoding | https://ffmpeg.org/ |

---

## Configuring `config/env.json`

`config/env.json` is `.gitignore`d so machine-specific paths never leak into Git. If `env_check.py` misses a custom install path, set environment variables or edit `skills/vrm-avatar-factory/config/env.json` based on [`../templates/env.example.json`](../templates/env.example.json):

- `BLENDER_PATH` — path to `blender.exe` / `blender`
- `VRM_CTL_PATH` — path to `vrm-ctl.exe` / `vroid-ctl.exe`
- `NODE_PATH` — path to `node.exe` / `node`
- `TRIPO_CLI_JS` — path to `tripo-cli/dist/cli.js`
- `WARUDO_ROOT` — Steam `Warudo` directory (optional)
- `FFMPEG_PATH` — path to `ffmpeg` (optional)
