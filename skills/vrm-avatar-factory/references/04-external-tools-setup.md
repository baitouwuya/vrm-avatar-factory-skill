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
| **FFmpeg + ffprobe** | Stage 4 | Optional | 6.x+ | MP4 encoding, review sheets, and center-stage output verification | https://ffmpeg.org/ |

---

## Configuring `config/env.json`

`config/env.json` is `.gitignore`d so machine-specific paths never leak into Git. If `env_check.py` misses a custom install path, set environment variables or edit `skills/vrm-avatar-factory/config/env.json` based on [`../templates/env.example.json`](../templates/env.example.json):

- `BLENDER_PATH` — path to `blender.exe` / `blender`
- `VRM_CTL_PATH` — path to `vrm-ctl.exe` / `vroid-ctl.exe`
- `NODE_PATH` — path to `node.exe` / `node`
- `TRIPO_CLI_JS` — path to `tripo-cli/dist/cli.js`
- `WARUDO_ROOT` — Steam `Warudo` directory (optional)
- `FFMPEG_PATH` — path to `ffmpeg` (optional)

Set `config/env.json` → `python` to the Python executable with NumPy and Pillow. Stage 2 uses it for automatic thin-wall measurement and under-skirt texture repair if Blender lacks Pillow. Stage 3 uses the same fallback for the declared cavity audit.

## Warudo Recording

Both recorders use Warudo’s installed `Warudo_Data/StreamingAssets/Scenes/DefaultScene.json` as the scene template and the bundled `config/warudo_builtin_catalog.json` for asset and cue definitions. Use a Python environment with `numpy`, `PIL`, `glfw`, `SpoutGL`, and `websocket` imports available for recording. The `--warudo` and `--ffmpeg` flags select the binaries. For center-stage capture, keep `ffprobe` beside a fully specified FFmpeg executable or on `PATH` when using `--ffmpeg ffmpeg`.

### Shared runtime deployment

Recording in either mode copies the following files into `<Warudo>/Warudo_Data/StreamingAssets/` before launching the player.

| Asset | Destination |
| --- | --- |
| Approved VRM | `Characters/<slug>.vrm` |
| Bundled C# runtime | `Playground/FactorySafePoseRuntime.cs` |
| Generated scene | `Scenes/<scene-name>.json` |

Both graphs use the same pose and safe-initialization runtime from [FactorySafePoseRuntime.cs](../scripts/warudo/FactorySafePoseRuntime.cs). For a center-stage scene preview, `--scene-only` generates JSON using the installed template. Add `--install` to deploy it while Warudo is closed.

### Backdrop and lighting

The center-stage `backdrop` preset records transparent RGBA and composites the default rooftop image. It sets `EnvironmentAsset.Enabled=false` and `AllowLightsToAffectCharacters=true`. Three directional lights target the avatar. The camera uses `EnableBloom=false` and `BloomIntensity=0.0`. Provide `--bg` for a different image. The bundled image is [assets/backdrops/twilight_rooftop_stage.png](../assets/backdrops/twilight_rooftop_stage.png).

`vr_room` and `classroom` show the built-in room geometry with environment lighting, reflections, and post-processing disabled by the preset settings. The studio lights continue to light the character. The dual-camera studio also sets `AllowLightsToAffectCharacters=true` and turns bloom off on both cameras.

### Spout alpha for center stage

`--spout-alpha premultiplied` is the backdrop default. The recorder keeps RGBA in the lossless intermediate and validates that the sender has both clear background and visible foreground. Composite as `RGB_premultiplied + backdrop × (1 - alpha)`. Use `--spout-alpha straight` when the sender provides unassociated RGB. The compositor then multiplies RGB by alpha once. Check hair edges, translucent fabric, and the reflected silhouette in the review sheet. The built-in room presets record the room directly.
