<h1 align="center">VRM Avatar Factory</h1>

<p align="center">
  <strong>Progressive-Disclosure AI Coding Agent Skill &amp; Interactive Engineering Playbook for Production VRM 1.0 Avatars</strong>
</p>

<p align="center">
  <a href="./README.md">简体中文</a> · <strong>English</strong> · <a href="./README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="https://vrm.dev/en/"><img src="https://img.shields.io/badge/Standard-VRM%201.0-6366f1?style=flat-square" alt="VRM 1.0" height="20" /></a>
  <a href="https://www.blender.org/"><img src="https://img.shields.io/badge/Blender-5.0%2B-f97316?style=flat-square" alt="Blender 5.0+" height="20" /></a>
  <a href="./skills/vrm-avatar-factory/scripts/apply_cel_shader.py"><img src="https://img.shields.io/badge/LookDev-MToon%201.0%20Cel-ec4899?style=flat-square" alt="MToon 1.0 Cel" height="20" /></a>
  <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/"><img src="https://img.shields.io/badge/Docs-Interactive%20Playbook-10b981?style=flat-square" alt="Interactive Playbook" height="20" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3b82f6?style=flat-square" alt="Apache-2.0" height="20" /></a>
</p>

<p align="center">
  <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/showcase.html" title="Watch the full 40s 720p/30fps showcase video">
    <img src="./docs/media/showcase-montage-preview.webp" alt="VRM Avatar Factory 9-Avatar Showcase Montage Preview" width="840" />
  </a>
</p>

<p align="center">
  <sub>
    <strong>Production Showcase</strong>: 9 VRM 1.0 avatars spanning tall anime, petite Chibi, fitted shorts, split coats, floor-length dresses, and an LED-mask cyber bunny — unified MToon 1.0 cel shading, V5 zero-clipping long-skirt physics, cleaned under-skirt leg textures, dynamic Warudo expressions, and a synchronized 3×3 spinning-jump finale.<br />
    ▶ <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/showcase.html"><b>Watch Full 40s Video (HTML5 Player)</b></a> ·
    <a href="./docs/media/showcase-montage.mp4"><b>Direct MP4 (3.5 MB)</b></a> ·
    <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/"><b>Open Interactive Playbook</b></a>
  </sub>
</p>

<details>
<summary>📸 Expand 3×3 Lineup Contact Sheet (All 9 Production Avatars)</summary>
<p align="center">
  <img src="./docs/media/showcase-lineup-3x3.jpg" alt="9-Avatar Lineup Contact Sheet" width="880" />
</p>
</details>

---

## Dependencies & Platform Support

| Software / Dependency | Stage | Acquisition & Install Mode | Supported Platforms |
| --- | --- | --- | --- |
| **Blender (4.2+ / 5.x)** | Stages 0C / 2 / 3 (Required) | **Manual download** (never auto-downloaded): [Steam](https://store.steampowered.com/app/365670/) (recommended) / [Official](https://www.blender.org/download/) | Windows · macOS · Linux |
| **VRoid Studio** | Stage 0B Full-New (**Optional**; not needed for re-outfitting) | **Manual download** (never auto-downloaded): [Steam](https://store.steampowered.com/app/1486350/) (recommended) / [Official](https://vroid.com/studio) | Windows · macOS |
| **Warudo** | Stage 4 Live Showcase Capture (Optional) | **Manual download** (never auto-downloaded): [Steam](https://store.steampowered.com/app/2079120/) / [Official](https://warudo.app/) | **Windows only** (no macOS build) |
| **VRM Add-on for Blender** | Stages 0C / 2 / 3 (Required) | `--bootstrap` **silent install** (once Blender is installed) / [Blender Extensions](https://extensions.blender.org/add-ons/vrm/) | Windows · macOS · Linux |
| **Python 3.11+ (`Pillow` / `NumPy`)** | Orchestration & Audits (Required) | Packages **silent install** via `--bootstrap` (`pip`) / [python.org](https://www.python.org/downloads/) | Windows · macOS · Linux |
| **Node.js 20+ & `tripo-cli`** | Stages 0A / 1A / 1B (Required) | `--bootstrap` **silent install** (requires your own [Tripo API Key](https://platform.tripo3d.ai/api-keys)) | Windows · macOS · Linux |
| **`vrm-ctl`** | Stage 0B VRoid Automation (**Optional**; not needed for re-outfitting) | `--bootstrap` **silent install** (prebuilt GitHub Release, SHA-256 verified, no Rust needed) / [Releases](https://github.com/baitouwuya/vrm-ctl/releases) | Windows · macOS |
| **FFmpeg + `ffprobe`** | Stage 4 Video Encoding & Checks (Optional) | `--bootstrap` **silent install** (`winget` / `brew`) / [Official](https://ffmpeg.org/download.html) | Windows · macOS · Linux |

> [!IMPORTANT]
> **Onboarding Note**: **Blender, VRoid Studio, and Warudo** are **never auto-downloaded** (direct official installers can be slow); `--bootstrap` opens their Steam Store links so you can install them yourself. Because **Warudo has no macOS version**, macOS cannot run Stage 4 live recording or complete the entire end-to-end pipeline—Stages 0–3 (building and exporting QA-passed VRM 1.0 avatars) still work on macOS, while **Windows 10/11** is recommended for the full end-to-end workflow.

---

## Overview

`vrm-avatar-factory` is a **progressive-disclosure AI skill** built for coding agents (Antigravity, Claude Code, Codex, Cursor) to turn 2D character illustrations (anime, stylized, or Q-version/Chibi) or existing VRM bases into **production-ready VRM 1.0 avatars** for Warudo, Unity, and VSeeFace.

The pipeline automates **VRoid base sculpting → modular Tripo generation → Blender fitting & rigging → V5 SpringBone physics → MToon 1.0 cel lookdev & under-skirt texture cleanup → fresh-import hard QA gates → optional single-avatar Warudo capture**, distilling hard-won geometry, skinning, and physics invariants into deterministic scripts and on-demand deep-dive guides.

---

## Key Capabilities

- **Garment-Aware Skinning & Physics**
  - **Fitted shorts & pants**: Side-isolated `pelvis_leg_L/R` radial projection eliminates buttocks flattening and back-thigh skin poke-through during 75° forward bends, while cleanly bypassing closed-skirt detectors.
  - **Flared / split coats**: Scoped coat-hem isolation keeps open coat tails free of thigh-bone bleed.
  - **Floor-length skirts (V5 long-skirt physics)**: `skirt_physics.py` enforces `center = humanoid.hips` to stop airborne spinning-jump skirt inversion, joins bilateral thigh/shin capsules at each anatomical knee with VRM `+Z` forward bias, strictly caps collider radii across every controlling joint head and simulated tip (`6 mm` default zero-overlap margin), and applies idempotent `FRONT 1.00 / SIDE 0.72 / BACK 0.30` drape ratios.
- **Lossless, Byte-Idempotent LookDev Post-Processors**
  - **MToon 1.0 Cel Shading (`apply_cel_shader.py`)**: Rewrites GLB JSON while preserving original BIN bytes, enforces authored/hidden material precedence over `BLEND`, and supports soft ink outlines on thin bright/white cloth to eliminate dark backface speckles.
  - **Under-Skirt Leg Cavity Cleanup (`underskirt_leg_textures.py`)**: Rasterizes 3D leg-bone tubes onto UV space, strictly protects all non-leg triangles on shared atlases, preserves crisp stocking/boot cuffs and alpha channels, and matches visible face/body skin in linear RGB with 6 px gutter dilation.
- **Strict Fresh-Import QA Gate (`stage3_qa.py`)**
  - Every revised export is audited by fresh-importing the final VRM in a clean Blender session, producing studio turntables and 3 defect-amplifying High-Contrast QA boards.
  - Hard-blocks missing leg spans, welded skirt-leg bridges, skirt-waist thigh bleed, extreme high-kick stretch, missing `hips` center, negative serialized collider clearance, and baked-dark cavities on declared bare-leg zones. Release requires both `qa_complete: true` and `passed: true` in `qa_report.json` for the exact delivered `vrm_sha256`.
- **Single-Avatar Warudo Delivery (Stage 4)**
  - Supports both the **dual-camera physics showcase** (`stage4_warudo_showcase.py`) and the **centered 1920×1080, 30 fps open-stage recorder** (`stage4_center_stage.py`) with transformed-geometry height framing, premultiplied Spout alpha compositing, live contact shadow & floor reflection, and automatic VRoid 7-expression or LED-mask emote binding.

---

## Installation

### Option 1 — Universal Skills CLI (`npx skills`)

```bash
npx skills add baitouwuya/vrm-avatar-factory-skill
```

### Option 2 — Manual Install (Antigravity / Claude Code / Codex / Cursor)

Clone the repository and copy (or symlink) `skills/vrm-avatar-factory/` into your agent's skills directory:

| Agent | Recommended Path |
| --- | --- |
| **Antigravity** | `<workspace>/.agents/skills/vrm-avatar-factory` or `~/.gemini/config/skills/vrm-avatar-factory` |
| **Claude Code** | `~/.claude/skills/vrm-avatar-factory` |
| **Codex** | `~/.codex/skills/vrm-avatar-factory` |
| **Cursor** | `.cursor/skills/vrm-avatar-factory` |

### First-Time Environment Probe & Bootstrap (Run Once)

```bash
# Read-only probe (defaults to reoutfit without VRoid/vrm-ctl; pass --route full_new for 2D-to-VRoid sculpting, --with-stage4 for Warudo)
python skills/vrm-avatar-factory/scripts/env_check.py

# One-shot bootstrap: silently install unattended tools + open Steam pages for required desktop apps
python skills/vrm-avatar-factory/scripts/env_check.py --route reoutfit --bootstrap   # Re-outfit existing VRM (skips VRoid & vrm-ctl)
python skills/vrm-avatar-factory/scripts/env_check.py --route full_new --bootstrap   # Full new avatar from 2D art
```

Automatically probes Python (`Pillow`/`NumPy` + optional Stage 4 capture packages), Blender + VRM Add-on, VRoid Studio, `vrm-ctl`/`vroid-ctl`, Node.js, `tripo-cli` (+ auth status), FFmpeg/`ffprobe`, and Warudo (scanning multi-drive Steam libraries) and writes a gitignored `skills/vrm-avatar-factory/config/env.json`. With `--bootstrap`, unattended CLI/package dependencies (including VRM Add-on once Blender is installed) install silently while Blender, VRoid Studio, and Warudo are never auto-downloaded—instead opening Steam store deep links (`steam://store/365670` / `steam://store/1486350` / `steam://store/2079120`) or Steam web links. See [04-external-tools-setup.md](./skills/vrm-avatar-factory/references/04-external-tools-setup.md) for details.

---

## Pipeline Stages & Canonical Scripts

| Stage / Script | Production Role |
| --- | --- |
| **Entry Point** · [`SKILL.md`](./skills/vrm-avatar-factory/SKILL.md) | Routing card loaded first by the agent: defines Stages 0–4, hard invariants, and symptom-triggered deep-dive routing. |
| **Stage 0** · `stage0_vroid_base.py` / `stage0_tpose_ref.py` / `stage0_audit_base.py` | VRoid base sculpting, canonical T-Pose reference capture, and base audit. |
| **Stage 1** · `stage1_tripo_gen.py` / `stage1_mesh_review.py` | Modular Tripo outfit/hair/accessory generation and multi-view mesh review. |
| **Stage 2** · `stage2_fit_rig_vrm.py` + `vrm_glb.py` + `skirt_physics.py` | Blender fitting, garment-routed skinning (shorts / split coat / skirt), skeleton normalization, V5 long-skirt physics, optional lookdev, and `stage2_report.json` with published `vrm_sha256`. |
| **LookDev** · `apply_cel_shader.py` / `underskirt_leg_textures.py` | Opt-in via `lookdev.cel_shader` and `lookdev.clean_underskirt_legs` in `spec.json`, or runnable standalone as idempotent CLIs. |
| **Stage 3** · `stage3_qa.py` + `qa_high_contrast.py` | Fresh-import structural, stress-pose, serialized V5, and texture QA plus High-Contrast visual diagnostic boards. |
| **Stage 4** · `stage4_warudo_showcase.py` / `stage4_center_stage.py` | Dual-camera physics showcase or single-camera 1920×1080 open-stage recorder (`--scene-only` for JSON review, `--install` to deploy, `--out-mp4` to capture). |

See [01-stage-playbook.md](./skills/vrm-avatar-factory/references/01-stage-playbook.md) and [03-recipes-and-specs.md](./skills/vrm-avatar-factory/references/03-recipes-and-specs.md) for exact CLI flags and declarative spec recipes.

---

## Interactive Offline Playbook

[`docs/index.html`](./docs/index.html) is a self-contained Distill-style offline playbook bundling the 11-node concurrent DAG, full reading packs, visual galleries, and **1-click 100% offline download of the complete 39-file Skill package (`vrm-avatar-factory-skill.zip`, ready to unzip into any agent's `skills/` directory)**:

- **Local Offline Viewing**: Open [`docs/index.html`](./docs/index.html) directly in any browser (zero internet or server required).
- **Online via GitHub Pages**: [https://baitouwuya.github.io/vrm-avatar-factory-skill/](https://baitouwuya.github.io/vrm-avatar-factory-skill/).
- **Refresh After Edits**: Whenever canonical skill files change, rebuild and verify the embedded payload:

```bash
python docs/refresh_index_payload.py
python docs/refresh_index_payload.py --check
```

---

## Progressive-Disclosure Architecture

```text
vrm-avatar-factory-skill/
├── README.md                                  # Chinese README (default)
├── README.en.md                               # English README (this file)
├── README.ja.md                               # Japanese README (日本語)
├── docs/
│   ├── index.html                             # Self-contained offline playbook (39 files / 20 scripts)
│   ├── showcase.html                          # 9-avatar montage HTML5 video player
│   ├── media/                                 # Animated WebP preview, 720p MP4 & 3×3 lineup poster
│   ├── refresh_index_payload.py               # Zero-dependency payload updater
│   └── .nojekyll                              # GitHub Pages static passthrough
└── skills/
    └── vrm-avatar-factory/
        ├── SKILL.md                           # [Level 1] Routing guide & hard invariants
        ├── config/                            # Proportion presets & Warudo catalog (env.json gitignored)
        ├── templates/                         # env.example.json & character_spec.example.json
        ├── assets/backdrops/                  # Default twilight rooftop stage backdrop
        ├── scripts/                           # Stages 0–4, shared GLB/physics/lookdev tools & C# runtime
        └── references/
            ├── 01-stage-playbook.md           # [Level 2] Exact CLI commands, concurrency DAG & gates
            ├── 02-invariants-and-qa-gates.md  # [Level 2] Export invariants & full release gates
            ├── 03-recipes-and-specs.md        # [Level 2] Declarative parameter recipes
            ├── 04-external-tools-setup.md     # [Level 2] External toolchain links & env setup
            ├── self-audit-and-emergence.md    # [Level 2] Autonomous audit & defect case studies
            └── deep-dives/                    # [Level 3] Symptom-triggered tuning guides
                ├── wig-head-fit-trilemma.md
                ├── warudo-gravity-flip.md
                ├── lateral-ears-cartilage.md
                ├── ahoge-and-ghost-sleeve.md
                ├── chibi-qversion-playbook.md
                ├── aline-skirt-and-high-knee.md
                ├── high-contrast-qa-and-hair-combing.md
                └── oneshot-3x-speedup.md
```

---

## License

Apache-2.0 — see [`LICENSE`](./LICENSE).
