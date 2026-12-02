---
name: vrm-avatar-factory
description: >-
  Build, re-outfit, rig, and verify one VRM 1.0 avatar from anime, stylized,
  or Q-version/Chibi art or an existing VRM base. Covers VRoid sculpting,
  modular Tripo generation, Blender fitting and SpringBone, MToon 1.0 lookdev,
  fresh-import QA, and optional Warudo showcase recording.
---

# VRM Avatar Factory (Progressive-Disclosure Skill)

> **Design Principle**: Reason from **first-principles geometric invariants** and tune declaratively via JSON specs (`character_spec.json`) using the bundled executable scripts in [`./scripts/`](./scripts/). **Do NOT load every reference file upfront** — read only the specific `references/` or `references/deep-dives/` file required by your current stage or observed defect.

---

## 0. First-Run Environment Preflight & Auto-Bootstrap (Mandatory Before Stage 0A)

Before starting any avatar build when `config/env.json` does not exist yet (or whenever a tool is missing on a fresh machine), **always** run [`scripts/env_check.py`](./scripts/env_check.py) first with the matching `--route` (`full_new`, `reoutfit`, or `qa_only`; add `--with-stage4` only if the user wants Warudo recording):

```bash
# Read-only probe first (defaults to `reoutfit`, where VRoid Studio & vrm-ctl are optional; pass `--route full_new` for 2D-to-VRoid sculpting)
python skills/vrm-avatar-factory/scripts/env_check.py --route reoutfit

# One-shot bootstrap: silently install unattended tools + open Steam/download pages for manual apps required by the chosen route
python skills/vrm-avatar-factory/scripts/env_check.py --route reoutfit --bootstrap   # Re-outfit existing VRM (no VRoid / vrm-ctl needed)
python skills/vrm-avatar-factory/scripts/env_check.py --route full_new --bootstrap   # Full new avatar from 2D art
```

- **Silent auto-install (`--install-silent` / `--bootstrap`)**: Installs missing `pillow`/`numpy`, `VRM Add-on for Blender` (official Extension ZIP via `blender --command extension install-file`, once Blender is installed), `Node.js`, `tripo-cli` (`npm i -g`), `FFmpeg` (`--with-stage4`), Stage 4 Python packages (`glfw`, `SpoutGL`, `websocket-client`), and prebuilt `vrm-ctl` from GitHub Releases (Windows `x86_64` / macOS Universal, SHA-256 verified, no Rust required; falls back to `cargo install` if needed).
- **Never auto-download Blender, VRoid Studio, or Warudo**: Large desktop installers / official direct downloads can be slow; leave all three for the user to install via **Steam** or official sites. Passing `--open-manual` / `--bootstrap` launches the Steam client deep link (`steam://store/365670` for Blender, `steam://store/1486350` for VRoid Studio, `steam://store/2079120` for Warudo) or falls back to the Steam Store web URL if Steam is not detected.
- **Stop & guide on remaining missing items**: If `env_check.py` still exits non-zero (`manual_required` non-empty, or `tripo_auth` advisory triggered), present the missing tools, Steam/download links, and setup steps from [`references/04-external-tools-setup.md`](./references/04-external-tools-setup.md) clearly to the user and pause until installed, then re-run `env_check.py` to refresh `config/env.json`.

---

## 1. Fast-Path Execution Topology (Target: 35–45 min)

```text
[01 🔒 Stage 0A] Env preflight (`env_check.py`) + Dressed Front T-Pose (`design_tpose_ref.png`) → pixel-locked grey-bodysuit ref (`base_bodysuit_ref.png`) + bare-head VRoid solver  (skip on `reoutfit`)
        │
        ▼
[02 🔗 Stage 0B] Base VRM prep: VRoid sculpt + transparent innerwear (`stage0_vroid_base.py`) OR strip old outfit (`strip_vrm_outfit.py` for `reoutfit`)
        │
        ▼
[03 🔗 Stage 0C] Headless Blender audit (≥50 bones, rest residual < 1e-3) + render orthographic 4-view `stage0_views/base_body_{front,left,back,right}.png` (& optional overlay check; loop back to 02 if proportion off)
        │
        ├──► [04A ⚡ Stage 1A] Outfit pixel-locked 4-view (`char_tpose` → `headless_outfit`) + Tripo P2 → Smart UV → 4K/8K PBR
        │                                                                                        (parallel with 04B)
        ├──► [04B ⚡ Stage 1B] Hair / ears / tail / wings (chroma-mannequin isolation) + Tripo P2 → Smart UV → 4K/8K PBR + batch 4-view review
        │
        ▼ (converge: `<slug>_base.vrm` + audited landmarks + textured modules)
[05A→05B→05C 🔗 Stage 2] Single Blender run: fit + strip + seam-safe rig + V5 SpringBone + normalized VRM 1.0 export → optional MToon 1.0 cel & under-skirt leg cleanup
        │
        ▼ (chain immediately)
[06 🔗 Stage 3] Fresh-import Blender QA (serialized V5/cavity gates + self-audit + 3-Board High-Contrast diagnostics)
        │ (if gate fails → hot-iterate Stage 2 via JSON spec patch in ~2 min)
        ├──► [08 ✅ Final Delivery] Verified VRM 1.0 + matching `qa_report.json` SHA-256 (works on Windows / macOS / Linux)
        └──► [07 🎬 Stage 4 · Optional, Windows only] Warudo dual-camera showcase or 1920×1080 center-stage recording → [08 ✅]
```

### Route Selection
- **New Avatar from 2D Art (`full_new`)**: Run `01 → 02 → 03 → (04A ∥ 04B) → 05 → 06 → 08` (plus optional `07` on Windows).
- **Q-Version / Chibi Avatar (`< 4.6` heads, furisode sleeves, curved animal tail, exposed midriff, or heterochromia)**: Load [`references/deep-dives/chibi-qversion-playbook.md`](./references/deep-dives/chibi-qversion-playbook.md) right after Stage 0A! Uses `chibi_super_4head` VRoid base + Stage 2 `chibi_reproportion` (warps all 58 Face BlendShapes & bones cleanly down to 3.2–4.0 heads) + `furisode_mode` + modular `tail` + `midriff_exposed` + native `heterochromia`.
- **Re-Outfit Existing VRM (`reoutfit`)**: Skip `01` & VRoid sculpting (no VRoid Studio / `vrm-ctl` required); start at `02` with [`scripts/strip_vrm_outfit.py`](./scripts/strip_vrm_outfit.py) → `03` (`base_body_*.png` + audit) → `(04A ∥ 04B)` → `05` → `06` → `08`.
- **Hot-Iterate Rig / Physics / Material**: Start with the JSON spec (`chibi_reproportion`, `fit_overrides`, `physics_spec`, `vrm_expressions`, `material_stylization`, `lookdev`) and re-run **Stage 2 + Stage 3**. Change shared scripts only for a reproduced invariant failure and within the current tool-edit scope.

---

## 2. Non-Negotiable Rules & 5 Universal Invariants

0. **Avatar-only sanitation.** Strip handheld items, companions, and detached VFX from Stage 0A/1A input. Keep both hands empty and open in T-Pose.
1. **Skin parity.** Put exposed module skin on a dedicated normal-map-free material that matches the VRoid Body's MToon 1.0 skin response.
2. **Highlight headroom.** Budget bright cloth in linear space and scope despill to the mannequin signal. Optional post-export `lookdev` applies lossless cel styling and cleans baked-dark under-skirt leg texels with cuff and atlas protection.
3. **Anatomical anchors.** Fit from measured landmarks and connected garment surfaces. Preserve the independent leg tubes and keep the fitted hip crease on the body’s weight gradient.
4. **Fresh-import QA.** Review multi-pose, pure-geometry, and High-Contrast boards. When a reference is available, read the face overlay alongside the three-quarter silhouette.
5. **Spring rest clearance and identity skeleton.** Check controlling heads and simulated tips. Long-skirt `long_v5` uses a hips center, knee-joined capsules, and asymmetric drape. Normalize local rotations on export.

### Self-Audit & Problem-Emergence Gate

- **Stage 2** — Always invoke Blender with `--python-exit-code 1` so a Python exception never silently exits `0` with a stale `.vrm`. Validate ownership against connected surfaces and local landmarks before export, and rerun Stage 3 from a fresh import after every changed export (including physics-only revisions).
- **Stage 3** — Require full `qa_report.passed` and `qa_report.qa_complete` for the exact VRM. Inspect `self_audit`, `serialized_glb`, and the weight domain, skeleton X-ray, and stress/expression boards alongside studio and High-Contrast renders.
- **Stage 4** — Review the contact sheet and consecutive frames around motion and expression changes. Trace any defect to its source, then repeat Stage 3 and the affected runtime checks on the revised export.

Use the investigation loop and visual probes in the [self-audit and emergence reference](./references/self-audit-and-emergence.md).

---

## 3. Progressive-Disclosure Reference Router (Load On Demand Only)

| When you need… | Open ONLY this file |
| :--- | :--- |
| Stage commands, concurrency, release gates, and dual/single-camera capture | [`references/01-stage-playbook.md`](./references/01-stage-playbook.md) |
| Self-audit evidence, diagnostic boards, or an unfamiliar visual defect | [`references/self-audit-and-emergence.md`](./references/self-audit-and-emergence.md) |
| Full 5 invariants, numeric & High-Contrast QA gates, and all 16 root-cause failure modes | [`references/02-invariants-and-qa-gates.md`](./references/02-invariants-and-qa-gates.md) |
| Spec recipes for fitted outfits, V5 skirts, cel styling, cavity cleanup, and Chibi staging | [`references/03-recipes-and-specs.md`](./references/03-recipes-and-specs.md) |
| Host toolchain, `config/env.json`, Warudo runtime deployment, and Spout alpha | [`references/04-external-tools-setup.md`](./references/04-external-tools-setup.md) |
| Starter templates for `config/env.json` or `character_spec.json` | [`templates/env.example.json`](./templates/env.example.json) / [`templates/character_spec.example.json`](./templates/character_spec.example.json) |
| **Deep-Dive** · Wig off-center, protruding bangs, flat back skull, or forehead poke | [`references/deep-dives/wig-head-fit-trilemma.md`](./references/deep-dives/wig-head-fit-trilemma.md) |
| **Deep-Dive** · Hair/skirt flipping 180° upward or floating in Warudo / Unity | [`references/deep-dives/warudo-gravity-flip.md`](./references/deep-dives/warudo-gravity-flip.md) |
| **Deep-Dive** · Lateral/animal/elf ears stiff, split-deformed, rubbery, or swept backward | [`references/deep-dives/lateral-ears-cartilage.md`](./references/deep-dives/lateral-ears-cartilage.md) |
| **Deep-Dive** · Long curved ahoge stiff/truncated, or hair floating on invisible T-Pose sleeve shelf | [`references/deep-dives/ahoge-and-ghost-sleeve.md`](./references/deep-dives/ahoge-and-ghost-sleeve.md) |
| **Deep-Dive** · V5 skirt selection, airborne inversion, or failure at 75° high knee | [`references/deep-dives/aline-skirt-and-high-knee.md`](./references/deep-dives/aline-skirt-and-high-knee.md) |
| **Deep-Dive** · Lowered-arm hair skewering, hijacked tendrils, collarbone/navel holes, static pendants, or 3-Board High-Contrast QA | [`references/deep-dives/high-contrast-qa-and-hair-combing.md`](./references/deep-dives/high-contrast-qa-and-hair-combing.md) |
| **Deep-Dive** · Q-Version / Chibi (3.2–4.5 heads), furisode hanging sleeves, curved cat/fox tails, exposed midriff, or heterochromia eyes | [`references/deep-dives/chibi-qversion-playbook.md`](./references/deep-dives/chibi-qversion-playbook.md) |
| **Deep-Dive** · Pipeline taking > 60 min — optimizing concurrency & cutting rework 3× | [`references/deep-dives/oneshot-3x-speedup.md`](./references/deep-dives/oneshot-3x-speedup.md) |

---

## 4. Bundled Scripts & Assets

| Stage | Integrated Script | Purpose |
| :--- | :--- | :--- |
| Setup | [`scripts/env_check.py`](./scripts/env_check.py) | One-shot host probe writing `config/env.json` |
| Shared | [`scripts/common.py`](./scripts/common.py) | Config, spec, and process helpers |
| Shared | [`scripts/vrm_glb.py`](./scripts/vrm_glb.py) | GLB I/O, accessors, and rest-space geometry |
| Stage 0A | [`scripts/stage0_tpose_ref.py`](./scripts/stage0_tpose_ref.py) | Avatar-only T-Pose reference generator, proportion solver & VRoid matcher |
| Stage 0B | [`scripts/stage0_vroid_base.py`](./scripts/stage0_vroid_base.py) | Native `vrm-ctl`/`vroid-ctl` declarative sculpting & transparent innerwear |
| Stage 0B (Reoutfit) | [`scripts/strip_vrm_outfit.py`](./scripts/strip_vrm_outfit.py) | Strip old outfit meshes from an existing VRM while preserving base rig/face |
| Stage 0C | [`scripts/stage0_audit_base.py`](./scripts/stage0_audit_base.py) | Headless Blender base VRM auditor & 4-view orthographic renderer |
| Stage 1A/1B | [`scripts/stage1_tripo_gen.py`](./scripts/stage1_tripo_gen.py) | Pixel-locked 4-view turnaround (avatar-only) + Tripo P2 clay + Smart UV + 4K/8K PBR |
| Stage 1B | [`scripts/stage1_mesh_review.py`](./scripts/stage1_mesh_review.py) | Batch 4-view clay & textured mesh review renderer |
| Stage 2 | [`scripts/stage2_fit_rig_vrm.py`](./scripts/stage2_fit_rig_vrm.py) | Fit, rig, shade, and export VRM 1.0 |
| Stage 2 / standalone | [`scripts/skirt_physics.py`](./scripts/skirt_physics.py) | V5 long-skirt profile authoring and validation |
| Stage 2 / standalone | [`scripts/apply_cel_shader.py`](./scripts/apply_cel_shader.py) | Idempotent MToon 1.0 cel pass |
| Stages 2–3 / standalone | [`scripts/underskirt_leg_textures.py`](./scripts/underskirt_leg_textures.py) | Baked-dark leg atlas repair and audit |
| Stage 3 | [`scripts/stage3_qa.py`](./scripts/stage3_qa.py) | Fresh-import VRM 1.0 self-audit, diagnostic boards, pure-geometry and multi-pose studio QA (auto-invokes High-Contrast QA) |
| Stage 3 (High-Contrast) | [`scripts/qa_high_contrast.py`](./scripts/qa_high_contrast.py) | 3-Board High-Contrast QA Trinity (`qa_semantic_flatcolor.png`, `qa_clipping_diff_map.png`, `qa_face_orientation.png`) |
| Stage 4 | [`scripts/stage4_warudo_showcase.py`](./scripts/stage4_warudo_showcase.py) | Dual-camera studio showcase and review sheets |
| Stage 4 | [`scripts/stage4_center_stage.py`](./scripts/stage4_center_stage.py) | Single-camera open stage or room capture, plus scene preview |
| Stage 4 asset | [`assets/backdrops/twilight_rooftop_stage.png`](./assets/backdrops/twilight_rooftop_stage.png) | Default open-stage backdrop |
| Stage 4 (Unity C#) | [`scripts/warudo/FactorySafePoseRuntime.cs`](./scripts/warudo/FactorySafePoseRuntime.cs) | Warudo safe-core pose guard + `IsLateral` cartilage ear liveliness |
| Helpers | [`scripts/make_overlay_and_grid.py`](./scripts/make_overlay_and_grid.py) | Sub-second 4-panel Red/Blue overlay, 50/50 compare & contact sheets |
| Helpers | [`scripts/stitch_contact_sheet.py`](./scripts/stitch_contact_sheet.py) | Standalone Pillow CLI wrapper for labeled multi-tile contact sheet stitching |

> **Human-Friendly Visual Reference**: Open [`../../docs/index.html`](../../docs/index.html) directly in any browser (100% offline, Light Mode) for the interactive 11-node Graph View, visual before/after thumbnails, and collapsible deep-dive cards.
