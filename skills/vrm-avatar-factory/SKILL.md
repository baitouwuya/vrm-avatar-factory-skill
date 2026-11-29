---
name: vrm-avatar-factory
description: >-
  End-to-end production pipeline and integrated CLI toolset for turning 2D character
  art (anime, doll, or true 3.2-4.5 head Q-version/Chibi, or existing VRM bases for
  re-outfitting) into production-grade VRM 1.0 avatars with VRoid base sculpting,
  rest-pose chibi reproportioning, Tripo P2/SmartUV/PBR generation, landmark-relative
  Blender rigging (including furisode hanging sleeves, curved cat/fox tails, exposed
  midriff, and heterochromia eyes), MToon1 linear exposure & skin parity, VRM 1.0
  SpringBone physics, identity skeleton normalization, fresh-import rig self-audit
  and diagnostic boards, and optional Warudo real-time verification. Use this skill
  whenever creating, re-outfitting, rigging, debugging, or QA-testing a VRM 1.0
  anime, stylized, or Q-version/Chibi avatar.
---

# VRM Avatar Factory (Progressive-Disclosure Skill)

> **Design Principle**: Reason from **first-principles geometric invariants** and tune declaratively via JSON specs (`character_spec.json`) using the bundled executable scripts in [`./scripts/`](./scripts/). **Do NOT load every reference file upfront** — read only the specific `references/` or `references/deep-dives/` file required by your current stage or observed defect.

---

## 1. Fast-Path Execution Topology (Target: 35–45 min)

```text
[01 🔒 Stage 0A] One-shot env probe + Avatar-only T-Pose 4-view + proportion solve
        │
        ├──► [02A ⚡ Stage 0B] VRoid sculpt / transparent innerwear (or skip if re-outfitting)
        │        └──► [03A 🔗 Stage 0C] Visual proportion review + landmark and overlay diagnosis
        │
        ├──► [02B ⚡ Stage 1A] Outfit & modular parts Tripo P2 clay + Smart UV  (parallel w/ 02A & 02C)
        │
        └──► [02C ⚡ Stage 1B] 4K/8K PBR texturing + chroma-mannequin hair isolation & batch review
                 │
                 ▼ (converge)
        [03B+04A+04B 🔗 Stage 2] Single Blender run: fit + strip + seam-safe rig + SpringBone + MToon1 + identity-skeleton VRM 1.0 export
                 │
                 ▼ (chain immediately)
        [05 🔗 Stage 3] Fresh-import Blender QA (self_audit + diagnostic boards + multi-pose and high-contrast review)
                 │ (if gate fails → hot-iterate Stage 2 via JSON specPatch in ~2 min)
                 ▼
        [06+07 🔗 Stage 4] Optional Warudo real-time 3-point studio showcase (WARUDO_NORMALIZE_TRIGGERS == 0 + dense 1.5fps audit) + 50/50 delivery
```

### Route Selection
- **New Avatar from 2D Art (`full_new`)**: Run `01 → (02A→03A) ∥ 02B ∥ 02C → 03B..04B → 05 → 06..07`.
- **Q-Version / Chibi Avatar (`< 4.6` heads, furisode sleeves, curved animal tail, exposed midriff, or heterochromia)**: Load [`references/deep-dives/chibi-qversion-playbook.md`](./references/deep-dives/chibi-qversion-playbook.md) right after Stage 0A! Uses `chibi_super_4head` VRoid base + Stage 2 `chibi_reproportion` (warps all 58 Face BlendShapes & bones cleanly down to 3.2–4.0 heads) + `furisode_mode` + modular `tail` + `midriff_exposed` + native `heterochromia`.
- **Re-Outfit Existing VRM (`reoutfit`)**: Skip `02A` VRoid sculpting; run [`scripts/strip_vrm_outfit.py`](./scripts/strip_vrm_outfit.py) on the source VRM, then `03A → 01 (dress on base views) → 02B/02C → Stage 2 → Stage 3`.
- **Hot-Iterate Rig / Physics / Material**: Start with the JSON spec (`chibi_reproportion`, `fit_overrides`, `physics_spec`, `vrm_expressions`, `material_stylization`) and re-run **Stage 2 + Stage 3**. Change shared scripts only for a reproduced invariant failure and within the current tool-edit scope.

---

## 2. Non-Negotiable Rules & 5 Universal Invariants

0. **Avatar-Only Sanitation (Stage 0A / 1A Mandatory)**: Completely strip all **handheld items** (weapons, axes, staffs, books, bags), **floating pets/companions**, and **detached floating VFX/sparkles** from source art. Keep both hands empty and open in T-Pose so arm-span measurement, finger topology, and rigging stay clean.
1. **Invariant 01 — Cross-Material Skin Parity**: Isolate unstripped module skin onto a dedicated **normal-map-free** material inheriting the exact base-body MToon1 `baseColorFactor / shadeColorFactor / shadingShiftFactor / shadingToonyFactor / giEqualizationFactor` (`skin_tone_parity == PASS`).
2. **Invariant 02 — Linear-Space Highlight Headroom**: MToon1 `baseColorFactor` is **linear** (`0.85` linear ≈ `0.93` sRGB). Keep bright/white garments in `[0.62, 0.70]` linear (`highlight_clipping_ratio < 5%`) and NEVER run global binary despill on skin or colored cloth.
3. **Invariant 03 — Relative Anatomical Anchors**: Zero hardcoded meters. Anchor all cutoffs, collar clearances, hem seams, wig alignment, and colliders to measured skeleton landmarks (`neck.z`, `upperArm.z`, `chest.z`, `hips.z`, `upperLeg.z`, `height`).
4. **Invariant 04 — Natural-Pose, Pure-Geometry, Face-Match & High-Contrast QA**: Never trust T-Pose or textured renders alone. Always verify in a **fresh Blender import** across 68°/72° standing + 5 poses (including **15-substep 75° high knee**), the **3-Panel 2D-vs-3D Face Alignment Overlay** (`qa_face_match.png` when a reference is available, interpreted alongside three-quarter facial volume, iris clarity, and outline quality), AND all **3 High-Contrast QA boards** (`qa_semantic_flatcolor.png`, `qa_clipping_diff_map.png`, `qa_face_orientation.png`): `pose_base_poke_count == 0`, `front_backface_hole_count == 0`, zero Neon Green see-through holes, `Stand 72°` arm-clip `< 250`, `Twist+Wave` arm-clip `< 350`, `hair_forehead_gap <= 0.045 m`, `|hair_crown_x_offset_m| <= 0.012 m`, `effective_physics_sway >= 3.0°`.
5. **Invariant 05 — Surface-Fitted Colliders & Identity Skeleton**: Bind hanging chains to surface-sampled `Adaptive_*` colliders (excluding T-Pose sleeves for hair) with **root-inclusive** `rest_overlap == 0.0` (`min_clearance >= +5 mm`). Always normalize exported VRM 1.0 skeletons to identity local rotations (`non_identity_human_bones == 0`, `non_identity_spring_joints == 0`) so UniVRM/Warudo never flips downward gravity upward.


### Self-Audit & Problem-Emergence Gate

- **Stage 2** — Always invoke Blender with `--python-exit-code 1` so a Python exception never silently exits `0` with a stale `.vrm`. Validate ownership against connected surfaces and local landmarks before export, and rerun Stage 3 from a fresh import after every changed export (including physics-only revisions).
- **Stage 3** — Require `qa_complete`, inspect `qa_report.json` → `self_audit`, and resolve errors and visibly confirmed risks. Open **`qa_weight_domain_map.png`**, **`qa_skeleton_xray.png`**, and **`qa_stress_and_expressions.png`** alongside the studio renders and High-Contrast QA boards. Inspect every tile even when the audit reports `no_findings`.
- **Stage 4** — When Warudo is in scope, review the dense contact sheet and consecutive frames around motion or expression changes. Investigate any new symptom with **hypothesis → quantitative probe → visual critique → root-cause fix → fresh verification**. Apply this loop to unexpected artifacts even when no existing check names the defect. Record the findings, visual evidence, remediation, and rerun results before delivery.

The visual probes, failure taxonomy, and investigation loop are in the [self-audit and emergence reference](./references/self-audit-and-emergence.md). This gate applies to all Stage 2–4 runs and takes precedence over visual-review shortcuts in the stage playbook.

---

## 3. Progressive-Disclosure Reference Router (Load On Demand Only)

| When you need… | Open ONLY this file |
| :--- | :--- |
| Exact CLI flags, concurrency caps (`Stage 0A = 1`, `Stage 1 = parallel`), and per-stage gates | [`references/01-stage-playbook.md`](./references/01-stage-playbook.md) |
| Self-audit evidence, diagnostic boards, or an unfamiliar visual defect | [`references/self-audit-and-emergence.md`](./references/self-audit-and-emergence.md) |
| Full 5 invariants, numeric & High-Contrast QA gates, and all 16 root-cause failure modes | [`references/02-invariants-and-qa-gates.md`](./references/02-invariants-and-qa-gates.md) |
| Ready-to-adapt declarative JSON recipes (VRoid, oversized, fitted, hair/ears/ahoge, A-line skirt, MToon1, back-combed hair & pendants) | [`references/03-recipes-and-specs.md`](./references/03-recipes-and-specs.md) |
| Installing Blender, VRM Add-on, VRoid Studio, `vrm-ctl`, `tripo-cli`, Warudo, or writing `config/env.json` | [`references/04-external-tools-setup.md`](./references/04-external-tools-setup.md) |
| Starter templates for `config/env.json` or `character_spec.json` | [`templates/env.example.json`](./templates/env.example.json) / [`templates/character_spec.example.json`](./templates/character_spec.example.json) |
| **Deep-Dive** · Wig off-center, protruding bangs, flat back skull, or forehead poke | [`references/deep-dives/wig-head-fit-trilemma.md`](./references/deep-dives/wig-head-fit-trilemma.md) |
| **Deep-Dive** · Hair/skirt flipping 180° upward or floating in Warudo / Unity | [`references/deep-dives/warudo-gravity-flip.md`](./references/deep-dives/warudo-gravity-flip.md) |
| **Deep-Dive** · Lateral/animal/elf ears stiff, split-deformed, rubbery, or swept backward | [`references/deep-dives/lateral-ears-cartilage.md`](./references/deep-dives/lateral-ears-cartilage.md) |
| **Deep-Dive** · Long curved ahoge stiff/truncated, or hair floating on invisible T-Pose sleeve shelf | [`references/deep-dives/ahoge-and-ghost-sleeve.md`](./references/deep-dives/ahoge-and-ghost-sleeve.md) |
| **Deep-Dive** · Wide A-line skirt crumpling on legs or failing 75° high-knee test | [`references/deep-dives/aline-skirt-and-high-knee.md`](./references/deep-dives/aline-skirt-and-high-knee.md) |
| **Deep-Dive** · Lowered-arm hair skewering, hijacked tendrils, collarbone/navel holes, static pendants, or 3-Board High-Contrast QA | [`references/deep-dives/high-contrast-qa-and-hair-combing.md`](./references/deep-dives/high-contrast-qa-and-hair-combing.md) |
| **Deep-Dive** · Q-Version / Chibi (3.2–4.5 heads), furisode hanging sleeves, curved cat/fox tails, exposed midriff, or heterochromia eyes | [`references/deep-dives/chibi-qversion-playbook.md`](./references/deep-dives/chibi-qversion-playbook.md) |
| **Deep-Dive** · Pipeline taking > 60 min — optimizing concurrency & cutting rework 3× | [`references/deep-dives/oneshot-3x-speedup.md`](./references/deep-dives/oneshot-3x-speedup.md) |

---

## 4. Integrated Executable Scripts (`./scripts/` — 14 Python Scripts + Unity C#)

First run **once** per machine to generate `config/env.json`:
```bash
python skills/vrm-avatar-factory/scripts/env_check.py
```

| Stage | Integrated Script | Purpose |
| :--- | :--- | :--- |
| Setup | [`scripts/env_check.py`](./scripts/env_check.py) | One-shot host probe writing `config/env.json` |
| Shared | [`scripts/common.py`](./scripts/common.py) | Shared config/spec/process helpers |
| Stage 0A | [`scripts/stage0_tpose_ref.py`](./scripts/stage0_tpose_ref.py) | Avatar-only T-Pose reference generator, proportion solver & VRoid matcher |
| Stage 0B | [`scripts/stage0_vroid_base.py`](./scripts/stage0_vroid_base.py) | Native `vrm-ctl`/`vroid-ctl` declarative sculpting & transparent innerwear |
| Stage 0B (Reoutfit) | [`scripts/strip_vrm_outfit.py`](./scripts/strip_vrm_outfit.py) | Strip old outfit meshes from an existing VRM while preserving base rig/face |
| Stage 0C | [`scripts/stage0_audit_base.py`](./scripts/stage0_audit_base.py) | Headless Blender base VRM auditor & 4-view orthographic renderer |
| Stage 1A/1B | [`scripts/stage1_tripo_gen.py`](./scripts/stage1_tripo_gen.py) | Pixel-locked 4-view turnaround (avatar-only) + Tripo P2 clay + Smart UV + 4K/8K PBR |
| Stage 1B | [`scripts/stage1_mesh_review.py`](./scripts/stage1_mesh_review.py) | Batch 4-view clay & textured mesh review renderer |
| Stage 2 | [`scripts/stage2_fit_rig_vrm.py`](./scripts/stage2_fit_rig_vrm.py) | Core assembly engine: fit, comb, strip/seal, seam-safe rig, SpringBone, MToon1 & identity-skeleton VRM 1.0 export |
| Stage 3 | [`scripts/stage3_qa.py`](./scripts/stage3_qa.py) | Fresh-import VRM 1.0 self-audit, diagnostic boards, pure-geometry and multi-pose studio QA (auto-invokes High-Contrast QA) |
| Stage 3 (High-Contrast) | [`scripts/qa_high_contrast.py`](./scripts/qa_high_contrast.py) | 3-Board High-Contrast QA Trinity (`qa_semantic_flatcolor.png`, `qa_clipping_diff_map.png`, `qa_face_orientation.png`) |
| Stage 4 | [`scripts/stage4_warudo_showcase.py`](./scripts/stage4_warudo_showcase.py) | Warudo 3-point studio real-time recorder & contact sheet generator |
| Stage 4 (Unity C#) | [`scripts/warudo/FactorySafePoseRuntime.cs`](./scripts/warudo/FactorySafePoseRuntime.cs) | Warudo safe-core pose guard + `IsLateral` cartilage ear liveliness |
| Helpers | [`scripts/make_overlay_and_grid.py`](./scripts/make_overlay_and_grid.py) | Sub-second 4-panel Red/Blue overlay, 50/50 compare & contact sheets |
| Helpers | [`scripts/stitch_contact_sheet.py`](./scripts/stitch_contact_sheet.py) | Standalone Pillow CLI wrapper for labeled multi-tile contact sheet stitching |

> **Human-Friendly Visual Reference**: Open [`../../docs/index.html`](../../docs/index.html) directly in any browser (100% offline, Light Mode) for the interactive 11-node Graph View, visual before/after thumbnails, and collapsible deep-dive cards.
