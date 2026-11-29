# VRM Avatar Factory — Progressive-Disclosure AI Skill & Interactive Playbook

Turn 2D anime/stylized character illustrations (or existing VRM bases for re-outfitting) into **production-ready VRM 1.0 avatars** with VRoid base sculpting, Tripo P2 + Smart UV + 4K/8K PBR generation, landmark-relative Blender rigging, MToon1 linear exposure & skin parity, VRM 1.0 SpringBone physics, identity-skeleton normalization, headless multi-pose QA, and optional Warudo real-time verification.

- **AI-Ready Progressive-Disclosure Skill**: [`skills/vrm-avatar-factory/SKILL.md`](./skills/vrm-avatar-factory/SKILL.md) — keeps base context ultra-lean (~115 lines) and loads stage playbooks, 16 failure modes, 7 JSON recipes, and 7 hard-won deep-dive manuals strictly on demand.
- **Integrated Executable Toolset**: 14 production Python scripts + Unity C# runtime bundled under [`skills/vrm-avatar-factory/scripts/`](./skills/vrm-avatar-factory/scripts/) (including `qa_high_contrast.py` and `stitch_contact_sheet.py`).
- **Zero-Dependency Interactive Offline HTML**: [`docs/index.html`](./docs/index.html) (Light Mode, interactive Graph View + Doc View + embedded scripts & visual before/after thumbnails) — open locally by double-clicking or share via GitHub Pages.

---

## Interactive Visual Reference (Human-Friendly & Rapid Sharing)

- **Local Offline Viewing**: Open [`docs/index.html`](./docs/index.html) directly in any browser (zero internet or server required).
- **GitHub Pages**: Configured from `/docs` (`docs/index.html` + `docs/.nojekyll`). Once Pages is enabled on GitHub, share the single URL directly with teammates or other agents.

---

## Progressive-Disclosure Skill Architecture

```text
vrm-avatar-factory-skill/
├── docs/
│   ├── index.html                           # Self-contained offline Light-Mode interactive Graph + Doc reference
│   └── .nojekyll                            # GitHub Pages static passthrough
└── skills/
    └── vrm-avatar-factory/
        ├── SKILL.md                         # [Level 1 · Always Loaded on Activation] ~150-line routing hub & 5 invariants
        ├── config/                          # Non-secret proportion presets & Warudo animation catalog (env.json is gitignored)
        ├── templates/                       # Starter env.example.json & character_spec.example.json
        ├── scripts/                         # [Executable Layer] 14 integrated Python scripts + warudo/FactorySafePoseRuntime.cs
        └── references/
            ├── 01-stage-playbook.md         # [Level 2 · Stage On-Demand] Exact CLI commands, concurrency DAG & gates
            ├── 02-invariants-and-qa-gates.md# [Level 2 · QA On-Demand] 5 invariants, High-Contrast QA gates & 16 failure modes
            ├── 03-recipes-and-specs.md      # [Level 2 · Config On-Demand] 7 declarative JSON parameter recipes
            ├── 04-external-tools-setup.md   # [Level 2 · Setup On-Demand] Toolchain links & env_check.py setup
            └── deep-dives/                  # [Level 3 · Symptom-Triggered Specialist Manuals]
                ├── wig-head-fit-trilemma.md
                ├── warudo-gravity-flip.md
                ├── lateral-ears-cartilage.md
                ├── ahoge-and-ghost-sleeve.md
                ├── aline-skirt-and-high-knee.md
                ├── high-contrast-qa-and-hair-combing.md
                └── oneshot-3x-speedup.md
```

---

## Installation for AI Coding Agents

### Option 1 — Universal Skills CLI (`npx skills`)
```bash
npx skills add baitouwuya/vrm-avatar-factory-skill
```

### Option 2 — Manual Install (Antigravity / Claude Code / Codex / Cursor)
Clone the repository and copy (or symlink) `skills/vrm-avatar-factory/` into your agent's skills directory:
- **Antigravity**: `<workspace>/.agents/skills/vrm-avatar-factory` or `~/.gemini/config/skills/vrm-avatar-factory`
- **Claude Code**: `~/.claude/skills/vrm-avatar-factory`
- **Codex**: `~/.codex/skills/vrm-avatar-factory`
- **Cursor**: `.cursor/skills/vrm-avatar-factory`

### First-Time Host Environment Probe (Run Once)
```bash
python skills/vrm-avatar-factory/scripts/env_check.py
```
This probes Blender, VRM Add-on, `vrm-ctl`/`vroid-ctl`, Node.js, `tripo-cli`, Python (`Pillow`/`NumPy`), FFmpeg, and Warudo once and writes a gitignored `skills/vrm-avatar-factory/config/env.json`. See [`skills/vrm-avatar-factory/references/04-external-tools-setup.md`](./skills/vrm-avatar-factory/references/04-external-tools-setup.md) for download links.

---

## Core Engineering Highlights

1. **Avatar-Only Sanitation**: Automatically strips handheld props (weapons, axes, books, staffs, bags), floating pets/companions, and detached VFX at Stage 0A/1A so both hands stay empty and clean in T-Pose.
2. **3× Faster Concurrency Topology (35–45 min target)**: One-shot env probe + strict Stage 0A `concurrency=1` + 3-way parallel fan-out (`VRoid ∥ Outfit ∥ Hair/PBR`) + single-process Blender Stage 2 chained into Stage 3 fresh-import QA.
3. **Warudo / UniVRM 1.0 Gravity-Flip Immunity**: Post-export `normalize_vrm1_skeleton_identity()` zeroes all Humanoid & SpringBone local rotations (`max_bind_err = 0.0`, `WARUDO_NORMALIZE_TRIGGERS == 0`) so Warudo never inverts downward gravity upward.
4. **Full Garment, Hair & Pendant Coverage**: Verified declarative recipes for oversized outerwear, fitted/armor outfits, long back-combed hair (`comb_back_hair` + `sideburn_owned_verts` + shared solid-body colliders), cartilage lateral ears, 3D curved ahoge, wide pleated A-line skirts with 0.3mm welded child `skirt_pendants`, watertight collar/waist sealing, and puffy-sleeve AO delighting.
5. **3-Board High-Contrast QA Trinity**: Auto-runs `qa_high_contrast.py` during Stage 3 to generate unlit semantic flat-color (`qa_semantic_flatcolor.png`), Red/Blue signed-distance clipping diff map (`qa_clipping_diff_map.png`), and Blue/Red/Green Face Orientation (`qa_face_orientation.png`) boards that catch arm-skewering, hijacked tendrils, and collarbone/navel cutouts textured renders hide.

---

## License

Apache-2.0 — see [`LICENSE`](./LICENSE).
