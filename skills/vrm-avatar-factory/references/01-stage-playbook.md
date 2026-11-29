# Stage-by-Stage Execution Playbook & Concurrency Schedule

Use this reference when executing stages, chaining commands, or deciding what can run in parallel vs sequentially.

---

## 1. Concurrency & Batching Rules (3× Faster One-Shot)

| Step | Stage | Mode | Scheduling Rule |
| :--- | :--- | :--- | :--- |
| **01** | Stage 0A | `🔒 Serial Anchor` | Run `env_check.py` ONCE into `config/env.json`. Generate Stage 0A T-Pose image(s) with **strict `concurrency=1`** (`chat_image_2.5_sunburst` rate-limits parallel bursts with 429). |
| **02A** | Stage 0B | `⚡ 3-Way Parallel` | Run VRoid sculpting **in parallel** with `02B` & `02C` (hides 100% of VRoid wall time behind Tripo cloud queue). Skip entirely for `reoutfit` (run `strip_vrm_outfit.py` instead). |
| **03A** | Stage 0C | `🔗 Batch · Parallel` | Chain `make_overlay_and_grid.py` + `stage0_audit_base.py` in one command (< 10s) while Tripo PBR finishes. Loop back to `02A` immediately if `IoU%` or `Eye Δ%` is off. |
| **02B** | Stage 1A | `⚡ Batch Parallel` | Submit all independent 3D modules (`outfit_body`, `hair_ears`, `tail`, `wings`) concurrently (respecting API concurrency cap ≤ 2–3) and wait once. Always run **P2 → Smart UV (`--no-bake`)** before PBR. |
| **02C** | Stage 1B | `⚡ Parallel · Batch Review` | Bake 4K/8K PBR on Smart UV; use a saturated cyan/green mannequin head for hair modules; render all module review sheets in **one** `stage1_mesh_review.py` call. |
| **03B–04B** | Stage 2A/2B/2C | `🔗 Single Process` | Execute landmark fit, back-hair combing, watertight collar/waist sealing, stripping, seam-safe rigging, SpringBone (+ `skirt_pendants`), MToon1 calibration (+ `delight_under_sleeve_ao`), and identity-skeleton VRM 1.0 export in **one** `stage2_fit_rig_vrm.py` invocation (~70–100s). |
| **05** | Stage 3 | `🔗 Chained Immediately` | Chain `stage3_qa.py` right after Stage 2 in a fresh headless Blender process (~25–40s); automatically invokes `qa_high_contrast.py` to produce the **3-Board High-Contrast QA Trinity**. During physics-only hot iterations where geometry is unchanged, you may jump straight to Stage 4 to save 50%. |
| **06–07** | Stage 4 + Deliver | `🔗 Single Command` | Deploy VRM + `FactorySafePoseRuntime.cs`, record 28s Warudo Spout capture, extract dense 1.5fps full-video grid (`dense_all_28s`) + macro closeups, and generate 50/50 Input-vs-Final overlay in one shot (~70s). |

---

## 2. Reference CLI Commands

Assume `SCRIPTS=skills/vrm-avatar-factory/scripts` and `WORK=./workdirs/<slug>`.

### Step 00 — One-Shot Host Environment Probe
```bash
python "$SCRIPTS/env_check.py"
```

### Step 01 — Stage 0A: Avatar-Only T-Pose Reference & Proportion Solve (`concurrency=1`)
```bash
python "$SCRIPTS/stage0_tpose_ref.py" \
  --mode generate \
  --workdir "$WORK" \
  --slug "<slug>" \
  --design-sheet "$WORK/refs/design_sheet.png"
```
**Gate 0A**:
- Arms strictly horizontal (`±3°`), palms flat open down, **both hands 100% empty**.
- All handheld items (weapons, axes, staffs, books, bags), floating pets/companions, and detached VFX/sparkles removed.
- Crown/shoulder/crotch/sole lines clean and aligned.

### Step 02A & 03A — Stage 0B/0C: VRoid Base Sculpt & Audit (Parallel with Stage 1)
*Full-New Path*:
```bash
python "$SCRIPTS/stage0_vroid_base.py" \
  --spec "$WORK/character_spec.json" \
  --workdir "$WORK" \
  --quit-after
```
- **Natural Neck Law**: Keep `body/WholeBody/006..008 = 0.0` (never stretch or hunch neck).
- **Transparent Innerwear Law**: Always query exact `transferable_id` for `InnerTop` / `InnerBottom` before running `transparent-texture`; NEVER target the shared `AdditionalClothingSkinAlphaMask` or Body skin becomes transparent (`alpha_max == 255` mandatory).

*Re-Outfit Path (Existing VRM)*:
```bash
blender --background --factory-startup --python-exit-code 1 \
  --python "$SCRIPTS/strip_vrm_outfit.py" -- \
  --vrm "<source.vrm>" --out "$WORK/<slug>_base.vrm"
```

*Audit & 4-View Orthographic Base Renders (Both Paths)*:
```bash
blender --background --factory-startup --python-exit-code 1 \
  --python "$SCRIPTS/stage0_audit_base.py" -- \
  --vrm "$WORK/<slug>_base.vrm" \
  --outdir "$WORK/stage0_audit" \
  --views-outdir "$WORK/stage0_views"

python "$SCRIPTS/stage0_tpose_ref.py" --mode compare --workdir "$WORK"
```
**Gate 0C**: `Humanoid bones >= 50`, rest pose residual `< 1e-3`, `Body alpha_max == 255`, overlay `IoU%` & `Eye Δ%` aligned.

### Step 02B & 02C — Stage 1A/1B: Pixel-Locked Turnaround + P2 + Smart UV + PBR
```bash
# 1) Clothed T-Pose 4-view (avatar-only, empty hands)
python "$SCRIPTS/stage1_tripo_gen.py" turnaround \
  --spec "$WORK/character_spec.json" --workdir "$WORK" \
  --modules outfit_body --step char --reuse-existing

# 2) Headless clothed mannequin 4-view (erases only head/hair/detachables)
python "$SCRIPTS/stage1_tripo_gen.py" turnaround \
  --spec "$WORK/character_spec.json" --workdir "$WORK" \
  --modules outfit_body --step headless --reuse-existing

# 3) P2 Clay -> Smart UV (--no-bake) -> 4K/8K PBR
python "$SCRIPTS/stage1_tripo_gen.py" mesh \
  --spec "$WORK/character_spec.json" --workdir "$WORK" \
  --modules outfit_body hair_ears --reuse-existing

# 4) Batch review sheet render
blender --background --factory-startup --python-exit-code 1 \
  --python "$SCRIPTS/stage1_mesh_review.py" -- \
  --workdir "$WORK" --spec "$WORK/character_spec.json"
```
**Gate 1**:
- Never pass bare `base_body_back.png` to Tripo 2D (triggers content filter `api_code: 2008`); always feed clothed `[front, left, right, design_back]`.
- Never feed multi-panel grids to Tripo 3D; feed 4 separate single-view PNGs (`multiview-to-model`) or 1 centered ortho PNG (`image-to-model`).
- **Hair Front Shaded Back-Curtain Rule**: The `Hair Front` turnaround reference MUST visibly show shaded back-hair behind the neck/shoulders (never erase the rear hair silhouette from the front view), or Tripo generates a Janus bald/hollow hole across the back of the head.
- **Hollow Puffy-Sleeve Flag**: Inspect the underside of puffy/bell sleeves in `stage1_mesh_review.py` — if Tripo baked dark brownish-gray AO into the hollow sleeve underside, enable `material_stylization.cloth.delight_under_sleeve_ao: true` in Stage 2.
- Verify `P2 -> Smart UV` vertex displacement `== 0.0` and chart compression `>= 8×`.
- Catch bad topology (merged armpits, fused props, broken hands) here before entering Stage 2.

### Step 03B–05 — Stage 2 Assembly + Chained Stage 3 Fresh-Import & High-Contrast QA
```bash
blender --background --factory-startup --python-exit-code 1 \
  --python "$SCRIPTS/stage2_fit_rig_vrm.py" -- \
  --spec "$WORK/character_spec.json" --workdir "$WORK"

blender --background --factory-startup --python-exit-code 1 \
  --python "$SCRIPTS/stage3_qa.py" -- \
  --vrm "$WORK/<slug>.vrm" \
  --outdir "$WORK/qa" \
  --spec "$WORK/character_spec.json"

# Optional standalone 3-Board High-Contrast QA rerun (already auto-run by stage3_qa.py):
blender --background --factory-startup --python-exit-code 1 \
  --python "$SCRIPTS/qa_high_contrast.py" -- \
  --vrm "$WORK/<slug>.vrm" --outdir "$WORK/qa"
```
**Stage 2 Production Assembly Checklist (Declarative Spec Knobs)**:
- **Wig Alignment & Long Back-Hair Combing**: Enable `anchor_x_by_chroma_chin: true` when one-sided head ornaments exist (keep `scale_xyz: [1, 1, 1]`). Enable `back_hair_drape.comb_back_hair` + `full_body_outfit_clearance: true` so back hair sweeps smoothly behind the virtual 72° lowered-arm/puffy-sleeve corridor **before** 6-segment `bob_hair` chains are built; use `front_tendril_trim_z_m` + `front_tendril_taper_m` for clean bust-plumb cheek locks.
- **Exclusive Front Tendrils & Solid-Body Hair Colliders**: `stage2_fit_rig_vrm.py` automatically isolates `sideburn_owned_verts` from `BobHair` (preventing 90° broken hooks on head turns) and binds split `HairBackTorsoCore`, `HairFrontTorsoCore`, `HairSkirtCore`, per-sphere rest-clamped `HairUpperArm_L/R` & `HairForearmHand_L/R`, and neighbor `HairWall_BobHair_i`.
- **Watertight Collar & Waist Sealing**: Keep `skin_strip.neck_cut_z_m` strictly above the collar rim, enable `collar_clamp.snug_to_neck: true` + `fit_overrides.neck_keep_below_m` / `neck_keep_radius_m` (Neck-to-Collarbone `Body` Visibility Seal), and enable `seal_skirt_waist_gap` (two-pass open-rim extrusion + dynamic raycast V-notch seal patch) whenever a skirt meets an overlying corset/bodice.
- **Pleated Skirt Continuity, Independent 3D Pendants & Sleeve Delighting**: Enable `subdivide_long_skirt_edges: true` on tall pleated skirts, `physics_spec.skirt_pendants` (0.3mm welded true 3D hanging ribbons/tassels parented to nearest `SEC_Skirt_*` or `Hips`/`Spine` with moving `Adaptive_Pendant_*` backstops and `exclude_bottom_anchored_straps: true`), and `material_stylization.cloth.delight_under_sleeve_ao: true` for hollow puffy/bell sleeves.

**Gate 3 (Inspect Textured Renders + Mandatory 3-Board High-Contrast QA Trinity + `qa_report.json`)**:
1. `Side-R` — Forehead snug (`hair_forehead_gap <= 0.045 m`), round cranium (`alpha >= 0.80`), zero nose/cheek poke.
2. `Front` & `Back` — Crown/ears centered (`|hair_crown_x_offset_m| <= 0.012 m`), natural shoulder drop, clean collar/hem, zero dark gray under-sleeve AO on raised arms.
3. `macro_Face` — Zero skin poke, zero cyan/green fringe, matched face/body/limb skin tone.
4. `qa_poses_and_physics.png` — 68° standing, 55° arms raised, **15-substep 75° high knee** with skirt drape, active SpringBone sway `>= 3°`, `non_identity_human_bones == 0`, `non_identity_spring_joints == 0`, root-inclusive `rest_overlap == 0.0`.
5. **Board 1 · `qa_semantic_flatcolor.png`** — Unlit flat-color across `Stand 72°` (4 views), `Twist+Wave`, `High Knee 75°`: verify zero Hot Magenta skin pokes, front tendrils 100% Bright Yellow (never hijacked Cyan), no Cyan hair bisecting Electric Blue sleeves, and independent pendants/tassels tagged Neon Lime (`#33FF40`).
6. **Board 2 · `qa_clipping_diff_map.png`** — Signed-distance Red=Clipping / Yellow=Grazing / Gray=Ideal / Blue=Floating heatmap: **HARD FAIL** if `Stand 72°` `clip_arms_verts >= 250` or `Twist+Wave` `clip_arms_verts >= 350`.
7. **Board 3 · `qa_face_orientation.png`** — Blue=Front / Red=Backface / Neon Green=See-Through Hole (with & without hair, including macro collarbone): verify **zero Neon Green see-through holes** at collarbone, neck, or waist/navel, and no hollow red collar bowl.

### Step 06–07 — Stage 4 Warudo Real-Time Verification & Delivery (Optional)
```bash
python "$SCRIPTS/stage4_warudo_showcase.py" \
  --vrm "$WORK/<slug>.vrm" \
  --spec "$WORK/character_spec.json" \
  --outdir "$WORK/stage4_showcase"
```
**Gate 4**:
- `Player.log` shows `WARUDO_NORMALIZE_TRIGGERS == 0`, `non_identity_spring_joints == 0`, `gravityDir == [0, -1, 0]` (confirms real downward gravity, zero 180° flip).
- Extract and inspect a **dense 1.5fps full-video contact sheet (`dense_all_28s`)** across the entire 28s capture (using `stitch_contact_sheet.py` / `make_overlay_and_grid.py`) plus macro closeups of **raised sleeves** (no dark gray baked AO), **collarbone/waist** (watertight), and **skirt pendants** (independent live sway attached cleanly to moving pleats, zero floating or static sticking).
- Back turnaround frames show natural downward hair/skirt drape (zero ghost T-Pose sleeve shelf, zero arm-through-hair skewering).
- Dance/motion frames confirm smooth skirt push, cartilage ear micro-perk (`IsLateral`), and elastic ahoge bounce.
- Archive verified `.vrm`, `character_spec.json`, `qa_report.json`, `qa_high_contrast_report.json`, High-Contrast QA Trinity boards, contact sheets, and 50/50 Input-vs-Final comparison.
