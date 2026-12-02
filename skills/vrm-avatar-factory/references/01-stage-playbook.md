# Stage-by-Stage Execution Playbook & Concurrency Schedule

Use this reference when executing stages, chaining commands, or deciding what can run in parallel vs sequentially.

---

## 1. Concurrency & Batching Rules (3× Faster One-Shot)

| Step | Stage | Mode | Scheduling Rule |
| :--- | :--- | :--- | :--- |
| **01** | Stage 0A | `🔒 Serial Anchor` | Run `env_check.py` ONCE into `config/env.json`. On `full_new`, run `stage0_tpose_ref.py --mode generate` with **strict `concurrency=1`** to produce dressed `design_tpose_ref.png` → zero-pollution in-place matte-grey `base_bodysuit_ref.png` (pixel-lock verified, optional `--skip-bodysuit-ref`) + calibrated bare-head VRoid sliders. Skip on `reoutfit`. |
| **02** | Stage 0B | `🔗 Base Prep` | Produce `<slug>_base.vrm`: run `stage0_vroid_base.py` on `full_new`, or run `strip_vrm_outfit.py` on `reoutfit` (no VRoid Studio / `vrm-ctl` needed). |
| **03** | Stage 0C | `🔗 Base Views & Audit` | Run `stage0_audit_base.py` (< 10 s) to audit `≥ 50` bones / rest residual and render orthographic `stage0_views/base_body_{front,left,back,right}.png` + `base_views_meta.json` required by Stage 1. On `full_new`, optionally check proportion overlay and loop back to `02` if off. |
| **04A** | Stage 1A | `⚡ Parallel` | Dress `base_body_*.png` into pixel-locked `char_tpose_*` → `headless_outfit_tpose_*`, then run Tripo **P2 → Smart UV (`--no-bake`) → 4K/8K PBR** for `outfit_body` in parallel with `04B`. |
| **04B** | Stage 1B | `⚡ Parallel · Batch Review` | Generate hair/ears/tail/wings with a saturated cyan/green mannequin head (P2 → Smart UV → 4K/8K PBR) in parallel with `04A` (respecting API cap ≤ 2–3), then review all modules in **one** `stage1_mesh_review.py` call. |
| **05A–05C** | Stage 2A/2B/2C | `🔗 Single Process` | Execute landmark fit, back-hair combing, watertight collar/waist sealing, stripping, seam-safe rigging, V5 SpringBone (+ `skirt_pendants`), normalized VRM 1.0 export, and optional post-export MToon 1.0 cel + under-skirt leg cleanup in **one** `stage2_fit_rig_vrm.py` invocation. |
| **06** | Stage 3 | `🔗 Chained Immediately` | Run `stage3_qa.py` in a fresh Blender process after every changed VRM, including physics-only and lookdev revisions. Require full `qa_report.passed && qa_complete` for the exact `vrm_sha256`. |
| **07–08** | Stage 4 (Optional) & Deliver | `🔗 Direct or Single Command` | Deliver verified VRM 1.0 directly once Stage 3 passes (Windows / macOS / Linux). On Windows, optionally run `stage4_warudo_showcase.py` or `stage4_center_stage.py` for live UniVRM 1.0 capture. |

---

## 2. Reference CLI Commands

Run the examples from the repo root. Set `SCRIPTS=skills/vrm-avatar-factory/scripts`, `SLUG` to the spec’s `slug`, and `WORK` to the avatar’s working directory.

### Step 00 — One-Shot Host Environment Probe & First-Run Bootstrap
```bash
# 1) Read-only probe (default route: reoutfit — skips VRoid/vrm-ctl; use --route full_new for 2D-to-VRoid sculpting, --with-stage4 for Warudo)
python "$SCRIPTS/env_check.py"

# 2) If missing tools are reported: silently install CLI/package tools and open Steam/download links for manual apps
#    (Blender, VRoid Studio & Warudo are NEVER auto-downloaded; opens Steam store deep link instead)
python "$SCRIPTS/env_check.py" --route reoutfit --bootstrap
```

### Step 01 — Stage 0A: Avatar-Only T-Pose + Pixel-Locked Grey-Bodysuit Reference & Proportion Solve (`concurrency=1`)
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
- **Two-step bodysuit prompt hygiene**: `base_bodysuit_ref.png` is edited strictly in-place from `design_tpose_ref.png` (matte light-grey sleeveless tank-and-shorts leotard, bald unobstructed face/eyebrows, **never** include `"mannequin"`, `"3D sculpting base-body"`, negative leg/age phrases, or re-framing clauses which cause 6-head drift). Verify `bodysuit_pixel_lock.passed == true` (`sole_delta_px`, `shoulder_delta_px` within ~0–25 px) in `tpose_proportion_fit.json`.
- For Stage 0B face fidelity on `full_new`, match iris gradient via UV-aligned custom `Iris` PNG (`colors/Iris/BothEyes=#FFFFFF`) and choose bold dark eyelash/eyeliner + cheek blush presets matching `base_bodysuit_ref.png`.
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

### Step 03B–04B — Stage 2 Assembly and Export

```bash
SPEC="$WORK/character_spec.json"
VRM="$WORK/$SLUG.vrm"
blender --background --factory-startup --python-exit-code 1 \
  --python "$SCRIPTS/stage2_fit_rig_vrm.py" -- \
  --spec "$SPEC" --workdir "$WORK"
```

Both script arguments are required. Check `stage2_report.json` for the current `vrm_sha256`, `skirt_physics`, and `lookdev` results before reviewing the candidate. Stage 2 normalizes the skeleton, checks serialized spring clearance, then applies any enabled `lookdev.cel_shader` and `lookdev.clean_underskirt_legs` passes in that order.

**Stage 2 Production Assembly Checklist (Declarative Spec Knobs)**:
- **Wig Alignment & Long Back-Hair Combing**: Enable `anchor_x_by_chroma_chin: true` when one-sided head ornaments exist (keep `scale_xyz: [1, 1, 1]`). Enable `back_hair_drape.comb_back_hair` + `full_body_outfit_clearance: true` so back hair sweeps smoothly behind the virtual 72° lowered-arm/puffy-sleeve corridor **before** 6-segment `bob_hair` chains are built; use `front_tendril_trim_z_m` + `front_tendril_taper_m` for clean bust-plumb cheek locks.
- **Exclusive Front Tendrils & Solid-Body Hair Colliders**: `stage2_fit_rig_vrm.py` automatically isolates `sideburn_owned_verts` from `BobHair` (preventing 90° broken hooks on head turns) and binds split `HairBackTorsoCore`, `HairFrontTorsoCore`, `HairSkirtCore`, per-sphere rest-clamped `HairUpperArm_L/R` & `HairForearmHand_L/R`, and neighbor `HairWall_BobHair_i`.
- **Watertight Collar & Waist Sealing**: Keep `skin_strip.neck_cut_z_m` strictly above the collar rim, enable `collar_clamp.snug_to_neck: true` + `fit_overrides.neck_keep_below_m` / `neck_keep_radius_m` (Neck-to-Collarbone `Body` Visibility Seal), and enable `seal_skirt_waist_gap` (two-pass open-rim extrusion + dynamic raycast V-notch seal patch) whenever a skirt meets an overlying corset/bodice.
- **Pleated Skirt Continuity, Independent 3D Pendants & Sleeve Delighting**: Enable `subdivide_long_skirt_edges: true` on tall pleated skirts, `physics_spec.skirt_pendants` (0.3mm welded true 3D hanging ribbons/tassels parented to nearest `SEC_Skirt_*` or `Hips`/`Spine` with moving `Adaptive_Pendant_*` backstops and `exclude_bottom_anchored_straps: true`), and `material_stylization.cloth.delight_under_sleeve_ao: true` for hollow puffy/bell sleeves.

#### Standalone VRM Revisions

Use distinct output paths when revising an existing VRM 1.0. Run the relevant commands in physics → cel → leg cleanup order and use the latest output as `$VRM` for the next pass. The cleanup example assumes bare skin. Match any standalone cleanup options in the spec used by Stage 3.

```bash
python -B "$SCRIPTS/skirt_physics.py" --in-vrm "$VRM" \
  --out-vrm "$WORK/${SLUG}-v5.vrm" --profile long_v5 --margin 0.006
python -B "$SCRIPTS/apply_cel_shader.py" --in-vrm "$VRM" \
  --out-vrm "$WORK/${SLUG}-cel.vrm" --thin-wall-outline auto
python -B "$SCRIPTS/underskirt_leg_textures.py" --in-vrm "$VRM" \
  --out-vrm "$WORK/${SLUG}-legs.vrm" --mode auto --options-json '{"expect_bare_skin":true}'
python -B "$SCRIPTS/underskirt_leg_textures.py" --in-vrm "$WORK/${SLUG}-legs.vrm" \
  --audit --mode auto --options-json '{"expect_bare_skin":true}'
```

| Script | CLI details |
| --- | --- |
| `skirt_physics.py` | Existing `SEC_Skirt_<sector>` chains required. `--profile long_v5` is the only standalone profile and the default. `--margin` defaults to `0.006` meters. |
| `apply_cel_shader.py` | `--outline-scale` defaults to `1.0`. `--thin-wall-outline {off,auto}` defaults to `off`. Repeat `--thin-wall-material NAME` for measured cloth exceptions or `--authored-material NAME` for materials to preserve. Both name lists default to empty. |
| `underskirt_leg_textures.py` | Choose `--out-vrm` for repair or `--audit` for read-only inspection. `--options-json` accepts the cleanup options object. `--mode {auto,dark_only,full_leg}` overrides its `mode`. The resolved default is `auto`. |

### Step 05 — Stage 3 Fresh-Import and High-Contrast QA

Use the same spec and point `$VRM` to the exact variant being reviewed.

```bash
blender --background --factory-startup --python-exit-code 1 \
  --python "$SCRIPTS/stage3_qa.py" -- \
  --vrm "$VRM" --outdir "$WORK/qa" --spec "$SPEC" --fail-on-sanity
```

`--vrm` and `--outdir` are required. Supply `--spec` so QA sees declared lookdev and skirt intent. Optional `--fail-on-sanity` stops early on a structural or serialized failure. **Gate 3 requires `qa_report.passed` and `qa_report.qa_complete` to be true** and `vrm_sha256` to match the artifact. Read `failures`, `self_audit`, and `serialized_glb`, and inspect the diagnostic and High-Contrast boards. Standalone repair and sanity checks contribute evidence to this gate.

Stage 3 invokes High-Contrast QA. Rebuild those boards alone when diagnosing a visual defect.

```bash
blender --background --factory-startup --python-exit-code 1 \
  --python "$SCRIPTS/qa_high_contrast.py" -- --vrm "$VRM" --outdir "$WORK/qa"
```

**Gate 3 visual review**
1. `Side-R` — Forehead snug (`hair_forehead_gap <= 0.045 m`), round cranium (`alpha >= 0.80`), zero nose/cheek poke.
2. `Front` & `Back` — Crown/ears centered (`|hair_crown_x_offset_m| <= 0.012 m`), natural shoulder drop, clean collar/hem, zero dark gray under-sleeve AO on raised arms.
3. `macro_Face` — Zero skin poke, zero cyan/green fringe, matched face/body/limb skin tone.
4. `qa_poses_and_physics.png` — 68° standing, 55° arms raised, **15-substep 75° high knee** with skirt drape, active SpringBone sway `>= 3°`, `non_identity_human_bones == 0`, `non_identity_spring_joints == 0`, root-inclusive signed clearance per [the Stage 3 gates](02-invariants-and-qa-gates.md#4-stage-3-release-gates).
5. **Board 1 · `qa_semantic_flatcolor.png`** — Unlit flat-color across `Stand 72°` (4 views), `Twist+Wave`, `High Knee 75°`: verify zero Hot Magenta skin pokes, front tendrils 100% Bright Yellow (never hijacked Cyan), no Cyan hair bisecting Electric Blue sleeves, and independent pendants/tassels tagged Neon Lime (`#33FF40`).
6. **Board 2 · `qa_clipping_diff_map.png`** — Signed-distance Red=Clipping / Yellow=Grazing / Gray=Ideal / Blue=Floating heatmap: **HARD FAIL** if `Stand 72°` `clip_arms_verts >= 250` or `Twist+Wave` `clip_arms_verts >= 350`.
7. **Board 3 · `qa_face_orientation.png`** — Blue=Front / Red=Backface / Neon Green=See-Through Hole (with & without hair, including macro collarbone): verify **zero Neon Green see-through holes** at collarbone, neck, or waist/navel, and no hollow red collar bowl.

### Step 06–07 — Stage 4 Warudo Recording and Delivery (Optional)

Use the Stage 3-approved `$VRM`. Save and close open Warudo sessions before recording. Both scripts accept `--warudo` as the install directory or `Warudo.exe` (default `C:\Programs\Steam\steamapps\common\Warudo`) and `--ffmpeg` (default `ffmpeg`). See [Warudo host setup](04-external-tools-setup.md#warudo-recording).

#### Dual-Camera Studio Showcase

```bash
python -B "$SCRIPTS/stage4_warudo_showcase.py" --slug "$SLUG" --vrm "$VRM"
```

`--slug` is required. The default input is `characters/<slug>/<slug>.vrm` relative to the skill root. The recorder reads `characters/<slug>/character_spec.json` if present for arm padding and its Warudo expression library. The 28 s Medium + Full Body Spout composite, review sheets, and `showcase_report.json` go to `characters/<slug>/showcase/`. The MP4 and two sheets also go to `D:/Output/Deliverables/vrm-avatar-factory/<slug>/`.

#### Single-Camera Center Stage

Record one centered Spout camera. The default open stage composites a transparent take over the bundled rooftop image.

```bash
python -B "$SCRIPTS/stage4_center_stage.py" --vrm "$VRM" --slug "$SLUG" \
  --env backdrop --suite kawaii --out-mp4 "$WORK/${SLUG}-center.mp4"
```

Generate a local scene preview, then add `--install` when deploying that scene to Warudo.

```bash
python -B "$SCRIPTS/stage4_center_stage.py" --vrm "$VRM" --slug "$SLUG" \
  --env classroom --scene-only --out-scene "$WORK/${SLUG}-classroom.json"
```

| Flag | Default and behavior |
| --- | --- |
| `--vrm PATH`, `--slug STEM` | Both required. Use a safe filename stem for the installed VRM and scene names. |
| `--env {backdrop,vr_room,classroom}` | `backdrop` composites the transparent camera feed. `vr_room` and `classroom` capture built-in Warudo rooms. |
| `--suite {kawaii,showcase}` | `kawaii` runs the 42 s dance and spinning-jump suite. `showcase` reuses the 28 s motion suite with one camera. |
| `--bg PATH`, `--foot-y PIXELS` | Backdrop input defaults to `assets/backdrops/twilight_rooftop_stage.png` in the skill. Backdrop ground row defaults to `835`. Accepted values are `1` to `1079`. |
| `--camera-z-scale FLOAT` | `0.0` auto-fits transformed VRM rest bounds with motion headroom. Positive values multiply the preset camera Z distance. |
| `--arm-padding FLOAT` | `0.055`. Nonnegative value passed to the pose runtime. |
| `--spout-alpha {premultiplied,straight}` | `premultiplied` for the backdrop feed. Set `straight` when the sender supplies straight alpha. |
| `--scene-only`, `--install` | `--scene-only` generates scene JSON. Add `--install` to deploy during scene-only mode. Recording installs automatically. |
| `--out-mp4 PATH`, `--out-sheet PATH` | Recording requires `--out-mp4`. The sheet defaults to `<out-mp4 stem>-contact-sheet.png` beside the MP4. |
| `--out-scene PATH` | Optional local JSON scene copy. Scene-only mode prints JSON to stdout when this path is omitted. |

Place the outputs at distinct paths outside Warudo and away from the input VRM and backdrop. The recording verifies the 1920×1080, 30 fps MP4 and builds a sheet with a frame from each beat.

**Gate 4 visual review**

- Check `Player.log` for normalization warnings and inspect that spring motion follows downward gravity. Review the generated sheets and sample the whole capture at 1.5 fps for dense coverage, then inspect consecutive frames around the strongest motion and expression changes.
- Check the airborne turn and landing, deep leg flexion, cloth and hair clearance, and expression readability. Review collar/waist seams, pendants, and sleeve undersides where present. For open stage, inspect alpha edges and foot placement on the floor.
- Archive the reviewed VRM, spec, full QA reports and boards, Stage 4 MP4 and sheets, and the Input-vs-Final comparison when available.
