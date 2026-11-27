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
| **03B–04B** | Stage 2A/2B/2C | `🔗 Single Process` | Execute landmark fit, repose, stripping, seam-safe rigging, SpringBone, MToon1 calibration, and identity-skeleton VRM 1.0 export in **one** `stage2_fit_rig_vrm.py` invocation (~70–100s). |
| **05** | Stage 3 | `🔗 Chained Immediately` | Chain `stage3_qa.py` right after Stage 2 in a fresh headless Blender process (~25s). During physics-only hot iterations where geometry is unchanged, you may jump straight to Stage 4 to save 50%. |
| **06–07** | Stage 4 + Deliver | `🔗 Single Command` | Deploy VRM + `FactorySafePoseRuntime.cs`, record 28s Warudo Spout capture, extract 16-frame contact sheet, and generate 50/50 Input-vs-Final overlay in one shot (~70s). |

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
- Verify `P2 -> Smart UV` vertex displacement `== 0.0` and chart compression `>= 8×`.
- Catch bad topology (merged armpits, fused props, broken hands) here before entering Stage 2.

### Step 03B–05 — Stage 2 Assembly + Chained Stage 3 Fresh-Import QA
```bash
blender --background --factory-startup --python-exit-code 1 \
  --python "$SCRIPTS/stage2_fit_rig_vrm.py" -- \
  --spec "$WORK/character_spec.json" --workdir "$WORK"

blender --background --factory-startup --python-exit-code 1 \
  --python "$SCRIPTS/stage3_qa.py" -- \
  --vrm "$WORK/<slug>.vrm" \
  --outdir "$WORK/qa" \
  --spec "$WORK/character_spec.json"
```
**Gate 3 (Inspect 4 Key Renders + `qa_report.json`)**:
1. `Side-R` — Forehead snug (`hair_forehead_gap <= 0.045 m`), round cranium (`alpha >= 0.80`), zero nose/cheek poke.
2. `Front` & `Back` — Crown/ears centered (`|hair_crown_x_offset_m| <= 0.012 m`), natural shoulder drop, clean collar/hem.
3. `macro_Face` — Zero skin poke, zero cyan/green fringe, matched face/body/limb skin tone.
4. `qa_poses_and_physics.png` — 68° standing, 55° arms raised, **15-substep 75° high knee** with skirt drape, active SpringBone sway `>= 3°`, `non_identity_human_bones == 0`, root-inclusive `rest_overlap == 0.0`.

### Step 06–07 — Stage 4 Warudo Real-Time Verification & Delivery (Optional)
```bash
python "$SCRIPTS/stage4_warudo_showcase.py" \
  --vrm "$WORK/<slug>.vrm" \
  --spec "$WORK/character_spec.json" \
  --outdir "$WORK/stage4_showcase"
```
**Gate 4**:
- `Player.log` shows `WARUDO_NORMALIZE_TRIGGERS == 0` (confirms real downward gravity, zero 180° flip).
- Back turnaround frames show natural downward hair/skirt drape (zero ghost T-Pose sleeve shelf).
- Dance/motion frames confirm smooth skirt push, cartilage ear micro-perk (`IsLateral`), and elastic ahoge bounce.
- Archive verified `.vrm`, `character_spec.json`, `qa_report.json`, contact sheets, and 50/50 Input-vs-Final comparison.
