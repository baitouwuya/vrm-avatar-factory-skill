# Deep-Dive: Chibi / Q-Version Avatars (3.2–4.5 Head Ratio, Furisode Sleeves, Curved Cat/Fox Tails, Exposed Midriff & Heterochromia)

Load this guide whenever the input art is a **Q-version / Chibi character** (`< 4.6` head-to-body ratio), or features **long hanging furisode sleeves**, **long curved animal tails**, **crop-top exposed midriff**, or **heterochromia eyes**.

---

## 1. Bridging VRoid's 4.4-Head Floor & Teen Face to True 3.2–4.0 Head Chibi (大脑袋高额头 + 低眼位 + 包子小脸)

VRoid Studio's native body sliders bottom out around **~4.4–4.5 head ratio** (`chibi_super_4head`, `126 cm`), and its default female face has a long pointy teenage chin with eyes near the vertical midpoint. Scaling a teen head up without sculpting the face produces a giant tall mask instead of a cute chibi!

### Image-Driven 3-Pillar Face Alignment Loop (Zero Hand-Guessing!)
1. **Stage 0A (`stage0_tpose_ref.py` → `face_analysis`)**: Directly measures the character's 2D reference image (`eye_h_over_head`, `chin_gap_over_eye_h`, `jaw_roundness`, `mouth_open_frac` → `"open_happy"` vs `"cute_smile"`, and sampled `anatomical_left_hex` / `anatomical_right_hex` + `is_heterochromia`) and outputs `face_analysis.recommended_face_sculpt`!
2. **Stage 0B (VRoid Studio)**: Apply **BOTH** `presets.chibi_super_4head` (body) **AND** `face_presets.chibi_qversion_face` from `config/vroid_proportion_presets.json`.
3. **Stage 2 (`chibi_face_sculpt` + `jewel` iris in `character_spec.json`)**:
   - Feed `face_analysis.recommended_face_sculpt` (`target_eye_h_over_head`, `target_chin_gap_over_eye_h`, `face_width_scale`, `jaw_taper`, `chin_round_lift`, `resting_expression`) into Stage 2. `apply_chibi_reproportion()` automatically solves the exact `eye_enlarge` & `lower_face_scale` delta against the current VRoid `Face` mesh and warps ALL base meshes, ALL 58 Shape Keys, and `Armature` bones identically (plus bakes `resting_expression` cleanly with Shape Key delta compensation!).
   - `custom_face_textures.heterochromia` (or `jewel_eyes`) uses `"style": "jewel"` by default — deriving a luminous 4-stop anime jewel gradient + crisp dual catchlights directly from ANY sampled 2D reference hex so eyes never look muddy/dark!
   - **Auto Chroma-Cap Hair Alignment (`auto_scale_by_chroma_face: true`, default ON)**: `fit_head_wig()` measures `chin -> central skull-cap crown` (`cap_z96`) directly on the green/cyan mannequin face cavity and scales to `1.12 × vroid_skull_h` (chibi) / `1.06 × vroid_skull_h` (standard) — `< 2%` error on Run #1 across all hairstyles (NEVER manually guess `wig_height_mult`!).
4. **Stage 3 Mandatory Visual-First Artist Face Gate (`qa_face_match.png` + `macro_Face_Mask_Ears.png`)**:
   > **CRITICAL — VISUAL CORRECTNESS > MATH CORRECTNESS**: Never declare a face "done" just because numeric IoU or Red/Cyan overlay numbers pass! Open `qa_face_match.png` and `macro_Face_Mask_Ears.png` side-by-side with the original 2D illustration and visually audit **all 6 artistic criteria**:
   > 1. **Eye Shape & Gaze**: Wide, soft, warm round anime eyes (`eye_scale_x >= eye_scale_z`, upper eyelash resting softly on the top 15% of the iris via `Fcl_EYE_Close: 0.14` — **NEVER** `Fcl_EYE_Spread` shocked sclera, **NEVER** skinny vertical pill eyes!).
   > 2. **Face Width & Jawline Curve**: Petite soft baby-round oval (`face_width_scale` in `[0.80, 0.90]`, `jaw_taper` in `[0.88, 0.94]`, `lower_face_scale` in `[0.70, 0.80]`) — **NEVER** wide squashed pancake (`>0.94`) and **NEVER** sharp alien V-chin (`<0.78`)!
   > 3. **Iris Luminance & Catchlights**: Vivid crystal-jewel gradient + crisp dual white highlights (`style: "jewel"`), matching the original 2D hues (never muddy dark brown/maroon).
   > 4. **Mouth & Expression**: Clean, cheerful cute mouth close under the eyes (`open_happy` uses `Fcl_MTH_A + Fcl_MTH_Fun + Fcl_HA_Hide` — zero dead flat `—` line, zero jagged one-sided tooth!).
   > 5. **Soft Face Outline & Blush**: Warm rosy-brown thin chin outline (`outline_width_factor = 0.0008`) + warm peachy shadow (no harsh black jaw border).
   > 6. **Bangs-to-Eyelash Seating**: Bangs touch cleanly right above the eyelashes with zero bald forehead skin triangle poking through.

```json
"chibi_reproportion": {
  "enabled": true,
  "head_scale": 1.24,
  "head_width_scale": 1.04,
  "torso_z_scale": 0.88,
  "leg_z_scale": 0.82,
  "arm_len_scale": 0.86,
  "hand_scale": 1.04
},
"chibi_face_sculpt": {
  "enabled": true,
  "target_eye_h_over_head": 0.209,
  "target_chin_gap_over_eye_h": 0.72,
  "face_width_scale": 0.90,
  "jaw_taper": 0.88,
  "chin_round_lift": 0.010,
  "resting_expression": "open_happy"
}
```

---

## 2. Furisode / Long Hanging Sleeve Tails (`furisode_mode: true`)

Knee-length or thigh-length hanging ribbon/furisode sleeves break standard sleeve rigging in two ways:
1. Nearest-surface weight transfer steals vertices below `arm_z - 0.12*h_scale` onto `Hips`/`UpperLeg`.
2. Rigid arm skinning turns hanging sleeves into stiff horizontal cardboard wings when arms raise.

### Declarative Fix
Enable `physics_spec.sleeve_drape.furisode_mode = true`:
- Automatically extends `transfer_weights` arm domain downward (`furisode_z_below_m = 0.58 * h_scale`) strictly outboard of `sh_x + 0.16 * arm_len` (never stealing skirt vertices).
- Traces **4-bone curved vertical centerlines** (`SleeveUpper_*`, `SleeveForearm_*`, and `SleeveOuter_*` past the wrist for trailing ribbon tips & charms) down to `max_drop_m = 0.58 * h_scale`.
- Uses soft silk SpringBone defaults (`stiffness: 0.26 -> 0.14`, `drag: 0.36`, `gravity_power: 0.45`, `hit_radius: 0.016`) bound to `HairFrontTorsoCore`, `HairBackTorsoCore`, `HairSkirtCore`, and `UpperThighs`.

```json
"physics_spec": {
  "sleeve_drape": {
    "enabled": true,
    "furisode_mode": true,
    "bones": 4,
    "max_drop_m": 0.58,
    "extend_past_wrist_m": 0.24,
    "weight_blend": 0.90
  }
}
```
Also set `fit_overrides.outfit_body.sleeve_align_mode = "top_surface"` so the upper sleeve clears the top of the arm bone while the long hanging silk drapes naturally beneath!

---

## 3. Multi-Segment Curved Cat / Fox Tails (`modules: [..., { "name": "tail" }]`)

- **Stage 1**: Generate long fluffy cat/fox tails as a **separate `tail` module** (keep `outfit_body` rear skirt clean without a fused static tail).
- **Stage 2**:
  - `name == "tail"` automatically anchors the tail's frontmost root flush onto the actual rear skirt/hips surface (`rear_y_t - 1.4 cm`) and defaults `weight_domain = "tail"` (`Hips` root pin).
  - For `span > 0.34 * h_scale`, `make_secondary_chains` automatically traces a **5-bone curved centerline** (`SEC_Tail_0..4`) and binds `HairSkirtCore`, `UpperThighs`, `LowerThighs`, and `Hips` colliders (`stiffness: 0.36 -> 0.18`, `drag: 0.32`, `gravity_power: 0.18`).

---

## 4. Exposed Midriff / Belly + Bare Legs (`midriff_exposed: true`)

For crop-top + miniskirt + bare-leg + ankle-sock designs:
- Set `"midriff_exposed": true` on `outfit_body` (and `"strip_bare_legs": true` in `skin_strip`):
  1. Automatically **skips** `seal_skirt_waist_gap` (never patches an intentional bare navel!).
  2. Strips Tripo's generated fake belly skin in the exposed waist band (`strip_midriff: true`) so seamless native VRoid `Body` belly skin shows through with zero seam.
  3. Protects VRoid `Body` belly/navel polygons inside `hide_and_sink_base_surface` (`midriff_keep`, applied after `occlude_full_torso`).

```json
{
  "name": "outfit_body",
  "midriff_exposed": true,
  "skin_strip": {
    "strip_arms": true,
    "strip_forearm": false,
    "strip_neck": true,
    "strip_bare_legs": true,
    "strip_midriff": true
  }
}
```

---

## 5. Native Heterochromia Eyes (Anatomical Left vs Right!)

> **CRITICAL CONVENTION**: `left_hex` = **character's anatomical Left Eye** (viewer's **right** in front view); `right_hex` = **character's anatomical Right Eye** (viewer's **left** in front view). `apply_custom_face_textures` verifies UV half (`U < 0.5` vs `U >= 0.5`) directly against `Face` polygon world-X coordinates so Left/Right are NEVER swapped!

```json
"custom_face_textures": {
  "heterochromia": {
    "enabled": true,
    "left_hex": "#F5B82E",
    "right_hex": "#E8458B",
    "saturation": 1.16,
    "brightness": 1.05
  }
}
```

---

## 6. Stage 0A / 1A Sanitation Checklist for Q-Version Art

- **Strip ALL floating 2D VFX**: remove floating stars, sparkles, halos, magic runes, and detached particles in Stage 0A T-Pose and Stage 1A 4-views — otherwise Tripo fuses them into floating debris or hair blobs.
- **Hair + Animal Ears (`hair_ears` module)**: keep cat ears, ahoge, side buns, star hairclip, and shaded back hair behind neck/shoulders inside `hair_ears`; pair with `comb_back_hair`, `sideburn_owned_verts`, and `anchor_x_by_chroma_chin: true`.
- **Skirt/Sock Charms**: enable `physics_spec.skirt_pendants` (welded 0.3 mm 3D pendant detection) for hanging star charms/chains on the miniskirt.
- **3-Board High-Contrast QA**: `qa_high_contrast.py` measures the head-skull Z floor dynamically from the evaluated `Face` mesh (zero hardcoded `1.32 m`), so `qa_clipping_diff_map.png` works identically on `1.05 m` Chibi and `1.70 m` tall avatars.
