# Declarative JSON Recipes & Parameter Bounds

Merge these option blocks into `character_spec.json`. For a `modules` example, update the existing entry with the matching `name`. Stage 4 framing and recording options belong on the recorder command line.

---

## 1. VRoid Base Sculpting & Transparent Innerwear (`Stage 0B/0C`)
- Height tolerance `<= 0.12 cm`, natural neck `body/WholeBody/006..008 = 0.0`, Body `alpha_max == 255`.
- Always query `transferable_id` via `vrm-ctl textures --unlock` before running `transparent-texture`.

```json
{
  "height_cm": 156.0,
  "clear_presets": 16,
  "natural_neck_lock": {
    "body/WholeBody/006": 0.0,
    "body/WholeBody/007": 0.0,
    "body/WholeBody/008": 0.0
  },
  "innerwear_slots": ["InnerTop", "InnerBottom"]
}
```

---

## 2. Oversized Outerwear (Hoodie / Coat / Jacket)
- Disable median sleeve lift; target `standing_shoulder_ratio ∈ [0.22, 0.255]`.
- Bind resting back hood to `upperChest` (not `head`); enable double-sided or 2–3 mm shell on open hems/cuffs.

```json
{
  "fit_overrides": {
    "disable_median_sleeve_lift": true,
    "shoulder_drop_anchor": "upperArm.z",
    "double_sided_open_hems": true
  },
  "outfit_weight_tuning": {
    "same_ok_across_islands": false,
    "resting_hood_bone": "upperChest",
    "weight_smooth_iters": 8
  }
}
```

---

## 3. Fitted Outfit (Shorts / Pants / Bodysuit / Armor)

Use the fitted route for close-fitting lower-body garments. It transfers the same-side pelvis-to-thigh gradient to preserve the hip crease. Keep open-coat hem isolation on the `flared_coat` route. For a measured closed skirt, use the skirt recipe below.

```json
{
  "physics_spec": {"skirt": {"enabled": false, "physics_profile": "auto"}},
  "modules": [{"name": "outfit_body", "garment_type": "fitted"}]
}
```

---

## 4. Long Curly Hair, Lateral Cartilage Ears & 3D Curved Ahoge
- Center X on symmetric crown band `zf ∈ [0.78, 0.96]`; shift wig backward via rigid `translation[1]` + gentle `front_seat_min_alpha = 0.85` & `bangs_clearance_m = 0.014`.
- Exclude T-Pose sleeves (`|X| > 0.145 m` or `Y > 0.105 m`) from hair `Adaptive_*` BVH.
- Enable `lateral_ear_repose` ONLY when Tripo swept lateral ears backward `> 35°`.

```json
{
  "fit_overrides": {
    "seat_front_overhang": true,
    "front_seat_min_alpha": 0.85,
    "bangs_clearance_m": 0.014,
    "cranium_tuck_m": 0.016,
    "crown_tuck_m": 0.022,
    "hair_scalp_liner": { "enabled": true, "radius_m": 0.070 },
    "lateral_ear_repose": {
      "enabled": true,
      "yaw_forward_deg": 36.0,
      "pitch_up_deg": 9.0,
      "length_scale": 0.82
    }
  },
  "physics_spec": {
    "gravity_dir": [0, 0, -1],
    "ears": {
      "enabled": true,
      "orientation": "lateral",
      "root_x_m": 0.102,
      "min_z_offset_m": -0.012,
      "max_z_offset_m": 0.155,
      "joints": 3,
      "weight_blend": 0.96,
      "stiffness": 0.80,
      "stiffness_tip": 0.52,
      "drag": 0.34,
      "gravity_power": 0.02,
      "hit_radius": 0.010
    },
    "ahoge": {
      "enabled": true,
      "module": "hair_ears",
      "min_z_offset_m": 0.220,
      "weight_blend": 0.96,
      "stiffness": 0.24,
      "drag": 0.22,
      "gravity_power": 0.08,
      "hit_radius": 0.008
    },
    "bob_hair": {
      "enabled": true,
      "chains": 9,
      "bones_per_chain": 4,
      "lower_full_wrap_z_offset_m": -0.045,
      "az_start_deg": -8,
      "az_end_deg": 188,
      "weight_blend": 0.96,
      "surface_clearance_m": 0.016,
      "stiffness": 0.44,
      "stiffness_tip": 0.26,
      "drag": 0.42,
      "gravity_power": 0.28,
      "hit_radius": 0.012
    }
  }
}
```

---

## 5. Wide A-Line / Petticoat Long Skirt

Use the measured cloth and leg domains and keep direct cloth leg follow at zero. V5 centers springs on `hips`, uses knee-joined capsules with forward bias, and applies front/side/back `Skirt_Drape` ratios. Stage 2 requires the serialized clearance margin and Stage 3 verifies zero signed overlap.

| `physics_spec.skirt.physics_profile` | Use |
| --- | --- |
| `auto` (default) | Use V5 for a measured long skirt with chains when `allow_long_skirt` is true (default). Otherwise generated skirt chains use legacy spheres. |
| `long_v5` | Force V5 for a long dress with generated `SEC_Skirt_<sector>` chains. Requires `enabled: true` (default). |
| `legacy` | Keep sphere colliders for mini or medium skirts and legacy comparisons. |

```json
{
  "modules": [
    {"name": "outfit_body", "garment_type": "skirt", "weight_tuning": {"skirt_leg_follow": 0.0}}
  ],
  "physics_spec": {
    "skirt": {
      "enabled": true,
      "physics_profile": "auto",
      "allow_long_skirt": true,
      "min_rest_clearance_m": 0.006,
      "chains": 12,
      "bones_per_chain": 5
    }
  }
}
```

`0.006` meters is the default V5 margin. The chain counts above are recipe values. V5 supplies its own joint tuning. See the measured-length rule and clearance cap in the [A-line deep dive](deep-dives/aline-skirt-and-high-knee.md).

---

## 6. MToon 1.0 Skin Parity & Optional Post-Export Lookdev

Use `material_stylization` to set MToon skin parity and linear cloth headroom. Enable `lookdev` passes for the surfaces that need them. Stage 2 runs cel first and cavity cleanup second after skeleton normalization. Stage 3 reads the same cleanup declaration.

```json
{
  "material_stylization": {
    "enabled": true,
    "skin_harmonize": {"enabled": true},
    "cloth": {"base_color": [0.66, 0.66, 0.68, 1.0]}
  },
  "lookdev": {
    "cel_shader": {"enabled": true, "outline_scale": 1.0, "thin_wall_outline": "auto"},
    "clean_underskirt_legs": {"enabled": true, "mode": "auto"}
  }
}
```

- **Cel.** `true` enables the default pass. `outline_scale` defaults to `1.0` and `thin_wall_outline` defaults to `"off"`. Choose `"auto"` to measure bright double-walled cloth and soften its outline. `thin_wall_materials` names explicit editable cloth exceptions. `authored_materials` names materials to preserve.
- **Leg cleanup.** `true` enables `auto`. An options object can select a mode, an exact `materials` list, an explicit sRGB `skin_rgb` triplet (0–255), or measured `stocking_cuff_y_m` and `boot_cuff_y_m` in rest VRM +Y meters. The pass preserves alpha and protects cuff and shared atlas coverage.

| Cleanup `mode` | Use |
| --- | --- |
| `auto` (default) | Detect a light stocking cuff or evidence of a baked skin-cavity shadow. Ambiguous legwear is left as authored. `expect_bare_skin: true` declares skin intent. |
| `dark_only` | Lift dark eligible texels above the stocking cuff and preserve light cuff details. |
| `full_leg` | Recolor bare leg above the boot cuff with feathering at the boundary. |

**Intentional dark legwear.** Use `{"lookdev":{"clean_underskirt_legs":{"mode":"auto","expect_bare_skin":false}}}`. This gives `declared_legwear` and exempts that texture from cavity repair and audit. Both stages resolve cleanup from `lookdev.clean_underskirt_legs` first, then `physics_spec.skirt.clean_underskirt_legs`, then `physics_spec.skirt.expect_bare_skin`. Enabled cleanup inherits the skirt’s `expect_bare_skin` when omitted in its options. A lone skirt-level `false` disables cleanup. Use `auto` with the exemption.

Pass the same spec to Stage 3 and require full `qa_report.passed`. See the audit thresholds and preservation rules in [Invariants & QA gates](02-invariants-and-qa-gates.md#4-stage-3-release-gates).

---

## 7. Long Back-Combed Hair, Watertight Collar/Waist, Skirt Pendants & Under-Sleeve AO Delight
- **Wig X-Center & Back-Hair Combing (`fit_overrides.hair_ears`)**: Use `anchor_x_by_chroma_chin: true` when one-sided head ornaments (flowers/ribbons/horns) would bias wig X-centering, and preserve `scale_xyz: [1, 1, 1]`. Enable `back_hair_drape.comb_back_hair` + `full_body_outfit_clearance: true` so back hair sweeps cleanly behind the virtual 72° lowered-arm/puffy-sleeve corridor BEFORE 6-segment `bob_hair` SpringBones are built, while `front_tendril_trim_z_m` + `front_tendril_taper_m` trim shredded lower claw webs into sleek plumb-line cheek locks (isolated from `BobHair` via `sideburn_owned_verts`).
- **Watertight Collar & Waist Sealing (`fit_overrides` + `modules[outfit_body]`)**: Pair `fit_overrides.neck_keep_below_m` / `neck_keep_radius_m` (Neck-to-Collarbone `Body` Visibility Seal) with `collar_clamp.snug_to_neck: true` (snugs gaping rear/side collars to `+6.0..6.5 mm` off VRoid neck/trapezius) and two-pass `seal_skirt_waist_gap` (0.2mm welded open-rim extrusion + dynamic 9×7 raycast corset-tucked V-notch seal patch).
- **Pleated Skirt Continuity, Independent 3D Pendants & Sleeve AO Delight**: Enable `subdivide_long_skirt_edges: true` on tall pleated skirts, `material_stylization.cloth.delight_under_sleeve_ao: true` on hollow puffy/bell sleeves (lifts dark baked AO while preserving gold/orange embroidery), and `physics_spec.skirt_pendants` (0.3mm welded true 3D ribbons/tassels parented to nearest `SEC_Skirt_*` or `Hips`/`Spine` with `exclude_bottom_anchored_straps: true`).
- Stage 3 automatically renders the **3-Board High-Contrast QA Trinity** (`qa_semantic_flatcolor.png`, `qa_clipping_diff_map.png`, `qa_face_orientation.png`) via `qa_high_contrast.py`.

```json
{
  "fit_overrides": {
    "neck_keep_below_m": 0.055,
    "neck_keep_radius_m": 0.062,
    "hair_ears": {
      "anchor_x_by_chroma_chin": true,
      "scale_xyz": [1.0, 1.0, 1.0],
      "back_hair_drape": {
        "enabled": true,
        "full_body_outfit_clearance": true,
        "front_tendril_trim_z_m": 1.18,
        "front_tendril_taper_m": 0.042,
        "comb_back_hair": {
          "enabled": true,
          "z_top_m": 1.405,
          "z_full_m": 1.235,
          "rear_margin_m": 0.030,
          "lowered_arm_extra_m": 0.028,
          "flank_sweep_m": 0.024,
          "x_gather_ratio": 0.44
        }
      }
    }
  },
  "modules": [
    {
      "name": "outfit_body",
      "subdivide_long_skirt_edges": true,
      "skirt_max_edge_m": 0.044,
      "collar_clamp": {
        "enabled": true,
        "snug_to_neck": true,
        "front_chin_clearance_m": 0.014,
        "back_chin_clearance_m": 0.004,
        "snug_target_clear_m": 0.0065,
        "snug_min_clear_m": 0.0060
      },
      "seal_skirt_waist_gap": {
        "enabled": true,
        "extrude_open_rim": true,
        "extrude_dz_m": 0.030,
        "inward_min_m": 0.0045
      }
    }
  ],
  "material_stylization": {
    "cloth": {
      "delight_under_sleeve_ao": true,
      "under_sleeve_target_rgb": [0.87, 0.83, 0.79]
    }
  },
  "physics_spec": {
    "gravity_dir": [0, 0, -1],
    "bob_hair": {
      "enabled": true,
      "chains": 10,
      "bones_per_chain": 6,
      "az_start_deg": 24,
      "az_end_deg": 156,
      "stiffness": 0.28,
      "stiffness_tip": 0.14,
      "drag": 0.34,
      "gravity_power": 0.50,
      "hit_radius": 0.018
    },
    "skirt_pendants": {
      "enabled": true,
      "module": "outfit_body",
      "weld_dist_m": 0.0003,
      "min_verts": 45,
      "max_verts": 900,
      "min_dz_m": 0.068,
      "z_min_m": 0.38,
      "z_max_m": 1.12,
      "exclude_bottom_anchored_straps": true,
      "bones_long": 3,
      "bones_short": 2,
      "stiffness": 0.34,
      "stiffness_tip": 0.18,
      "drag": 0.28,
      "gravity_power": 0.42,
      "hit_radius": 0.010
    }
  }
}
```

---

## 8. Single-Camera Open-Stage Recording

Use `stage4_center_stage.py` with a Stage 3-approved VRM. `--env backdrop` uses the bundled rooftop image and `--suite kawaii` runs the dance, loop, and spinning-jump beats.

```bash
python -B "$SCRIPTS/stage4_center_stage.py" --vrm "$VRM" --slug "$SLUG" \
  --env backdrop --suite kawaii --camera-z-scale 0 \
  --out-mp4 "$WORK/${SLUG}-center.mp4"
```

- **Petite Chibi.** Start with `--camera-z-scale 0` to fit the transformed bounds. Read the resolved scale in the recording log. A smaller positive override moves the camera closer. Check head and foot margins throughout the spin and jump before keeping the tighter crop. For the backdrop, adjust `--foot-y` if the resting feet miss the floor mark.
- **LED mask emotes.** Author `Emote_Happy`, `Emote_Wink`, and `Emote_Sparkle` morph targets on the same mesh and preserve them in `extras.targetNames`. The recorder prefers a `Face` mesh with `Fcl_MTH_Joy` or `Fcl_EYE_Joy_L`. Without that candidate, it selects a mask carrying all three emotes and prefers the renderer named `P2 Mask Graphic Relief`. In `kawaii`, check the happy, wink, and sparkle graphics at cues such as `Cheerful`, `WinkL`, and `IdolBeam`. `showcase` maps GentleSmile, Cheerful, PlayfulSurprised, and Wink to the LED library.
- **Scene preview and capture.** Use `--scene-only --out-scene` to inspect framing JSON. See all recording and deployment flags in the [stage playbook](01-stage-playbook.md#single-camera-center-stage).

---

## 9. Q-Version / Chibi Recipe (3.2–4.2 Head Ratio + Mochi Chibi Face + Auto-Aligned Hair + Furisode + Curved Tail + Exposed Midriff + Heterochromia)

Use with Stage 0B `presets.chibi_super_4head` (`126 cm`) **AND** `face_presets.chibi_qversion_face` (from `config/vroid_proportion_presets.json`). Full details in [`deep-dives/chibi-qversion-playbook.md`](./deep-dives/chibi-qversion-playbook.md):

```json
{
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
    "lower_face_scale": 0.78,
    "cranium_dome_scale": 1.06,
    "cheek_roundness": 0.12,
    "chin_blunt": 0.24,
    "face_width_scale": 0.94
  },
  "custom_face_textures": {
    "heterochromia": {
      "enabled": true,
      "left_hex": "#F5B82E",
      "right_hex": "#E8458B",
      "saturation": 1.16,
      "brightness": 1.05
    }
  },
  "fit_overrides": {
    "outfit_body": {
      "sleeve_align_mode": "top_surface"
    },
    "hair_ears": {
      "auto_scale_by_chroma_face": true,
      "cap_height_ratio": 1.06
    }
  },
  "modules": [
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
    },
    {
      "name": "hair_ears",
      "anchor_mode": "head_wig",
      "weight_domain": "head",
      "strip_mannequin_face": true,
      "face_strip": { "mode": "chroma_green" }
    },
    {
      "name": "tail",
      "operation": "multiview-to-model",
      "weight_domain": "tail"
    }
  ],
  "physics_spec": {
    "gravity_dir": [0, 0, -1],
    "sleeve_drape": {
      "enabled": true,
      "furisode_mode": true,
      "bones": 4,
      "max_drop_m": 0.58,
      "extend_past_wrist_m": 0.24,
      "weight_blend": 0.90
    },
    "tail": {
      "enabled": true,
      "bones": 5
    }
  }
}
```
> **CRITICAL**:
> - **NEVER manually guess `wig_height_mult`** on long-hair or tall-eared wigs — `auto_scale_by_chroma_face: true` measures the chroma mannequin's `chin -> central skull-cap crown` directly (`< 2%` error on Run #1 across all hairstyles/heights)!
> - **NEVER write `"gravity_dir": [0, -1, 0]`** in Blender specs — Blender uses Z-up **`[0, 0, -1]`** (which exports to VRM 1.0 glTF Y-up `[0, -1, 0]`).
> - In `heterochromia`, `left_hex` is the **character's anatomical Left Eye** (viewer's right in front view), and `right_hex` is the **character's anatomical Right Eye** (viewer's left in front view). `midriff_exposed: true` automatically skips `seal_skirt_waist_gap` and protects VRoid `Body` belly skin.
