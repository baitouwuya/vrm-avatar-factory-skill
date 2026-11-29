# Declarative JSON Recipes & Parameter Bounds

Adapt these proven recipes inside `character_spec.json` instead of editing `stage2_fit_rig_vrm.py`.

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

## 3. Fitted Outfit (Bodysuit / Armor / Mini Skirt)
- Purity-gated hybrid segmentation (`island_purity >= 0.88` → UV island vote; straddling islands → HSV + PBR fallback).
- Keep rigid armor plates bone-dominant; strip inner base body via silhouette raycast with landmark-relative margins (`~0.010–0.012 * height`).

```json
{
  "fit_overrides": {
    "base_clearance_m": 0.004,
    "silhouette_raycast_strip": true,
    "neck_margin_height_frac": 0.011
  },
  "material_segmentation": {
    "mode": "hybrid_uv_pbr",
    "island_purity_gate": 0.88,
    "matte_gold_hsv_fallback": true
  },
  "outfit_weight_tuning": {
    "skirt_leg_follow": 0.65,
    "rigid_armor_bone_dominant": true
  }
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
- Force `skirt_leg_follow = 0.0` (Leg `<= 10%`, `SEC_Skirt >= 80%`) and `cut_interleg_bridges = false`.
- 12 chains × 5 bones with front-pair knee-meridian alignment + tapered thigh & 4-sphere lower-leg colliders + post-export `normalize_vrm1_skeleton_identity()`.

```json
{
  "outfit_weight_tuning": {
    "skirt_leg_follow": 0.0,
    "smooth_torso_leg_seam": true,
    "weight_smooth_iters": 10
  },
  "outfit_module": {
    "cut_interleg_bridges": false,
    "skirt_upper_x_scale": 0.90
  },
  "physics_spec": {
    "gravity_dir": [0, 0, -1],
    "post_smooth_iters": 8,
    "skirt": {
      "enabled": true,
      "allow_long_skirt": true,
      "waist_offset_torso": 0.04,
      "chains": 12,
      "bones_per_chain": 5,
      "weight_blend": 0.95,
      "stiffness": 0.48,
      "stiffness_tip": 0.30,
      "drag": 0.46,
      "gravity_power": 0.34,
      "hit_radius": 0.020
    }
  }
}
```

---

## 6. MToon1 Skin Parity & Linear Exposure Calibration

```json
{
  "mtoon1_calibration": {
    "bright_garment_base_color_linear": [0.66, 0.66, 0.68, 1.0],
    "highlight_clipping_ratio_max": 0.05,
    "global_binary_despill": {
      "bare_skin": false,
      "colored_garment": false,
      "cyan_head_strip_only": true
    }
  },
  "skin_parity": {
    "isolate_unstripped_module_skin": true,
    "strip_normal_map_on_skin": true,
    "inherit_from_base_body_skin": [
      "baseColorFactor",
      "shadeColorFactor",
      "shadingShiftFactor",
      "shadingToonyFactor",
      "giEqualizationFactor"
    ]
  }
}
```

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
