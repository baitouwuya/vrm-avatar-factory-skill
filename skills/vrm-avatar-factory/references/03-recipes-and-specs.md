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

## 7. Long Back-Combed Hair, Plumb-Line Front Tendrils, Pleated Skirt & Under-Sleeve AO Delight
- Use `anchor_x_by_chroma_chin: true` when one-sided head ornaments (flowers/ribbons/horns) would bias wig X-centering.
- Use `comb_back_hair` + `full_body_outfit_clearance: true` so back hair sweeps cleanly behind the virtual 72° lowered-arm/puffy-sleeve corridor BEFORE SpringBones are built, while front cheek tendrils drape straight down off the bust apex via the monotonic gravity plumb-line envelope.
- Use `subdivide_long_skirt_edges: true` on tall pleated skirts (cuts weight cliffs >95%) and `delight_under_sleeve_ao: true` on puffy/bell sleeves to remove Tripo-baked dark gray underside shadows while preserving gold embroidery.
- Stage 3 automatically renders High-Contrast `qa_semantic_flatcolor.png` (unlit semantic flat-color) & `qa_clipping_diff_map.png` (red=clip, blue=float) via `qa_high_contrast.py`.

```json
{
  "fit_overrides": {
    "anchor_x_by_chroma_chin": true,
    "full_body_outfit_clearance": true,
    "subdivide_long_skirt_edges": true,
    "comb_back_hair": {
      "enabled": true,
      "rear_margin_m": 0.030,
      "flank_sweep_m": 0.024,
      "x_gather_ratio": 0.44
    }
  },
  "cloth_overrides": {
    "delight_under_sleeve_ao": true
  },
  "physics_spec": {
    "bob_hair": {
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
