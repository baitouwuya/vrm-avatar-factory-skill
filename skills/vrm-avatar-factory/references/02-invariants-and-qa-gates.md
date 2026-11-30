# Universal Invariants, QA Gates & 16 Failure Modes

Use this reference when diagnosing QA failures, interpreting `qa_report.json` / `qa_high_contrast_report.json`, or verifying whether an avatar is ready for delivery.

---

## 1. The 5 Universal Garment-Agnostic Invariants

| # | Invariant | Core Engineering Principle | Hard Gate |
| :--- | :--- | :--- | :--- |
| **Inv 01** | **Cross-Material Skin Parity** | Unstripped module bare skin (thighs/hands/neck) must split into a dedicated **normal-map-free** material inheriting exact base-body MToon1 `baseColorFactor / shadeColorFactor / shadingShiftFactor / shadingToonyFactor / giEqualizationFactor`. | `skin_tone_parity == PASS` |
| **Inv 02** | **Linear-Space Highlight Headroom** | MToon1 `baseColorFactor` is linear (`0.85` linear ≈ `0.93` sRGB). Bright/white/silver cloth keeps 15–25% headroom (`[0.62, 0.70]`). Never run global binary despill on bare skin or colored cloth. Delight dark baked AO on hollow puffy-sleeve undersides (`delight_under_sleeve_ao`). | `highlight_clipping_ratio < 5%` |
| **Inv 03** | **Relative Anatomical Anchors** | Anchor fit and placement to measured `neck.z / upperArm.z / chest.z / hips.z / upperLeg.z / height`. Apply explicit world-meter tolerances for contact and clearance. | Scales cleanly `135–185 cm` |
| **Inv 04** | **Natural-Pose, Pure-Geometry & High-Contrast QA** | Never trust T-Pose or textured renders alone. Verify in a **fresh Blender import** under 68°/72° standing + 42° A-Pose + 55° arms raised + **15-substep 75° high knee** + twist/wave AND all **3 High-Contrast QA boards** (`qa_semantic_flatcolor.png`, `qa_clipping_diff_map.png`, `qa_face_orientation.png`). | `pose_base_poke_count == 0` · `front_backface_hole_count == 0` · `Stand 72°` arm-clip `< 250` · `Twist+Wave` arm-clip `< 350` · `0` green see-through holes · `hair_forehead_gap <= 0.045 m` · `|hair_crown_x_offset_m| <= 0.012 m` |
| **Inv 05** | **Surface-Fitted Colliders & Identity Skeleton** | Sample underlying mesh surface (`Adaptive_*`, excluding T-Pose sleeves for hair) + split solid-body hair colliders (`HairBackTorsoCore`/`HairFrontTorsoCore`/`HairSkirtCore`/per-sphere rest-clamped `HairUpperArm_L/R` & `HairForearmHand_L/R`); check **both** the controlling joint head and simulated tip, including root `*_1`; keep wide A-line `skirt_leg_follow = 0.0`; normalize all bones to identity rotation `[0,0,0,1]` post-export. | `non_identity_human_bones == 0` · `non_identity_spring_joints == 0` · root-inclusive serialized clearance (see §3–4) · `effective_physics_sway >= 3.0°` |

---

## 2. Empirical Numeric Bounds & High-Contrast QA Gates

| Metric / Parameter | Recommended Bound / Hard Gate | Notes |
| :--- | :--- | :--- |
| `supported_avatar_height_cm` | `135 – 185 cm` | Landmark-relative scaling |
| `bright_garment_linear_base_color` | `[0.62, 0.70]` | Linear MToon1 headroom |
| `highlight_clipping_ratio` | `< 0.05` (`< 5%`) | Studio 3-point lighting |
| `standing_shoulder_ratio` (oversized) | `[0.22, 0.255]` | Prevents linebacker puff |
| `smart_uv_island_purity_gate` | `>= 0.88` | Hybrid UV + HSV/PBR fallback |
| `hair_forehead_gap` | `<= 0.045 m` (target `~0.026 m`) | Snug bangs without flat skull |
| `hair_crown_x_offset_m` | `|offset| <= 0.012 m` | Crown-band or chroma-chin center |
| `front_seat_min_alpha` | `>= 0.85` | Preserves round cranium |
| Spring rest clearance (root-inclusive) | Legacy safe-group filter defaults to `+0.005 m` | Stage 2 blocks serialized `rest_overlap > 1e-6 m`. Stage 3 generic sanity blocks `rest_overlap > 1e-5 m`. V5 has its own stricter signed-clearance gate. |
| `non_identity_human_bones` / `spring_joints` | `0` / `0` | Prevents Warudo gravity flip |
| `effective_physics_sway` | `>= 3.0°` | Confirms live secondary motion |
| `Stand 72°` `clip_arms_verts` (`qa_clipping_diff_map.png`) | `< 250` (**HARD FAIL `>= 250`**; early alert `>= 40`) | Catches lowered-arm hair skewering |
| `Twist+Wave` `clip_arms_verts` (`qa_clipping_diff_map.png`) | `< 350` (**HARD FAIL `>= 350`**; early alert `>= 40`) | Catches dynamic arm-sweep hair clipping |
| `qa_face_orientation.png` Neon Green holes | `0` (**HARD FAIL on any green see-through cutout**) | Inspect Full Front/Back + Macro Collarbone (with & without hair) |
| `qa_semantic_flatcolor.png` region integrity | `0` Hot Magenta skin pokes; front tendrils 100% Bright Yellow; pendants Neon Lime | Exposes hijacked sideburns & unrigged pendants instantly |

---

## 3. Stage 2 Garment & Export Invariants

### Surface ownership and routing

- **Measured skirt.** `prepare_skirt_surfaces` takes horizontal sections around the anatomical leg axes and traces their position-welded connectivity. A leg tube encloses one limb. The flared skirt surrounds both. Cut the mixed transition faces, preserve fully anatomical faces and UVs, and bind the leg tubes and outer cloth independently. Measured skirt cloth starts with zero direct leg follow.
- **Missing leg span.** Keep the complete stocking or boot below the last usable cuff. `fit_body_to_skirt_cuffs` fits the same-side VRoid Body section to `0.92` of the measured cuff radii and blends back into the original leg above it. Occlusion preserves the replacement Body through the opening with a recessed overlap. Inspect `stage2_report.json` → `modules.outfit_body.strip.skirt_surface` for `fallback_cuffs` and `cut_faces`.
- **Fitted shorts, pants, or bodysuit.** Set `physics_spec.skirt.enabled: false` and `garment_type: "fitted"` on the `outfit_body` module. Skirt-off bypasses closed-skirt measurement and main skirt-chain creation. At the hip crease, `pelvis_leg_L` / `pelvis_leg_R` query the same-side source BVH with the XY offset from the thigh head halved and Z held fixed. This preserves the source `Hips` ↔ `UpperLeg` gradient. Below the crease, transfer within `leg_L` / `leg_R`.
- **Open flared coat.** Set `garment_type: "flared_coat"` on the module. On `auto`, `weight_tuning.isolate_flared_coat_hem: true` selects this route. It isolates the outboard, body-clear hem by a welded flood from the waist, with a separate test for detached flaps. Reserve this route for coat hems. The `fitted` route skips the coat flood.

### Long-skirt physics

- `physics_spec.skirt.physics_profile` defaults to `auto`. Measured long skirts use `long_v5` when `allow_long_skirt` is true. `legacy` keeps the sphere-based setup. See the measured-length rule and profile settings in the [A-line deep dive](deep-dives/aline-skirt-and-high-knee.md).
- V5 centers each `SEC_Skirt_<sector>` spring on humanoid `hips`. `SkirtLegCapsules` contains a thigh and shin capsule per side and a hips sphere. Both capsule endpoints at each knee coincide with its anatomical hinge. Thigh starts and shin ends bias forward along VRM `+Z`.
- Cap each radius at `min(target_radius, min_i(d_i - hitRadius_i - margin))`. Here `d_i` is rest distance to the capsule segment or sphere center. Test every controlling joint head and simulated tip using that joint's hit radius for both, including the root head. The cap is binding at every positive radius. Reject a nonpositive result. Stage 2 normalizes the exported rig and requires the serialized skirt clearance to meet `physics_spec.skirt.min_rest_clearance_m` (default `0.006 m`).
- `Skirt_Drape` rotation constraints use saved baseline weights multiplied by `FRONT 1.00` / `SIDE 0.72` / `BACK 0.30`. Reapplying the profile uses the same baseline, so rear weights stay stable.

### Post-export lookdev

Both passes are opt-in. Stage 2 applies cel styling before leg cleanup on the normalized VRM.

| Spec option | Invariant |
| --- | --- |
| `lookdev.cel_shader` | `apply_cel_shader.py` edits MToon 1.0 JSON losslessly and idempotently. It preserves mesh, texture, and animation payloads and reuses the saved shade baseline. Names prefixed `CEL_` or named in `authored_materials` take precedence, followed by hidden/occluded surfaces and face details. Ordinary `BLEND` materials get no outline. `outline_scale` defaults to `1.0`. `thin_wall_outline` defaults to `"off"`. `"auto"` measures opposing walls on bright double-sided cloth at the proposed outline width. Softened cloth gets a lighter, narrower outline. `thin_wall_materials` can name measured cloth exceptions. |
| `lookdev.clean_underskirt_legs` | `underskirt_leg_textures.py` limits edits to weighted anatomical leg triangles on the target cloth. It protects UV coverage across every atlas-sharing primitive, variant, and texture binding, retains alpha, and limits gutter fill to unused texels. It samples visible skin in linear RGB, compensates for the cloth's linear tint within its reachable gamut, and writes sRGB. Optional `skin_rgb` sets the desired skin in sRGB `0–255`. Repairs use the original atlas as their baseline. |

`clean_underskirt_legs` accepts a boolean, mode string, or options object. `mode` defaults to `"auto"`, which chooses `"dark_only"` for a light stocking cuff and can select `"full_leg"` for bare skin. Ambiguous legwear yields no edit. Use `dark_only` to preserve stockings and `full_leg` for bare skin above boots. Measure `stocking_cuff_y_m` and `boot_cuff_y_m` in rest-pose VRM `+Y` meters when overriding inferred cuffs.

Both stages resolve cleanup from `lookdev.clean_underskirt_legs`, then `physics_spec.skirt.clean_underskirt_legs`, then `physics_spec.skirt.expect_bare_skin`. Enabled options inherit the skirt's `expect_bare_skin` when the option is absent there. Set `expect_bare_skin: false` for intentional dark legwear. Enabled `auto` then reports `declared_legwear` and skips repair and the cavity gate. A lone `physics_spec.skirt.expect_bare_skin: true` enables `auto` cleanup. The value `false` leaves it disabled. The example template keeps both passes disabled and illustrates a bare-skin declaration for use when enabling cleanup.

---

## 4. Stage 3 Release Gates

Run `stage3_qa.py` on a fresh import with the same `--spec` used in Stage 2. Callers must require **`qa_report.passed` and `qa_report.qa_complete`** to be `true` in `qa_report.json` for the delivered VRM. `--fail-on-sanity` enables an early abort on structural or serialized failure. Delivery requires the full report, including the following checks and visual QA.

### Fresh-import findings (`self_audit.findings`)

Each row is an `error` and blocks `passed`. `T` is the mean rest thigh height from upper-leg head to knee.

| Finding code | Hard failure |
| --- | --- |
| `incomplete_visible_leg` | A visible leg gap or cuff-connected coverage shortfall exceeds `0.16 × T`. The audit only joins adjacent cuff spans whose height and XY rim bounds meet within `0.08 × T`. |
| `welded_skirt_leg_boundary` | A visible edge on a non-base mesh with skirt roots joins a leg-dominant vertex (`leg_total >= 0.46` and `leg_total > skirt_w`) to a skirt-dominant vertex (`skirt_w >= 0.24` and `skirt_w > leg_total`). |
| `skirt_waist_upperleg_bleed` | A visible vertex in the outer skirt waist band has combined `UpperLeg` weight `> 0.20`. |
| `stress_pose_surface_tear` | In `Split + high kick`, a tracked edge grows to `>= 3.0×` rest length and by `> 0.09 × T`, with rest length `> 0.005 × T` and posed length `> 0.065 × T`. A tracked triangle also fails at double-area `> 4.5×` rest and growth `> 0.006 × T²`, with rest double-area `> 1e-5 × T²`. |

### Final VRM checks (`serialized_glb`)

- **`long_skirt_physics`** runs when the spec requests `long_v5` or the VRM carries its collider group or drape baseline. Require an integer `center` index for humanoid `hips` at or above each chain root, the managed group binding, correct weights on existing drape drivers, and both capsule endpoints within `1e-5 m` of each knee. Final signed clearance `d_i - (radius + hitRadius_i)` must be `>= 0` on every bound skirt collider at both sample ends. Check `worst_contact` for the limiting spring, collider, and head or tail.
- **`underskirt_leg_textures`** runs with resolved cleanup options. For eligible skin texels, fail if the audited sample is empty or the dark fraction is `> 0.075`. A dark texel has sRGB luma `< min(170, 0.72 × target_luma)`. Shared-UV protection limits writes and still leaves obstructed candidates in the audit. `baked_dark_cavity` and `invalid_texture_audit` fail release. Review `not_declared`, `declared_legwear`, `no_closed_skirt_evidence`, and `ambiguous` against the intended leg appearance. See the [visual checks](self-audit-and-emergence.md#garment-and-lookdev-case-studies).

---

## 5. All 16 Root-Cause Failure Modes (Diagnostic Table)

| ID | Failure Mode | Root Cause | Signal | Universal Fix |
| :--- | :--- | :--- | :--- | :--- |
| **PF01** | **Oversized Shoulder Puff** | Median sleeve lift pulls dropped shoulders upward; hard upper-arm/chest weight cliff. | `standing_shoulder_ratio > 0.26` in 68° standing | Disable median sleeve lift on oversized outerwear; anchor shoulder drop to `upperArm.z` with smooth falloff. |
| **PF02** | **Hem / Shorts Weight-Cliff Tearing** | A welded skirt-to-leg transition or mismatched skin weights across the fitted hip crease. | `welded_skirt_leg_boundary`, `stress_pose_surface_tear`, or rear thigh pokes in motion | Cut measured skirt/leg bridges. For shorts use the fitted pelvis domains and inspect rear silhouette and hip flexion in the stress pose. |
| **PF03** | **Collar / Clavicle Poke-Through** | Hardcoded meter neck radius or VRoid neck sliders (`006..008 != 0.0`) shift neckline. | `pose_base_poke_count > 0` at collar | Keep VRoid `006..008 = 0.0`; anchor `neck_keep` & silhouette stripping to `neck.z`. |
| **PF04** | **Floating / Crossing Physics Colliders** | Fixed sphere offsets or wiring huge torso/hand colliders onto soft cloth/hair chains. | Root-inclusive `rest_overlap > 0` or jitter | Auto-sample actual mesh surface (`Adaptive_*`, `surface_y + r + clearance`); remove crossing hand/torso spheres from soft cloth. |
| **PF05** | **Patchwork Skin & Blown-Out White Cloth** | Module bare skin keeps PBR normal map + different MToon shade; linear `baseColor > 0.80`; global binary despill. | `skin_tone_parity == FAIL` or `highlight_clipping_ratio >= 5%` | Split module skin (strip Normal Map, copy base MToon1); set white cloth `[0.62, 0.70]` linear; restrict despill to cyan mannequin interior only. |
| **PF06** | **Drawstrings / Front Hair Clipping Into Chest** | Hanging front chains lack surface-sampled chest/bodice backing colliders. | Front chains sink inside chest in idle/walk | Sample bodice/chest surface `Adaptive_*` spheres (`surface_y + r + 0.002 m`) with `rest_overlap == 0`. |
| **PF07** | **Backface Holes & Matte Gold Mis-Classification** | Single-sided open hems/cuffs under Unity `Cull Back`; Tripo cel-shaded gold has `Metallic ≈ 0.015`. | `front_backface_hole_count > 0` or gold classified as cloth | Enable double-sided or 2–3 mm shell on open hems/cuffs; use purity-gated (`>= 0.88`) UV-island + HSV/PBR segmentation. |
| **PF08** | **VRoid Transparent Body Skin (Wrong Innerwear ID)** | Targeting whole innerwear slot wipes shared `AdditionalClothingSkinAlphaMask`. | VRoid Body `alpha_max < 255` | Query exact `InnerTop`/`InnerBottom` `transferable_id` via `vrm-ctl textures --unlock` before `transparent-texture`. |
| **PF09** | **Wig Visor Overhang (Floating Front Bangs)** | Wig anchored without chroma-face reference or seated too far forward. | `hair_forehead_gap > 0.045 m` in side view | Rigidly translate wig backward (`translation[1]`) + gentle `seat_front_overhang` (`front_seat_min_alpha >= 0.85`, `bangs_clearance_m ≈ 0.014`). *(See Deep-Dive: `wig-head-fit-trilemma.md`)* |
| **PF10** | **Stiff Long Hair & Root-Blind Collider False Pass** | >30% rigid `Head` weight below chin; old QA skipped root joint `head_local` (`*_1`). | Below-chin `Head > 15%`, `sway < 3°`, root `min_clr < 0` | 8–10×4 `bob_hair` chains (`stiffness 0.44→0.26, drag 0.42, gravity 0.28`), decay `Head < 5%` below chin, enforce root-inclusive `min_clr >= +5 mm`. |
| **PF11** | **A-Line Crumple, Airborne Inversion & Knee Poke** | Direct thigh weighting distorts the bell. World-space spring lag and discontinuous knee coverage can fold long cloth into the legs. | Spikes in a step, an inverted hem in an airborne turn, or poke-through at 75° flexion | Use measured cloth ownership and V5 hips-centered springs, asymmetric drape, and knee-joined capsules for long skirts. Recheck the 15-substep high-knee sweep. *(See Deep-Dive `aline-skirt-and-high-knee.md`.)* |
| **PF12** | **Warudo / UniVRM 1.0 Anti-Gravity 180° Flip** | Non-identity Humanoid bones trigger Warudo `BoneNormalizer` → `Vrm10SpringBoneJointBackup` calls `TransformDirection(m_gravityDir)` on 180°-rotated Blender bones, flipping gravity upward! | `Player.log`: `Bone ... has non-zero local rotation. Normalizing` | Run `normalize_vrm1_skeleton_identity()` post-export (`non_identity_human_bones == 0`, `max_bind_err == 0.0`) so `WARUDO_NORMALIZE_TRIGGERS == 0`. *(See Deep-Dive: `warudo-gravity-flip.md`)* |
| **PF13** | **Asymmetric Face X-Bias, Flat Skull & Ghost Sleeve Shelf** | Green-face median X skewed by side bangs; low `alpha` squashes skull; hair BVH includes T-Pose sleeves at `|X|≈0.28 m`. | `|hair_crown_x_offset_m| > 0.012 m`, flat back skull, `Adaptive_BobHair max|X| > 0.20 m` | Center X on symmetric crown band `zf ∈ [0.78, 0.96]`; rigid backward shift + `front_seat_min_alpha >= 0.85`; exclude `|X| > 0.145 m` / `Y > 0.105 m` from hair BVH. *(See Deep-Dives: `wig-head-fit-trilemma.md`, `ahoge-and-ghost-sleeve.md`)* |
| **PF14** | **Lateral Ear Stub/Split/Rubber & Stiff Curved Ahoge** | Old `ears` assumed upright rabbit ears; high Z-floor split ears in half; low stiffness bent tips into rubber U-shapes; vertical-Z ahoge truncated curved arc. | `earJoints == 0`, ear split/twisting, stiff ahoge | `lateral_ear_repose` if back-sweep >35° + `ears.orientation="lateral"` (3D tube weight + `ear_owned_verts` + cartilage `0.80→0.52, gravity 0.02` + `IsLateral` base-pivot perk); 3D curved-arc 3-joint `ahoge` (`0.24→0.21, gravity 0.08`). *(See Deep-Dive: `lateral-ears-cartilage.md`)* |
| **PF15** | **Lowered-Arm Hair Skewering, Hijacked Front Tendrils & Under-Sleeve Baked AO** | Wide T-pose back hair sits inside the 72° lowered-arm corridor; `BobHair` overwrites `Sideburn_L/R` causing 90° broken hooks on head turns; one-sided ornaments skew wig X-center; Tripo bakes dark brownish-gray AO into hollow puffy-sleeve undersides. | `Stand 72°` `clip_arms_verts >= 250` or `Twist+Wave >= 350` in `qa_clipping_diff_map.png`; Cyan front tendrils in `qa_semantic_flatcolor.png`; dark gray raised sleeve underside. | Enable `anchor_x_by_chroma_chin: true` (preserve `scale_xyz: [1,1,1]`); enable `back_hair_drape.comb_back_hair` BEFORE building 6-segment `bob_hair` chains (`gravity_power: 0.50`, `hit_radius: 0.018`) + split `HairBackTorsoCore`/`HairFrontTorsoCore`/`HairSkirtCore` + per-sphere rest-clamped `HairUpperArm_L/R` & `HairForearmHand_L/R` + `HairWall_BobHair_i`; enforce exclusive `sideburn_owned_verts` + `front_tendril_trim_z_m`/`front_tendril_taper_m`; enable `material_stylization.cloth.delight_under_sleeve_ao: true`. *(See Deep-Dive: `high-contrast-qa-and-hair-combing.md`)* |
| **PF16** | **Waist/Navel V-Notch Hole, Hollow Neck/Collarbone Cutout & Detached/Static Skirt Pendants** | Skirt top rim or flat plateau stops below an overlying corset V-notch; loose base-occlusion or low `neck_cut_z_m` chews holes in VRoid neck/collarbone skin while wide rear collars gap open; free-hanging 3D ribbons/tassels either sit static/unrigged, tear off moving pleats, or get mis-rigged when bottom-anchored straps are included; tall skirt edges create weight cliffs. | Neon Green see-through hole or hollow Red collar bowl in `qa_face_orientation.png` (collarbone or waist/navel); pendants missing Neon Lime tag in `qa_semantic_flatcolor.png`, static in Warudo, or detaching from skirt pleats; tall skirt `mesh_weight_cliff_edges > 50`. | Enable `fit_overrides.neck_keep_below_m` / `neck_keep_radius_m` (Neck-to-Collarbone `Body` Visibility Seal), `collar_clamp.snug_to_neck: true`, and keep `skin_strip.neck_cut_z_m` strictly above collar rim (`force_cap: true`); enable two-pass `seal_skirt_waist_gap` (0.2mm welded open-rim extrusion + dynamic 9×7 raycast corset-tucked V-notch seal patch); enable `subdivide_long_skirt_edges: true`; enable `physics_spec.skirt_pendants` (0.3mm welded islands parented to nearest `SEC_Skirt_*` or `Hips`/`Spine` + moving `Adaptive_Pendant_*` backstops + `exclude_bottom_anchored_straps: true`). *(See Deep-Dive: `high-contrast-qa-and-hair-combing.md`)* |
