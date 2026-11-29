# Deep-Dive: 3-Board High-Contrast QA, Back-Hair Combing, Watertight Collar/Waist & Skirt Pendants

**Open this playbook ONLY when** long back hair skewers through lowered 72° arms/puffy sleeves, front tendrils break into 90° hooks on head turns, macro inspection exposes collarbone/navel see-through holes or hollow red collar bowls, raised puffy sleeves show dark gray baked AO, or 3D waist/skirt ribbons & tassels stay static or detach from moving pleats.

---

## 1. Why Textured QA Camouflages Critical Defects
Standard lit/textured studio renders repeatedly gave false passes during `marigold_maiden` repair cycles:
- **Hair-Through-Sleeve Camouflage**: Warm blonde/brown hair bisecting cream/gold puffy sleeves blends into shadows in Front/Back studio lighting—only to slice visibly through both elbows the moment arms lower to 72° in Warudo.
- **Collarbone & Waist V-Notch Camouflage**: Small see-through cutouts between an open blouse neckline and an over-stripped VRoid neck, or under a corset inverted-V notch above a flat-capped skirt plateau, read as "soft shadow" against a dark studio backdrop.
- **Hijacked Front Tendrils**: If `BobHair` overwrites `Sideburn_L/R` weights on cheek locks, T-Pose looks fine while head turns snap the tendrils backward into jagged 90° hooks.

---

## 2. The 3-Board High-Contrast QA Trinity (`scripts/qa_high_contrast.py`)
Auto-invoked by `stage3_qa.py` (and runnable standalone), generating three unlit diagnostic boards + `qa_high_contrast_report.json`:

1. **`qa_semantic_flatcolor.png`** (Unlit Semantic Flat-Color across `Stand 72°` Front/Side-L/Side-R/Back, `Twist+Wave`, `High Knee 75°`):
   - **Hot Magenta (`#FF00C8`)** = Base Body/Face skin (skin-poke radar)
   - **Electric Cyan (`#00E6FF`)** = Back/Main hair (`BobHair`)
   - **Bright Yellow (`#FFE600`)** = Front bangs/sideburns/ahoge (front tendrils MUST stay 100% Yellow)
   - **Electric Blue (`#1E78FF`)** = Arms/sleeves · **Deep Violet (`#7B2CFF`)** = Torso/corset · **Vivid Orange (`#FF6E00`)** = Skirt/lower · **Pure White (`#F2F2F2`)** = Head accessories
   - **Neon Lime (`#33FF40`)** = Independent physics pendants/tassels (`SEC_Pendant_*`)
2. **`qa_clipping_diff_map.png`** (Signed-Distance Heatmap on T-Pose, `Stand 72°` 4-views, `Twist+Wave`):
   - **RED (`< 0 mm`)** = Clipping/penetration · **YELLOW (`0–8 mm`)** = Grazing danger · **GRAY (`8–65 mm`)** = Ideal snug fit · **BLUE (`> 65 mm`)** = Floating gap · **SLATE** = Body/outfit reference.
   - **Stage 3 Hard-Fail Gates**: `Stand 72°` `clip_arms_verts >= 250` or `Twist+Wave` `clip_arms_verts >= 350` fails Stage 3 outright (with early JSON alerts at `>= 40` verts per region).
3. **`qa_face_orientation.png`** (Full Front/Back + Macro Collarbone Front & 3/4-L, **both with and without hair**):
   - **BLUE** = Outward front face · **RED** = Inverted/interior backface · **NEON GREEN** = Background / see-through hole.
   - **Gate**: **Zero** Neon Green see-through cutouts anywhere on the neck, collarbone, or waist/navel; no hollow red collar bowl behind the nape.

---

## 3. Why `comb_back_hair` Beats SpringBone Colliders Alone
In T-Pose, Tripo generates wide back-hair sheets hanging directly inside the volume that lowered 72° arms and puffy sleeves will occupy. Relying purely on SpringBone colliders fails because:
- Arm colliders sweep downward through pre-existing hair rest geometry, pushing vertices to the wrong side (trapping arms inside hair curtains) or triggering violent collider-rest overlap that legacy filters deleted wholesale.

**Permanent Fix (`fit_overrides.hair_ears.back_hair_drape.comb_back_hair`)**:
1. **Virtual Lowered-Arm Envelope (`68°` & `78°`)**: Before building `bob_hair` SpringBones, `stage2_fit_rig_vrm.py` rotates fitted `outfit_body` arm/sleeve clouds to lowered angles (`+lowered_arm_extra_m = 0.028 m`) and merges them with the rear torso/skirt envelope (`+rear_margin_m = 0.030 m`, `+flank_sweep_m = 0.024 m`).
2. **Smooth Rear Sweep + Cohesive Gather**: Combs all back/side hair below `z_top_m ≈ 1.405 m` smoothly backward (`+Y`) behind the lowered-arm corridor and gathers wide outer wings inward (`x_gather_ratio = 0.44`) with 10 Laplacian smoothing passes — leaving crown/bangs/ornaments and narrow front locks untouched.
3. **6-Segment Earth-Gravity Chains + Split Solid-Body Colliders**: Build `10 × 6` `bob_hair` chains (`stiffness: 0.28 → 0.14`, `drag: 0.34`, `gravity_power: 0.50`, `hit_radius: 0.018`) bound to split `HairBackTorsoCore` (never shrunk by front sideburns), `HairFrontTorsoCore`, `HairSkirtCore`, **per-sphere rest-clamped** `HairUpperArm_L/R` & `HairForearmHand_L/R` (zero all-or-nothing arm-collider deletion), and neighbor `HairWall_BobHair_i`.
4. **Chroma-Chin X-Centering**: Set `anchor_x_by_chroma_chin: true` (symmetric lower 35% of green mannequin face) so one-sided temple flowers/ribbons never skew wig X-center, and keep `scale_xyz: [1.0, 1.0, 1.0]`.

---

## 4. Exclusive Front Tendrils (`sideburn_owned_verts`) & Plumb-Line Trim
- **Anti-Hijack Ownership**: `stage2_fit_rig_vrm.py` assigns front cheek locks first into `sideburn_owned_verts` and explicitly skips them (plus any front-of-chest vertex with `y < head.y - 0.018` and `|x - head.x| < 0.135`) during `BobHair` weight assignment — keeping front tendrils 100% Bright Yellow in `qa_semantic_flatcolor.png` with smooth sway on head turns.
- **Clean Anime Tips**: Set `front_tendril_trim_z_m` (e.g. `1.18`) and `front_tendril_taper_m` (`0.042`) to taper shredded Tripo waist-claw webs into sleek pointed tips draping via a natural bust-plumb line.

---

## 5. Watertight Collar/Neck & Two-Pass Waist/Navel Sealing
- **Neck-to-Collarbone `Body` Visibility Seal**: `fit_overrides.neck_keep_below_m` (e.g. `0.055`) and `neck_keep_radius_m` (`0.062`) keep VRoid neck, trapezius, and upper clavicle skin 100% solid (never hidden by loose proximity occlusion), applying only tight inward recess where cloth actually wraps. Pair with `skin_strip.neck_cut_z_m` strictly above the collar rim.
- **Snug Collar Wrap (`collar_clamp.snug_to_neck: true`)**: Pulls gaping rear/side high-collar rims smoothly onto the VRoid neck/trapezius (`+6.0..6.5 mm` clearance, 8 welded Laplacian passes + minimum clearance floor) while preserving sculpted front brooches/jabots — eliminating hollow Red collar bowls with `pose_base_poke_count == 0`.
- **Two-Pass `seal_skirt_waist_gap`**:
  - *Pass 1*: Positionally welds the main skirt shell at `0.2 mm`, finds true open top-rim edges in the waist band, and extrudes two smooth tiers upward (`+3.0 cm`) and inward (`4.5–8.0 mm`) into the corset with matched skirt UVs and outward Blue normals.
  - *Pass 2*: Raycasts a `31 × 29` front waist/navel grid to catch flat-capped skirt plateaus stopping below an overlying corset V-notch; when gap hits are found, synthesizes a `9 × 7` curved corset-tucked UV-matched seal patch strictly outward-facing (`-Y` Blue) behind the corset wall.

---

## 6. 0.3 mm Welded `skirt_pendants` & Under-Sleeve AO Delighting
- **Independent 3D Pendants (`physics_spec.skirt_pendants`)**:
  - Welds UV-split edges at `weld_dist_m = 0.0003` (`0.3 mm`) to extract true 3D dangling ribbon/tassel islands (`45–900` verts, `dz >= 0.068 m`, `z ∈ [0.38, 1.12]`), automatically filtering out two-ended waist-to-hip taut straps terminating inside rigid clasp islands (`exclude_bottom_anchored_straps: true`).
  - Parents each pendant root directly to its nearest moving `SEC_Skirt_*` pleat bone (or `Hips`/`Spine` above waist) with `2–3` child SpringBone joints (`stiffness: 0.34 → 0.18`, `drag: 0.28`, `gravity_power: 0.42`, `hit_radius: 0.010`) and moving `Adaptive_Pendant_*` backstop spheres — rendered **Neon Lime** in `qa_semantic_flatcolor.png`.
- **Under-Sleeve Baked AO Delighting (`material_stylization.cloth.delight_under_sleeve_ao: true`)**:
  - Rasterizes downward-facing puffy-sleeve triangles (`|X| ∈ [0.132, 0.465]`, `Z ∈ [1.08, 1.37]`, `wn.z < -0.10`) into a dilated/feathered UV mask, lifts dark gray/brown baked AO shadow pockets toward clean warm ivory while retaining ~14–16% subtle fold shading and strictly protecting saturated gold/orange embroidery.
