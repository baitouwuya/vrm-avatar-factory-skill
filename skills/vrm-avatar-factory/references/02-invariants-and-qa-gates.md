# Universal Invariants, QA Gates & 14 Failure Modes

Use this reference when diagnosing QA failures, interpreting `qa_report.json`, or verifying whether an avatar is ready for delivery.

---

## 1. The 5 Universal Garment-Agnostic Invariants

| # | Invariant | Core Engineering Principle | Hard Gate |
| :--- | :--- | :--- | :--- |
| **Inv 01** | **Cross-Material Skin Parity** | Unstripped module bare skin (thighs/hands/neck) must split into a dedicated **normal-map-free** material inheriting exact base-body MToon1 `baseColorFactor / shadeColorFactor / shadingShiftFactor / shadingToonyFactor / giEqualizationFactor`. | `skin_tone_parity == PASS` |
| **Inv 02** | **Linear-Space Highlight Headroom** | MToon1 `baseColorFactor` is linear (`0.85` linear ≈ `0.93` sRGB). Bright/white/silver cloth keeps 15–25% headroom (`[0.62, 0.70]`). Never run global binary despill on bare skin or colored cloth. | `highlight_clipping_ratio < 5%` |
| **Inv 03** | **Relative Anatomical Anchors** | Zero hardcoded meters. Anchor all vertical cutoffs, collar clearances, hem seams, wig offsets, and colliders to measured `neck.z / upperArm.z / chest.z / hips.z / upperLeg.z / height`. | Scales cleanly `135–185 cm` |
| **Inv 04** | **Natural-Pose + Pure-Geometry QA** | Never trust T-Pose alone. Verify in a **fresh Blender import** under 68° relaxed standing + 42° A-Pose + 55° arms raised + **15-substep 75° high knee** + head tilt + walk twist. | `pose_base_poke_count == 0` · `front_backface_hole_count == 0` · `hair_forehead_gap <= 0.045 m` · `|hair_crown_x_offset_m| <= 0.012 m` |
| **Inv 05** | **Surface-Fitted Colliders & Identity Skeleton** | Sample underlying mesh surface (`Adaptive_*`, excluding T-Pose sleeves for hair); check **both** `head_local` (root `*_1`) and `tail_local`; keep wide A-line `skirt_leg_follow = 0.0`; normalize all bones to identity rotation `[0,0,0,1]` post-export. | `non_identity_human_bones == 0` · `non_identity_spring_joints == 0` · root-inclusive `rest_overlap == 0.0` (`min_clr >= +5 mm`) · `effective_physics_sway >= 3.0°` |

---

## 2. Empirical Numeric Bounds Dictionary

| Metric / Parameter | Recommended Bound | Notes |
| :--- | :--- | :--- |
| `supported_avatar_height_cm` | `135 – 185 cm` | Landmark-relative scaling |
| `bright_garment_linear_base_color` | `[0.62, 0.70]` | Linear MToon1 headroom |
| `highlight_clipping_ratio` | `< 0.05` (`< 5%`) | Studio 3-point lighting |
| `standing_shoulder_ratio` (oversized) | `[0.22, 0.255]` | Prevents linebacker puff |
| `smart_uv_island_purity_gate` | `>= 0.88` | Hybrid UV + HSV/PBR fallback |
| `hair_forehead_gap` | `<= 0.045 m` (target `~0.026 m`) | Snug bangs without flat skull |
| `hair_crown_x_offset_m` | `|offset| <= 0.012 m` | Crown-band symmetric center |
| `front_seat_min_alpha` | `>= 0.85` | Preserves round cranium |
| `springbone_rest_overlap` (root-inclusive) | `0.0` (`min_clearance >= +0.005 m`) | Checks root `*_1` + tail |
| `non_identity_human_bones` / `spring_joints` | `0` / `0` | Prevents Warudo gravity flip |
| `effective_physics_sway` | `>= 3.0°` | Confirms live secondary motion |

---

## 3. All 14 Root-Cause Failure Modes (Diagnostic Table)

| ID | Failure Mode | Root Cause | Signal | Universal Fix |
| :--- | :--- | :--- | :--- | :--- |
| **PF01** | **Oversized Shoulder Puff** | Median sleeve lift pulls dropped shoulders upward; hard upper-arm/chest weight cliff. | `standing_shoulder_ratio > 0.26` in 68° standing | Disable median sleeve lift on oversized outerwear; anchor shoulder drop to `upperArm.z` with smooth falloff. |
| **PF02** | **Hem / Shorts Weight-Cliff Tearing** | Nearest-vertex transfer bridges disconnected garment shells (`same_ok`), welding hem to thighs. | `mesh_weight_cliff_edges > 50` on 55° arms raised | Disable cross-component `same_ok`; enforce topological isolation + vectorized smoothing (`<= 4` joints/vert). |
| **PF03** | **Collar / Clavicle Poke-Through** | Hardcoded meter neck radius or VRoid neck sliders (`006..008 != 0.0`) shift neckline. | `pose_base_poke_count > 0` at collar | Keep VRoid `006..008 = 0.0`; anchor `neck_keep` & silhouette stripping to `neck.z`. |
| **PF04** | **Floating / Crossing Physics Colliders** | Fixed sphere offsets or wiring huge torso/hand colliders onto soft cloth/hair chains. | Root-inclusive `rest_overlap > 0` or jitter | Auto-sample actual mesh surface (`Adaptive_*`, `surface_y + r + clearance`); remove crossing hand/torso spheres from soft cloth. |
| **PF05** | **Patchwork Skin & Blown-Out White Cloth** | Module bare skin keeps PBR normal map + different MToon shade; linear `baseColor > 0.80`; global binary despill. | `skin_tone_parity == FAIL` or `highlight_clipping_ratio >= 5%` | Split module skin (strip Normal Map, copy base MToon1); set white cloth `[0.62, 0.70]` linear; restrict despill to cyan mannequin interior only. |
| **PF06** | **Drawstrings / Front Hair Clipping Into Chest** | Hanging front chains lack surface-sampled chest/bodice backing colliders. | Front chains sink inside chest in idle/walk | Sample bodice/chest surface `Adaptive_*` spheres (`surface_y + r + 0.002 m`) with `rest_overlap == 0`. |
| **PF07** | **Backface Holes & Matte Gold Mis-Classification** | Single-sided open hems/cuffs under Unity `Cull Back`; Tripo cel-shaded gold has `Metallic ≈ 0.015`. | `front_backface_hole_count > 0` or gold classified as cloth | Enable double-sided or 2–3 mm shell on open hems/cuffs; use purity-gated (`>= 0.88`) UV-island + HSV/PBR segmentation. |
| **PF08** | **VRoid Transparent Body Skin (Wrong Innerwear ID)** | Targeting whole innerwear slot wipes shared `AdditionalClothingSkinAlphaMask`. | VRoid Body `alpha_max < 255` | Query exact `InnerTop`/`InnerBottom` `transferable_id` via `vrm-ctl textures --unlock` before `transparent-texture`. |
| **PF09** | **Wig Visor Overhang (Floating Front Bangs)** | Wig anchored without chroma-face reference or seated too far forward. | `hair_forehead_gap > 0.045 m` in side view | Rigidly translate wig backward (`translation[1]`) + gentle `seat_front_overhang` (`front_seat_min_alpha >= 0.85`, `bangs_clearance_m ≈ 0.014`). *(See Deep-Dive: `wig-head-fit-trilemma.md`)* |
| **PF10** | **Stiff Long Hair & Root-Blind Collider False Pass** | >30% rigid `Head` weight below chin; old QA skipped root joint `head_local` (`*_1`). | Below-chin `Head > 15%`, `sway < 3°`, root `min_clr < 0` | 8–10×4 `bob_hair` chains (`stiffness 0.44→0.26, drag 0.42, gravity 0.28`), decay `Head < 5%` below chin, enforce root-inclusive `min_clr >= +5 mm`. |
| **PF11** | **A-Line Skirt Leg Crumple & Teleport Knee Poke** | Wide skirt wired with `skirt_leg_follow > 0`; Stage 3 teleported leg 75° before physics. | Mid/lower skirt `Leg > 10%` or knee pokes skirt | Force `skirt_leg_follow = 0.0` + 12×5 knee-meridian SpringBone + tapered thigh/4-sphere lower-leg colliders + 15-substep Stage 3 knee sweep. *(See Deep-Dive: `aline-skirt-and-high-knee.md`)* |
| **PF12** | **Warudo / UniVRM 1.0 Anti-Gravity 180° Flip** | Non-identity Humanoid bones trigger Warudo `BoneNormalizer` → `Vrm10SpringBoneJointBackup` calls `TransformDirection(m_gravityDir)` on 180°-rotated Blender bones, flipping gravity upward! | `Player.log`: `Bone ... has non-zero local rotation. Normalizing` | Run `normalize_vrm1_skeleton_identity()` post-export (`non_identity_human_bones == 0`, `max_bind_err == 0.0`) so `WARUDO_NORMALIZE_TRIGGERS == 0`. *(See Deep-Dive: `warudo-gravity-flip.md`)* |
| **PF13** | **Asymmetric Face X-Bias, Flat Skull & Ghost Sleeve Shelf** | Green-face median X skewed by side bangs; low `alpha` squashes skull; hair BVH includes T-Pose sleeves at `|X|≈0.28 m`. | `|hair_crown_x_offset_m| > 0.012 m`, flat back skull, `Adaptive_BobHair max|X| > 0.20 m` | Center X on symmetric crown band `zf ∈ [0.78, 0.96]`; rigid backward shift + `front_seat_min_alpha >= 0.85`; exclude `|X| > 0.145 m` / `Y > 0.105 m` from hair BVH. *(See Deep-Dives: `wig-head-fit-trilemma.md`, `ahoge-and-ghost-sleeve.md`)* |
| **PF14** | **Lateral Ear Stub/Split/Rubber & Stiff Curved Ahoge** | Old `ears` assumed upright rabbit ears; high Z-floor split ears in half; low stiffness bent tips into rubber U-shapes; vertical-Z ahoge truncated curved arc. | `earJoints == 0`, ear split/twisting, stiff ahoge | `lateral_ear_repose` if back-sweep >35° + `ears.orientation="lateral"` (3D tube weight + `ear_owned_verts` + cartilage `0.80→0.52, gravity 0.02` + `IsLateral` base-pivot perk); 3D curved-arc 3-joint `ahoge` (`0.24→0.21, gravity 0.08`). *(See Deep-Dive: `lateral-ears-cartilage.md`)* |
| **PF15** | **Lowered-Arm Hair Skewering, Shrinkwrapped/Hijacked Front Tendrils, Collarbone Over-Stripping & Under-Sleeve Baked AO** | Wide T-pose back hair sits inside the 72° lowered-arm corridor; `BobHair` overwrites `Sideburn_L/R` causing 90° broken hooks on head turns; `strip_generated_skin` chews holes in ivory high-neck collarbones; Tripo bakes dark gray AO into hollow puffy-sleeve undersides. | `clip_arms_verts >= 250` in `Stand 72°`, Cyan front tendrils, red collarbone holes in Face Orientation, dark gray raised sleeve | Enable `comb_back_hair` BEFORE building 6-segment `bob_hair` chains + per-sphere rest-clamped `HairBackTorsoCore`/`HairFrontTorsoCore`/`HairSkirtCore`/`HairUpperArm`/`HairForearmHand` + `HairWall`; isolate `sideburn_owned_verts` from `BobHair` + `front_tendril_trim_z_m` / plumb-line drape; keep `neck_cut_z_m` strictly above collar rim; enable `delight_under_sleeve_ao`; inspect all 3 High-Contrast QA boards (`qa_semantic_flatcolor.png`, `qa_clipping_diff_map.png`, `qa_face_orientation.png` Blue=Front/Red=Back/Green=Hole via `qa_high_contrast.py`). |
