# Deep-Dive: A-Line Skirts, Long V5 & the 75° High-Knee Sweep

**Open this playbook when** a wide skirt crumples during a step, inverts in an airborne turn, or clips the thighs at deep flexion.

## Root Cause

Direct thigh weights pull a wide bell into spikes. World-space spring lag can flip long cloth as the hips rotate in the air. Gaps between leg spheres leave the kneecap exposed to the skirt during flexion. A teleported high-knee pose also bypasses the collider sweep that should displace the fabric.

## Stage 2 Profile Selection

Set `physics_spec.skirt.physics_profile` on the character spec. Stage 2 defaults to `auto` with `enabled` and `allow_long_skirt` both true.

| Profile | Routing and physics |
| --- | --- |
| `auto` | Uses `long_v5` when a measured closed skirt has generated chains, `allow_long_skirt` is true, and the waist-to-hem span exceeds `0.35 × h_scale` meters (`h_scale = avatar height in meters / 1.54`). Otherwise generated skirt chains use `legacy`. |
| `legacy` | Retains the sphere-based recipe for mini and medium skirts. Stage 2 filters the `UpperThighs`, `LowerThighs`, `LowerLeg`, and `Hips` sphere groups for safe motion and rest clearance. |
| `long_v5` | Forces V5. Requires `enabled: true` and generated `SEC_Skirt_<sector>` chains. Use it for long or floor-length skirts when selecting the profile explicitly. |

- **Wide closed skirt.** Keep the `outfit_body` module's `weight_tuning.skirt_leg_follow` at `0.0`. Stage 2 separates the measured bell from the anatomical legs before assigning weights. The template requests `chains: 12` and `bones_per_chain: 5`, plus the terminal joint in each exported chain. V5 sets per-joint stiffness, drag, gravity power, and hit radius from its own preset in `skirt_physics.py`.
- **Fitted shorts or pants.** Use `garment_type: "fitted"` on `outfit_body` and `physics_spec.skirt.enabled: false`. The fitted route uses the same-side anatomical pelvis and leg gradients.

## V5 Rest and Motion Invariants

1. **Hips center.** Each skirt spring uses the humanoid `hips` node as `center`, so its simulation follows the moving pelvis frame during jumps and turns.
2. **Continuous knee coverage.** `SkirtLegCapsules` holds four capsules and one hips sphere. The thigh capsule ends at the knee and the shin starts at that same hinge. Start the thigh capsule `min(0.20, 0.05 m / thigh_length)` of the way down the thigh and offset it by `+0.012 m` along VRM `+Z`. Offset the shin end from the foot origin by `+0.008 m` along `+Z`. The sphere sits `0.020 m` below the hips. Target radii are `0.088 m` (thigh), `0.078 m` (shin), and `0.090 m` (hips sphere), all subject to the clearance cap.
3. **Asymmetric drape.** Scale each `Skirt_Drape` rotation constraint from its stored baseline by `FRONT 1.00` / `SIDE 0.72` / `BACK 0.30`. The sector uses rest depth of joint index `min(2, len(joints) - 1)` relative to the hips. Depth above `+0.025 m` is front and below `−0.025 m` is back. Remaining sectors are side. Repeated application reuses `extras.vrmAvatarFactoryLongSkirtDrapeBase`.
4. **Zero rest overlap.** For each collider, cap radius at `min(target_radius, min_i(d_i - hitRadius_i - margin))`, where `d_i` is the distance to the capsule segment or sphere center. Use each controlling joint's `hitRadius` at both its head and its simulated tip, including the root head. The cap governs even below a nominal minimum radius. Fail if the cap gives no positive radius. Stage 2 checks all bound skirt colliders after skeleton normalization against `physics_spec.skirt.min_rest_clearance_m` (default `0.006 m`).

For a physics-only revision of a VRM 1.0 with existing skirt chains, run from the skill directory with a distinct output path. The standalone tool supports `long_v5` and `--margin` defaults to `0.006` meters.

```powershell
python -B scripts/skirt_physics.py --in-vrm avatar.vrm --out-vrm avatar-v5.vrm --profile long_v5
```

## Fresh-Import Verification

- Stage 3 rechecks the final serialized centers, collider bindings, drape ratios, and anatomical knee continuity. Both endpoints must be within `1e-5 m` of each knee. Every bound skirt collider must have signed clearance `d_i - (radius + hitRadius_i) >= 0`. See `serialized_glb.long_skirt_physics.worst_contact` for the limiting head or tip.
- Inspect `pose_High_Knee_75deg.png`. Stage 3 raises the thigh to `75°` over 15 steps, stepping springs through the ramp before settling. Inspect the skirt and leg ownership in the separate `Split + high kick` stress tile.
- Recheck the airborne spin and forward bend in the target runtime when in scope. Require the full `qa_report.json` with `qa_complete: true` and `passed: true` for the revised VRM.
