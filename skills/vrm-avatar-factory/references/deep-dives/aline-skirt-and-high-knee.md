# Deep-Dive: Wide A-Line Skirt Anti-Crumple & 15-Substep High-Knee Sweep

**Open this playbook ONLY when** an A-line/petticoat/maid/pleated long skirt develops jagged spiky creases during walking/leg raises, or knees poke straight through the skirt in Stage 3 `High Knee 75°`.

---

## Root Cause
1. **Leg-Bone Pull on Wide Skirts**: Enabling high `skirt_leg_follow` (e.g., `0.96`) on a wide skirt left `44.5%` leg-bone weight on mid/lower pleats, pulling fabric into sharp spikes whenever legs stepped apart.
2. **Teleport Knee-Poke False Failure**: Legacy Stage 3 teleported the thigh bone directly to `75°` and then reset SpringBones — leg colliders never swept continuously through the cloth, guaranteeing immediate penetration.

---

## Verified Fix
1. **Zero Leg-Follow Weighting**:
   - Force `outfit_weight_tuning.skirt_leg_follow = 0.0` (verified `SEC_Skirt = 96.79%`, `Leg = 3.07%`) and `cut_interleg_bridges = false` (single-tube skirt auto-protection).
2. **12-Chain Knee-Meridian SpringBone + Tapered Leg Colliders**:
   - `12 chains × 5 bones` with front pair aligned directly to `leftUpperLeg.x / rightUpperLeg.x`.
   - Waist-to-hem taper: `stiffness = 0.48 → 0.30`, `drag = 0.46`, `gravity_power = 0.34`, `hit_radius = 0.020`.
   - Tapered `Thighs` + 4-sphere `LowerLeg` colliders with root-inclusive `rest_overlap == 0.0`.
3. **15-Substep Continuous High-Knee QA (`scripts/stage3_qa.py`)**:
   - Raises the leg incrementally across 15 substeps while stepping SpringBone Verlet integration, accurately simulating the knee pushing the skirt outward.

---

## Garment Routing Rule
- **Wide A-line / Petticoat / Long Dress**: `skirt_leg_follow = 0.0` (physics-driven).
- **Tight Pencil / Mini Skirt / Shorts**: keep normal leg-bone weight following (`skirt_leg_follow ≈ 0.65`).
