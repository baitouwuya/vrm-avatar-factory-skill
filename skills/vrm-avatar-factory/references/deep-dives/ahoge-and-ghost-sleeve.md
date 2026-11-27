# Deep-Dive: 3D Curved Ahoge Tracing & T-Pose Ghost Sleeve Collider Shelf

**Open this playbook ONLY when** a long curved ahoge looks stiff/truncated, OR long back hair floats over an invisible horizontal shelf behind the shoulders/back.

---

## Issue A: Stiff / Truncated Curved Ahoge
- **Cause**: Legacy vertical-Z slicing placed only 2 short bones along pure `+Z`, cutting off `~12 cm` of the backward-curving arc, while `stiffness = 0.54, drag = 0.42` made it feel like wire.
- **Fix (Built into `scripts/stage2_fit_rig_vrm.py`)**:
  - Traces a 3D curved arc from root → crown peak → farthest drooping tip and generates 3 full-arc joints (`SEC_Ahoge_1..3`, verified `19.8 cm` full span, `96%` unified weight).
  - Bouncy spring feel: `stiffness = 0.24 → 0.21`, `drag = 0.22`, `gravity_power = 0.08`, `hit_radius = 0.008`.

---

## Issue B: Invisible T-Pose Sleeve "Ghost Shelf" Under Long Hair
- **Cause**: `_build_chain_backing_bvh` sampled the entire T-Pose outfit mesh to place `Adaptive_BobHair` colliders. The horizontally extended T-Pose sleeves created spheres at `|X| ≈ 0.284 m` bound to `UpperChest`. Once arms lowered to 68° standing, the sleeves moved down, but the `UpperChest`-bound spheres stayed hovering in mid-air and propped the back hair up like a coat hanger!
- **Fix (Built into `scripts/stage2_fit_rig_vrm.py`)**:
  - Excludes T-Pose sleeve & oversized rear bow vertices (`|wco.x| > 0.145 m` or `wco.y > 0.105 m`) when building the hair backing BVH (`Adaptive_BobHair max|X|` drops to `<= 0.193 m`), allowing back curls to drape naturally flush against the back.

---

## Quick Diagnostic Checklist for Floating Hair
Check BOTH items together:
1. `WARUDO_NORMALIZE_TRIGGERS == 0` in Warudo `Player.log` (rules out 180° gravity flip).
2. `Adaptive_BobHair` collider spheres have `max(|X|) <= 0.20 m` (rules out ghost T-Pose sleeve shelf).
