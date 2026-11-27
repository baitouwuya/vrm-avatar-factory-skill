# Deep-Dive: Warudo / UniVRM 1.0 Anti-Gravity 180° Flip (Engine-Level Root Cause & Permanent Fix)

**Open this playbook ONLY when** hair and skirts drape naturally in Blender Stage 3, yet float weightlessly or flip 180° straight toward the ceiling in Warudo / Unity (and increasing `gravity_power` makes them fly upward even harder).

---

## Empirical Symptom
- In Blender Stage 3, long hair and A-line skirts hang vertically downward.
- In Warudo, raising `gravity_power` from `0.12 → 0.58` causes hair to shoot upward like flames and skirts to invert 180° like an umbrella at `t = 0.50s` idle standing — while upward-pointing `SEC_Ahoge` behaves normally!

---

## Engine-Level IL Root Cause
1. Blender exports bone local `+Y` along `head → tail`, so downward-pointing hair/skirt chains carry an ~180° X local rotation, and Humanoid torso bones often carry non-identity local rotations.
2. When Warudo loads a VRM 1.0 file (`Warudo.Plugins.Core.dll → LocalCharacterResourceUriResolver.Resolve`) and detects ANY non-zero local rotation on a `HumanBodyBone`, it logs:
   ```text
   Bone J_Bip_C_Hips has non-zero local rotation. Normalizing
   ```
   and invokes UniVRM's `BoneNormalizer + Vrm10GeometryBackup`.
3. Inside `VRM10.dll`, `Vrm10SpringBoneJointBackup..ctor` erroneously treats world-space `m_gravityDir = (0, -1, 0)` as a local vector and calls `TransformDirection(m_gravityDir)` — rotating `(0, -1, 0)` by the 180° downward bone rotation into **world upward `(0, +1, 0)`**!

---

## Permanent Fix (`normalize_vrm1_skeleton_identity()`)
`scripts/stage2_fit_rig_vrm.py` automatically runs `normalize_vrm1_skeleton_identity(vrm_path)` immediately after glTF/VRM export:
1. Resets ALL Humanoid and SpringBone node local rotations to identity `[0, 0, 0, 1]` while preserving exact world-space joint positions.
2. Recomputes skin `inverseBindMatrices` exactly (`M_new @ IBM_new == M_old @ IBM_old`, verified `max_bind_err == 0.0`).
3. Rotates collider offsets/tails cleanly into the normalized bone local frames.

---

## Hard Verification Gates
- **Stage 3 (`qa_report.json`)**: `non_identity_human_bones == 0` AND `non_identity_spring_joints == 0`.
- **Stage 4 (Warudo `Player.log`)**: `WARUDO_NORMALIZE_TRIGGERS == 0`.
