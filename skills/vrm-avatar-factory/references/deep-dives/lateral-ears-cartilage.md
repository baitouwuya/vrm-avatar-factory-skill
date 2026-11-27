# Deep-Dive: Lateral Animal / Whale-Fin / Elf Ears (5-Round Cartilage & Repose Tuning)

**Open this playbook ONLY when** a character has lateral/horizontal ears (whale-fin, elf, droopy/side animal ears) that stay rigid, deform/split horizontally, flop like soft rubber, or sweep overly backward from Tripo.

---

## 5-Round Progression & Lessons Learned

1. **Round 1 — Stub Chain & Zero Runtime Liveliness**:
   - Legacy `ears` only supported upright rabbit/cat ears; proxying lateral ears via `braids` produced a `2.6 cm` stub (`7 cm` short of tip) and Warudo `FactorySafePoseRuntime` reported `earJoints = 0`.
   - **Fix**: Added `ears.orientation = "lateral"` building full-span 3-joint `SEC_Ear_L/R` chains out to `dx.max() - 8 mm` (excluding front bangs).
2. **Round 2 — Horizontal Split Deformation**:
   - Setting `min_z_offset_m = 0.045` sliced across the lower ear lace/tip; bottom half stayed `89.8%` locked to `Head` while top half drooped `81%`, twisting the ear in half.
   - **Fix**: Lowered `min_z_offset_m = -0.012`, added 3D bone-axis polyline tube weighting + `ear_owned_verts` isolation (preventing `bob_hair` from stealing ear vertices), unifying `SEC_Ear` ownership to `~95.5%`.
3. **Round 3 — Soft Rubber Flop**:
   - Soft hair stiffness (`0.28 → 0.20`, `gravity = 0.10`) plus tip-heavy Warudo perk (`0.58`) curled the ear tip into a U-shaped rubber strip.
   - **Fix**: Cartilage-grade stiffness taper (`stiffness = 0.80 → stiffness_tip = 0.52`, `drag = 0.34`, `gravity_power = 0.02`). Updated `scripts/warudo/FactorySafePoseRuntime.cs` so `IsLateral` drives vertical ear perk from the **base pivot** (`baseGain 1.05 → 0.45`, `perkBias 0.10`, `twitch 0.24`).
4. **Round 4 — Tripo 50° Backward Ear Sweep**:
   - Tripo's raw mesh swept the lateral ears backward `51.2° / 48.3°` and downward `21°`, hiding them behind the head from the front.
   - **Fix**: Added optional `fit_overrides.lateral_ear_repose` (`yaw_forward_deg = 36`, `pitch_up_deg = 9`, `length_scale = 0.82`) inside `fit_head_wig` **before** rigging, bringing back-sweep to a natural `14.5° / 20.0°` spread cleanly toward `±X`.

---

## Universal Rule of Thumb for Cartilage Ears
1. Fix geometry orientation **before** rigging (`lateral_ear_repose` only when back-sweep `> 35°`).
2. Wrap the entire ear volume in a 3D polyline tube + `ear_owned_verts` isolation so no vertex splits between `Head` and `SEC_Ear`.
3. Cartilage feel requires high base stiffness (`0.80 → 0.52`), near-zero gravity (`0.02`), and base-pivot vertical micro-perk.
