# Deep-Dive: Wig Head-Fit Trilemma (Off-Center × Protruding Bangs × Flat Skull × Forehead Poke)

**Open this playbook ONLY when** side/front views show protruding front bangs (`hair_forehead_gap > 0.045 m`), a squashed/flat back skull after overhang seating, an off-center headband/ears (`|hair_crown_x_offset_m| > 0.012 m`), or forehead/eye-corner hair clipping.

---

## Root Cause
Three coupled degrees of freedom were fighting each other:
1. **Asymmetric Green-Face X-Bias**: `fit_head_wig` computed wig X-center from `median(X)` of the cyan/green mannequin face. Asymmetric side-swept bangs occluded one cheek and skewed the entire wig/headband off-center by `+2.29 cm`.
2. **Squashing Forehead Instead of Shifting Whole Wig**: Legacy `seat_front_overhang` clamped front alpha down to `0.38` (squashing the front cranium by `36%`) to force protruding bangs back, leaving the rear skull `1.56 cm` shorter than the base head.
3. **Relaxing Alpha Without Rigid Rear Shift**: Raising `front_seat_min_alpha` to `0.84` and stretching `scale_xyz[1] = 1.16` restored rear roundness, but left the entire wig shifted `5.5 cm` too far forward (`7.8 cm` visor gap).

---

## Diagnostic Rule (Measure Before Guessing)
Slice `Face`, `Body`, and `Hair` Z-extrema at 4–5 heights (`Y ∈ [1.33, 1.40, 1.46, 1.52, 1.58]`, or Blender `Z` equivalents):
- If **both** front and back hair extrema sit forward of the base skull → adjust **rigid `translation[1]`** backward first!
- **NEVER** use low `front_seat_min_alpha` to crush a whole-wig translation offset.

---

## Verified Fix Trajectory (5 Rounds → Converged)
1. **Symmetric Crown-Band X-Centering**: Compute wig X center from `(p5 + p95) / 2` in the symmetric upper crown band `zf ∈ [0.78, 0.96]` → reduced off-center error from `+2.29 cm` to `-2.0 mm`.
2. **Rigid Rearward Shift + Unstretched Depth**: Set `scale_xyz[1] = 1.0`, shift whole wig backward via `translation[1]` (`0.076 → 0.126`), keep `cranium_tuck_m = 0.016`, `crown_tuck_m = 0.022`, `hair_scalp_liner.radius_m = 0.070`.
3. **Gentle Overhang Polish**: Set `front_seat_min_alpha = 0.85` and `bangs_clearance_m = 0.014`.
4. **Converged Result**: `after_front_gap = 2.6 cm` (`<= 4.5 cm`), round cranium (`alpha = 0.936`), centered crown (`|X| = 2.0 mm`), zero eye/cheek poke.
