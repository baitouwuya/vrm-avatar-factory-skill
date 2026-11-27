# Deep-Dive: One-Shot 135-Minute Timing Audit & 3× Speedup (35–45 min Target)

**Open this playbook ONLY when** end-to-end avatar runs exceed 60 minutes or you are planning concurrent execution for a batch of characters.

---

## Empirical Baseline Audit (135.52 min Full Run)
| Category | Wall Time | Share | Primary Culprits |
| :--- | :---: | :---: | :--- |
| **Unavoidable Compute** (API + Blender + Warudo) | `22.58 min` | `16.7%` | Tripo 2D/3D/PBR + Stage 2/3/4 runs |
| **Avoidable Rework** | `73.65 min` | `54.3%` | Editing 400 KB Python script instead of JSON spec, missing identity-skeleton/root-overlap checks |
| **Serialization / Env Re-Probe / Poll Bloat** | `39.29 min` | `29.0%` | Bursting Stage 0A (`429` retries), serializing VRoid + Tripo modules, bloated verifier context |

---

## The 5 Concrete Speedup Rules (3× Faster → 35–45 min)
1. **One-Shot Env Probe**: Run `scripts/env_check.py` ONCE into `config/env.json` at session start (`~4.7 min` saved).
2. **Strict Stage 0A `concurrency=1` vs Parallel Fan-Out at 02A ∥ 02B ∥ 02C**:
   - Never burst parallel `chat_image_2.5_sunburst` calls at Stage 0A (`~11.2 min` of 429 stalls eliminated).
   - Once Stage 0A locks, fan out **VRoid sculpting (02A/03A) ∥ Tripo outfit (02B) ∥ Tripo hair/accessories (02C)** concurrently (`~18 min` saved).
3. **Zero-Wrapper Bundled CLIs & JSON-Only Hot Iteration**:
   - Call `scripts/stage2_fit_rig_vrm.py` + `scripts/stage3_qa.py` directly in one chained command (~100s total).
   - Tune via `character_spec.json` only — never edit `stage2_fit_rig_vrm.py` unless a real traceback proves a script bug (`~60 min` saved).
4. **Skip Stage 3 on Physics-Only Tweaks**: When geometry is verified and you are only tuning SpringBone stiffness/drag for Warudo feel, go straight from Stage 2 → Stage 4 (`~2 min/iteration`).
5. **Lean Verifier Context**: Run visual/QA checks in a fresh or compact context so long multi-image histories don't cause multi-minute LLM turn latency.
