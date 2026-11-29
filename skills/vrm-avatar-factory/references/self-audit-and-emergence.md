# Self-Audit and Problem Emergence

Investigate the rig through its actual volume and motion. Use automated checks to localize evidence and compare revisions. Treat any unexplained visual change as a hypothesis to test, including symptoms with no existing audit class.

## Mandatory visual evidence

Open these boards from the fresh import identified in `qa_report.json`. Review the textured multi-pose sheets and the three High-Contrast QA boards alongside them.

| Board | What to inspect |
| --- | --- |
| `qa_weight_domain_map.png` | Front, back, and head macro with labeled bone-domain colors. Look for wrong drivers on local patches, rigid jewelry, swapped shoe ownership, and small triangles escaping hems. White marks interior weight cliffs and crimson marks vertices beyond secondary-chain reach. Probe the highlighted vertices to check whether the transfer is intentional. |
| `qa_skeleton_xray.png` | Front, side, and back views through a translucent mesh. Follow solid root-to-tip axes through their own surfaces. Wire cages show collider bounds and gray marks shared colliders. Look for unsupported chains, inward hooks, displaced hinges, and opposing collider surfaces. |
| `qa_stress_and_expressions.png` | Inspect the split and high kick, raised arms, 75° lowered arms, crossed arms, and both 30° head tilts. Follow ownership and look for stretch, drift, and clipping after spring settling. Review Neutral, Blink, Wink (L), Happy/Joy, Surprised, and Aa. A tile labeled `no morph bind` makes unavailable morph coverage explicit. |

When Warudo is in scope, inspect the dense full-video contact sheet and consecutive frames through the transition where a defect is strongest. Compare heel separation, hands crossing the torso, gravity settling, and expression switches with the Blender diagnostics. Record the Warudo expression that drove the affected frame. Stage 4 can supply its own expression library and spec overrides.

## Generalized failure classes (举一反三)

| Visible symptom | Underlying cause | Audit or visual evidence | First-principles correction |
| --- | --- | --- | --- |
| **Proxy-driven aesthetics.** High overlay agreement with wide cheeks, a pointed chin, or dull eyes | Optimizing a single projection loses facial volume, material contrast, or silhouette coherence across views | Compare neutral and expression macros with a three-quarter sculpt view. Use the overlay to locate alignment differences. | Preserve skull, jaw, and eyelid landmarks through reproportioning. Judge the face in multiple views and tune iris luminosity and skin outline in the textured render. |
| **Cross-domain cutoffs.** Ear-tip spikes, torn hem corners, or ankle socks following a skirt | Spatial masks omit distal islands, confuse neighboring parts, or create abrupt weight transfers within a shell | `secondary_chain_reach`, the domain map, and `weight_cliff_breakdown` grouped by transferred bone pair and zone. Probe both sides of the worst edge. | Seed ownership on each connected surface. Trace a local chain, limit it to its topology, and taper normalized weights through the attachment. |
| **Cross-limb coupling.** Shoes tether during a split or a gap becomes a hole | Midline sign changes during fit, a shoe receives opposite-foot weights, or geometry connects the limbs | `cross_limb_skin_weights`, `shoe_gap_topology_bridge`, shoe colors, and the split/high kick. Trace whether the two anatomical foot cores actually share edges below the knees. | Keep stable ownership through fitting. Transfer weights within each limb and repair the specific joining path when topology connects the feet. |
| **Contaminated drapery axis.** A sleeve flies outward when the arm lowers | Sampling another garment region creates an inward hook. Gravity settling rotates a long lever around the sleeve root. | `drapery_rest_axis`, reach evidence, side X-ray, and raised/lowered arm stress. Compare rest and settled segment directions. | Trace the axis through its own fabric using the arm and hem as anchors. Keep the hanging profile continuous and preserve authored outward flare on A-line garments. |
| **Composite expression overshoot.** Squint, bulging eyes, or an overextended mouth | Lid closure drifts into Basis or layered deltas move the same region twice | Missing, degenerate, or invalid binds, `blink_neutral_drift`, `expression_layer_overshoot`, `expression_displacement_spike`, and the face strip. Compare the serialized and runtime expression. | Keep a coherent neutral Basis and authored targets. Evaluate overlapping eye, brow, and mouth layers before judging the full composite. |
| **Lever and collider interference.** Front tendrils pop as hands meet the chest | A distant back chain drives a front lock, or arm and torso colliders trap the same lock | `secondary_chain_reach`, `sideburn_collider_sandwich`, `spring_collider_rest_overlap`, X-ray, and crossed arms. Follow collider nodes and signed clearances through the transition. | Give front locks local drivers. Bind colliders to the backing surfaces the lock should respond to. Verify rest and relative motion. |
| **Missing ornament rig.** Dangling beads or trim move as part of a rigid skull, hip, or arm | Disconnected jewelry embedded in a larger module misses secondary assignment | `unrigged_dangling_island`, neutral domain colors on the ornament, and a supported top with a free distal end | Fit a local hinge or chain along the suspended topology. Keep each bead or charm rigid within its own moving sub-island. |
| **Scale and axis assumptions.** A Chibi wig loses fit or physics points sideways or up | Fixed cutoffs use a different body's proportions, or a Blender Z-up direction is serialized on the wrong glTF axis | Inspect proportional reach and zone measurements, `spring_gravity_direction`, identity-rotation counts, and the settled drape | Measure the skull, shoulder, forearm, hip, knee, and ankle on the current avatar. Verify downward active gravity in the export and the final runtime. |

## Investigation loop

1. **Hypothesize from the first visible failure.** Identify the part, view, pose, expression, and time interval. Consider which driver or contact could move it in that direction. Keep competing explanations when the images support several.
2. **Read the quantitative evidence.** Look up the `self_audit` finding and verify `coverage` for the relevant chain, shell, or expression. Use `weight_cliff_breakdown.groups` to locate the strongest interior transfers by mesh, bone pair, and landmark-relative zone.
3. **Probe a variable that separates hypotheses.** Select the implicated vertex, edge, shell, joint segment, binding, or collider node on the fresh import. Compare its evaluated position and driven neighbors in rest and stressed poses. Isolate a chain, collider group, or morph target at a time on the diagnostic copy and preserve the original export for comparison.
4. **Critique the result visually.** Compare the domain colors, X-ray, and stress strip with textured multi-angle views. Judge silhouette, deformation continuity, material response, and expression readability. Follow motion defects through adjacent frames.
5. **Generalize the fix.** State the violated relationship in terms of anatomy, connectivity, transform space, skin weights, or delta composition. Change the spec when it misstates intent. For a shared script defect, fix the invariant within the current tool-edit scope. Preserve adjacent domains and intentional asymmetry.
6. **Re-verify the changed export.** Re-import the exact revised VRM, confirm `qa_complete`, and repeat the views and stresses that exposed the defect. Re-run the Warudo review when in scope. Compare before and after at the affected location and inspect neighboring parts before delivery.

### Invent a probe for an unfamiliar symptom

For a sleeve that flares only while settling, draw rest and successive simulated axes over the same silhouette and mark attachment points. For a hair jitter, record the implicated tip and minimum signed clearance through the transition, then isolate the bound collider groups. For a needle spike, find the first stretched edge and color both weight vectors before tracing topology and normals. For a rigid charm, compare its shell and parent in a pose that should change their relative angle. For a facial artifact, inspect each isolated target and their sum on the same vertices.

Keep each probe narrow enough to falsify a specific hypothesis and repeat it after the fix. Promote it to a reusable check once it captures a measured invariant or clear risk across proportions and has evidence from an affected case and a clean comparison case.

## Interpreting the JSON

- `self_audit.status` is `fail` for invariant violations, `review` for localized risks, or `no_findings` when the checks report neither. Informational cliff groups still require visual inspection. `qa_complete` requires the diagnostic boards and High-Contrast QA to finish for the current import.
- Reach checks sum normalized weight on each `SEC_*` chain above `0.15` and measure vertex-to-segment distance along the rest polyline. The envelope uses segment lengths, hit radii, local anatomical size, and near-axis support. Inspect the reported shell in the intended silhouette before changing a broad drape.
- The leg check infers side from below-knee connectivity and anatomical axes before testing `> 0.05` opposite-side influence. Coverage identifies bilateral and weakly owned shells. A bridge finding requires a path connecting ankle-region cores from both sides below the knees.
- Gravity is checked on active joints in exported glTF Y-up space. Rest clearances include each simulated tip and the factory root margin. Drapery evidence includes abrupt bends and inward/upward tilts over 32° where gravity can affect them.
- Blink-drift evidence needs an independent neutral displacement. Use the sculpted base and the Neutral/Blink/Wink macros to resolve shared shifts across Basis and all targets. Facial strain uses adjacent vertices and interocular scale.
- Dangling island evidence requires a rigid attachment, an elongated drop with plausible top support, and a free distal end. The drop threshold scales with the skull, thigh, or forearm. Confirm the intended mobility before changing the attachment.
