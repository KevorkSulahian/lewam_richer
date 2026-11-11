# Step 4 disposition: implementation complete; real fitting not qualified

The frozen transport experiment completed all 120 episodes. The proposed XY ×0.5 correction does not satisfy the preceding protocol's requirement that recurring repairs, successful-case preservation and control comparisons support the mechanism.

| Source | Unchanged | XY ×0.5 | Repairs / regressions |
|---|---:|---:|---:|
| Original | 10/15 | 9/15 | 2 / 3 |
| Retrained rich | 11/15 | 11/15 | 1 / 1 |

Every attenuation repair also appears under Z ×0.5. Start 015 is repaired by both XY attenuation and its converse in both models. This supports sensitivity to trajectory perturbations, but does not identify excess XY speed as the failure mechanism. Original attenuation regressions 010, 012 and 014 have no qualifying grasp-loss event and never reach on-peg within 400 actions: reducing the grasp-loss proxy is not equivalent to task repair. All failures here are failures within the fixed horizon; we did not extend it to see whether they would eventually succeed.

The same physical start 000 is repaired by attenuation in original and broken by it in rich. That establishes different responses for these two checkpoints on this start; it does not establish a general causal effect of rich-supervision training. The Z control has 3 repairs/1 regression on original but 1 repair/2 regressions on rich. We do not promote it after inspecting these results or silently change the hypothesis.

## What is implemented and tested

- Final-Euler command-to-velocity target conversion with the native normalization and an explicit action-slot mask for partial execution chunks.
- FIT-only ridge, sparse LP and simple bias candidate materialization for the two X/Y output rows.
- Source, bank, split and causal-receipt hash binding; exposed/validation/TEST start rejection; saved-dtype edit budgets; verification of unchanged tensors/rows; checkpoint reload checks.
- Synthetic end-to-end materialization and incompatible-preservation tests. Full scoped suite: 150 passed. These tests do not establish real-data repair.

## What was intentionally not executed

No real FIT bank was collected or fitted, no real repair checkpoint was materialized, and no independent evaluation panel was opened. The causal prerequisite failed, and there is no qualified FIT target manifest. The current discovery traces remain exposed discovery evidence. The 120 action-intervention episodes did not modify either checkpoint's weights.

This is the conditional stop specified before execution in [NEXT_PROTOCOLS.md](../evidence_refresh_20261111/NEXT_PROTOCOLS.md), not an infrastructure failure or a new numerical threshold. The compiler's readiness must not be reported as completion of a real repair experiment. The scope is closed; no automatic rerun, target collection or paid call is queued.

## What the LP work changes

The [review](LP_REVIEW.md) supports adding LP as a compilation baseline once a corrective target is established. Preservation constraints and reported slack are particularly useful given the regressions above. But fitting an unsupported target more precisely would not validate it. Next research should separate transport loss from placement/held-object stalls, establish a useful intervention with successful controls on eligible FIT cases, then compare LP, ridge and bias under a fixed independent evaluation protocol. This is a proposed next direction, not an authorized new run or a positive result.
