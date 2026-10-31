# Saved correction signal audit — 31 October 2026

Completed locally, without fitting, policy inference, feature extraction, simulator actions, new collection, paid work or sealed scoring. The question is whether the existing fit correction data supports the learning signals suggested by the literature review.

## Findings

| Check | Measured result | Meaning |
|---|---:|---|
| Fit correction corpus | 113 traces, 68 source episodes, 7,791 starts | All pilot fit corrections audited; not the full attempted collection |
| Successful in both reset/progress controllers | 76 traces | These are not 76 independent initializations |
| Progress-only successful | 37 traces | “Progress-only” means reset failed; all 113 progress traces eventually succeed |
| Takeover schedule | 64 at step 80; 49 at step 120 | Scheduled takeover, not an identified incorrect policy action |
| Repeated source episodes | 45 episodes with two traces, 23 with one | Episode grouping remains necessary |
| Continuation length | median 41; range 22–252 actions | Equal windows give long continuations more weight |
| Actions strictly after first success | 1,038 / 7,791 = 13.32% | Includes success maintenance/retreat; not necessarily waste or harmful labels |
| Exact current RGB duplicates | 38 excess frames / 7,791 = 0.49% | Exact image duplication is small; temporal correlation remains |
| Rejected proposal field | Absent in all 113 trace schemas | Same-observation proposal/correction supervision is unavailable in these archives |
| Controller internal-state fields | Absent in all 113 trace schemas | Teacher phase/timers/targets cannot be reconstructed from these fields alone |

All trace hashes match the frozen pilot inventory. Shape, finite-value, action-range, start/end and consecutive state-transition checks passed. The inventory contains only fit episodes and is disjoint from development/audit. Cached action targets independently match saved trace actions for all 1,356 fit cache rows.

These are successful progress-controller traces selected for the pilot. This audit does not estimate collection success rate, study failed corrections, count independent solution modes, or measure an effective sample size. A failed reset controller is not a rejected student-policy action. No labels or training samples were changed.

## Coverage and observability

The corrected current-state label cache supplies 490 post-takeover fit rows across all 68 source episodes. This is a sparse, previously chosen sample, not a stage census of every correction step:

| Physical stage | Sample rows | Share |
|---|---:|---:|
| Ungrasped | 101 | 20.61% |
| Grasped | 61 | 12.45% |
| Raised | 208 | 42.45% |
| On peg | 120 | 24.49% |

All four physical stages are represented. Coverage does not establish that visually similar configurations with different required actions are distinguishable. The teacher's actual controller includes `open_raise`, `pregrasp`, `approach`, `secure_lift`, `carry`, `lower`, `release` and `retreat`; it also uses grasp streaks, timers, reference indices, stored targets and retry history. The physical-stage label is not this controller state. Simulator state alone also does not encode all of that controller memory.

A descriptive nearest-neighbor check used the already cached keypoint maps, restricting candidates to the same physical stage and a different source episode. All 490 rows had an eligible neighbor. Median keypoint-feature MSE was 0.108405; median action disagreement was 0.160436 in checkpoint-standardized action units squared, averaged over seven dimensions. No readout was fitted and no predictive accuracy is claimed. This does **not** prove visual aliasing: the features are lossy, the full observation/action histories differ, and multiple valid actions can exist. Pair identities are retained for inspection rather than labeling any pair contradictory.

The median normalized action jump at takeover was 2.211025. This compares adjacent states across a controller switch; it is not a same-state preference, a policy error, or a measure of correction quality. The nearest-neighbor disagreement and takeover jump have different populations and must not be compared as a treatment effect.

## Decision

1. **Paired correction objective:** unsupported by the current archived schemas. A future collector must store the student proposal and teacher action at the same observation, with executed/counterfactual status explicit. No proposal is inferred to be wrong merely because a teacher chose something else.
2. **Teacher observability:** unresolved. The saved data supports a feature-neighbor diagnostic, not a causal observability verdict. Teacher-memory reconstruction would require retained telemetry or a separately scoped deterministic replay. The local fit archives contain no such telemetry; this is not a claim that no remote historical copy exists.
3. **Coverage/redundancy:** all four sampled physical stages are present; repeated episodes and uneven continuation length matter. Do not discard post-success frames automatically: retreat and stable completion may be necessary behavior.
4. **Next controlled experiment:** choose a source visual-representation lock, with new ordinary and rich controls. Ordinary continuation already loses competence, while this audit supplies neither valid rejected-action pairs nor proof that a larger visual representation is needed. Locking the entire encoder and its buffers tests a specific adaptation restriction, distinct from the prior running-statistics-only or output-preservation arms. It is a hypothesis, not a guaranteed fix.

See [the bounded experiment specification](next_steps/08_SOURCE_REPRESENTATION_LOCK.md). Weight 0.1 and spatial-token replacement remain deferred alternatives. No experiment was launched by this audit. Fresh confirmation remains conditional on a useful prospective screen.

## Reproduction and evidence

Run from the repository with the saved artifacts available:

```bash
.venv/bin/python scripts/rich/audit_saved_correction_signal.py \
  --artifacts ../artifacts/research_v2 \
  --output ../artifacts/research_v2/saved_correction_signal_audit_v1
```

The command refuses an existing output directory. The completed output must not be overwritten. Exact calculations, all per-trace rows, neighbor pairs and hashes are in [saved evidence](saved_correction_signal_audit_results/summary.json), with the reproducible [audit script](../../../scripts/rich/audit_saved_correction_signal.py). Bulky originals remain outside Git at the paths recorded in provenance. This audit uses existing corrected labels rather than the superseded t−1 labels. Source pretraining exposure and the frozen Step 1 paper remain unchanged.
