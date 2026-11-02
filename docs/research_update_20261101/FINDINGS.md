# LeWAM rich-supervision research: consolidated findings

**Status: the current paired-correction variant is closed at a failed collection gate. No learned-policy improvement over the frozen source has been established.**

This document consolidates the completed policy studies, diagnostics, collection work and remaining limitations. It distinguishes measured results from proposals. The original frozen manuscript and earlier negative results remain unchanged.

## Main conclusion

Across the completed fresh confirmation and repeated local development experiments, richer corrective supervision did not produce a better learned policy under the tested recipes. Ordinary continued training generally retained more source competence than corrective training, while fully freezing the source encoder reduced further degradation. Neither observation demonstrates a benefit from richer supervision.

The final paired-recording program successfully logged same-observation student/teacher actions at scale, but its full collection failed the declared handback requirement. The proposed three-arm comparison—ordinary data, paired teacher imitation, and imitation plus the experimental preference surrogate—was therefore never trained or evaluated. No fresh confirmation followed.

## Completed policy evidence

### Fresh RSS confirmation

The original locked study compared the frozen source with continued policies on 50 fresh starting situations, three fitting seeds and two action-noise settings.

| Policy | Completion |
|---|---:|
| Frozen source | **82.0%** |
| Ordinary continued training | 80.0% |
| Progress corrections plus preservation (primary D) | 75.0% |
| Reset corrections plus preservation | 73.0% |
| Progress corrections alone | 69.0% |
| Reset/reapproach corrections alone | 67.7% |
| Balanced progress corrections | 66.3% |

The primary D-minus-frozen difference was −7 percentage points, with a paired 95% interval of −15.7 to +1.3 points. The preregistered improvement target was not met. One ordinary seed reached 87%, but selecting it would not represent the all-seed result.

The progress-preserving teacher was better on its source-collection measures: 190/224 unfinished TRAIN cases completed versus 131/224 for reset/reapproach, and blinded review preferred preserved progress 35/40 versus 23/40. Better teacher behavior did not translate into a better student policy.

Controlling evidence: [RSS results](../../experiments/rich_supervision/RSS_RESULTS_SUMMARY.md).

### Action-history pilot

All four matched fits and 240 development rollouts completed. Each arm used ten complete data passes and the same ordinary-data exposure.

| Arm | Successes / 48 |
|---|---:|
| Frozen | 43 |
| Original architecture, ordinary | 34 |
| Original architecture, richer corrections | 16 |
| Action-history architecture, ordinary | 35 |
| Action-history architecture, richer corrections | 11 |

Richer-minus-ordinary differences were −37.5 points for the original architecture and −50.0 points with action history. Action history did not rescue corrective training. Training losses decreased while task performance degraded, so lower fitting loss was not evidence of better control.

Controlling evidence: [history pilot](../../experiments/rich_supervision/research_v2/HISTORY_PILOT_RESULTS_REPORT.md).

### Full source-encoder lock

Freezing all encoder parameters and buffers improved retention relative to the historical rich fit, but did not establish an added-correction benefit.

| Arm | Successes / 48 |
|---|---:|
| Frozen | 43 |
| Locked ordinary | 43 |
| Locked rich | 41 |

Locked rich minus locked ordinary was −4.17 points, with an episode-grouped 95% interval of −14.58 to +6.25 points. The declared development screen failed, closing this variant.

Controlling evidence: [encoder-lock report](../../experiments/rich_supervision/research_v2/SOURCE_ENCODER_LOCK_REPORT.md).

## Supporting diagnostics

The saved-data probes helped localize problems but did not establish task-success causation:

- Previous-action information improved some offline action predictions, but recorded previous actions are not necessarily the learner's own executed commands.
- Corrective windows were timestep-audited and previous-step geometry/stage labels corrected. Historical reports retain correction notices.
- Missing, noisy or delayed action history degraded offline predictions; these tests did not justify the history adapter as a policy improvement.
- Fixed-fit component gradients showed much larger corrective action norms, but did not establish broad systematic gradient opposition or a single cause of degradation.
- Saved-checkpoint analysis found projector variance and weight drift. These were associations, not proof of a mechanism.
- Buffer recovery completed all 192 intended diagnostic cases and preserved the negative policy results; it did not rescue richer supervision.
- The paid RSS mechanism investigation stopped incomplete. Its learnability gate remains unmeasured and must not be reported as passed or failed.

The [research ledger](../research_update_20261031/RESEARCH_LEDGER.md) links the individual probe, correction, gradient, runtime and integrity reports.

## Paired collection program

### Recorder and small qualifications

The paired recorder writes an intent before execution and an acknowledgment only after the exact applied command returns. Student and teacher actions name the same observation; unexecuted student proposals remain counterfactual rather than observed failures.

The first four-case qualification collected 487 aligned pairs but produced zero handbacks and failed. A revised release-aware takeover and state-based handback rule passed on four separate FIT episodes: 331 verified pairs, four handbacks and actual subsequent student execution in every episode. Three teacher-assisted episodes succeeded and one timed out. This qualified the recording mechanism on those cases, not learned-policy performance.

### Full 64-episode collection

The first full invocation stopped after two episodes because a progress receipt incorrectly used a write-once helper. A newly authorized V2 fixed only that bookkeeping issue and ran the 62 unattempted episodes without repeating the completed two.

| Measure | Result |
|---|---:|
| FIT episodes | 64 |
| Executed actions | 15,050 |
| Independently verified pairs | 5,208 |
| Episodes containing pairs | 45 |
| Handbacks | 34 |
| Teacher-assisted native successes | 49/64 |
| Sample-size gate | **Passed** |
| Operational handback gate | **Failed** |

All intent/acknowledgment joins, exact applied actions, image/state hashes, post-state transitions, handback calculations and subsequent student-action counts passed independent artifact validation. Thus, the failed gate is not explained by corrupt pair records.

Eleven intervened episodes did not hand back:

- **Four terminal successes:** `demo_175`, `demo_185`, `demo_19`, and `demo_43` succeeded before satisfying handback. They expose a gate-design issue: a completed episode cannot return control, and requiring handback after native success is not operationally meaningful.
- **Five unrecovered acquisitions:** `demo_156`, `demo_157`, `demo_23`, `demo_3`, and `demo_42` timed out without establishing the required stable lift.
- **Insufficient grasped progress:** `demo_145` retained a stable grasp and lift but improved nut-to-peg distance by less than the required 2 cm.
- **Lost recovery:** `demo_40` initially achieved lifted, stable-grasp states but later dropped the nut and timed out.

The last seven are genuine recovery/handback failures. The four successful cases should be separated in any future gate design rather than mislabeled as failed task executions. Changing the gate retrospectively would not produce a valid pass for the seven unsuccessful cases.

Controlling evidence: [full collection report](../../experiments/rich_supervision/research_v2/PAIRED_COLLECTION_FULL_REPORT.md), [audit receipt](../../experiments/rich_supervision/research_v2/paired_collection_full_results/summary.json), and [stopped V1 report](../../experiments/rich_supervision/research_v2/PAIRED_COLLECTION_FULL_V1_REPORT.md).

## What was not established

- No richer-supervision arm has demonstrated a reproducible improvement over frozen LeWAM.
- Teacher-assisted success is not learned-policy success.
- Handback is not proof of continued recovery or student competence.
- Offline readout, gradient or loss improvements are not task-success improvements.
- Development results are not fresh confirmation and must not be pooled with the original RSS confirmation.
- The paired preference surrogate remains experimentally untested in the proposed three-arm policy fit.
- The original full Tool Hang A/B/C/D program remains incomplete and deferred.
- No new checkpoint is promoted for deployment.

## Closeout and possible future work

No further rerun was needed for this closeout: the complete saved histories already identify the failed conditions, and repeating completed cases would not repair the seven genuine recovery failures. The current variant remains closed with its negative gate result.

A future paired experiment would need a newly frozen protocol that treats terminal native success separately from handback, addresses failed acquisition and sustained post-lift progress, and qualifies any revised controller on new cases before collection. It would still need independent data validation, matched ordinary controls, a native three-arm preflight and fresh confirmation after a useful development screen. These are proposals, not completed work.

All work in the final collection and documentation cycle was local, with zero paid compute and no research training updates.

## Spatial screen partial update — 2026-11-02

Both ordinary controls scored45/48; the spatial control gained one case and lost one. Pooled-rich training finished, while spatial-rich stopped at a saved5000/26600 updates after a supervisor timeout. Neither rich arm was evaluated. The efficacy screen remains unmeasured. See the [audited partial report](../../experiments/rich_supervision/research_v2/SPATIAL_RESIDUAL_PARTIAL_REPORT.md) and [continuation specification](../../experiments/rich_supervision/research_v2/next_steps/11_SPATIAL_INTERRUPTION_CONTINUATION.md). No continuation was launched.

## Spatial recovery completion

The separately authorized continuation completed. pooled ordinary 45/48, pooled rich 43/48, spatial ordinary 45/48, spatial rich 44/48. Original screen failed; tested readout closed. [Verified report](../../experiments/rich_supervision/research_v2/SPATIAL_RECOVERY_REPORT.md). The earlier interruption remains preserved.

## Correction-weight screen complete

ordinary 43/48, weight1 41/48, weight01 42/48. Original screen failed; coefficient/recipe closed. [Verified report](../../experiments/rich_supervision/research_v2/CORRECTIVE_WEIGHT_REPORT.md).

## Submission and teacher-information audit closeout

A separate six-page RSS candidate now includes the completed follow-up scores while preserving the original confirmed study. The extended paper retains all steps. The new saved-data audit finds16larger-difference exact-history groups across15episodes, with teacher memory and simulator state both changing. It motivates a crossed offline information diagnostic, not a causal explanation or policy improvement. [Audit](../../experiments/rich_supervision/research_v2/TEACHER_OBSERVABILITY_REPORT.md) · [Submission package](../submission_20261102/README.md).

## Completed offline teacher-information diagnostic

On9episode-held-out diagnostic episodes, action MSE: short2.1695, long0.5313, long+state0.6585, long+memory0.4710, both0.5904, previous-action persistence0.2896. Memory gives an11.3%point reduction versus the learned long baseline, but its interval crosses zero; no privileged block passes. Linear oracle diagnostic closed without a sweep. No policy training, simulator actions or paid jobs. [Report](../../experiments/rich_supervision/research_v2/TEACHER_GAP_REPORT.md).

## Fresh paired checkpoint confirmation

Frozen 148/200 (74.0%), selected pooled ordinary 142/200 (71.0%). Paired difference -3.0pp,95%CI [-10.0,+4.0], exact McNemar p=0.470879. The fixed checkpoint does not meet the predeclared improvement criterion. One candidate training seed, fresh native-factory draws, no rich-supervision or method-level claim. [Full result](../../experiments/rich_supervision/research_v2/FRESH_CHECKPOINT_CONFIRMATION_REPORT.md).

## Final saved-failure and correction-coverage audit

All 110 failed rollouts and 48 successful counterparts were reconstructed; 73 failures never reached a 4cm relative raise and 27 raised near the peg without finishing. Gain/loss stage mixes are similar. All 7,791 FIT correction starts were audited: every physical stage occurs in every one of the 68 source episodes. Fixed geometric coverage is 26.2% over failed trajectories; a post-hoc matched early-prefix control gives 54.6% for successes versus 44.1% for failures. These are descriptive associations, not action-quality or causal evidence. The fresh candidate was ordinary-only and did not use these corrections. No specific new intervention is selected for another fit in this paper; native-factory recovery-source qualification remains future work. [Report, charts and all48endpoint pairs](../../experiments/rich_supervision/research_v2/FRESH_FAILURE_COVERAGE_REPORT.md).
