**Completed 2026-11-02.** [Results and visual report](../TEACHER_GAP_REPORT.md). No privileged block passed; close this diagnostic without a sweep. The design below is retained as the prospective specification.

# Next experiment specification: separate teacher memory from physical state

Status: designed from the completed saved-data audit; **not executed**. No new policy training or collection is authorized by this specification. Existing failed collection gate remains failed. The paper can proceed independently of this diagnostic.

## Why this test

Sixteen exact two-frame-history groups have appreciable teacher-target differences, but every group changes both teacher memory and simulator state. A memory-only explanation is therefore unsupported. Test their incremental information separately before choosing a larger visual encoder, recurrent policy or new collection method.

## Data and split

Use all5208executed teacher pairs from45FIT episodes in the existing failed collection, only for diagnostic readouts. Include failed recovery episodes; never filter on success. Reuse the original checkpoint normalization and verify every raw input hash. This is not the113-trace policy-training corpus and must not be merged into it.

The linked [episode split](../teacher_observability_results/next_diagnostic_split.json) freezes27readout-fit/9development/9evaluation episodes, assigned by sorting SHA-256 of `teacher-gap-v1:<episode>`. All belong to original FIT, not the original sealed audit/confirmation. These records have already been explored; the new split is an episode-held-out diagnostic, **not fresh confirmation**. Report physical/phase coverage and stop or qualify unsupported categories; do not reassign after scoring.

## Matched comparisons

Use fixed source keypoint features for the two current image-history frames; keep the encoder immutable. Include an observable-history baseline that adds eight past image frames and eight actually executed past commands (padding and validity masks explicit, no current/future commands). This tests whether accessible context already supplies the missing information.

On the stronger observable baseline selected on development only, compare a2×2design:

1. Observable features only.
2. Same features plus privileged physical state at the current observation.
3. Same features plus teacher memory **before** the current action.
4. Same features plus both privileged blocks.

Physical state must exclude future/post-state, success-after-action and teacher action. Memory uses documented phase/timer/reference-index/grasp-streak/retry/target fields with explicit missing masks. Stored targets and phase may encode the teacher's desired command; any benefit is an information upper bound, not deployable performance. Keep input block slots and readout architecture fixed, masking excluded blocks to zero. Fit normalizers on the diagnostic-fit episodes only. Do not infer that equal parameter count makes effective capacity identical.

Use ridge readouts with a small fixed regularization grid{0.01,1,100}, selected once per arm using episode-mean development action MSE. This is a bounded diagnostic, not a broad model sweep. Predict the currently executed teacher action in the original standardized units. Report all selected and nonselected development results. Do not use student proposals as negative labels.

## Evaluation and decision

Primary metric: per-episode mean seven-dimensional standardized action MSE, then equal mean across evaluation episodes. Also report dimension-wise errors, temporal-persistence baseline, phase/grasp/lift strata, and sample counts. Compute paired episode bootstrap intervals, preserving all within-episode correlation; nine evaluation episodes imply wide uncertainty. Do not pool action rows as independent trials.

A useful information signal requires at least10% lower episode-mean MSE than the strongest learner-observable baseline and a paired95% interval for the absolute reduction above zero. This is a descriptive prospectively fixed screen on reused data, not a policy-success claim. The crucial contrasts are memory beyond observable+physical, and physical beyond observable+memory. Show both regardless of outcome.

- Observable longer history closes the gap: prioritize a tightly matched causal-history architecture only after a separate policy contract; earlier action-history failure remains relevant.
- Memory adds information beyond physical state: investigate whether a deployable teacher-phase estimate/history representation can recover it. Never feed privileged teacher memory at test time and call the policy image-only.
- Physical state adds information beyond memory: investigate visual precision/view coverage or privileged-state distillation; larger capacity alone is not established as the remedy.
- Neither adds a reliable signal: stop this explanation and reassess target quality/readout limitations before further policy spending.

Do not promote a successful diagnostic into permission to train on the failed paired corpus. Any policy test needs an independently qualified correction source and a separate matched design. No fresh-confirmation run follows automatically.

## Proposed execution bound

Preparation only here. A future concrete contract should cap local frozen-feature extraction at30minutes and readout fitting/scoring at20minutes, paid spend$0, no simulator actions, no policy optimizer updates, no retries. Hash-bind feature code, schema, split, candidates and decision rule before extraction. Stop on missing fields, invalid joins, leakage or insufficient source provenance. Save every failure and all readout predictions; commit/push report and paper addendum after a completed diagnostic.
