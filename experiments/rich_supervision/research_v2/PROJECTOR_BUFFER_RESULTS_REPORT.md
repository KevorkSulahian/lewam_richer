# Projector-buffer diagnostic: interrupted, one arm complete

**The four-arm diagnostic did not finish.** The original ordinary arm completed at **25/48**, compared with **34/48** before restoration. Its paired difference is **-18.75 percentage points**, with a descriptive episode-grouped 95% interval **[-37.50, -2.08]**. This completed arm provides no evidence that restoring source normalization statistics rescues performance.

![Completed-arm result; partial arms excluded](projector_buffer_results/buffer_restoration.png)

| Arm | Saved completed cases | Status |
|---|---:|---|
| Original / ordinary | 48/48 | complete |
| Original / rich | 40/48 | interrupted |
| History / ordinary | 0/48 | not_started |
| History / rich | 0/48 | not_started |

The original-rich arm has an interrupted case directory; its saved prefix is not a full-arm result. Missing cases are not counted as failures, and no partial-prefix success rate is used to compare against the original 48-case score. No restored rich-minus-ordinary or history contrast can be concluded from this incomplete run.

## What happened

On continuation, the saved controller status still said running, but its PID and evaluator PID were absent and no replacement owned process was found. There was no completion or failure receipt for the overall run. The termination cause is unknown; routine library warnings are not proof of the cause. The original stale receipt and all partial artifacts are preserved. The new reconciliation receipt records the observed state without rewriting execution history.

The frozen contract has no retries and stops dependent evaluations after an incomplete arm. Accordingly no interrupted case or remaining arm was launched during reconciliation. Four derived checkpoints and their passed native preflights remain available. This is a closed incomplete attempt, not a completed diagnostic and not an active job.

## Interpretation and next steps

The completed arm became less successful after restoring source running statistics while holding learned weights fixed. That weakens a simple inference-time buffer-restoration fix for this arm. It does not establish what freezing statistics during training would do, and cannot settle the richer-data or history conditions. We retain the frozen reference and do not promote a model.

See the [explicit 104-case recovery proposal](next_steps/06_BUFFER_DIAGNOSTIC_RECOVERY.md). Before any further simulator work, establish a persistent execution supervisor and an explicit recovery contract. Such a contract must preserve the 48 completed ordinary cases and 40 completed rich cases, identify the interrupted case separately, and explicitly authorize any retry. Do not silently reuse the exhausted no-retry contract. No larger-model training is justified by this partial diagnostic. The existing retention/loss-balance and representation questions remain open.

## Validation and provenance

All four derived checkpoints were rechecked against parent and source tensors: exactly the declared running mean and variance differ. All five original evaluation-summary hashes remain unchanged. All 88 saved complete cases passed trace shape, finite-value, action-bound and exact initial-state checks; completed videos passed dimension and frame-count checks. The interrupted video is preserved as incomplete and not treated as valid evidence. These checks do not independently rescore success or visually inspect every frame.

The completed-arm interval uses 10,000 paired bootstrap draws with seed 20261029, resampling 24 starting situations and keeping their two flow seeds together. It is descriptive, conditional on one adaptation seed and unadjusted for multiple comparisons. The development starts were reused and exposed during source pretraining; this is not fresh confirmation.

[Measurements, complete outcome rows and hashes](projector_buffer_results/summary.json) · [Reconciliation receipt](projector_buffer_results/reconciliation.json) · [Native preflight receipts](projector_buffer_results/preflight.json) · [Fixed contract](PROJECTOR_BUFFER_CONTRACT.json).

Large checkpoints, videos and traces remain outside Git at `artifacts/research_v2/projector_buffer_execution_v1/`. No training, retry, new simulator action or paid job occurred during reconciliation. The original run used local evaluation only. Step 1 remains frozen.

The [frozen-paper audit](projector_buffer_results/frozen_paper_audit.json) passed. Native controller checks previously passed 3 tests; the current scoped lightweight suite passed 272 tests with 17 documented skips. No runtime training/evaluation source was changed during this reconciliation.
