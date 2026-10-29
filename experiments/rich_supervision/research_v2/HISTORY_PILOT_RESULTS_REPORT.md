# Matched action-history pilot results

**The tested action-history adapter did not rescue richer-supervision training. Both richer-data arms failed the +5 percentage-point development screen and performed worse than their matched ordinary-data controls.** No trained arm is promoted.

All four fixed ten-pass fits and all 240 declared development rollouts completed. No paid jobs ran. This is exploratory development evidence, not fresh confirmation.

![Matched task success and paired richer-supervision differences](history_pilot_results/task_success.png)

| Arm | Successes / 48 | Rate |
|---|---:|---:|
| Frozen reference | 43 | 89.6% |
| Original / ordinary | 34 | 70.8% |
| Original / rich | 16 | 33.3% |
| History / ordinary | 35 | 72.9% |
| History / rich | 11 | 22.9% |

## Matched richer-data effects

| Architecture | Rich minus ordinary | Descriptive paired 95% interval |
|---|---:|---:|
| Original | -37.5 pp | [-54.2, -20.8] pp |
| History | -50.0 pp | [-64.6, -33.3] pp |

The resampling unit is the episode: both flow seeds stay together. These are 24 starting situations, not 240 independent starts. Intervals are conditional on the single source checkpoint and adaptation seed and are not multiplicity-adjusted.

The five-percentage-point gate is a development screen only. A positive screen requires independent adaptation seeds and fresh locked confirmation before a reproducible improvement claim. Both the matched ordinary control and unchanged frozen reference remain necessary comparisons.

## Execution and provenance

Each arm completed 26,600 updates and saw 106,400 ordinary examples. Rich arms additionally saw 77,910 corrective examples from all 113 fit correction traces. No development/audit corrections entered fitting. Only fixed pass-10 checkpoints were scored.

[Exact metrics and source hashes](history_pilot_results/summary.json) · [Fixed contract](HISTORY_PILOT_CONTRACT.json). Full checkpoints, videos and traces remain outside Git under `artifacts/research_v2/history_pilot_execution_v1/`. The original negative paper stays frozen.

## Interpretation and saved-training diagnostics

Adding action history changed ordinary-data success from 34/48 to 35/48, which does not establish an architecture benefit. For rich training it changed 16/48 to 11/48. The difference between the two rich-minus-ordinary effects is -12.5 percentage points (paired 95% interval [-31.25, +6.25]); this does not establish that history itself causes harm. These findings concern this adapter and recipe, not every possible encoder, embedding or larger architecture.

Even ordinary continuation scored below the frozen reference. Before increasing model size, investigate why adaptation loses task success. Recorded ordinary training objectives decreased from pass 1 to pass 10 in every arm; corrective objectives decreased from 1.217 to 0.652 (original) and 1.207 to 0.583 (history). Lower training objectives therefore did not establish better task performance. These are sampled training objectives, not held-out loss evaluations.

Every update exceeded the configured pre-clipping gradient norm of 1. Median pre-clipping norms were 5.46/9.22 for original ordinary/rich and 5.32/8.91 for history ordinary/rich. Both history adapters acquired nonzero weights. These observations motivate examining adaptation and loss balance; they do not prove a causal explanation.

## Independent integrity verification

The [saved-artifact audit](history_pilot_results/independent_validation.json) passed: contract-bound source hashes, all four final checkpoint hashes and finite model/optimizer tensors, all 106,400 update-ledger entries, exact per-pass example counts, and identical first ordinary objective across all four arms. All 240 initial states exactly matched their source demonstrations; trace dimensions, finite values and action bounds passed. All 240 videos had the expected dimensions and frame counts (61,665 frames total). Recorded outcomes independently aggregate to the table above.

This verifies saved evidence, not an independent simulator replay or visual rescoring of success. Video metadata was checked for every case; every frame was not manually inspected. The scoped lightweight suite passed **270 tests with 16 skips**; these tests do not establish simulator correctness by themselves. The [frozen-paper audit](history_pilot_results/frozen_paper_audit.json) passed. No simulator actions, policy updates, new scored rollouts or paid jobs were used for this verification.

Small receipts and all five evaluation summaries are archived beside the chart, including the [execution completion receipt](history_pilot_results/completion.json) and [authorization](history_pilot_results/authorization.json). Large checkpoints, traces and videos remain in the workspace artifact directory documented above.

## Next steps

Follow the [saved-artifact diagnosis plan](next_steps/04_POST_PILOT_DIAGNOSIS.md). First characterize adaptation drift and failure patterns using the existing checkpoints, ledgers and trajectories. Then specify one controlled retention/loss-balance comparison if warranted. Encoder, embedding and capacity experiments remain open questions and must be isolated as separate factors. No new training or rollout is queued by this report; paid compute remains on hold. Preserve the original paper and keep the audit partition closed.
