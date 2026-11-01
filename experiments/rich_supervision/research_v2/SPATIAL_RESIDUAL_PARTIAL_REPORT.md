# Spatial residual screen: audited partial results

Status: stopped incomplete; neither a passed nor a failed efficacy screen. Both owned services have exited. No paid jobs, new fitting, inference or simulator actions were performed during this audit.

| Arm | Verified updates / 26,600 | Successes / 48 |
|---|---:|---:|
| Pooled ordinary | 26,600 | 45 (93.75%) |
| Spatial ordinary | 26,600 | 45 (93.75%) |
| Pooled rich | 26,600 | Not evaluated |
| Spatial rich | 5,000 saved | Not evaluated |

Both ordinary controls exceed the fixed 41/48 retention gate. Spatial minus pooled ordinary is 0 percentage points, with descriptive episode-grouped 95% bootstrap interval [-6.25,+6.25] points (10,000 replicates, seed 20261029). Spatial gains one case and loses one; identical totals do not mean identical outcomes. This is one adaptation seed, 24 reused development episodes with two flow seeds each, and shared source-pretraining exposure. It does not establish equivalence or spatial benefit.

## Interruption diagnosis

The supervisor raised `TimeoutError: Call scope exhausted; no retry` during spatial-rich fitting, then terminated its owned process group. Its nonzero exit is independently recorded; the finishing service correctly refused to label the experiment complete. The child log is empty and there is no fit-completion receipt.

The supervisor uses `time.time()` with a two-hour allowance plus 600 seconds grace. Its last timestamp is 10,891 seconds after this fit started, exceeding even that 7,800-second bound. The saved checkpoint was last written approximately 321 seconds after launch. This establishes a wall-clock enforcement overrun and a long gap in saved progress; it does not identify whether suspension, scheduler blocking, clock adjustment, GPU blocking or another event caused it. Available system journal queries provided no corroborating entries. Do not report a demonstrated CUDA failure, OOM or model-learning failure.

The checkpoint loads successfully at cursor 5,000, with 20,000 ordinary and 14,647 corrective examples, 5,000 finite metric records, finite model/optimizer tensors, 101 optimizer-state entries and an unchanged original source encoder. Remaining committed work is 21,600 updates, 86,400 ordinary examples and 63,263 corrective examples. Up to 99 unsaved updates may need deterministic replay; their actual number is unknown. Optimizer state exists, but native resume equivalence for this spatial wrapper still needs an engineering check before execution.

## Independent evidence checks

The audit verified original contract-bound sources, all four checkpoint identities and coverage ledgers, source encoder equality, three completed endpoint hashes, and all 96 ordinary case intents/outcomes/action traces/video presence. It retained a SHA-256 manifest of checked artifacts. It did not visually judge every video or re-execute a policy. Neither rich evaluation directory exists.

Reproduce the audit logic in [audit_spatial_partial.py](../../../scripts/rich/audit_spatial_partial.py) (single-use output directory; preserve the existing report). [Machine-readable evidence](spatial_residual_partial_results/summary.json) and [case outcomes](spatial_residual_partial_results/outcomes.json).

## Decision

The corrective-data question remains unmeasured. Preserve the two completed evaluations and three completed fits. Prepare only a versioned continuation from the saved spatial-rich checkpoint, then the two never-started rich evaluations; do not restart from initialization. The original no-retry contract remains unchanged.

[Bounded continuation specification](next_steps/11_SPATIAL_INTERRUPTION_CONTINUATION.md). No confirmation is justified yet. Preserve the existing screen: spatial-rich must reach 48/48 given its ordinary control at 45/48, and exceed pooled-rich by at least three successes. Do not lower this threshold after observing controls.
