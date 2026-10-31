# Projector-buffer diagnostic: recovery complete

**Restoring source projector statistics did not rescue any tested arm: observed success declined in all four. The history-rich arm reached 0/48. Keep the original checkpoints and frozen reference; do not deploy these restored variants.**

All 192 unique declared cases are now complete: 88 preserved outcomes plus 104 recovery outcomes. Original-rich case040 was explicitly retried once after an interruption with no saved outcome; its partial first attempt remains preserved. No completed case was rerun. No training or paid compute was used.

![Complete paired buffer-restoration results](projector_buffer_recovery_results/buffer_restoration.png)

| Arm | Prior /48 | Restored /48 | Restored minus prior | Paired 95% interval |
|---|---:|---:|---:|---:|
| Original / ordinary | 34 | 25 | -18.75 pp | [-37.50, -2.08] pp |
| Original / rich | 16 | 11 | -10.42 pp | [-27.08, +6.25] pp |
| History / ordinary | 35 | 23 | -25.00 pp | [-39.58, -10.42] pp |
| History / rich | 11 | 0 | -22.92 pp | [-37.50, -10.42] pp |

The unchanged frozen reference remains 43/48. The intervals resample 24 episodes, keeping both flow seeds together, using 10,000 draws and seed 20261029. They are descriptive, conditional on one adaptation seed, and unadjusted for multiple comparisons. Reused development cases and source-pretraining exposure preclude a fresh-confirmation claim.

## Richer-data comparisons after restoration

| Architecture | Restored rich minus restored ordinary | Paired 95% interval |
|---|---:|---:|
| Original | -29.17 pp | [-50.00, -8.33] pp |
| History | -47.92 pp | [-62.50, -33.33] pp |

## Execution and independent integrity checks

The systemd user supervisor passed a synthetic survival/heartbeat/exit-receipt test before launch. The real service recorded a clean exit with a matching invocation identity. The recovery contract authorized exactly 104 additional attempts, local only, with no further retry. All preserved file hashes stayed unchanged, including the interrupted attempt. User-service supervision is not a guarantee of survival through host shutdown or logout.

All four derived checkpoints were re-compared with their parent and source tensors: exactly the projector running mean and variance differ. All learned parameters, history adapters and other buffers remain unchanged. All five original evaluation-summary hashes match. All 192 completed traces passed shape, finite-value, command-bound and exact initial-state checks; all completed videos passed dimensions and frame-count checks. Success records were verified and aggregated, not independently rescored. Every video frame was not visually reviewed.

[Exact measurements, paired intervals, provenance map and artifact hashes](projector_buffer_recovery_results/summary.json) · [Recovery completion](projector_buffer_recovery_results/completion.json) · [Supervisor exit receipt](projector_buffer_recovery_results/recovery_exit.json) · [Recovery contract](PROJECTOR_BUFFER_RECOVERY_CONTRACT.json) · [Original interrupted report](PROJECTOR_BUFFER_RESULTS_REPORT.md).

Large artifacts remain in `artifacts/research_v2/projector_buffer_execution_v1/` and `artifacts/research_v2/projector_buffer_recovery_v1/`. Each combined outcome links to its exact source directory. The partial historical report is retained. Step 1 remains frozen.

This intervention tests inference-time sensitivity of already adapted models. It does not test freezing statistics during training, because learned weights co-adapted with their normalization. No policy is promoted from this diagnostic alone.

## Interpretation and next steps

The original-rich restoration interval includes zero; the other three descriptive intervals are below zero. All four point estimates are negative, but this is one adaptation seed on repeatedly reused development starts. We do not claim a universal effect across training seeds or tasks. The result shows that source statistics are not a useful inference substitution at these final weights; it does not establish whether normalization drift caused the original adaptation decline or whether freezing statistics throughout training would help.

After restoration, rich training remains below ordinary training by 29.17 percentage points in the original architecture and 47.92 points in the history architecture. No restored arm approaches the unchanged 43/48 source reference. Lower training loss, useful offline readouts and this buffer intervention have not established a task-success gain from the extra corrections.

The [next preparation plan](next_steps/07_CORRECTIVE_WEIGHT_CONTROL.md) isolates one corrective-loss weight (0.1), keeps normalization behavior unchanged, retains all existing controls, and adds an explicit source-retention guardrail. It is proposed, not launched. Bigger architectures and encoder changes remain separate questions; no further compute is authorized by this report.

Recovery took approximately 68.5 minutes across the three evaluation calls. The supervisor recorded a clean exit; a separate synthetic timeout test also confirmed bounded termination and an exit receipt. No runtime training/evaluation sources changed during reporting. The current scoped suite passed **275 tests with 17 skips**; native targeted prelaunch checks passed 6 tests. The [frozen-paper audit](projector_buffer_recovery_results/frozen_paper_audit.json) passed. Both chart panels were visually inspected against the saved measurements.
