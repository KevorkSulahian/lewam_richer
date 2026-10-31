# Full source encoder lock results

Two fixed-endpoint local fits and 96 development rollouts completed. No paid jobs. Encoder weights and buffers exactly match the source at both endpoints.

| Arm | Successes / 48 |
|---|---:|
| frozen | 43 |
| historical ordinary | 34 |
| historical rich | 16 |
| locked ordinary | 43 |
| locked rich | 41 |

## Paired development comparisons

| Comparison | Difference | Episode-grouped 95% interval |
|---|---:|---:|
| locked rich minus locked ordinary | -4.17 pp | [-14.58, +6.25] pp |
| locked ordinary minus frozen | +0.00 pp | [-8.33, +8.33] pp |
| locked rich minus frozen | -4.17 pp | [-16.67, +10.42] pp |
| locked ordinary minus historical ordinary | +18.75 pp | [+0.00, +39.58] pp |
| locked rich minus historical rich | +52.08 pp | [+39.58, +64.58] pp |

Declared development screen: **not passed**. Requires at least 41/48 rich successes and at least three more rich successes than locked ordinary.

These are reused development starts, not independent confirmation. Both noise seeds stay together in the 24-episode bootstrap (10,000 replicates, seed 20261029). No new source checkpoint, alternative endpoint or favorable-seed selection.

Each fit used 26,600 updates and 106,400 ordinary examples; rich added 77,910 corrective examples. Three disposable optimizer updates were used earlier for engineering preflight and were not research initialization. Full encoder freezing also fixes encoder forward mode; the experiment does not isolate a single encoder submodule.

Next: fresh locked confirmation specification only if the screen passed. Otherwise close this variant; no automatic encoder-subset, coefficient or endpoint sweep. Retain spatial representations and teacher-aware collection as separate hypotheses.

[Metrics and hashes](source_encoder_lock_results/summary.json) · [Contract](SOURCE_ENCODER_LOCK_CONTRACT.json). Full outputs: workspace artifacts/research_v2/source_encoder_lock_execution_v1. Step 1 paper unchanged.
