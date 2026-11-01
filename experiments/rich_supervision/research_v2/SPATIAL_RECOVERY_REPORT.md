# Spatial residual readout screen

Execution status: **complete**. Zero paid jobs. No automatic expansion or confirmation.

| Arm | Successes /48 |
|---|---:|
| pooled ordinary | 45 |
| spatial ordinary | 45 |
| pooled rich | 43 |
| spatial rich | 44 |

Frozen source reference:43/48 from the same saved development panel; not rerun. All newly scored checkpoints preserve the complete source encoder.

Declared added-benefit screen: **not passed**.

| Paired comparison | Difference | Descriptive95% episode interval |
|---|---:|---:|
| spatial minus pooled ordinary | +0.00pp | [-6.25,+6.25]pp |
| pooled rich minus ordinary | -4.17pp | [-12.50,+4.17]pp |
| spatial rich minus ordinary | -2.08pp | [-10.42,+6.25]pp |
| spatial minus pooled rich | +2.08pp | [-4.17,+10.42]pp |
| supervision interaction | +2.08pp | [-6.25,+10.42]pp |

Intervals use10,000 paired episode bootstrap replicates, seed20261029. Both noise seeds stay with their episode. These exploratory intervals are conditional and unadjusted for repeated development use or multiple comparisons.

If the ordinary gate stopped execution, no rich comparison was measured and no conclusion about richer-data benefit follows. If the full screen failed, close this readout variant without a sweep. A passing screen justifies a separate prospectively locked confirmation design, not an improvement claim.

[Contract](SPATIAL_RESIDUAL_CONTRACT.json) · [Evidence](spatial_recovery_results/summary.json) · [Design](next_steps/10_SPATIAL_RESIDUAL_SCREEN.md). Ordinary outputs and three original fits remain in spatial_residual_execution_v1; resumed spatial-rich and rich evaluations are in spatial_recovery_execution_v2. The original timeout and partial checkpoint are preserved. Recovery V1 then stopped before fit output because optional GPU telemetry was missing from the systemd PATH; the explicitly authorized V2 attempt repaired only telemetry lookup/failure handling. One explicitly authorized resume starts from saved update5000; up to99 unsaved updates may have been replayed. No scored cases were repeated.
