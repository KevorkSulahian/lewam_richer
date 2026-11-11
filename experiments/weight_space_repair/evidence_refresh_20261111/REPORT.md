# Complete feedback and failure-evidence audit

2026-11-11. Steps 1 and 2 complete locally; steps 3 and 4 prepared as disabled protocols in [NEXT_PROTOCOLS.md](NEXT_PROTOCOLS.md). No new API calls, model predictions, simulator actions, training or paid compute. No repair claim.

## What changed

The new `wsp_session_v2.py` uses outcome-preserving feedback, selected explicitly through `calibration_live_v2.py` and `feedback_protocol=complete_outcomes_v1`. All requested cases, native successes, step counts, trace identities, candidate identity and paired repairs/regressions precede optional details. If required information exceeds the budget, execution fails instead of silently cutting off cases. The new launcher uses direct API only. Archived drivers remain unchanged; prior sessions are not retroactively corrected.

The integrated mocked-transport test verifies that all four outcomes actually enter the next model payload, including the fourth repair. It also checks current-patch validation and rejection of legacy/prepared conditions. This validates local plumbing, not live LLM behavior.

## What the saved trajectories show

We verified 68 source-file hashes and analyzed all 32 discovery trajectories from 16 shared physical initializations: original 10/16 successes, retrained rich 11/16. Both sources' case 011 lack a qualifying raised grasp-loss event; all trajectories remain in the inventory. This is exposed, outcome-conditioned discovery data, not independent confirmation or a controlled estimate of fine-tuning benefit.

![All eligible cases at two different anchors](speed_comparison.png)

| Source | Before first loss: failure / success | Common transport stage: failure / success |
|---|---:|---:|
| Original | 11.48 / 2.73 cm/s | 16.94 / 15.63 cm/s |
| Retrained rich | 14.79 / 2.29 cm/s | 19.05 / 15.86 cm/s |

Values are medians of each trajectory's mean hand XY speed over the preceding ten actions. Eligible counts are original 5 failed/10 successful and rich 4 failed/11 successful.

The striking first-loss speed contrast is confounded by task stage: successes typically lose grasp close to the peg, whereas several failures lose it while transporting. Comparing a common transport-stage anchor substantially reduces the contrast and shows overlapping distributions. It does not establish that speed causes failure. Relative hand–object speed is also inconsistent: at that anchor failure/success medians are 2.43/1.90 cm/s for original and 1.44/2.30 for rich. Hand–object distance change does not provide a consistent pre-loss separation either.

Strong opening is not a universal explanation. Earlier cases 002 lost grasp well before opening, but some other failed trajectories contain opening commands before loss. Near-peg failures, transport losses and failures to achieve a raised grasp should not be collapsed into one mechanism. The previous 16-episode causal screen found zero repairs; this audit does not overturn it.

## Measurement and limitations

Geometry stores nut-minus-peg and hand-minus-nut positions in world meters. Hand and object velocities come from finite differences at 20 Hz, not action-command magnitudes. Stage row t follows action t; pre-event windows end at t−1 and exclude the loss action. The first-loss definition requires three preceding grasp-proxy samples and an earlier rise of 4 cm. Lift sensitivity at 2/6 cm is retained.

The common transport anchor requires three prior grasp samples, current rise at least 4 cm, nut–peg XY at least 6 cm and not on peg. It was chosen after seeing the phase confound, so it is exploratory. The 2/4/6 cm lift × 3/6/9 cm peg sensitivity is in `phase_results.json`; higher lift excludes more failed cases. These are our analysis definitions, not reference-paper gates. A grasp proxy is not contact force or aperture; those quantities are unavailable here. No causal or mechanistic interpretation follows from these correlations alone.

## Next decisions

The concrete next experiment is a bounded transport-command intervention with unchanged, attenuation, converse and axis-control arms, plus successful controls. It is prepared, not run, and its evidence is currently weak enough that a null result would be unsurprising. Full native replay equality is required before interpreting an effect.

Compilation remains conditional on a useful causal result and new FIT-only targets. The preparation explains how raw command corrections differ from flow-velocity targets, how to preserve untouched behavior, and how to freeze independent evaluation. Neither the existing diagnostic bias edits nor this saved-data audit supplies eligible FIT targets.

## Evidence and reproducibility

- `results.json`: per-case first-loss metrics, exclusions, sensitivity and input hashes.
- `phase_results.json`: per-case transport anchors, metrics and sensitivity.
- `readback.json`: original analysis code/result hashes and external raw-output path.
- `analyze.py` and `phase_audit.py`: immutable one-shot analyses; do not overwrite existing run directories.
- `plot.py`: repeatable rendering from saved JSON; figure inspected visually.
- Native scoped test suite: see `validation.json` for the recorded result.

Original checkpoint SHA starts `9a4b1e29`; retrained rich starts `8c489405`. This rich model is not the deleted historical Paper 1 D checkpoint. Bulky raw evidence remains under `artifacts/research_v2/grasp_loss_evidence_20261111_v1/` outside Git.
