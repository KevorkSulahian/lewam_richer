# Tool Hang generality: paired-source qualification

**Source gate FAILED.** This is correction-source evidence, not learned-policy improvement.

Eight prospective TRAIN-only native-factory initializations produced 16 frozen-policy prefixes and 32 paired source attempts.

| Outcome | Cases |
|---|---:|
| Reset source success | 0 |
| Progress source success | 0 |
| Joint success | 0 |
| Reset only | 0 |
| Progress only | 0 |
| Both failed | 16 |

Joint successes cover **0 distinct initializations**; the fixed minimum is four.

## Per-attempt outcomes

| Case | Takeover | Reset | Progress |
|---|---:|---:|---:|
| train_000, flow 70007 | 80 | failure | failure |
| train_000, flow 170007 | 120 | failure | failure |
| train_001, flow 70007 | 80 | failure | failure |
| train_001, flow 170007 | 120 | failure | failure |
| train_002, flow 70007 | 80 | failure | failure |
| train_002, flow 170007 | 120 | failure | failure |
| train_003, flow 70007 | 80 | failure | failure |
| train_003, flow 170007 | 120 | failure | failure |
| train_004, flow 70007 | 80 | failure | failure |
| train_004, flow 170007 | 120 | failure | failure |
| train_005, flow 70007 | 80 | failure | failure |
| train_005, flow 170007 | 120 | failure | failure |
| train_006, flow 70007 | 80 | failure | failure |
| train_006, flow 170007 | 120 | failure | failure |
| train_007, flow 70007 | 80 | failure | failure |
| train_007, flow 170007 | 120 | failure | failure |

## Verification and decision

All 32 source traces passed hash, alignment, action-bound, terminal-native-success, gripper-open, and object-separation verification without new policy actions.

None of the 16 takeover states had an assembled frame. Progress initialization therefore never diverged from reset: all 16 paired traces and videos are byte-identical. This is a failed shared source controller, not a measured reset-versus-progress effect.

The original demonstrations supplied reference motion only; all new initializations and prefixes remain TRAIN-collection data. No validation/test corrections, fitting, scored policy evaluation, or paid compute were used.

Dependent fitting remains stopped. Preserve every failure; do not select only successful sources or lower the gate. Use this result to decide whether a concrete teacher repair is justified before mechanism work.
