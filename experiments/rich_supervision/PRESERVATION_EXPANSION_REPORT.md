# Stronger preservation and broader recovery data

**Measured:** Expanded-data location supervision does not show a positive paired gain in every declared training/noise combination. It does not consistently exceed frozen P in every combination.

The [completed regression audit](PRESERVATION_AUDIT_REPORT.md) found six insertion,
four hanging and one assembly-loss regression among11 lost successes. That selected
TRAIN insertion starts for the fixed new source plan. All results below use original
P initialization and fixed pass10 endpoints; no checkpoint was chosen after scoring.

## Stronger preservation on the same data

![Preservation strength](figures/preservation_strength.png)

| Recipe (fit seed7) | Noise70007 | Noise170007 |
|---|---:|---:|
| Frozen P · reused | 21/30 | 23/30 |
| Previous weight1 · recovery only · train7 | 18/30 | 19/30 |
| Previous weight1 · recovery + location · train7 | 19/30 | 22/30 |
| Same data · weight5 · recovery only · train7 | 20/30 | 23/30 |
| Same data · weight5 · recovery + location · train7 | 21/30 | 23/30 |

Only the teacher-preservation loss weight changes from1 to5 in this comparison.
Data/order/head, learning rates, trainable layers, normalization and ten full passes
match. The old-data results have one training seed; they are not three replicas.

## Broader verified data and independent training seeds

55 qualifying traces across 36 distinct TRAIN demonstrations, supplying 15539 post-pulse actions. Minimum20 gate passed; no threshold relaxation or replacement attempts. The160 new attempts span40 new eligible TRAIN demos with controls,
fixed disturbances and two source noise seeds. Original seven traces are reused.
The teacher is frozen P: this remains success-filtered self-imitation, not an
independent stronger expert or correction actions from validation failures.

![Three training seeds](figures/preservation_replicas.png)

| Training seed | Arm | Noise70007 | Noise170007 |
|---|---|---:|---:|
| 0 | recovery | 20/30 | 20/30 |
| 0 | combined | 15/30 | 20/30 |
| 1 | recovery | 22/30 | 21/30 |
| 1 | combined | 18/30 | 20/30 |
| 7 | recovery | 17/30 | 24/30 |
| 7 | combined | 24/30 | 19/30 |

The six expanded endpoints were declared in advance, regardless of preservation
scores. Within each training seed the two arms share data order and initialization;
only the combined arm sends capped location gradients into the policy. Comparing
expanded versus old data is directly matched at training seed7. Variation across
seeds0,1,7 measures training sensitivity; the old-data comparison does not have
three-seed coverage. One noise seed is not one independent training run.

![Learning diagnostics](figures/preservation_learning.png)

| New endpoint | Eligible action-start rows | Full passes | Updates | Presentations |
|---|---:|---:|---:|---:|
| expanded_combined_s0 | 72268 | 10 | 11300 | 722680 |
| expanded_combined_s1 | 72268 | 10 | 11300 | 722680 |
| expanded_combined_s7 | 72268 | 10 | 11300 | 722680 |
| expanded_recovery_s0 | 72268 | 10 | 11300 | 722680 |
| expanded_recovery_s1 | 72268 | 10 | 11300 | 722680 |
| expanded_recovery_s7 | 72268 | 10 | 11300 | 722680 |
| preserve_combined_s7 | 58623 | 10 | 9160 | 586230 |
| preserve_recovery_s7 | 58623 | 10 | 9160 | 586230 |

Every eligible ordinary and accepted recovery action-start row is seen exactly
once per pass, ten times total; all120 ordinary TRAIN demos remain represented.
The final short batch is retained. Four pulse actions are excluded and recovery
histories restart afterward. Full optimizer/head/RNG/exposure state is saved each
pass, with source/checkpoint hashes and independent CPU readback. The shared head
warms for five full TRAIN passes; validation is diagnostic only. Native early
encoder prefixes are cached; trainable layers recompute every update. Additional
location gradients are nonzero and capped at10% for encoder and projector before
clipping. No inference coordinates or new task-stage input is supplied.

## Watch every inference and source attempt

[Native inference player](http://127.0.0.1:4187/) contains 480 new and180
reused recordings on the SAME30 familiar validation starts. Reused frozen/weight1
references are labelled reused;660 recordings at full completion are not660
independent demonstrations. Actual agent panels are cropped from native composites
and trimmed to execution masks; originals and derivation hashes remain preserved.

[All160 new TRAIN source attempts](http://127.0.0.1:4187/sources/) include every
control, failed disturbance and successful continuation. Original32 source attempts
remain in the [earlier source player](http://127.0.0.1:4184/).

![First fixed validation start](figures/preservation_first_demo.gif)

## Evidence and practical limits

Matched native comparisons verify all initial fields, controller settings, budgets,
constructor seeds and common episode-noise bytes. All numeric traces and recordings
are independently read back; checkpoint/config identities, frozen buffers, all
per-pass checkpoint hashes, action targets/windows, gradient streams and exact
exposure counts pass CPU checks. Recovery geometry is checked against fixed start/
middle/end recorded images; ordinary geometry remains a simulator-version proxy.
The first offline audit's trace-I/O interruption and pre-submission CLI error remain
preserved; four completed cases were reused, fifteen continued, no scored retry.

Original P saw the pool during pretraining; previous validation diagnostics informed
this engineering recipe. No unseen-generalization or robust statistical-superiority
claim follows from these familiar starts and three training seeds. Every unfavorable
seed is retained. No automatic checkpoint promotion, sealed TEST labels/evaluation
or final four-arm study. Requested-function resource proxy **$18.641**,
not an invoice; build/startup/storage/egress excluded. RLM resources/ledgers untouched.

[Fixed contract](PRESERVATION_EXPANSION_RUN.md),
[paired numeric outcomes](evidence/modal/preserve-expand-20261021-v1/comparison.json),
[source gate](evidence/modal/preserve-expand-20261021-v1/source_verification.json).
Bulky datasets, cache, checkpoints, gradients, noise and full videos stay outside
Git on dedicated Volume `lewam-rich-supervision-storage` under
`/results/rich_supervision/modal/preserve-expand-20261021-v1/`, native checkpoint policies in its
`checkpoints.json`, and final archive `/artifacts/preservation/preserve-expand-20261021-v1/`.
