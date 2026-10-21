# Does learning successful recoveries help?

**Measured:** Recovery does not improve on frozen P at either noise seed. Keep frozen P as the reference pending independent replicas.

![Matched native task scores](figures/self_recovery_fit_scores.png)

| Policy | Action seed 70007 | Action seed 170007 |
|---|---:|---:|
| Frozen P | 21/30 | 23/30 |
| Ordinary fine-tune | 25/30 | 16/30 |
| Recovery fine-tune | 20/30 | 23/30 |

| Recovery versus frozen | Gained starts | Lost starts | Net |
|---|---:|---:|---:|
| 70007 | 4 | 5 | -1 |
| 170007 | 4 | 4 | +0 |

These are 180 rollouts on the same 30 familiar starts, not 180 independent examples.
Each comparison matches starting state, image, controller values, constructor seed,
budget and per-episode action-noise draws. No endpoint was picked after evaluation.
All results, including any worse seed, are retained. Both new fits start from the
same fully trained P checkpoint; neither is training from scratch.

## What changed

The prior scripted teachers failed their reliability gate. The frozen policy itself
then completed 7 disturbed continuations with successful matching controls across 5
TRAIN demonstrations. All 32 source attempts remain in the
[source report](SELF_RECOVERY_REPORT.md); its minimum-four gate stayed unchanged.
The resulting 1,894 post-disturbance actions are success-filtered self-imitation,
not stronger independent expert labels or actual learner-failure corrections.

Both fits take 1,280 updates, batch 64, seed 7, same AdamW LR 1e-5 and gradient clip 1.
The recovery arm substitutes 16 verified recovery samples for 16 ordinary samples;
the first 48 ordinary samples and first 16 preservation histories match exactly.
Both visual encoders stay frozen and use identical cached native features; native
non-encoder parameters, including the action generator, can adapt. Native flow
action loss plus same-noise velocity preservation coefficient 1 is used in both.
Original P normalization and exact model-config bytes are preserved. There are
five 256-update blocks, not five complete passes through every data sample.

![Learning and action drift](figures/self_recovery_fit_learning.png)

Validation action loss and action drift describe model behavior, not robot success.
The small recovery set is repeatedly sampled; this does not establish that data
quantity, full-policy fitting options or other reliable teachers have been exhausted.
One fit seed and two action-noise seeds cannot establish a robust general gain.

## Watch the inference

The [paired player](http://127.0.0.1:4185/) contains all 180 real native recordings.
Select any of 30 starts and six policy/noise combinations. The example below is
the first fixed validation start at the first noise seed, regardless of outcome.
The player shows the actual agent panel cropped from the native composite recording,
trimmed at each attempt's last executed step. Full originals and their hashes are retained.

![First fixed validation start](figures/self_recovery_fit_first_demo.gif)

## Evidence and limitations

Eight canonical tests passed without skips, including native temporal-sampler
equivalence at episode boundaries. Independent CPU examination verified both
checkpoint hashes, exact frozen encoder tensors, changed action-generator tensors,
all 2,560 finite gradient records, exact cached action targets and original action
normalization. All four disturbance actions are excluded from each accepted trace;
histories and future masks never cross continuation boundaries. Strict native
checkpoint reloads passed. Full evaluation traces, noise hashes and all 180 videos
were independently read back; paired starts and shared noise bytes match.

Original P saw the full demonstration pool during pretraining; earlier validation
diagnostics informed the targeted stage. This is familiar-data engineering, not
unseen-generalization evidence. The sealed 50-episode test and final four-arm study
remain untouched. Historical uncontrolled-evaluator variation stays separate.

The initial image-build/frame-transport errors and the fitting app's pre-submission
connection failure remain preserved. Automatic completion later stopped because the GIF helper expected a square agent video while native recordings contain three panels. The report now crops the actual agent panel and trims inactive tails; the original failure and all full recordings are retained. No failed scored rollout or fit was rerun.
The detached controller sequences bounded single-use jobs on the dedicated LeWAM
Volume. Checkpoints, cached latents, full traces and videos stay outside Git at
`/results/rich_supervision/modal/self-recovery-20261021-v1/self_recovery_fit/` and the checkpoint
locations in the [registry](evidence/modal/self-recovery-20261021-v1/self_recovery_fit/training/checkpoints.json).

See [independent verification](evidence/modal/self-recovery-20261021-v1/self_recovery_fit/comparison.json)
and the [precommitted fit contract](SELF_RECOVERY_FIT_RUN.md). The total retained
requested-function resource proxy is $4.101,
not an invoice; build/startup/storage/egress excluded. Final project-only shutdown
and persistent report readback are recorded separately. RLM resources are unchanged.
