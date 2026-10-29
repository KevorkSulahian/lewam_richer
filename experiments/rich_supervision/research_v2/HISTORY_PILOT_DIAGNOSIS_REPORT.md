# Why did adaptation lose task success? Saved-artifact diagnosis

30 October 2026. **Adaptation changed both learned weights and visual-projector normalization statistics. Rich training changed both more than ordinary training. This identifies testable mechanisms, not a proven cause.** No new training, inference, simulator action, success scoring or paid job was used.

The completed pilot remains negative. See the [original result](HISTORY_PILOT_RESULTS_REPORT.md). This analysis reads the same source checkpoint, four final checkpoints, training ledgers and 240 saved trajectories. It does not select an intermediate checkpoint or reopen the audit partition.

## 1. Training improved its objective while task success declined

![Training objectives and parameter drift](history_pilot_diagnosis/training_and_drift.png)

Ordinary training objectives fell between pass 1 and pass 10 in every arm, with a small increase in the final pass. Corrective objectives also fell: 1.217 to 0.652 without history and 1.207 to 0.583 with history. These are averages of sampled training objectives during optimization, not fixed held-out measurements. No intermediate rollout scores exist here, so we cannot say when success deteriorated or whether earlier stopping would help.

Every recorded update was gradient-clipped at norm 1. Median pre-clipping norms were 5.46/9.22 for original ordinary/rich and 5.32/8.91 for history ordinary/rich. Clipping limits total update-gradient magnitude, but does not guarantee balanced contributions from ordinary and corrective batches. The logs do not contain separate per-component gradients for these updates.

In plain language: getting better at the training exercise did not make the robot better at finishing the task.

## 2. Normalization changed substantially

The visual trunk uses GroupNorm in this configuration; the projector contains BatchNorm with saved running mean and variance. Thus a blanket explanation involving trunk BatchNorm would be wrong. The relevant running statistics are `encoder.projector.net.1.*`.

| Arm | Projector mean drift | Projector variance drift | Transformer weight drift | Visual trunk weight drift |
|---|---:|---:|---:|---:|
| Original ordinary | 21.8% | 27.3% | 6.47% | 3.62% |
| Original rich | 27.2% | 57.7% | 8.25% | 4.73% |
| History ordinary | 23.8% | 29.8% | 6.48% | 3.68% |
| History rich | 27.8% | 72.6% | 8.48% | 4.73% |

Each percentage is `L2(final − source) / L2(source)` for that tensor or concatenated parameter group. It is not the percentage of neurons changed, and parameter-group ratios are not comparable measures of functional importance. Buffers are excluded from learned-weight groups. History-adapter parameters have no nonzero source counterpart and are excluded from these source-relative ratios.

The projector batch counter increased by 26,600 in ordinary arms and 46,080 in rich arms, exactly matching 26,600 ordinary plus 19,480 corrective forward batches. The rich condition therefore changes normalization exposure as well as training examples and gradients. This is an observed mechanism of the implemented recipe, not evidence of an implementation failure. Source and final variance values remain finite and positive.

A useful next intervention is to restore only the projector running mean and variance from the source in copies of the final models, holding learned weights fixed. That would test sensitivity to these buffers. It would not show that freezing them throughout training gives the same result, because the learned weights have co-adapted.

## 3. Which previously successful cases were lost?

![Successes by matched starting situation](history_pilot_diagnosis/paired_outcomes.png)

Each cell contains the number of successes out of the two recorded flow seeds. All 24 starts are shown in contract order; none were selected for a favorable story.

| Adapted arm | Frozen successes retained | Frozen successes lost | Frozen failures gained | Both failed |
|---|---:|---:|---:|---:|
| Original ordinary | 30 | 13 | 4 | 1 |
| Original rich | 14 | 29 | 2 | 3 |
| History ordinary | 30 | 13 | 5 | 0 |
| History rich | 11 | 32 | 0 | 5 |

These are paired rollout counts out of 48, not 48 independent starting situations. Both ordinary models lost 13 frozen successes but recovered four or five frozen failures: adaptation is not simply a uniform weakening. Rich history lost 32 of the 43 frozen successes and recovered none of the five frozen failures. The matrix shows failures across many starts, rather than a single exceptional episode. Success labels are unchanged.

Recorded action summaries provide additional descriptive clues:

| Arm | Median steps among successes | Mean XYZ command change per step | XYZ command saturation |
|---|---:|---:|---:|
| Frozen | 127 | 0.100 | 2.06% |
| Original ordinary | 137 | 0.127 | 1.65% |
| Original rich | 158.5 | 0.156 | 2.12% |
| History ordinary | 134 | 0.111 | 2.11% |
| History rich | 175 | 0.117 | 2.73% |

Command change is mean absolute adjacent-step difference across the first three executed command dimensions, first averaged within each rollout and then equally across 48 rollouts. Saturation is the fraction of those command coordinates with absolute value at least 0.999, with the same averaging. These are controller command units, not physical distances. Gripper commands are excluded. Saturation does not tell us whether the pre-clipped command exceeded the bound. Variable trajectory lengths and changing success subsets limit comparisons; successful-only time is subject to selection bias. These metrics do not establish contact, grasp, or insertion failure stages. No new semantic stage labels were inferred from opaque simulator state vectors.

## 4. What follows from this?

The evidence supports testing normalization sensitivity before a larger architecture. It does **not** establish catastrophic forgetting, prove normalization is the main cause, or rule out loss balance, distribution shift, or changes to visual representations. Both weights and buffers changed together. A controlled intervention is needed to separate their effects.

The [next bounded diagnostic proposal](next_steps/05_PROJECTOR_BUFFER_DIAGNOSTIC.md) changes only saved inference buffers, requires no new training, and retains all four arms. It is planned, not executed. Subsequent training controls depend on that result. Encoder, embedding and larger-capacity studies remain open questions; this pilot does not answer them.

## Evidence and validation

[Machine-readable measurements, all per-rollout rows and input hashes](history_pilot_diagnosis/diagnosis.json) · [Analysis script](../../../scripts/rich/diagnose_history_pilot.py) · [Prior integrity audit](history_pilot_results/independent_validation.json).

The script verified the source checkpoint hash, all four final checkpoint hashes, five summary hashes and all 240 trace hashes against the completed-run audit. Native state keys and shapes matched; the attention buffer stayed identical. Recorded outcomes were aligned to the fixed contract. Both figures were rendered and visually inspected for legibility and agreement with the measurements. This is one adaptation seed on reused development starts, with source-pretraining exposure; no fresh confirmation or causal attribution is claimed.

Validation: scoped suite **270 passed, 16 skipped**; [frozen-paper audit](history_pilot_diagnosis/frozen_paper_audit.json) passed. Separate arithmetic checks verified all paired-count totals, two-seed episode coverage and expected normalization-counter increments.
