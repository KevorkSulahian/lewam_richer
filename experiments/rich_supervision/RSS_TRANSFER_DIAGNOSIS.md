# Why the correction study did not beat frozen

The strongest supported interpretation is that corrective adaptation changed a
strong existing policy in ways that did not transfer reliably. The experiment
does not identify a single proven cause, and passing engineering checks does not
exclude every possible implementation defect.

![Measured diagnostic evidence](figures/rss_transfer_diagnosis.png)

## What the controls establish

| Comparison | Completion | Interpretation |
|---|---:|---|
| Frozen → ordinary continuation |82% →80% | Ordinary updating stayed near source performance. |
| Progress corrections without/with preservation |69% →75% | Preservation mitigated degradation descriptively. |
| Reset corrections without/with preservation |67.7% →73% | Same direction with the other source. |

The source effect is much smaller after learning: B−A is+1.3 points and D−C+2.0.
These are exploratory contrasts, not a proven causal account. Full paired
intervals and fit-seed effects remain in [verified results](rss_publication/results.json).
The primary D−frozen interval includes zero; no improvement was demonstrated.

## What the loss and exposure records show

For D at seed7/weight5, action-training loss fell from0.683
to0.487 by the selected fifth pass (-28.7%).
Legacy validation moved from0.934 to
0.917 (-1.8%).
From pass2 to pass10, validation drifted from0.912
to0.923 while training kept decreasing. This is
consistent with weak generalization/overfitting, not proof of a single mechanism.
Training combines ordinary and corrective targets; validation is a different
legacy cohort. Raw losses must not be compared across arms as equivalent mixtures.

All ordinary TRAIN starts were visited once per pass. At five passes,28,640
supplementary presentations came from131 paired correction cases across93 TRAIN
initializations, with each case sampled218–219 times.
These are repeatedly sampled, overlapping windows, not28,640 independent rescues.
More updates alone do not create additional independent situations.

## Design weaknesses and hypotheses

1. **Successful privileged control is not a proven learnable training target.**
   The teacher uses exact simulator geometry, grasp information and internal
   controller phase/history. The deployed student receives two camera frames.
   We have not established that these observations distinguish every teacher
   decision, or that its action style fits the source policy's distribution.
   This is a hypothesis; frozen82% shows the base task is often solvable from images.
2. **We discarded part of the teacher advantage to make a matched comparison.**
   Progress succeeded on190 cases, but only131 joint successes entered fitting.
   The59 progress-only successes were excluded. This isolates source behavior on
   shared states; it does not test the benefit of expanding recovery coverage.
3. **Preservation constrains old TRAIN histories, not every deployment state.**
   It reduced the observed loss of task success, but did not restore frozen's
   average. Full-network updates can still change behavior elsewhere; a
   layer-freezing comparison has not been run in this study.
4. **Common factorial selection is not D-only performance tuning.**
   The protocol selected five passes/weight5 using mean A/B/C/D development
   completion. D itself peaked at five passes/weight1 (83.3% development), versus
   78.3% at the common setting. This may cost performance, but the five-point
   difference could be noise on30 starts. Weight1 has NOT been tested in the
   locked confirmation; it cannot be declared an improvement after the fact.

## What to do differently

Before another long training run, audit the corrective TRAIN targets: image/action
alignment, action scale, teacher/student action disagreement, hidden phase
requirements and competing gradients with ordinary demonstrations. Existing
alignment/normalization/gradient checks passed, so any remaining suspicion should
be measured rather than assumed. Then use development-only pilots to compare
smaller correction influence, a frozen encoder/smaller trainable subset, and
D-specific selection against an ordinary-data control. These are proposed tests,
not validated remedies. Confirmation is already opened and must not become the
new tuning set. No training, new inference or GPU job was launched for this diagnosis.

[Exact calculations and input hashes](evidence/modal/rss-progress-20261024-v1/transfer_diagnosis.json)
· [Training objective](../../lewam/rich_supervision/rss_training.py)
· [Locked study results](RSS_RESULTS_SUMMARY.md)
