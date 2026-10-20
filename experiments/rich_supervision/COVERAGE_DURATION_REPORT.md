# Completion coverage and training duration

**Measured policy result:** The fixed epoch-20 checkpoint did not beat frozen at either noise seed. Changes versus frozen: -6 and +0 tasks out of thirty. The short and long checkpoints come from one fine-tuning trajectory; these are familiar-data pilot results.

Frozen P means our existing trained model, left unchanged. The other checkpoints are saved points from one fine-tuning trajectory that started from the same completed P weights.

**Decision:** keep frozen as our reference; none of the fixed checkpoints shows a consistent gain over it across both noise seeds. More training in this recipe did not establish an improvement.

<!-- Reusable measured audit narrative for the coverage-duration report. -->

**Measured: the earlier sparse label sample missed most completion supervision.**
The complete training scan found 280 hanging-positive and 233 three-frame
sustained-success-positive rows, across 118 and 115 of the 120 training
demonstrations. The old sample retained only ten and one. The new 12,772-row
training selection retains every eligible positive for those two targets, alongside
earlier phases. All five binary targets pass the fixed training-support gate.

![Measured completion-label coverage](figures/coverage_duration_labels.png)

| Quantity | Earlier sample | New selection | Full trajectory scan |
|---|---:|---:|---:|
| Training frames | 2,385 | 12,772 | 56,849 |
| Hanging-positive frames | 10 | 280 | 280 |
| Sustained-success-positive frames | 1 | 233 | 233 |
| Validation frames | 299 | 870 | 14,490 |

The old sampling window stopped five frames before each demonstration ended.
That cutoff alone excluded **235/280 eligible hanging positives (83.9%)** and
**226/233 eligible sustained-success positives (97.0%)**, before sparse uniform
sampling removed further examples. This explains much of the missing supervision;
it does not establish the cause of previous rollout failures.

Positive counts refer to reconstructed proxies on eligible recorded states, not numbers of
successful demonstrations or new independent data. Three-frame persistence is
unknown in each demonstration's final two frames, which are excluded from selected
labels and from the positive-count comparison. The scan never opened test trajectories for labels. Broader coverage does
not establish better policy behavior.

Twelve train-only early/middle/ending RGB restoration checks passed the fixed
alignment gate, with median pixel error 2.445/255. The paired source/restored
[image sheet](figures/coverage_duration_alignment.png) was visually inspected.
The dataset's robosuite-1.4.1 metadata versus pinned 1.5.1 reconstruction remains a
known limitation; these are not human-verified contact/success annotations.
The executed task-source hash exactly matches the official
[robosuite v1.5.1 task definition](https://github.com/ARISE-Initiative/robosuite/blob/v1.5.1/robosuite/environments/manipulation/tool_hang.py#L535).
Its success predicate combines frame assembly with tool hanging; persistence
requires that condition at three consecutive recorded states.

**Measured repeatability:** both frozen seed-70007 calls completed **21/30** tasks.
Every full trace array, recorded initial field, policy input, noise/proposal record,
and all thirty native videos matched exactly across distinct physical L40S GPUs.
The controlled equality gate passed. These scores use the new diagnostic protocol;
they do not replace historical native results or explain their discrepancy.

**Completed fit:** the second frozen noise seed scored **23/30**. One continuous
twenty-block fit saved the declared epoch-5/10/20 snapshots with 1,024/2,304/4,864
policy updates. All three passed strict native reload and unchanged frozen-state
checks; all seventeen canonical training tests passed. On the fixed validation
labels, task-head loss was 0.378/0.490/0.629 at the three snapshots; geometry MAE
was 1.097/1.115/1.027 cm. These prediction diagnostics do not establish policy gain.
Each block has 256 minibatches, rather than a full pass through the dataset.

**Completed:** all 270 declared simulator rollouts, the one 20-epoch fit and
the fixed three-checkpoint comparison. The duplicate frozen repeat is used only
for repeatability; the comparison below uses thirty starts per noise seed.

| Checkpoint | Noise seed 70007 | Noise seed 170007 |
|---|---:|---:|
| Frozen P | 21/30 | 23/30 |
| Epoch 5 | 20/30 | 19/30 |
| Epoch 10 | 22/30 | 21/30 |
| Epoch 20 | 15/30 | 23/30 |

![Measured completion](figures/coverage_duration_results.png)

Primary duration comparison, epoch 20 minus epoch 5: **70007: -5 tasks, 170007: +4 tasks**.
These are matched descriptive outcomes on the same thirty starts, not independent
training replications or an unseen-generalization estimate. All endpoints are
retained; none was selected or retried using rollout scores. The frozen baseline
is the same P checkpoint used to initialize the fit. The new evaluation protocol
changes simulator construction seeding and episode-specific flow-noise draws;
its scores do not replace or explain historical native 13/20 versus 16/20.

![Learning diagnostics](figures/coverage_duration_learning.png)

Training prediction loss falls while validation task-head loss rises after early
learning, and measured action drift grows. This is consistent with predictor
overfitting, but does not prove the cause of rollout failures: epoch 10 completes
more tasks than epoch 5 despite higher validation task-head loss. Geometry error
changes little. More repeated examples alone did not yield a reliable policy gain.

![Every starting state](figures/coverage_duration_matrix.png)

Epochs 5/10/20 received **1,024 / 2,304 / 4,864 policy updates**, respectively,
with the action decoder and batchnorm statistics frozen. All use the same label
pool, objective and constant learning rates; epoch 5 is the exact prefix of the
longer trajectory. This tests duration within this constrained recipe, not
unrestricted full-policy training or a clean causal effect of the coverage change
versus the earlier pilot. An epoch here is a fixed 256-minibatch block, not a full
pass through every row. Twenty blocks present 327,680 action and 163,840 task-label
examples, with repeats; these are not new independent demonstrations. Prediction
loss is a diagnostic, not task completion.

The [controlled repeatability gate](evidence/modal/coverage-duration-20261020-v1/coverage_duration/summary_repeatability.json)
passed exact trace/input/noise/proposal equality on distinct physical GPUs; all
thirty videos also match byte for byte. Original native evaluation variation
remains unresolved. Training has one seed; the two flow seeds are repeated
measurements on thirty familiar validation starts. The fifty test demos remain
sealed.

The [local recorded-inference viewer](http://127.0.0.1:4181/) contains all
**240 unique checkpoint/noise attempts**, with matching start selection, outcome filters, seeking, playback
speed and paired videos. The duplicate frozen thirty recordings remain on the
project Volume and are byte-identical to the first repeat.

Independent analysis checked all **5,120 gradient-update records**, the raw
auxiliary-gradient cap on all active updates, checkpoint bytes, native strict
reloads, fixed validation-example traces, authoritative native success flags and
actual recording frame counts. Exact evidence is in the
[comparison receipt](evidence/modal/coverage-duration-20261020-v1/coverage_duration/comparison.json)
and [run contract](COVERAGE_DURATION_RUN.md).

Requested-function resource proxy: **$6.099**,
not a Modal invoice; build/startup/storage/egress excluded. Persistent raw evidence:
Modal Volume `lewam-rich-supervision-storage`, under
`/results/rich_supervision/modal/coverage-duration-20261020-v1/coverage_duration`. Fixed model snapshots:
`/checkpoints/coverage_e{5,10,20}_coverage-duration-20261020-v1`. Datasets, models and videos stay out
of Git. Verification receipts: [desktop/mobile browser](evidence/modal/coverage-duration-20261020-v1/coverage_duration/browser_validation.json),
[study shutdown](evidence/modal/coverage-duration-20261020-v1/coverage_duration/shutdown.json), and
[persistent artifact readback](evidence/modal/coverage-duration-20261020-v1/coverage_duration/artifact_verification.json).
The final verifier records actual completion and hashes in those receipts.

Selected inference examples, frozen versus fixed epoch 20 at noise seed 70007.
These are the first starts in the gained/lost groups, chosen after outcomes;
they illustrate behavior and do not estimate its frequency. Playback is 4×;
a shorter attempt holds its final real frame.

**Rescued a frozen failure · episode_00042**

![Selected recorded inference](figures/coverage_duration_inference_gained.gif)

**Lost a frozen success · episode_00000**

![Selected recorded inference](figures/coverage_duration_inference_lost.gif)
