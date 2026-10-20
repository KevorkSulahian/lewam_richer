# Completion coverage and training duration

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

**Pending:** the two epoch-20 evaluations and the full duration comparison.
The completed candidate results are:

| Checkpoint | Noise seed 70007 | Noise seed 170007 |
|---|---:|---:|
| Frozen P | 21/30 | 23/30 |
| Epoch 5 | 20/30 | 19/30 |
| Epoch 10 | 22/30 | 21/30 |
| Epoch 20 | Pending | Pending |

Epoch 10 improved on epoch 5 at both seeds but has not shown a consistent gain
over frozen. No checkpoint was promoted. The timestamped
[partial first-pair inference preview](http://127.0.0.1:4182/) contains all thirty
attempt pairs from epoch 5 / noise seed 70007 and passed desktop/mobile playback
checks. The two epoch-20 outcomes remain unknown.
The controlled evaluator uses independently seeded episode/replan action noise and
seeded simulator construction; its results must remain separate from historical
native scores. All policies have pretraining exposure to this demonstration pool.

Exact scope: [run contract](COVERAGE_DURATION_RUN.md).
Audit [manifest](evidence/modal/coverage-duration-20261020-v1/coverage_duration/labels/manifest.json)
and [alignment checks](evidence/modal/coverage-duration-20261020-v1/coverage_duration/labels/ending_alignment.json).
The six canonical audit tests passed. The 102.03-second audit requested-function
resource proxy was $0.0877, excluding build/startup/storage/egress; this is not an invoice.

Bulky label arrays persist on Modal Volume `lewam-rich-supervision-storage`, under
`/results/rich_supervision/modal/coverage-duration-20261020-v1/coverage_duration/labels`.
Label SHA-256: `a590edba1f9f1e731e5c58e08b693bd6ff8b96813eb86d82735970d478f77e62`.
