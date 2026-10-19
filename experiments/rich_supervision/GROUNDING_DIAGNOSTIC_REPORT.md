# Learning the tool box: diagnostic results

These are measured learning diagnostics from the original trained LeWAM, **not new robot-success results**.
The [earlier task comparison](FINE_TUNING_REPORT.md) remains unchanged: extra supervision did not help in that run.

## What we learned

With the policy completely frozen, validation box IoU at 1,024 head updates was
**0.120 at 1e-5, 0.608 at 1e-4,
and 0.711 at 1e-3**, on 299 labels.
This demonstrates that useful tool-location information can be decoded from the existing image latent.
In this matched frozen probe, the original low predictor rate was a learning bottleneck.
It does not establish that this explains all of the earlier robot-task result.

In the short joint fits, all-label validation IoU was **0.069 with the original head rate
and 0.593 with the separate rate**. The corresponding action-validation losses were
**0.28190 and 0.28196**;
ordinary continued training was **0.28182**.
These are prediction diagnostics; none of these three new policies has a robot-task success score.

Each supervised joint fit used **3,245 usable box targets across 81,920
training-example presentations (4.0%)**. The dense frozen probes instead
use a label on every sampled example. This difference is one reason a strong frozen probe does not
guarantee strong joint training under the original sparse sampler.

There is a second weakness to address before a longer run: the coefficient is calibrated only once.
In sampled batches of the separate-rate fit, the weighted auxiliary encoder-gradient norm reached
**1.31 times the base norm**, despite the initial
0.10 calibration target. The old-rate fit peaked at **0.18**.
The separate-rate gradients pointed against the combined base objective in
**8/14**
sampled nonzero batches. These are raw gradients before clipping, not proof of actual optimizer displacement or task harm.
The cosines were small (-0.068 to
0.037), so the directions were close to perpendicular.
Negative signs alone do not establish a substantial conflict with the task.
Better box learning alone does not establish that this setting produces a better robot policy.

The higher rate is not universally better: on the fixed eight-frame memorization check,
final training IoU was **0.728 at 1e-5 and 0.551 at 1e-3**.
Both runs passed the declared 50% training-loss reduction gate. There is no monotonic-learning-rate claim.

## Frozen pretrained policy: can a new predictor learn the boxes?

Every head starts identically. Only the head learns; encoder parameters and buffers stay fixed.
Small-set runs repeatedly fit the same eight training frames from eight episodes. Dense probes sample
only retained labeled training frames; validation labels never supply gradients. All fixed final heads are shown.

| Diagnostic | Head learning rate | Training frames | Training loss, start → final | Final train box IoU | Final validation box IoU |
|---|---:|---:|---:|---:|---:|
| eight frame memorization | 1e-05 | 8 | 1.410 → 0.306 | 0.728 | 0.099 |
| eight frame memorization | 0.001 | 8 | 1.410 → 0.451 | 0.551 | 0.099 |
| frozen probe | 1e-05 | 2,385 | 1.329 → 1.053 | 0.108 | 0.120 |
| frozen probe | 0.0001 | 2,385 | 1.329 → 0.403 | 0.626 | 0.608 |
| frozen probe | 0.001 | 2,385 | 1.329 → 0.257 | 0.751 | 0.711 |

Each head receives 1,024 updates. IoU is intersection divided by union of predicted and correct boxes;
1 is exact overlap, 0 is no overlap. It is not task accuracy. The eight-frame validation column covers
all retained validation labels and is not a memorization gate. The dense probes use unweighted box
loss, center crops, fixed rates and dense labeled sampling; do not interpret them as direct replicas of sparse joint training.

![Learning curves](figures/grounding_diagnostic_learning.png)

![Eight training frames](figures/grounding_eight_frame_boxes.png)

![Frozen policy: validation box predictions](figures/grounding_frozen_validation_boxes.png)

## Short joint fits: does changing only the head rate help the learning signal?

Three copies load the full original pretrained state with its unchanged action normalization.
All receive 1,280 updates, matching sample/crop schedules, seed 7 and the native five-epoch cosine schedule.
The body starts at 1e-5 in every fit. New heads start fresh, without frozen-probe warmup.
The separate-rate comparison changes the head rate from 1e-5 to 1e-3; both are decayed by the same scheduler.
These are fixed final checkpoints, not checkpoints selected after inspecting outcomes.

| Joint fit | Final validation action loss | Box IoU: existing 32-label subset | Box IoU: all retained validation labels |
|---|---:|---:|---:|
| Ordinary | 0.28182 | — | — |
| Head LR 1e-5 | 0.28190 | 0.087 | 0.069 (299 labels) |
| Head LR 1e-3 | 0.28196 | 0.593 | 0.593 (299 labels) |

Original zero-update validation action loss: **0.27829**. Lower is better for that prediction objective;
it does not directly determine robot-task success. The five-epoch schedule differs from the previous twenty-epoch run.

![Joint fit: validation box predictions](figures/grounding_joint_validation_boxes.png)

## Predictions as the tool moves

The original fixed previews mostly show the initial scene. This inference-only supplement shows
the first two validation episodes, five uniformly spaced retained labels per episode. All ten frames
are shown. It changes no fitting or metrics and was declared before supervised joint final outcomes.
The same correct boxes and slow/fast predictor styles apply in both figures.

![Frozen original: phase-spaced predictions](figures/grounding_phase_frozen_boxes.png)

![Joint final: phase-spaced predictions](figures/grounding_phase_joint_boxes.png)

## Is the extra objective pushing against the existing objective?

![Sampled loss gradients](figures/grounding_diagnostic_gradients.png)

| Fit | Parameter group | Observed weighted auxiliary/base norm ratio | Median gradient cosine | Opposing directions / nonzero samples |
|---|---|---:|---:|---:|
| Head LR 1e-5 | encoder | 0.057–0.183 | -0.007 | 9/14 |
| Head LR 1e-5 | projector | 0.089–0.313 | -0.017 | 9/14 |
| Head LR 1e-3 | encoder | 0.063–1.307 | -0.015 | 8/14 |
| Head LR 1e-3 | projector | 0.091–1.717 | -0.007 | 8/14 |

The initial coefficient targets auxiliary encoder gradients at 10% of the base gradient norm.
It is calibrated once; the ratio can change as training progresses. The projector was not separately
calibrated. A negative cosine indicates opposing raw loss-gradient directions on the sampled batch.
These measurements precede gradient clipping and AdamW; they do not measure actual optimizer displacement
and do not establish that a particular gradient caused task failure. Zero-norm observations are excluded from cosine statistics.

## Scope, artifacts and reproducibility

**Proposed next experiment, not executed here:** first teach the new predictor with the existing policy frozen,
then permit limited changes to the policy's image encoder while monitoring and bounding the auxiliary-gradient
contribution. Compare complete robot-task success against both the unchanged source and ordinary continued
training on identical starts before promoting any setting. The present results support that diagnostic direction;
they do not establish that this next experiment will improve task completion.

- One initialization and small bounded diagnostics. Pretraining already saw this demonstration pool.
  No unseen-data generalization or robot-task improvement has been measured here. No test episodes were evaluated.
- Boxes are simulator visible-geometry annotations, not human gold; no relations, contact, 3D pose or teacher labels were added.
- Preview selection is fixed: first retained center-crop label in each of the first eight distinct episodes
  per partition. All sixteen previews are shown; no selection by predicted quality or task success.
- [Declared scope](GROUNDING_DIAGNOSTIC_RUN.md), [complete measurements](evidence/modal/grounding-check-20261020-v1/grounding_diagnostics/summary.json),
  [gradient statistics](evidence/modal/grounding-check-20261020-v1/grounding_diagnostics/report_validation.json), [executed sources](evidence/modal/grounding-check-20261020-v1/source_manifest.json).
- Original checkpoint SHA-256: `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`; original weights and extraction buffers verified unchanged.
- Source dataset SHA-256: `98a2578938aae6175a1ab1d28ce308bee45ecda1d662f4109998dfe6e04fca0b`; split `80e191299d271c2cc6d1763e6199fbfab566afacb5bf8469a834fa95d5fbdc9e`.
- Model/cache/preview binaries stay on Modal Volume `lewam-rich-supervision-storage`,
  `/results/rich_supervision/modal/grounding-check-20261020-v1/grounding_diagnostics/`; joint checkpoint paths and hashes
  are recorded in each joint receipt. Git contains code, compact receipts and figures only.
- Requested-compute estimate and exclusions: [receipt](evidence/modal/grounding-check-20261020-v1/grounding_diagnostics/compute_estimate.json).
  No automatic fit retry, policy deployment or RLM-ledger change.
