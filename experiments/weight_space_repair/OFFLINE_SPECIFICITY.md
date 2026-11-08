# Exploratory offline specificity study

Status: completed, exploratory, prediction-level only. Not a repair result.

## What was run

`weight_space_repair/offline_specificity.py` built a bank of 371 observations from
80 already-exposed Square cases (20 per frozen/candidate outcome group, first by
index) at video frames 0, 20, 50, 100 and 200 (where the episode lasted that long).
Inputs are hash-verified, decoded H.264 frames (lossy), cropped `[11:213]` and
ImageNet-normalized as in the rollouts, with fixed per-observation flow noise.
Cases were split by order within each group into development (184 observations)
and evaluation (187). No simulator actions, training, LLM calls or spend.

**Component controls.** For each of the 12 action-stream modules, per-observation
zero ablation was compared with a norm-matched random replacement of the module
output (3 draws), and failure- versus success-observation effects were contrasted
with a case-clustered bootstrap CI (4000 replicates).

**Edit arms** (budgets `small`: 64 coords, |delta| 0.01; `wide`: 256 coords,
|delta| 0.05; all applied through the validated `apply_proposal` path):
bias calibration, unrestricted top-gradient edits, gradient edits restricted to the
two components with the largest development-set ablation contrast, and 10 random
sparse edits. The *proxy target* is the paired candidate checkpoint's
prediction on the same decoded frames and noise. It is not a verified correct action
(the candidate had no net task benefit in Paper 1's panel).
Metrics on the evaluation partition: fraction of baseline RMSE-to-target removed
(`target gain`) on frozen-failure versus frozen-success observations; specificity is
their difference; drift is RMSE versus frozen predictions.

## Results

Ablation: zero-ablation effects were about 0.13-0.28 relative L2 in every module
and were **no larger than norm-matched random replacement** (zero/random ratio
0.88-0.99). Failure-minus-success differences were small (<= +0.027) and only
`blocks.0.mlp_action` (+0.016, CI 0.006 to 0.028) excluded zero; the other
modules' intervals included zero, and no multiplicity correction is applied. No
component is a distinguished failure locus.

Edits (evaluation partition, specificity = target gain on failures minus
successes):

| Arm | Budget | Specificity | 95% CI |
|---|---|---:|---|
| Bias calibration | small | +0.002 | -0.006, +0.010 |
| Gradient, diagnostic-restricted | small | -0.004 | -0.166, +0.056 |
| Gradient, unrestricted | small | +0.031 | -0.139, +0.274 |
| Random sparse (10 draws) | small | mean +0.0002 | range -0.0007, +0.0010 |
| Bias calibration | wide | +0.003 | -0.020, +0.023 |
| Gradient, diagnostic-restricted | wide | +0.095 | -0.332, +0.389 |
| Gradient, unrestricted | wide | +0.142 | -0.651, +1.869 |
| Random sparse (10 draws) | wide | mean -0.0025 | range -0.0071, +0.0016 |

Every non-random arm moves predictions toward the proxy target about as much on
preserved (frozen-success) observations as on failure observations, so none
shows specificity: all CIs include zero. The wide unrestricted gradient edit
badly degrades predictions (target gain about -4.9). Random edits move almost nothing.

## Interpretation and limits

This is a negative/inconclusive prediction-level result under a proxy target on
exposed data. It supports neither a localized failure mechanism nor a
specific, preservation-safe edit. It does not test closed-loop success. Frames are
lossy decodes, the selection is outcome-stratified, and the proxy is imperfect.
The task data also differs from the spec's TRAIN-only mechanism-discovery stage, which
remains to be done on a TRAIN failure corpus (this needs simulator rollouts). Do
not use these numbers to choose a final method; per the protocol they inform
only the design of the next stage.

Artifacts (outside Git): `artifacts/research_v2/weight_space_repair_offline_v1/`
(1.6 GB including 26 edited checkpoints and their manifests).
`results.json` SHA-256 `4ee3633ec831cb32a0338dfd0d241419c82badad371f0f2c03583d738d21d8e5`.
Inputs: checkpoint `9a4b1e29...28ab` (see ACTIVATION_DIAGNOSTIC.md), candidate
`13c69ed3364158bb405f2cc2ce3b93a3c5eabc24684044e5f683a3e6d537b05e`, panel records
`2cccf530be0c06006ef19a3fd2fb6d19735a8bc2d147249cf2ba7dd96d3cf458`.
