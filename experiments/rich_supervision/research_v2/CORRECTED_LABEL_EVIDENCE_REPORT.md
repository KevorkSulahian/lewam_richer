# Corrected geometry/stage evidence — fit/development only

**Correctly aligned current-state labels preserve the broad conclusion that
physical stage is visually readable, but they do not make geometry readouts
competitive with truly causal persistence.** The best visual geometry ridge has
development episode-mean normalized MSE **0.1698**; previous-state geometry is
**0.0038**. The best visual nonlinear stage readout reaches **0.9399 accuracy /
0.9273 macro-F1 / 0.1790 log loss**, but post-takeover rows are less accurate
than ordinary and frozen-policy prefix rows.

This label-only analysis supersedes the misaligned interpretation of the old
geometry/stage probes. It does not alter or delete their historical evidence,
and it does not rescore their audit partition.

![Corrected geometry, stage and source-population results](corrected_label_evidence/corrected_label_evidence_v2/corrected_label_results.png)

## What changed

The old cache assigned geometry/stage at **t−1** and its geometry persistence at
**t**. The new artifact assigns geometry/stage at **t** and persistence at
**max(0,t−1)**, using `causal_target_labels` and restored saved states.

| Population | Fit rows | Development rows | Stage labels changed fit / dev | Geometry rows changed fit / dev |
|---|---:|---:|---:|---:|
| Ordinary demonstrations | 864 | 288 | 43 / 15 | 792 / 264 |
| Corrective-trace prefix | 866 | 277 | 17 / 5 | 753 / 240 |
| Actual post-takeover | 490 | 167 | 17 / 8 | 490 / 167 |
| Pooled | 2,220 | 732 | **77 / 28** | **2,035 / 671** |

The prefix is recorded frozen-policy behavior, not expert correction. All fits
use the original pooled fit population; subgroup scores are reported separately
without fitting a corrective-only variant.

The [native timing gate](corrected_label_evidence/corrected_label_evidence_v2/native_timing.json)
passed before full reconstruction. It checked timestep zero (current equals
initial previous geometry), a stable scene with pixel-identical repeated state
restoration, and a physical transition whose current and previous stages differ.
Dataset, source-state, trace and corrective-image joins were hash checked.
**Zero simulator actions** were taken.

## Current-state geometry

Lower development episode-mean normalized MSE is better. Feature scaling and
target normalization use fit rows only; ridge strength and fixed nonlinear
endpoints follow the original schedules and development-only selection.

| Representation | Ridge MSE | Nonlinear MSE |
|---|---:|---:|
| Keypoint maps | 0.1728 | 0.2156 |
| Keypoint spatial mean | 0.3555 | 0.2323 |
| Pre-projector coordinates | 0.2313 | **0.1743** |
| Projected latent | 0.1812 | 0.1938 |
| Transformer 0 | 0.1733 | 0.1929 |
| Transformer 1 | 0.1779 | 0.2099 |
| Transformer 2 | 0.1777 | 0.1960 |
| Transformer 3 | 0.1724 | 0.1784 |
| Trunk 2×2 grid | **0.1698** | 0.2342 |
| Trunk spatial mean | 0.2037 | 0.2248 |
| Privileged state (diagnostic) | 0.1522 | **0.0364** |
| Fit-mean baseline | 0.9670 | 0.9670 |
| Truly causal previous geometry | **0.0038** | **0.0038** |

Spatial maps/grids remain useful for linear geometry readouts, while the
pre-projector is the best visual nonlinear readout. These small differences are
development-selected descriptions, not a new architecture choice. Even the
privileged nonlinear diagnostic is behind causal persistence. The old reversed
persistence comparison cannot support a claim about current-state prediction.

## Current physical stage

All metrics are row-level on development data. Temperature and readout strength
were selected on development only, within the original linear/MLP schedules.

| Representation | Linear accuracy / macro-F1 / log loss | Nonlinear accuracy / macro-F1 / log loss |
|---|---:|---:|
| Keypoint maps | **0.9317 / 0.9243 / 0.2453** | 0.9249 / 0.9126 / 0.2336 |
| Keypoint spatial mean | 0.8893 / 0.8457 / 0.3213 | 0.9235 / 0.9002 / 0.2080 |
| Pre-projector coordinates | 0.9303 / 0.8852 / 0.2430 | 0.9358 / 0.9140 / 0.1921 |
| Projected latent | 0.8989 / 0.8347 / 0.3057 | 0.9276 / 0.8949 / 0.2084 |
| Transformer 0 | 0.9126 / 0.8616 / 0.2875 | 0.9235 / 0.8826 / 0.2163 |
| Transformer 1 | 0.9167 / 0.8668 / 0.2766 | 0.9262 / 0.9008 / 0.2265 |
| Transformer 2 | 0.9221 / 0.8733 / 0.2694 | 0.9249 / 0.8891 / 0.2243 |
| Transformer 3 | 0.9194 / 0.8731 / 0.2672 | 0.9235 / 0.8824 / 0.2155 |
| Trunk 2×2 grid | 0.9303 / 0.9189 / 0.2235 | **0.9399 / 0.9273 / 0.1790** |
| Trunk spatial mean | 0.9221 / 0.9077 / 0.2360 | 0.9262 / 0.9128 / 0.2195 |
| Privileged state (diagnostic) | 0.9262 / 0.8864 / 0.2338 | **0.9617 / 0.9419 / 0.1433** |
| Fit-prior baseline | 0.5628 / 0.1801 / 1.0864 | 0.5628 / 0.1801 / 1.0864 |

Stage information remains broadly available across the visual hierarchy. The
best corrected visual nonlinear result comes from the trunk 2×2 grid rather
than keypoint maps; keypoint spatial averaging is weakest for the linear readout.
This modifies the earlier representation ranking on these familiar development
rows, without using old audit outcomes to make a new selection.

For the best visual nonlinear readout, accuracy/macro-F1 is **0.9306/0.8859**
on ordinary rows, **0.9603/0.9218** on prefix rows and **0.9222/0.9075** on actual
post-takeover rows. Development class support differs sharply: ordinary has
161/39/88/0 ungrasped/grasped/raised/on-peg rows, prefix 210/34/33/0 and
post-takeover 41/22/69/35. The absence of on-peg ordinary/prefix development
examples and pooled fitting limit stage-imbalance conclusions.

## Reproducibility and limits

The [frozen contract](corrected_label_evidence/corrected_label_evidence_v2/contract.json)
binds old array/split hashes, row counts, all 11 representations and original
readout schedules. The two historical caches' selected fit/development feature
arrays were checked for **exact byte equality**; the new `labels.npz` contains
identities and corrected targets only and references the original feature bytes.
The old cache, reports and audit scores remain untouched.

An initial v1 contract-only attempt stopped at the audit-exclusion guard and was
preserved. Completed v2 arrays are under
`artifacts/research_v2/corrected_label_evidence_v2/`: corrected labels, native
checks, reconciliation and development predictions. The
[complete measurements](corrected_label_evidence/corrected_label_evidence_v2/results.json)
retain every representation, readout, source population, per-coordinate geometry
error, class support and baseline.

**Zero audit rows relabeled or scored, new feature extractions, simulator
actions, policy updates, rollouts or cloud jobs.** These are familiar fit/
development measurements after development selection, not fresh confirmation.
They do not demonstrate that auxiliary geometry/stage supervision improves
control, and no task-success improvement over ordinary training or the frozen
reference has been established.

Previous: [action-history robustness](ACTION_HISTORY_ROBUSTNESS_REPORT.md). Next:
fixed-TRAIN component gradients before any matched policy-pilot contract.
