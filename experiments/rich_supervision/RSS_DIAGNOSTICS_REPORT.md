# RSS study: the native model passes basic learning and routing checks

**Measured:** all eight diagnostic gates passed. Action loss on eight fixed TRAIN
examples decreased from0.312911 to0.001303
(99.58% reduction) over400 discarded action-only updates. No new task
success score, deployable checkpoint, or generalization improvement is claimed.

![Measured diagnostic comparison](figures/rss_diagnostics.png)

## What this resolves

- Source/crop/action/history identities and native loss/gradient repeatability passed.
  Both encoder and nonencoder parameters updated. This argues against a basic
  inability to optimize or broken shared image-to-action path.
- Changing clean demonstrated actions changed world outputs but changed action
  outputs by exactly0. Changing future-state slots also changed actions by0;
  changing observation history changed action outputs. This is the intended
  native mask. Direct action inference does not plan through predicted futures.
- BN-only changes produced normalized action RMSE0.123/0.085 from frozen for
  ordinary/corrective checkpoints. Weight-only changes produced0.107/0.131.
  These are output sensitivities on32 TRAIN observations, not success effects.
  Source BN with tuned corrective weights had demo RMSE0.403 versus0.398 with
  its tuned BN. Restoring BN alone is not an established remedy.
- On12 whole TRAIN trajectories held out from probe fitting, visual readout MSE
  was0.136, privileged-state readout0.275, and mean-action floor1.001. Ridge
  coefficients were selected on12 separate TRAIN trajectories after fitting96.
  This shows accessible information in frozen visual features; it does not show
  images dominate privileged state, or that contact information is fully observable.

## Limits and prospective decision

The tiny optimization freezes BN/dropout behavior and optimizes action loss only;
it cannot validate a large mixed-objective fine-tune. The probes are linear and
have different information/representations; the visual encoder was pretrained on
all120 TRAIN demos, including the12 probe-audit demos. Neither probe is a policy.
Original validation and TEST are not used by these checks. Shared initialization
loads existing prepared arrays, but sampled diagnostic rows are TRAIN-allowlisted.

Proceed to a bounded paired controller qualification. Keep native routing and
images-only inference. Future factorial fits will use **source BN running buffers
frozen in every arm**, while affine parameters stay trainable. This removes a
known source of output drift as a shared design choice, not a claim that it raises
success. Keep the original recorded regressions unchanged and visible.

Raw diagnostic runtime:44.0s; outer worker runtime53.8s.
Maximum initial compute reservation$2.12 plus$5 overhead reserve is not an invoice.
The$300 total-study ceiling and$40 extension reserve remain in force.

[Exact evidence](evidence/modal/rss-progress-20261024-v1/diagnostics-v1/diagnostics.json) ·
[Prospective protocol](RSS_STUDY_RUN.md) · [Related work](RSS_RELATED_WORK.md).
Source checkpoints and full evidence persist on Modal Volume
`lewam-rich-supervision-storage`; no benchmark inference or TEST access occurred.
