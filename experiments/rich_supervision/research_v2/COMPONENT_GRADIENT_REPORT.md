# Fixed-TRAIN component gradients — measured locally

**The main observed difference is gradient scale, not strong systematic directional
opposition.** At the frozen source, corrective-action gradients are about **8–11×**
larger than ordinary-action gradients in this selected sample. Their median
cosines are positive but close to zero across the backbone, projector and all four
transformer blocks. This does not establish a cause of the earlier policy failure.

The prior robustness/corrected-label milestone was independently revalidated before
execution: artifact and source hashes, clean prediction parity, shared noise and
residual add-back, corrected timestep checks, original feature hashes and frozen
paper all passed. Git commit `492d12749ed321098e9259055560fc53d0b76f44` matched
`origin/main`. The existing 259-test suite passed with 10 skips.

![Action-gradient scale by component](component_gradient_evidence/component_gradient_norms.png)

## Ordinary versus corrective action gradients

These are medians over six paired batches after averaging two flow draws within
each batch. Negative counts refer to the six batch-averaged cosines, not 12
independent replications.

| Parameter group | Corrective / ordinary norm | Median cosine | Negative batches |
|---|---:|---:|---:|
| Visual backbone and keypoint maps | 10.79× | +0.063 | 2 / 6 |
| Projector | 10.73× | +0.068 | 2 / 6 |
| Transformer block 0 | 9.16× | +0.036 | 1 / 6 |
| Transformer block 1 | 7.63× | +0.022 | 2 / 6 |
| Transformer block 2 | 8.61× | +0.014 | 0 / 6 |
| Transformer block 3 | 8.18× | +0.027 | 1 / 6 |
| Remaining native parameters | 9.35× | +0.125 | 0 / 6 |

The native weighted objective (action + world + 0.04×SIGReg) gives a similar
ordinary/corrective alignment pattern. Median batch action losses are 0.2292
ordinary and 1.9442 corrective. A pretrained policy already fits ordinary behavior
better; the ordinary/corrective windows share source episodes but **are not
state- or stage-matched**. Difficulty, action distribution, temporal masks and
distance from the pretrained solution can all contribute to the norm gap.

![All measured gradient-direction comparisons](component_gradient_evidence/component_gradient_alignment.png)

## What the component measurements support

- **Dynamics:** corrective action/world gradients have positive median cosines
  in every group. The world gradient norm is about 2.9% of action at the projector
  and 5.9% at the backbone. Ordinary action/world alignment is mixed and near zero.
  This is not evidence that the dynamics objective broadly cancels corrective
  action learning in this sample.
- **SIGReg:** corrective action/regularization backbone cosine is −0.154 and
  projector cosine is −0.054. At the native **0.04 weight**, the regularizer norm
  is only about **2.0% / 1.6%** of corrective action in those groups. The corresponding
  ordinary ratios are about 15.9% / 13.3%. Raw norms without the loss weight would
  give a misleading impression of regularizer influence.
- **Geometry auxiliary:** a frozen fit-only ridge readout gives corrective-action
  backbone cosine +0.151 and projector cosine +0.004. Ordinary backbone/projector
  medians are −0.034 / −0.013. At unit diagnostic weight, geometry norm is about
  1.23× ordinary action at the backbone and 3.07× at the projector, but only
  0.127× / 0.229× corrective action. No auxiliary weight was selected or applied
  in an optimizer step.
- **Attachment matters mechanically:** this geometry readout attaches to the
  current visual latent. It has no direct transformer gradient path; dashes in
  the plot mean zero/no gradient, not conflict or measurement failure. The same
  applies to encoder-only SIGReg. This does not test transformer-attached labels.

These observations justify tracking component norms and preserving ordinary
behavior in a future controlled comparison. They do not justify claiming that
gradient surgery, a particular loss coefficient, a larger encoder or more layers
will improve task success. The completed historical balanced RSS arm remains
negative evidence; simply repeating it is not a new proposed experiment.

## Frozen protocol and execution

Selected **12 distinct adaptation-fit episodes**, with six shared-success and six
progress-only correction cases. Each supplies two post-takeover corrective windows
and two ordinary demonstration windows: 24 of each, arranged into six paired
four-row batches. Corrective starts are the earliest/latest eligible cached
post-takeover starts; ordinary starts are fixed cached indices 3 and 8. Selection
uses a fixed seed and no development/audit outcomes.

The native trajectory loader provides causal histories, normalized ten-action
chunks, terminal masks and a five-step future image. Dataset/checkpoint/config and
all selected trace hashes were checked. Current geometry matches restored states,
and newly encoded current images match the original cached latent within the
predeclared numerical tolerance. No feature cache was regenerated.

Each paired batch uses seeds 20261028 and 20261029, equal tensor shapes, deterministic
CUDA and equal post-forward RNG states. Action, world, SIGReg and geometry gradients
are taken from the same forward graph with `autograd.grad`; parameter `.grad`
buffers remain unset. The measured native sum uses weights 1 / 1 / 0.04. Source
weights and buffers are hash-identical before and after the run.

The geometry readout is a **new diagnostic head**, not a policy fit or the historical
RSS auxiliary head: fixed ridge alpha=100 on all 2,220 corrected fit latent/geometry
rows, then frozen. Its standardized fitting MSE is 0.2644; no development selection
or held-out readout claim is made. Geometry gradients use standardized squared
error. No semantic/stage-head gradient is claimed.

Runtime: **92.4 seconds**, local RTX 4090 Laptop GPU. The vanished temporary native
environment was restored from the pinned package lock at
`artifacts/research_v2/native_runtime/`. The initial attempt to invoke the old
`/tmp` interpreter did not execute the diagnostic. The first actual native run
completed successfully. There were **zero policy optimizer updates, simulator
actions, scored rollouts, development/audit batch measurements or cloud jobs**.

## Limits and next steps

This is a small selected fitting sample, with two windows per episode and only two
flow draws. Evaluation mode disables dropout and fixes running buffers; it is not
train-mode replay. Groupwise raw gradients do not model Adam preconditioning,
clipping, repeated optimization, forgetting or closed-loop task success. Cosines
near zero are not proof of either harmlessness or harmful interference.

The diagnostics are now sufficient to **prepare**, rather than automatically run,
one matched pilot. See [the pilot preparation steps](next_steps/03_MATCHED_PILOT_PREPARATION.md):
keep the LeWAM core and encoder fixed, isolate action-history access from residual
action targets, preserve ordinary/rich controls and the frozen reference, and
instrument loss/gradient scales. Native wiring and a measured runtime/storage plan
must precede any policy training. Paid compute remains on hold.

Validation: **261 tests passed, 10 documented skips**, plus four targeted checks
in the restored native environment (overlapping tests). Hash checks, finite-gradient
arithmetic, native data/label/cache alignment, identical flow RNG progression,
untouched gradients and unchanged source weights passed. The two PNGs were inspected.

[Exact sample and contract](component_gradient_evidence/contract.json) ·
[All batch/seed measurements](component_gradient_evidence/results.json) ·
[Aggregated measurements](component_gradient_evidence/summary.json) ·
[Validation](component_gradient_evidence/validation.json).
Large diagnostic readout parameters remain outside Git in
`artifacts/research_v2/component_gradients_v1/`. The completed measurements must
not be repeated as pending work.
