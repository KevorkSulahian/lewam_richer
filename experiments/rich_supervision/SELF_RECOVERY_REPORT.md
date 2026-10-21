# Frozen-policy recovery source

**Measured:** 5/8 training demonstrations qualify; the required minimum is four. The recovery-source gate passed. Frozen P remains unchanged. These attempts test a source
of training actions, not whether a newly trained model is better.

![All fixed recovery attempts](figures/self_recovery_attempts.png)

| Fixed case | Sustained successful attempts |
|---|---:|
| 70007 · control | 6/8 |
| 70007 · disturbed | 3/8 |
| 170007 · control | 8/8 |
| 170007 · disturbed | 4/8 |

The qualifying IDs are episode_00001, episode_00003, episode_00005, episode_00007, episode_00008.
Eight training demonstrations are reused at two flow seeds; there are not sixteen
independent demonstrations. Each disturbed attempt must also have a successful
same-seed control, at least 5mm actual end-effector displacement, finite bounded
actions, no success during disturbance and three consecutive native success flags.
The minimum of four distinct training demonstrations was fixed before launch.

This source is **success-filtered self-imitation**: the original frozen P policy
generates the actions, and actual simulator outcomes determine eligibility. It is
not a stronger independent expert. Demonstration-local disturbance recovery is
different from correcting actual learner-visited failures. Earlier validation
diagnostics guided the targeted stage, and original P pretraining saw the full
demonstration pool. No unseen-generalization claim or sealed-test evaluation.

## Recorded inference

The [local player](http://127.0.0.1:4184/) includes all 32 recorded attempts.
This example uses the first fixed training ID and first declared seed, regardless
of outcome. Controls and disturbed continuations start at the same saved state;
disturbed recordings include four extra actions. Videos retain every fourth action
at 5fps plus success/final frames. Playback aligns recording time, not task stage.

![First fixed demonstration: control and disturbed](figures/self_recovery_first_demo.gif)

## Protocol and verification

The native policy performs image normalization, history handling, chunk prediction
and action denormalization using the original P statistics. Both cases begin with
empty policy history; no live state is restored after an attempt starts. Collection
uses native segment-pose controller synchronization and clipped [-1,1] actions;
raw proposals and every clipped component are retained. This differs from the
preceding scripted controller's nullspace reference and from scored native evaluation.

All 32 trace/video/noise artifacts were read back and hashed independently. Live
pre-action RGB, states, raw/executed actions, disturbance masks and post-action
native flags align. Source state/image identity and noise-seed equality hold in
each pair. Five canonical tests passed without skips, including native image,
history, action-unit, reset and negative-stride transport checks. All 54 protected
native source files match. The initial image-layer rejection and pre-inference
negative-stride failure remain preserved separately; neither produced an outcome.

Source: [independent verification](evidence/modal/self-recovery-20261021-v1/self_recovery_v2/comparison.json)
and [fixed run contract](SELF_RECOVERY_RUN.md). The first worker and corrected worker
are separate immutable outputs. No quality threshold or scored result changed.
Raw arrays, images and videos live on Modal Volume `lewam-rich-supervision-storage`,
`/results/rich_supervision/modal/self-recovery-20261021-v1/self_recovery_v2/feasibility/`.
The retained requested-function resource proxy, including the initial worker, is
recorded in the final artifact receipt; it is not an invoice and excludes build,
startup, storage and egress. Final readback/shutdown checks are reported separately.
