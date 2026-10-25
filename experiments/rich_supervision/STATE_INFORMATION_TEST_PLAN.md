# Test richer student inputs: free preparation, paid execution on hold

Status2026-10-25: local checks and the single approved CPU-only native wiring
preflight are COMPLETE. Two recorded TRAIN histories passed exact zero-adapter
action equivalence, nonzero adapter/input gradients, action sensitivity after a
temporary adapter perturbation, masking and unchanged source weights. The app is
stopped with zero own containers and evidence has been archived/read back.
No optimizer updates, simulator actions or deployable checkpoints were produced.
See [measured result](STATE_INFORMATION_PREFLIGHT_REPORT.md). The$0.25 one-run
allowance is consumed; future paid jobs remain on hold.
The completed RSS correction study and its negative result remain unchanged.

## Question and permitted conclusion

Does a specified bundle of current simulator observations improve native LeWAM
continuation under a matched protocol? This tests a **state-assisted variant**,
not the original image-only observation architecture. The native visual encoder,
MoT/action network and action convention remain unchanged; an explicit small
state-to-history adapter is added. Training-only geometry targets are a different
condition and must not be described as extra deployment observations.

Failure can only rule out a chosen effect size under this feature bundle,
data/initialization/training/tuning protocol. It cannot prove that every form of
richer information is useless or that the architecture lacks representational
capacity. A wiring failure is an implementation result, not a performance result.

## Precisely specified observations

Version `square-physical-state-v1`:59 floating-point features per observation.

| Slots | Contents |
|---|---|
|0–8|Nut relative to hand: translation plus first two rotation columns|
|9–17|Nut relative to peg: same representation|
|18–26|Hand relative to peg: same representation|
|27–33 /34–40|Seven arm joint positions / velocities|
|41–42 /43–44|Two gripper joint positions / velocities|
|45–47 /48–50|Last three causal grasp flags / availability masks|
|51–57 /58|Previous executed raw action / availability mask|

The native image and state histories align at exactly t−1,t. Grasp flags are the
current and preceding two contacts; previous action is strictly t−1. Episode-start
padding and reset masks match the native policy. Normalize continuous features
using approved TRAIN episodes only; keep masks/contact bits binary. Logged steps
must be read before their corresponding target action. No labels, future images,
future states/actions, success flags, teacher phase, waypoint indices or reference
demonstrations enter observations. This is a physical-state bundle, not a promise
to replicate all private teacher-controller memory.

Local code rejects unknown fields, invalid rigid rotations, nonfinite data,
invalid action ranges, skipped/duplicated steps and cross-episode history. Future
dataset integration must bind those fields to original per-frame IDs and hashes;
schema checks alone cannot prove the raw extractor is correct.

## Minimal engineering check before learning

```mermaid
flowchart LR
    I[Two camera frames] --> E[Frozen native visual encoder]
    E --> H[Native history latents]
    S[59 causal physical-state features] --> N[TRAIN-only normalization]
    N --> A[Small zero-initialized adapter]
    H --> F[Add aligned history residual]
    A --> F
    F --> M[Existing LeWAM action pathway]
    M --> P[Predicted actions]
```


`StateConditioner` maps59→64→native z_dim and adds the residual to matching visual
history latents, which already have an allowed attention path to actions. The
final adapter layer starts at zero, preserving image+state source behavior
exactly. Padded history residuals are masked. The immutable54-file native source
snapshot is not edited. State-only input is an optional diagnostic and has a
different starting behavior; it is not a fair source-warm-start performance arm.

The prepared CPU-only preflight reads two recorded TRAIN histories and the pinned
source checkpoint. It runs no simulator action and no optimizer update. It checks:

1. Exact source action predictions with the zero adapter and identical flow noise.
2. Nonzero gradients to the final adapter layer at initialization. Gradients to
   earlier adapter layers/inputs may correctly be zero at this zero initialization.
3. After a discarded temporary nonzero adapter perturbation, nonzero input
   gradients and changed native action outputs when state is ablated.
4. No influence from masked history features and no source-weight/buffer change.
5. TRAIN-only extraction, feature/history/image row alignment and normalization.

No deployable model is saved. Passing proves a usable computational path; it does
not establish learnability, success improvement or a minimal training budget.
Failing stops dependent work and preserves the receipt; there is no automatic retry.

## Approved cost for ONLY that preflight

Prepared entrypoint: `modal_state_information_preflight.py`.

- One CPU worker;8CPU/16GiB; **no GPU**;900s execution and600s startup maximum.
- Requested-resource estimate: `(900+600)×(8×0.0000131+16×0.00000222)` = **$0.21048**
  using [Modal function rates](https://modal.com/pricing) rechecked2026-10-25. This is not an invoice or account cap.
- Proposed isolated preflight allowance **$0.25**, including tiny JSON evidence;
  reuse existing image, volume and checkpoint. No bulk egress or new persistent
  dataset. No waiting cloud controller, deployment, training or evaluation campaign.
- The entrypoint refuses submission while its explicit approval file is absent.
  The user explicitly approved this single preflight on2026-10-25; its approval
  receipt is now recorded. This does not
  authorize an unpriced training/confirmation campaign or spending the$40 reserve.
- After any approved preflight, read back its exact call result and stop only that
  new app. If an outcome is ambiguous or the bound is exceeded, do not resubmit.

## Later pilot, only if funded separately

Use existing ordinary TRAIN examples first, with two matched variants: image-only
sham state adapter (zeros after normalization) and image+real-state adapter. Same
source checkpoint, parameterization, trainable parameter names, data, update
budget, crops, optimizer and noise. Start with frozen visual/backbone weights and
train the adapter/action output subset in both conditions. This bounds compute and
preserves source features; it tests that subset only, not arbitrary full-network
training. A fixed tiny TRAIN memorization check precedes any whole-data fit.

Use development-only tuning with equal opportunities per variant. A priori
state-zero/shuffled TRAIN-bank input interventions on development can check whether
the trained policy relies on information rather than a constant adapter change.
Only if this earns a clear development improvement should we price a larger
study. No automatic stage expansion. Corrections versus ordinary data, more
modalities and state-only learners are additional questions, not free extra arms.

The30 existing development starts are already exposed and may support exploratory
pilots. All50 RSS confirmation starts and legacy tests are opened: never call them
fresh confirmation again. Any final claim needs separately frozen new starts,
multiple fitting seeds, common action-noise seeds and an explicit evaluation
budget. Retain every attempted run; no confirmation-driven retuning or seed picking.

## Statistical decision before final evaluation

Predefine the minimum useful gain, initially+5 percentage points. Pair outcomes
by starting situation and cluster all fitting/noise repeats within each situation.
A frozen pretrained source is a reference; the primary input-effect contrast is
**state-assisted continuation minus matched image-only continuation**. Equal
adaptation controls isolate the input bundle from optimizer/model changes.

For a prespecified paired interval [L,U], in probability units:

- L≥0.05: support a gain of at least five points under the protocol.
- U<0.05: rule out a five-point gain under the protocol.
- Otherwise: inconclusive about that practical threshold.
- Separately record L>0: a small positive gain may exist even when U<0.05. Such a
  result must never be described as “information cannot help.”

Report decreases and all seeds. Estimate needed independent-case count/precision
before agreeing to a final run budget;50 situations cannot automatically give a
narrow enough interval. A small low-cost pilot cannot establish a universal
negative claim. If estimates remain noisy, report inconclusive rather than
buying repeated batches until a preferred conclusion appears.

## Current handoff

Implemented:59D causal schema, TRAIN-only normalization, zero adapter prototype,
statistical classification and local unit tests. Completed: CPU native wiring
check on two TRAIN histories, archive readback and exact-app shutdown. Pending:
full saved-data extraction/alignment, training/inference integration, pilot and
fresh confirmation. No new performance result is claimed. The single$0.25 CPU wiring preflight completed successfully; its allowance is
consumed. No additional preflight, training or confirmation campaign is authorized.


Local continuation2026-10-25: the [tiny matched action-learning protocol](STATE_LEARNING_SMOKE.md),
frozen TRAIN selection, NumPy contracts and native runner are prepared.19 local
tests pass; the runner compiles but has not run in Torch/MuJoCo. No paid job,
optimizer update or rollout was launched. A separate concrete execution budget
and native runtime validation remain pending.


Completed continuation: the separately approved25-cent CPU learning smoke finished
both128-update variants. Fitting losses decreased, adaptation-holdout losses
increased; no rollout was warranted or executed. See
[STATE_LEARNING_REPORT.md](STATE_LEARNING_REPORT.md). Both one-run allowances
are now consumed; further paid compute remains on hold.
