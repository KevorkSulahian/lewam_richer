# Approved completion allowance supersedes the initial proposal

2026-10-25: the user explicitly said “go even higher if needed so it doesnt stop
after we spend money”. The same four-fit scope is now authorized with a bounded
**$2 total allowance**, **10,800s total CPU execution** plus600s startup. One
8CPU/16GiB worker, no GPU or automatic retry/next stage. Maximum configured
compute estimate including2s idle: **$1.59992864** at the previously checked rates;
this is not an invoice or account-level cap. Keep the allowance bounded even if
an interruption or failure occurs. No further user confirmation is required for
this scoped launch.

For recoverability, atomically save the trainable weights, adapter, optimizer,
coverage, source/data/config hashes and fixed-schedule position after each whole
pass. Retain only the latest snapshot per condition under `flexibility/recovery/`
on the dedicated project Volume. Reload/verify every saved snapshot immediately.
The parent commits Volume progress periodically and at subprocess completion.
There is no automatic resume/retry; if infrastructure interrupts the run, an audited
continuation can reuse saved complete-pass boundaries instead of discarding all
training. Recovery snapshots are not promoted or exported as a deployed policy.
Earlier “no checkpoint” wording below means the original pre-approval proposal;
recovery-only snapshots are now explicitly permitted for this completion scope.

The following one-hour/$0.75 pending notes retain the initial proposal history.
The current authority is STATE_FLEXIBILITY_APPROVAL.json and this update.

# More TRAIN examples, with a matched final-transformer-block comparison

Status2026-10-25: **implementation prepared; no paid job launched**.26 local
NumPy contract tests pass, native/Modal scripts compile, and the Modal module
imports without invoking remote functions. Torch/MuJoCo execution of this new
runner is untested locally. The previous smoke completed and is not being rerun.
A separate **$0.75 allowance** for this whole bounded check is proposed below;
`STATE_FLEXIBILITY_APPROVAL.json` remains pending explicit budget approval.

## Question

Does allowing the final native transformer block to adapt make physical-state
inputs more useful for action prediction, when compared on substantially more
distinct TRAIN examples? Model width/depth stays unchanged. Every fit starts
from the same completed ordinary Square checkpoint; none starts from scratch or
from the discarded weights of the tiny smoke.

Changing data size and freezing simultaneously would confound the explanation.
Therefore include the corresponding frozen-backbone pair on the same expanded
data. These are four small offline diagnostic fits, not four robot-evaluation
campaigns or the earlier deferred semantic four-arm study.

| Condition | Images | Physical state | Allowed native updates |
|---|---|---|---|
|frozen_image_only|Yes|Zeros after normalization|Action output head|
|frozen_image_state|Yes|59 causal features|Action output head|
|block_image_only|Yes|Zeros after normalization|Action output head + final block|
|block_image_state|Yes|59 causal features|Action output head + final block|

All four also train the identical59→64→192 state adapter. Frozen image-only has
a trainable sham adapter with constant input, giving each input comparison the
same parameter count. Within each freezing condition, trainable parameter names,
starting weights, optimizer groups, inputs, update count and random draws match.
The block pair intentionally has more trainable native parameters than the frozen
pair, while total model size is unchanged.

```mermaid
flowchart TD
    D[80 original TRAIN demonstrations<br/>960 fitting windows] --> F[Frozen-backbone pair]
    D --> U[Final-block-trainable pair]
    F --> FI[Images only]
    F --> FS[Images + state]
    U --> UI[Images only]
    U --> US[Images + state]
    H[20 other TRAIN demonstrations<br/>240 adaptation-holdout windows] --> C[Same four fixed flow draws]
    FI --> C
    FS --> C
    UI --> C
    US --> C
    C --> R[Compare input effects and their interaction<br/>Preserve all outcomes and stop]
```

## Fixed data and exposure

[STATE_FLEXIBILITY_SELECTION.json](STATE_FLEXIBILITY_SELECTION.json) locks80 fit,
20 adaptation-holdout and20 unused original TRAIN episodes. Whole initial-state/
trajectory duplicate groups remain together. Group ordering uses a deterministic
hash independent of outcomes. All six episodes used by the earlier tiny smoke
are excluded from this adaptation holdout. They may be in fit or reserve.
No original validation or test examples are used for learning or scoring here.

Choose12 evenly spaced starts per episode, each with real t−1,t histories and
at least5 valid action targets. Use the native ten-action chunk and terminal-row
mask. There are **960 fitting windows**,60 times the earlier16, from **80 distinct
demonstrations**,20 times the earlier4. The holdout has240 windows from20 episodes.
Windows overlap and are not independent robot situations.

Every fit completes **10 whole passes over its960 selected windows**: batch16,
60 updates/pass, **600 updates and9,600 window presentations per fit**. Every
selected window is presented exactly10 times. The complete four-fit check has
2,400 optimizer updates and38,400 window presentations. These are planned counts;
none has executed. This does not cover every eligible action start or every one
of the original120 TRAIN episodes.

All these episodes were seen during original source pretraining. “Held out” means
held out from these four adaptation fits; it is not fresh task generalization.
The four fits share one fitting seed7. Earlier smoke results are historical
context, not the data-size-matched frozen control for this experiment.

## Training and evaluation

- Freeze the camera encoder and all earlier transformer blocks. Keep every
  condition in evaluation mode to disable dropout and preserve BN buffers while
  gradients remain enabled for the explicitly allowed parameters. This is a
  controlled action-learning diagnostic, not full native-policy training.
- Train `action_out.*` and the same adapter in every condition. In the block
  conditions additionally enable `blocks.3.*`, dynamically checked against the
  pinned four-block source. The final block contains several token streams;
  parameters that do not participate in action loss may correctly have no gradient.
- AdamW: adapter/output LR0.0001, final-block LR0.00001 when enabled;
  weight decay0.0001; global gradient norm cap1. Same rates within each matched
  input pair, with no hyperparameter search or outcome-driven extension.
- Preserve the source action normalization. Fit state statistics on the1,920
  history rows from the960 fitting windows only, leaving availability/contact bits
  binary. Image-only receives zeros after normalization.
- Keep the earlier diagnostic's action-flow-only objective, with zero clean/future
  slots as in action deployment; no world-prediction or SIGReg loss. Match the
  native flow-time distribution. Identical per-update flow/noise draws across fits.
- Measure at passes0,2,4,6,8,10 using **four fixed flow draws per window**, independent
  of training noise. Evaluate all240 holdout windows and a fixed128-window probe
  of the960 fitting windows. Label the probe explicitly; it is not full TRAIN loss.
  Also record stochastic training loss for each whole pass.
- Primary endpoint is pass10, chosen before outcomes. Keep every earlier curve
  point; do not select a favorable endpoint or fitting seed after inspecting it.

Define lower-loss-is-better contrasts on the same20 holdout episodes:

`frozen input effect = frozen_state − frozen_image`

`unfrozen input effect = block_state − block_image`

`interaction = unfrozen input effect − frozen input effect`

The interaction tests whether unfreezing changes the input effect under this
fixed recipe. A negative interaction alone is not enough: image-only could have
become worse. Inspect whether state-assisted unfreezing also beats its unchanged
source, its matched image-only condition and its frozen-state control. Report all
comparisons and per-episode losses, including decreases. Any later paired interval
must cluster windows/noise draws within these20 episodes and be labeled conditional
on one fitting seed and familiar source data; no universal capacity or task-success
claim is licensed. No result automatically authorizes another stage.

## Gates and evidence

Reuse the previously checked physical-state extractor and original restore path.
Each selected history must match recorded state/RGB/geometry identity hashes;
current geometry must exactly match the cached preparation row. Restore prefixes
before actions and record previous raw actions without executing simulator actions.
No new renderer output replaces cached camera inputs.

Before fitting: verify all54 immutable upstream files, source checkpoint/config/
dataset SHA256, split/selection, exactly equal initial losses for every evaluation
draw, and identical initial adapter hashes. Encode images in bounded batches16;
cache only frozen latents, normalized causal features, targets/masks on the project
Volume. This avoids loading all image activations at once.

During/after fitting: require exact full-pass coverage, finite gradients, nonzero
final-block gradients and changed final-block weights in unfrozen conditions,
unchanged forbidden native parameters/buffers, and shared batch-order hashes.
Record actual trainable names rather than claiming every final-block stream must
change. Preserve partial progress if a gate or time limit fails. No retry.

Source checkpoint SHA256:
`9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`.
Source state SHA256:
`db2211805ed63a3028b765404ce7b2b1af469ade608d718a9428b3313cec6fa3`.
Config SHA256:
`44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b`.
Dataset SHA256:
`3d9d6cadfa9395c5b368c029582dd73f1d4f699c1d82f78f0875e9bded61e596`.

Dedicated Volume `lewam-rich-supervision-storage`, mounted `/vol/lewam`:
`/results/rich_supervision/modal/state-flexibility-v1/`. Store cached input arrays
there; keep them, datasets, checkpoints and logs out of Git. Retain small hashes,
curves and source receipts in Git. Discard fitted model weights after hashing;
no deployable checkpoint or closed-loop rollout is produced. RLM resources remain
untouched. Previous completed checks/studies stay unchanged.

## Concrete spending proposal — approval pending

| Resource / scope | Hard configuration or proposed allowance |
|---|---|
|Separate allowance|**$0.75 for the entire four-fit check**|
|Worker|One CPU worker capped at8 cores/16GiB; no GPU|
|Total execution limit|3,600s for extraction and all four fits combined|
|Startup allowance|600s; scaledown2s; subprocess timeout3,540s|
|Requested-resource estimate|**$0.58962464**, including maximum startup/execution/idle|
|Retries / automatic follow-up|0 / none|
|Simulator actions / robot evaluations|0 / none|

Formula: `(3600+600+2) × (8×0.0000131 +16×0.00000222)` using
[Modal rates](https://modal.com/pricing), rechecked2026-10-25. This estimate is not
an invoice or an account-level spending cap; no free credits are assumed. Reuse
the existing image/data/Volume and write only modest derived arrays and receipts.
Existing storage charges are not attributed to this incremental run.

Duration is unmeasured; success within the bound is not guaranteed. If it times
out, retain partial results and stop. An incomplete four-fit comparison cannot
answer the interaction question. No automatic retry, GPU substitution, new data
collection, full-network fit, task-success inference or budget-reserve draw.

Prepared launch: `modal_state_flexibility.py`; native runner:
`scripts/rich/check_state_flexibility.py`. The approval validator rejects pending,
consumed, old or broader authority before any function submission. No paid job
has been submitted. The user's request authorizes preparation, but the prior
paid-compute hold still requires explicit approval of this newly priced scope.

After budget approval: commit/push exact allowance and source hashes, submit once,
verify actual startup, then use `scripts/rich/finish_state_flexibility.py` to read
back receipts, stop only the new app and consume the allowance. Completion does
not depend on a local waiter to keep the detached worker alive. Report the four
curves and matched contrasts visually from saved evidence; no cloud report job.
