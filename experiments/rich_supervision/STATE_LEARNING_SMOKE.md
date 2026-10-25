# Completed: see measured results

Both128-update variants completed successfully; the app is stopped and the25-cent
allowance consumed. Read [STATE_LEARNING_REPORT.md](STATE_LEARNING_REPORT.md).
The preparation/pending notes below preserve the protocol history, not current
authority to launch another run. No further paid compute is authorized.

# Tiny matched learning check — prepared, not run

Status2026-10-25: local contracts/tests and an unlaunched CPU runner are prepared.
**No new training, inference, rollout or paid job has run.** Native runtime
validation is pending: this workspace has no Torch/MuJoCo. Passing local NumPy
checks and Python compilation does not validate the native training loop.
The earlier approved25-cent wiring check is complete and its allowance consumed.
Paid execution requires a separate concrete resource budget; no automatic launch.

The question is narrow: can a small state adapter learn recorded TRAIN actions
through the native action path? A wiring pass establishes connectivity. This
check measures offline action learning; task success requires a later, separately
funded evaluation. It does not attempt to finish the whole study.

```mermaid
flowchart LR
    D[Same 16 recorded TRAIN windows] --> I[Image-only continuation]
    D --> S[Image plus physical-state continuation]
    I --> L[Compare fixed-noise action losses]
    S --> L
    H[8 adaptation-holdout windows] --> L
    L --> R[Report both curves and stop]
```

## Fixed comparison

| Item | Both variants |
|---|---|
|Initialization|Same completed Square ordinary checkpoint; fitting seed7|
|Model|Native encoder/backbone frozen in evaluation mode; same59→64→192 adapter|
|Trainable weights|Adapter and native `action_out.*` only|
|Input difference|Image-only gets zeros **after** state normalization; other gets causal state|
|Images|Same cached original202×202 center crops; histories t−1,t|
|Objective|Action-flow velocity masked MSE, native flow-time distribution|
|Excluded objective terms|World prediction and SIGReg; this is an action-only diagnostic|
|Slots|Zero clean-action and future-state slots, as in action deployment|
|Updates|128 per variant, batch8, AdamW learning rate0.001, weight decay0, gradient norm cap1|
|Matching|Identical batches and per-update flow noise/time; same initial adapter weights|
|Loss measurement|Before and every16 updates; fixed evaluation flow draws separate from training|
|Outputs|Small JSON losses, curves, hashes, exact per-window exposure; discarded model weights|
|Stop|After both variants or first error; no retries, rollout, saved checkpoint or next stage|

This freezes the full backbone, so failure would apply to this limited adapter/
output-head recipe. It cannot establish that the full architecture cannot learn.
Evaluation uses one fixed flow draw per window; it is a smoke check, not a robust
estimate of expected action error or deployed action-chunk error. There is one
fitting seed and no hyperparameter search. No outcome-based endpoint selection.

## Exact selected data

Selection is locked in [STATE_LEARNING_SELECTION.json](STATE_LEARNING_SELECTION.json)
from the original hashed120/30/50 split, before new learning outcomes. Whole
initial-state/trajectory duplicate groups remain together. Every chosen group is
in original TRAIN. No validation or test examples enter fitting or this check.

| Role | Episode | Length | Action-window starts |
|---|---|---:|---|
|Fit|demo_165|132|1,42,84,126|
|Fit|demo_57|114|1,36,72,108|
|Fit|demo_76|162|1,52,104,156|
|Fit|demo_8|160|1,52,103,154|
|Adaptation holdout|demo_14|152|1,49,97,146|
|Adaptation holdout|demo_61|152|1,49,97,146|

There are16 fitting windows and8 adaptation-holdout windows. The deterministic
128-update schedule gives **1,024 window presentations per variant**, with each
fitting window presented **49–80 times**. These are calculated schedule counts,
not completed training. Only these windows are training targets; this is not a
full-data pass. Each target has up to10 actions; the final raw terminal row is
excluded using the native dataset convention. Final selected windows have5 valid
actions. History never crosses an episode boundary.

State normalization uses only the32 history rows from the16 fitting windows;
contact/availability bits remain binary. Source action normalization is unchanged.
Both groups were already seen during source pretraining. “Holdout” means **held
out from this tiny adaptation fit**, not unseen generalization. Eight windows
from two episodes are not eight independent task situations.

## Alignment and unchanged-source gates

The runner restores the recorded prefix with the same `SquareRuntime.restore`
path as ordinary data preparation, observing before each logged action. It never
executes simulator actions. It checks current geometry against the cached row,
and both history frames against saved state/RGB/geometry identity hashes. It uses
cached RGB; it does not replace it with a different renderer's new images.

Checkpoint SHA256:
`9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`.
Config SHA256:
`44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b`.
Dataset SHA256:
`3d9d6cadfa9395c5b368c029582dd73f1d4f699c1d82f78f0875e9bded61e596`.
The existing Volume `lewam-rich-supervision-storage` holds source data, prepared
arrays and checkpoint; nothing bulky is added to Git. Dedicated project storage
is mounted at `/vol/lewam`; RLM resources remain separate.

The initial loss must match exactly across variants. After each fit, every native
weight/buffer except `action_out.*` must equal the pinned source. A durable
single-use output directory is created before data/model work. Partial receipts
remain if a gate fails. No automatic retry or stage expansion.

Prepared native entrypoint: `scripts/rich/check_state_learning.py` with required
`--storage`, `--selection` and a fresh `--output`. A launch wrapper is now prepared in `modal_state_learning_smoke.py`; its separate
approval record remains pending. Training runtime is unmeasured; the prior wiring
check's runtime is not a training-time estimate.

## Interpretation

Report both loss curves and exposure counts, even if the state variant does worse.
A lower fit loss shows memorization of these recorded actions. A lower adaptation-
holdout loss is preliminary evidence for action prediction within familiar data.
Neither is a robot success-rate improvement. Flat losses should trigger inspection
of this recipe before buying rollouts. A negative result cannot prove that richer
information is universally unhelpful. The completed RSS study's measured negative
result remains unchanged.


## Concrete execution proposal — approval pending

The user's “sure go ahead” followed a preparation handoff without a numerical
new budget. The existing paid-compute hold explicitly requires a concrete new
cap/scope. Therefore `STATE_LEARNING_APPROVAL.json` remains
`pending_explicit_budget`; no remote call has been submitted.

| Bound | Prepared launch |
|---|---|
|Separate proposed allowance|$0.25 for this single CPU learning check|
|Worker|One container, capped8 CPU cores and16GiB RAM; no GPU|
|Execution / startup|900s /600s; learning subprocess timeout840s|
|Compute estimate|$0.21048 at maximum startup+execution; $0.21076064 including2s idle|
|Rate source|[Modal pricing](https://modal.com/pricing), rechecked2026-10-25|
|Training|Exactly the two128-update variants already specified; no rollout or saved model|
|No expansion|No retry, waiting controller, next stage or reserve draw|
|Output location|Dedicated Volume `/results/rich_supervision/modal/state-information-learning-smoke-v1/`|

Estimate formula: `(900+600+2) × (8×0.0000131 +16×0.00000222)`.
This is a resource estimate, not an invoice or account-level spending cap. No
free credits are assumed. Existing image/Volume are reused; only small JSON/logs
are written. Existing storage costs are not attributed to this incremental run.
It may time out before both variants finish; any partial progress remains evidence,
and the wrapper forbids an automatic retry. An incomplete result is not a negative
learning result.

The local approval guard rejects pending/consumed approvals, the previous wiring
allowance, a GPU, extra updates, retries and broader resource bounds.20 local
contract tests pass; the Modal module safely imports without invoking a remote
function. After separate approval: commit/push the exact allowance, submit once,
verify the durable call started, read back exact results, stop only its app,
mark the one-run allowance consumed, and publish both loss curves locally.
No author-submission or larger study is covered by this proposal.


Execution approval2026-10-25: after the concrete25-cent proposal, the user said
“do it”. The separate one-run approval is recorded in STATE_LEARNING_APPROVAL.json.
Exactly the bounded CPU check above is authorized; no retry or automatic follow-up.
Earlier pending notes describe the pre-approval stage.
