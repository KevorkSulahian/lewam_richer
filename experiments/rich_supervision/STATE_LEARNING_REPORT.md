# The tiny state-input fit learned its examples but did not transfer

**Measured,2026-10-25:** both matched128-update CPU fits completed. Physical state
lowered final fitting loss slightly more than image-only, but increased error
on the examples held out from this small adaptation fit. This is an overfitting
signal under this recipe, not evidence to buy a robot rollout campaign.
The new input path works; a benefit to task success remains unestablished.

![Measured action-learning curves](figures/state_learning/learning_curves.svg)

The left panel measures the same16 fitting windows throughout training; the
right measures8 windows from2 separate original TRAIN episodes. Every loss is
computed with fixed evaluation flow noise separate from per-update training
noise. Lower is better. These are normalized action-flow prediction losses,
**not success percentages or errors in physical distance**.

| Measured quantity | Images only | Images plus physical state |
|---|---:|---:|
|Fitting loss before updates|0.345724|0.345724|
|Fitting loss after128 updates|0.294773|0.285790|
|Fitting error reduction|14.7%|17.3%|
|Adaptation-holdout loss before updates|0.198215|0.198215|
|Adaptation-holdout loss after128 updates|0.245363|0.268772|
|Adaptation-holdout error increase|23.8%|35.6%|

The state variant's final adaptation-holdout loss is **0.023409 higher, or9.5%
higher**, than the matched image-only variant. Both variants' holdout losses are
already above their source baseline at the first16-update measurement, and remain
above it at every recorded endpoint. No favorable endpoint was promoted.
The two panels contain different examples, so their absolute levels should not
be interpreted as a direct train-versus-holdout difficulty comparison.

## What was actually trained

Both copies started from the same completed Square ordinary checkpoint. The native
visual encoder and transformer backbone stayed frozen in evaluation mode. Only
the identical state adapter and native action output head were updated. Image-only
received zeros after state normalization; image-plus-state received59 causal
physical-state features. Source action normalization, crops, batch ordering,
optimizer, flow-time/noise schedule and initial adapter weights matched exactly.
Initial losses were identical in both conditions.

Both fits executed128 updates with batch8: **1,024 fitting-window presentations
per variant**, with the same exact per-window counts ranging49–80. This repeats
the selected examples, not the full120-episode training dataset. The state
normalizer used only32 history rows from the fitting windows. Saved source,
state, configuration, per-frame input and final discarded-weight hashes remain
in the evidence. All native weights/buffers outside the permitted output head
passed the unchanged-source check; all54 upstream files passed remote verification.

See the [fixed protocol](STATE_LEARNING_SMOKE.md) and
[frozen selection](STATE_LEARNING_SELECTION.json). The model weights were
intentionally discarded; no deployable checkpoint was saved.

## What this result can and cannot establish

The earlier wiring check proved that state can reach the native action pathway.
This new check shows that this small optimization recipe can lower recorded-action
fit loss. The state-assisted condition fits slightly better at the fixed endpoint,
but transfers worse on this tiny adaptation holdout. There was no trained-input
ablation, so this does not independently establish which state fields were used.

Both the fitting and adaptation-holdout episodes were seen in source pretraining.
There is one fitting seed,4 fitting episodes and2 holdout episodes; windows from
one episode are correlated. Evaluation uses one fixed flow draw per window,
without uncertainty estimates or a multi-draw action-error study. The objective
is action-flow loss only, omitting native world/SIGReg terms; most model parameters
are frozen. This is a learnability smoke, not a full native training reproduction,
fresh generalization study or robot success evaluation.

It cannot prove that richer information is useless, that the architecture cannot
learn, or that more training would help. It does not isolate tiny data coverage,
learning rate, state normalization support and restricted trainable capacity as
causes. The observed holdout deterioration argues against simply extending this
same fit or spending on rollouts now. Preserve it as bounded negative evidence
alongside the completed RSS study; it does not change those study scores.

## Execution, preservation and cost boundary

- Exact app: `ap-5PpX6HixL1wfaIeLIfPGyz` — **STOPPED, zero own containers**.
- Exact call: `fc-01M5SEJVBZFVVEYM3TZGH4871V`.
- Submitted source commit: `f10834c6d656ec4e02ae5d301fb3ae06bc903ee5`.
- Logged subprocess duration87.3s, including imports; inner data/learning timer66.8s.
- GPU requested: none. Simulator actions/closed-loop rollouts:0. Retries:0.
- The separately approved$0.25 allowance is consumed. No additional spending is
  authorized. The account invoice was not retrieved; the allowance is not actual
  measured spending. Broader paid compute remains on hold.

Ten cloud evidence files were downloaded and SHA256 checked. Small JSON receipts
are tracked under [evidence/modal/state-information-learning-smoke-v1](evidence/modal/state-information-learning-smoke-v1/).
The full log stays outside Git at `../artifacts/state_learning/learning.log` and
on the dedicated `lewam-rich-supervision-storage` Volume at
`/results/rich_supervision/modal/state-information-learning-smoke-v1/`.
The readback receipt was uploaded there and read back byte-for-byte; its SHA256 is
`43da8998be96a1957bcf995e26097c02dcefd3be878625f63ab23a4537a398da`.

The first local downloader failed on leading-slash normalization after it had
already stopped the app. Only that local no-ML reader was repaired/rerun; the
successful cloud check was not retried. Its failure/repair receipt is preserved.
RLM jobs, volumes and budget ledgers were untouched.

The scientific figure was rendered locally with Matplotlib, checked against its
source values and visually inspected. Reproduce it with
`scripts/rich/report_state_learning.py` in the existing SDK/plotting environment.
Verification includes all downloaded JSON hashes, both curves/endpoints, exact
coverage counts and the app shutdown receipt; it does not rerun state extraction
or claim an independent robot evaluation.
