# Unfreezing lowered fitting loss without improving held-out action loss

**Completed,2026-10-25:** both missing final-block fits finished10 full passes.
Together with the two preserved frozen-backbone fits, all four conditions are
now complete. Unfreezing improved fitting loss, but its final mean action loss
on the adaptation-holdout examples was slightly worse. The paired uncertainty
intervals do not establish an input benefit or an interaction with unfreezing.
This test did not demonstrate that final-block freezing was the missing fix.

![Measured learning curves](figures/state_flexibility_recovery/learning_curves.svg)

The vertical scale is explicitly zoomed to show small changes. Lower loss is
better; left is a fixed128-window fitting probe, right is the240-window adaptation
holdout. Their absolute levels describe different examples, not relative task
difficulty. These are normalized action-flow losses, **not robot success rates**.

| Condition | Final fitting-probe loss | Final adaptation-holdout loss | Provenance |
|---|---:|---:|---|
|Images, backbone frozen|0.303074|0.300978|Reused completed fit|
|Images + state, backbone frozen|0.301843|0.300840|Reused completed fit|
|Images, final block trainable|0.299516|0.301087|New missing-pair fit|
|Images + state, final block trainable|0.298801|0.301133|New missing-pair fit|

Shared unadapted source holdout loss was0.302043. Across all four final variants,
the mean held-out losses span only0.000293, about0.10% of their level. This narrow
observed range is not an equivalence test or a robot-success improvement claim.
The two frozen controls still trained their adapter/output head; “backbone frozen”
does not mean that those controls had no updates.

## What the matched comparisons say

![Paired episode contrasts](figures/state_flexibility_recovery/paired_contrasts.svg)

| Fixed pass10 contrast | Mean loss difference | Exploratory95% paired interval |
|---|---:|---:|
|State minus images, frozen backbone|−0.000138|[−0.000649,+0.000378]|
|State minus images, final block trainable|+0.000046|[−0.000300,+0.000416]|
|Change in the input effect after unfreezing|+0.000184|[−0.000048,+0.000428]|

For the first two rows, negative favors state. For the interaction, negative would
mean unfreezing favored the state-input contrast. All intervals include zero.
The intervals resample20 whole episodes20,000 times, retaining their windows and
noise draws together. They are conditional on this one fitting seed and familiar
source data; they do not cover fitting-seed variability or fresh robot situations.
No favorable endpoint or fitting seed was selected after viewing results.

There were80 fitting demonstrations/960 selected windows and20 adaptation-holdout
demonstrations/240 windows, all from original TRAIN. Each fitting window was seen
exactly10 times per condition:600 updates/9,600 presentations each. Earlier tiny-
smoke episodes were excluded from this adaptation holdout, but **all episodes
were already seen in source pretraining**. Four fixed evaluation flow draws were
used per window; fitting noise/order/crops/normalization matched across conditions.

The final block had nonzero gradients and its weights changed in both new fits.
All forbidden native weights/buffers stayed identical. The encoder/earlier blocks
remained frozen. The model size, source checkpoint and small input adapter stayed
unchanged. This was action-flow-only optimization, omitting native world/SIGReg
terms and using evaluation mode to keep dropout/BN behavior controlled.

This supports a narrow conclusion: more trainable flexibility in the final block
helped fit the selected examples without demonstrating better held-out prediction
under this recipe. It cannot prove that richer information is useless, that the
full architecture is too small, or that full-network adaptation/another fusion
method would fail. No robot-success inference was executed or model promoted.

## Repair and preservation

The original attempt remains recorded as failed before either final-block fit.
Recovery used the exact old feature cache and both completed frozen result files,
with hashes pinned in [STATE_FLEXIBILITY_RECOVERY_INPUTS.json](STATE_FLEXIBILITY_RECOVERY_INPUTS.json).
No simulator extraction, rendering, encoder re-extraction or completed fit was
repeated. The two new fits each started from the original source checkpoint,
not from their control's final weights or a partially trained state.

Before any new optimizer update, the identical source model was evaluated with
final-block gradient flags off/on/off. Repeated frozen forwards were bitwise
identical. Toggling trainability changed individual losses by at most
**2.3841858e-7**, with unchanged model-state hashes. Prior-to-current frozen loss
values differed by at most3.5762787e-7. All differences passed the prespecified
absolute5e-7+relative2e-6 loss tolerance. This reproduced tiny trainability-
associated numerical changes; the exact underlying PyTorch kernel was not
identified. Checkpoint/input/config/source hashes remained exact. The repair
changed the numerical guard, not the measured target, training recipe or endpoint.

Source checkpoint SHA256:
`9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`.
Recovery code commit: `c4ca53638c4a0fc67a59f5eb1d9f0236af886460`.
The [recovery protocol](STATE_FLEXIBILITY_RECOVERY_RUN.md),
[numerical diagnostic](evidence/modal/state-flexibility-recovery-v1/flexibility/numerical_parity.json)
and [combined results](evidence/modal/state-flexibility-recovery-v1/flexibility/summary.json)
retain all values and hashes. Original failed-attempt receipts/source are unchanged.

## Completion and cost boundary

Exact recovery app `ap-yuD4SSeQE3HifJeLIx7zJE` is **STOPPED with zero own containers**;
call `fc-01M5T43REKWXNJ8TAXGBVZY5NW` completed. The inner load/diagnose/fit timer
was68.8s; it excludes process imports and is not an account-billing duration.
The$0.75 recovery allowance is consumed. No invoice was retrieved and no exact
spend is claimed. Both the original and recovery apps are stopped; further paid
compute is on hold. No GPU, robot rollout, automatic retry or next study ran.

The22 cloud evidence files were downloaded and SHA256 checked. The readback receipt
was uploaded to the dedicated Volume and read back byte for byte, SHA256:
`dd2e7293ee8e01c4e93e5325c29251abe7c9f3865a1e56806362c3d557db0622`.
Cloud root on `lewam-rich-supervision-storage`:
`/results/rich_supervision/modal/state-flexibility-recovery-v1/`.
Original cache/completed weights remain at the original run's recorded locations;
new complete-pass recovery weights/optimizer states remain under this run's
`flexibility/recovery/`. Full logs are on that Volume and outside Git locally at
`../artifacts/state_flexibility_recovery/flexibility.log`. RLM resources were untouched.

Scientific figures were generated locally with Matplotlib, checked against the
saved numerical evidence and visually inspected. The verification checks include
JSON hashes, episode aggregation, fixed coverage/order, endpoints and snapshot
metadata; they do not re-execute the raw-state extractor or robot evaluation.
