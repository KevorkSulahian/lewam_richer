# Missing-pair continuation, preserving the original failed attempt

User authorization:2026-10-25 “do it”, after the explicit proposal to repair the
numerical check and run only the missing pair using saved data/completed fits.
Fresh run ID `state-flexibility-recovery-v1`; original `state-flexibility-v1`
remains failed/incomplete with its allowance consumed. No old claims or receipts
are reset. Current bounded recovery allowance is **$0.75**, CPU-only, for the
same study completion scope previously granted a$2 envelope. No further study
or automatic retry is authorized.

## Unchanged experiment

Reuse **both** completed frozen-backbone fits at10 passes/600 updates. Never
retrain them. Train only `block_image_only` and `block_image_state`, each10 full
passes over the same960 selected windows from80 original TRAIN episodes, with
exactly600 updates. Reuse the same240 adaptation-holdout windows from20 other
TRAIN episodes,128-window fitting probe, normalization, four fixed evaluation
flow draws, optimizer, rates, weight decay, batch order and training noise.
All source-pretraining exposure and one-fitting-seed limitations remain.

The final transformer block, native action output and adapter can learn in the
two missing fits. The image encoder and earlier blocks remain frozen. The
objective remains action flow only; no model-size, full-network, robot-success
or universal-information claim is added. See the original
[locked protocol](STATE_FLEXIBILITY_RUN.md).

## Preserve and reuse, rather than repeat extraction

`STATE_FLEXIBILITY_RECOVERY_INPUTS.json` pins exact SHA256 hashes for the old
`inputs.npz`, `data.json`, completed result JSONs, recovery metadata and both
completed-fit recovery checkpoints. Load the old cached visual embeddings,
normalized causal state features, targets and masks directly. Check every array's
shape and content hash. No simulator construction, restoration, rendering or
encoder re-extraction is needed. Reuse the original completed-fit JSONs byte for
byte; they enter the final four-condition comparison as reused evidence.

Original storage on `lewam-rich-supervision-storage`:
`/results/rich_supervision/modal/state-flexibility-v1/flexibility/`.
New records/snapshots go only under:
`/results/rich_supervision/modal/state-flexibility-recovery-v1/`.
Recovery snapshots and caches stay outside Git. Small JSON provenance, diagnostics,
curves and combined results are retained in Git. RLM resources stay untouched.

## Numerical gate before ANY new optimizer update

The original `np.array_equal` loss gate rejected values differing around1e-7
before the first final-block fit. An identical checkpoint's weights were already
verified exactly, but the original failure did not record the full discrepancy.
Do not assume the underlying numerical mechanism is proven.

In the native CPU runtime, evaluate the identical source model, identical cached
inputs and identical zero adapter with final-block gradients **off, on, off**.
Require source-state hashes to remain bitwise identical after each forward.
Record comparisons to the saved initial losses, between gradient-flag modes and
between repeated frozen forwards. This probes whether numerical differences are
associated with trainability flags or occur across runtime invocations.

Predeclare loss-array tolerance **absolute5e-7 + relative2e-6**, per element.
Reject wrong populations/shapes, nonfinite values and material differences.
Record maximum/mean absolute difference and exact-equality status for each
population. Persist diagnostics **before** asserting the gate, even if it fails.
This relaxes only FP32 loss equality; input/checkpoint/config/source hashes,
initial adapter hash, matching batch/noise schedules and forbidden-weight checks
remain exact. Passing numerical equivalence is not a performance result.

Before each missing fit, repeat the comparison to the saved source loss arrays.
On any gate failure, stop with no optimizer retry and preserve the evidence.
The two completed frozen fits must remain hash-identical throughout recovery.

## Fixed bounded execution

One worker capped8CPU/16GiB, no GPU;3,600s total execution plus600s startup,
2s idle and3,540s subprocess timeout. Maximum configured compute estimate
`4202 × (8×0.0000131 +16×0.00000222)` = **$0.58962464** at the previously checked
[Modal rates](https://modal.com/pricing). This is not an account-level hard cap
or actual invoice. No free credits are assumed. The separately recorded
recovery allowance is$0.75; no automatic next stage or reserve draw.

The earlier failed attempt ran18 minutes; the longer ceiling was not exhausted.
This continuation addresses the implementation guard. Recovery checkpoints,
optimizer states and coverage are still saved/verified after each full pass.
No completed fit is resampled or rerun. New snapshots remain recovery-only and
are not promoted as a deployed model. No robot rollouts or new data collection.

Prepared native runner `scripts/rich/check_state_flexibility_recovery.py`,
launcher `modal_state_flexibility_recovery.py`, reader
`scripts/rich/finish_state_flexibility_recovery.py` and scientific figure renderer
`scripts/rich/report_state_flexibility_recovery.py`.29 local contract tests pass;
new native execution remains pending the single launch. Commit/push exact source
and approval first, submit once, verify actual startup, collect/read back all
outcomes, stop only the new app and consume the recovery allowance. Preserve any
partial failure as partial; never label an incomplete contrast a negative result.
