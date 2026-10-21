# Matched ordinary versus recovery action learning

This is the conditional comparison already authorized in `SELF_RECOVERY_RUN.md`.
Execute only after `self_recovery_v2/comparison.json` independently verifies the
32 fixed attempts and the unchanged four-demo gate. Its exact SHA and accepted
trace hashes are frozen in `SELF_RECOVERY_FIT.json` before launch. Do not silently
replace this manifest or any failed fit/output marker.

Two copies of the original P checkpoint, seed 7, 1,280 updates each (five blocks
of 256 updates; not full dataset passes), batch 64, AdamW LR 1e-5, decay1e-4, gradient
clip 1. Train all non-encoder parameters, including the native action decoder;
freeze the complete visual encoder and its buffers. This tests corrected action
targets with an adaptable action generator, unlike earlier frozen-decoder auxiliary
pilots. Both arms use identical trainable parameters and update counts.

The ordinary arm samples 64 ordinary examples per update. The recovery arm uses
the same first 48 ordinary examples plus16 success-filtered recovery examples.
Sample demonstrations uniformly, then real action rows uniformly; recovery traces
are sampled uniformly. All ordinary120 and recovery source IDs must be TRAIN.
Match all ordinary sampling and flow/dropout random streams between arms; the
replaced16 examples are the intended intervention. Neither arm is selected using
validation success or best-checkpoint selection. Save only the fixed final endpoint.

Keep P action mean/std and exact native model-config bytes. Cache visual latents
from the frozen native encoder using its native center crop and ImageNet transform,
identically for both arms. Verify the decoded image cache against its persistent
source SHA. Fit native flow action loss only, plus coefficient 1 same-noise native
inference-style velocity preservation on the identical first 16 ordinary histories.
Use no box/stage predictor or dynamics/representation loss. Shared ordinary anchor
inputs prevent recovery examples from changing the preservation comparison.

Recovery frames begin at the first post-disturbance observation; all four pulse
actions are removed. Each image precedes its target action. Add the actual final
RGB observation as the terminal frame. Histories are two frames with stride1;
left-pad only at the new continuation boundary, predict10 actions, mask actions
past the actual end, and use a +5 future-frame target with an explicit validity
mask. No history or future target crosses episodes. Ordinary examples obey the
same temporal contract. Test the cached sampler against native TrajectoryDataset
including the final action and padded horizons before either fit.

Measure initial/final action loss on 512 fixed validation histories and decoded
action drift on16; preserve every intermediate 256-update diagnostic without
choosing a checkpoint. Compare encoder tensors exactly, changed non-encoder tensors,
all gradient records, shared ordinary input traces, initial state hashes, strict
native reloads and exact normalization/config bytes.

Evaluate fresh frozen P, fixed ordinary and fixed recovery endpoints once each at
flow seeds70007/170007 on the same 30 familiar validation starts:180 native rollouts.
Reuse the controlled episode-noise-isolated protocol verbatim except checkpoint
allowlist/output paths. Retain full state/action/noise/input traces and videos.
Compare paired gained/lost outcomes within each seed; do not pool60 repeated
attempts as independent demonstrations. No scored retries, sealed test, endpoint
selection, checkpoint promotion by a favorable single seed or final four-arm study.

One L40S8CPU96GiB at a time, a single combined fitting function <=1800s (child1650s),
six evaluation children <=1140s each, no retries; stop dependent stages on error.
Maximum retained requested-function proxy reservation <=$8, excluding the completed
source-feasibility window; not invoice and excludes build/startup/storage/egress.
Only the dedicated LeWAM Volume. RLM resources and ledgers remain unchanged.

Success-filtered self-imitation is not independent expert supervision. The small
correction set and one training seed limit conclusions. Original P pretraining
saw the demonstration pool, and prior validation analysis guided the stage choice.
Report measured results with actual recordings, retain all failures/source hashes,
verify persistent artifact readback/project-only worker shutdown and push milestones.

## Pre-submission connection repair

The first app `ap-EH3QsGAF3BEQGqYbLL3bA8` stopped during function/image startup
after repeated Modal heartbeat timeouts; no fit call or update started. Preserve
its initialization error and original wrapper source. Use a detached app with a
single 1CPU/2GiB remote controller to sequence the identical seven declared GPU
stages. Controller timeout 3h, no retries, single-use marker, stop on child failure;
maximum GPU resource reservation is unchanged and controller proxy adds <=$0.19.
Run `modal run --detach modal_self_recovery_fit.py`, then synchronize retained
receipts from the Volume. This repairs orchestration before fitting, not a result retry.

The detached pre-submission app `ap-mukSTem24NghLBIOb28tnr` also stalled while
uploading the accumulated 88MiB report/evidence mount. Exact app state and zero
containers were checked; no fit call receipt exists. Its TCP connection retained
120400 unsent bytes and 111 retransmissions. Stop only this app and retain its
wrapper/error receipt. An opt-in `LEWAM_RUNTIME_MINIMAL=1` mount includes only the
four required contracts/protected-source metadata files; default benchmark images
are unchanged. Native code, image build/dependency versions, model/data bytes,
quality gates and compute reservations are unchanged. The same untouched fit
markers remain single-use. This removes report media from GPU startup uploads.
