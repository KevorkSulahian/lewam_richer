# Square: middle checkpoints and more frequent feedback

User authorization:2026-10-23 “start doing it”, following the progress audit.
Run`square-score-20261023-v1`. Reuse original fresh-seed42 Square models; no fit,
new training seed, TEST access, flow-step change or scored retry. Original results
and their locks remain intact. Keep RLM resources/ledgers separate.

Exactly16 new validation calls /480 rollouts: both vanilla and location models,
both original flow seeds70007/170007, all30 original validation starts, for each
of(pass60,execute5),(pass90,execute5),(pass120,execute2),(pass120,execute1).
The120 pass120/execute5 validation recordings are reused as reference, not rerun.
Checkpoint and feedback factors are separate: feedback changes are tested only
at fixed pass120, and middle checkpoints keep execute5. Each episode has the same
400-action budget, native success predicate, original controller/state/XML/
constructor settings, image normalization and8 flow steps. No goal, coordinates,
auxiliary head or teacher is supplied at inference.

Before scoring, strict-load and hash all six checkpoints. Recompute all4,390
validation action/state/SIGReg/zstd terms for each checkpoint against the original
history (rtol/atol1e-5). Audit the new adapter against the original execute5 policy
on32 fixed TRAIN-frame inputs: exact actions/noise/proposals and expected buffer
lengths for execute1/2/5. Fail-stop on mismatch; keep every failure.

Policy draws remain keyed by episode, original flow seed and decision/replan
index. Shared decision indices have identical noise hashes. Different execution
counts change the physical time of later replans; do not claim noise/action equality
at every environment step. Original5-step cadence is bitwise checked in the audit.

Report every candidate, each seed and paired gains/losses. Any validation candidate
ranking uses mean success across BOTH seeds; ties retain original pass120/execute5,
then fewer replans, then later checkpoint. This is exploratory tuning on reused
validation starts, not new test evidence or independent training replication.
No automatic checkpoint promotion, teacher fit or corrective-data fit follows.
Further independent confirmation requires a separately frozen evaluation strategy.

One L40S8CPU96GiB at a time, no minimum/idle GPUs. Audit<=1,200s; each evaluation
<=1,800s; controller<=36,000s. Requested-function proxy bound<$28, not invoice;
startup/build/storage/egress excluded. Guard every submission. Single-use calls,
no failed-stage resubmission. Dedicated LeWAM Volume, immutable source/checkpoint
hashes and native-source protection. A bounded local no-ML completion worker
verifies all numeric traces/noise/video frames, builds charts and a matched viewer,
archives/readbacks, stops exact new app, commits/pushes and records GitHub receipt.

Semantic-teacher feasibility is a separate isolated stage with its own contract,
runtime and bounded resource reservation. It must wait until this GPU controller
ends before allocating a GPU. Data correction requires verified successful expert
actions at TRAIN-only states; no unverified correction is added to training.
