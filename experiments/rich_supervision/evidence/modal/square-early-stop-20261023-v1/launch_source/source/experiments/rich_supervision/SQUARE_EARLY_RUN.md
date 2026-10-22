# Square: test stopping before late offline overfitting

The user's “can we try to not overfit” authorizes this bounded first intervention:
run `square-early-stop-20261023-v1`. Reuse the original matched vanilla and location
pass30 snapshots. No new fit, training seed, data mixture, regularization change,
resume, or TEST rollout is launched. Existing completed results remain unchanged.

Both models already saw every17,180 TRAIN start30 complete times (8,070 updates).
Pass30 is the earliest retained native model snapshot, near the observed validation
action-loss minima at passes28/21; those exact minimum checkpoints are not retained.
Choose pass30 for BOTH models before any new rollout, not an arm-specific or
task-success-selected endpoint. This is a retrospective validation experiment,
not an independent confirmation or a new unseen-test result.

First audit source/config/final-run receipts and SHA256 of both pass30 models.
Strict native reload, finite tensors and unchanged train-only normalization must
pass. Recompute ALL4,390 validation action/dynamics/SIGReg losses with the original
fixed validation RNG and crop schedule; require agreement with original pass30
history within1e-5 absolute/relative tolerance. Geometry-head weights were not
retained at pass30, so do not claim a reproduced early geometry-head metric.
Freeze checkpoint hashes and the contract hash before policy inference.

Then execute exactly120 new native validation rollouts:30 starts ×2 arms ×2 flow
seeds70007/170007. Use original XML, constructor/reset/controller settings,
normalization, history, action chunk10/execute5/eight flow steps,400-action budget,
native success predicate, and episode-isolated noise. Reuse the120 original
pass120 validation outcomes/videos as clearly labelled references; never rerun
them. Reconcile initial state/RGB/controller/hidden fields and common noise bytes.
No scored retries or alternative endpoints after seeing results. Source/gate
failure stops dependent work and remains recorded.

Report every score and paired gains/losses against pass120 within each arm/noise,
along with the offline losses. Provide charts, all new inference recordings and
matched viewers. Neither a lower offline loss nor stopping earlier guarantees
better task completion. One fit seed and30 reused validation starts limit inference.
The already-opened Square TEST cannot be used to select a checkpoint; no TEST
access is part of this continuation. Tool Hang TEST and RLM resources stay untouched.

Dedicated LeWAM Volume only. One L40S8CPU96GiB container at a time; no minimum
GPU containers. Audit<=600s, each of4 evaluations<=1,800s, controller<=8,400s.
Requested-function resource proxy bound<$8 (not invoice; startup/build/storage/
egress excluded), with a guard before each call and no automatic failed-stage
resubmission. All calls single-use. Commit/push executable milestones before
launch. A separate local completion worker submits no ML; it validates recordings,
builds the report/viewer, archives/readbacks, stops the exact new app, and
commits/pushes. Preserve hashes and original failed local-worker network receipts.
