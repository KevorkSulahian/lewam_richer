# Matched evaluation of the completed fine-tuned checkpoints

The user's “ok” authorizes the proposed matched evaluation and visual failure
analysis. This milestone contains no new training or new supervision pilot.

## Fixed scope before launch

Two sequential single-use L40S calls: ordinary, then staged. Use the existing
fixed epoch-5 checkpoints from `staged-dense-seed7-20261020-v1`, verified by
the SHA-256 allowlist in `lewam/rich_supervision/matched.py`. No checkpoint
selection, score-dependent repeats or changed policy RNG. Reference is **repeat 0**
of the completed `full-replay-20261020-v1`; repeat 1 corroborates it and is
not another independent task sample. Do not relaunch the completed frozen runs.

Use the verified full-trace sidecar, identical 20-start validation allowlist/order,
flow seed 70007, native resets, native per-start action budgets and task-only
success. The only evaluator change is explicit checkpoint selection from the fixed
allowlist and outcome metadata. Protected upstream files stay byte-identical.
Store every outcome, full action/state/mask trace, replan hashes and 20 native
videos per new checkpoint. Preserve historical 13/20, 11/20, 12/20 and all earlier
results. The historical frozen discrepancy remains unresolved.

After evaluation, reconstruct task stages from all executed post-action states
of each policy in a separate process; frozen states are read from the previous
run. Use the pinned ToolHang predicates for assembly/hanging and bilateral-finger
contact for grasp. These are retrospective diagnostic measurements, not extra
policy inputs or success overrides. Restoring qpos/qvel and forwarding physics
can recompute contacts differently from a live step; compare reconstructed success
at the terminal state against native flags, retain disagreements, and label contact
measurements as reconstructions. Inspect initial render hashes against saved traces.
Report assembly-ever versus assembly-at-end separately, so transient assembly does
not get mistaken for stable progress. Failure categories describe observed stages,
not causal explanations.

## Bounds and evidence

Dedicated `lewam-rich-supervision-storage`; RLM jobs/files/volumes/ledgers untouched.
One concurrent L40S, 8 CPU, 96 GiB; each call 20 minutes, evaluation child 13 minutes,
state-analysis child 5 minutes; zero automatic retries. A failure stops subsequent
calls and retains receipts; any repair must be recorded separately, with no silent
rerun. Function resource proxy at previously recorded $0.00085992/s is at most
$2.064 for both caps; reserve $3 excluding image build/startup, storage and egress.

Commit/push the implementation and scope before launch. Independently verify
downloaded hashes, matched initial images/states/budgets and native result counts;
make paired outcome/stage figures, representative inference and a three-policy
viewer. Raw files and MP4s persist outside Git and on the project Volume. Verify
app shutdown and artifact readback, then commit/push the completed milestone.

These are twenty familiar validation starts: the source P checkpoint already saw
the demonstration pool. No unseen-generalization claim or statistically established
gain from one training seed; no sealed-50-test access or final four-arm study.

## Recorded repair before continuing unfinished work

The ordinary evaluation passed (11/20, identical to its historical vector), but
its post-rollout reconstruction exceeded the 150-second child cap. The pipeline
stopped and did not submit staged. Preserve the failed overall invocation and
partial analysis directory. No successful rollout will be repeated.

The offline analyzer now builds its simulator/XML once and restores state directly
for each start, avoiding repeated model/renderer rebuilding. It records progress
per start and still compares every initial RGB hash. One new single-use 10-minute
L40S call reconstructs the saved ordinary and frozen trajectories only, with
240 seconds per child and no rollout. If it passes, submit the sole unfinished
staged invocation with its original evaluation/analysis caps and unchanged evaluator.
The maximum function-resource proxy for the original 20-minute cap, 10-minute repair,
and remaining 20-minute cap is $2.580, within the $3 reservation (same exclusions).
The repair and original source snapshots, receipts and costs remain distinct.

The first analysis-only repair was deliberately cancelled after finding a second
reader bottleneck: accessing `NPZ['post_states']` inside the timestep loop repeatedly
decompressed the entire member. No rollout occurred in this call. Version 2 loads
the post-state array once before iteration, retains all earlier partial evidence,
and uses fresh `recovered_stages_v2_*` output directories. Its one analysis call
retains the 10-minute cap and 240-second child caps; only afterward may the unstarted
staged evaluation proceed. No automatic retry or completed evaluation rerun. The
new absolute function-proxy envelope, including both 10-minute repair caps plus
the two 20-minute evaluation caps, is $3.096; **actual used time** from the original
ordinary call and cancelled repair plus the two remaining caps stays below the
original $3 reservation. Record the cancelled-call wall-time proxy separately.

## One ordinary control after final settings audit

The original ordinary call used 8 Torch inter-op threads; frozen and staged used 4.
All 400 captured initial fields matched, but the backend-thread contract did not.
Keep its valid 11/20 outcome and complete evidence as a separate context. The fresh
staged call completed 16/20 (historically 12/20), so historical variation also affects
that checkpoint. Do not label that change a training gain.

One additional, predeclared ordinary-only control pins inter-op threads to 4 before
model initialization. It changes no weights, starts, flow seed, native budgets or
success predicate. Fresh `ordinary_thread4` trace/video and stage-analysis paths;
one 20-minute L40S call, 780-second evaluation child, 150-second cached analysis
child, zero retries. The control's outcome will be primary regardless of score;
the original ordinary result is retained and not overwritten. This is a settings
compliance repair, not a favorable-result retry. No frozen/staged rerun or training.
Actual compute already used plus this final function cap remains below the original
$3 reservation; record all calls, including interrupted analysis. New rollouts total
60 (two primary candidate evaluations plus the retained thread-8 ordinary context).
