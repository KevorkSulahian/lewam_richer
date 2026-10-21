# Success-filtered frozen-policy recovery feasibility

The user's latest “ok let's do that” resumes work on a new verified correction
source after the failed scripted-controller gate. New run: `self-recovery-20261021-v1`.
The completed 64-case expert pilot is preserved unchanged.

Use the frozen P checkpoint (SHA `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`)
as the generator. This is success-filtered self-imitation, not an independent
stronger expert. Its output is eligible only after actual sustained native task
success. The generator's own predictions never establish correctness.

## Fixed feasibility protocol

Exactly eight sorted TRAIN IDs (00001,00003,00004,00005,00007,00008,00010,00011),
each at 60 recorded steps before first assembly, as in the preceding expert pilot.
Two flow seeds 70007/170007; one undisturbed and one disturbed continuation per
ID/seed: 32 attempts. No outcome-based expansion, retries or seed selection.
The disturbance is the same four .25 translational OSC pulses with source gripper
command, alternating axis/sign by fixed episode index. Controls receive no pulse.
Both start at exactly the same saved source state. Native wrapper reset_to and
controller synchronization use the segment's restored arm pose, with no subsequent
state restoration. This differs from the scripted pilot's original-demo nullspace
reference and is a new collection protocol, not a score comparison of controllers.

Use native LeWAMPolicy preprocessing, histories and original action statistics;
five actions per replan. Reset all policy histories and buffers after intervention
(or immediately at control start). Isolate action noise by episode/replan, sharing
the draw seed between each control and disturbed pair. Record unbounded proposals
and execute clipped [-1,1] raw-unit actions, retaining every clipping count. This
collection protocol is separate from native scored evaluation. Budget per attempt
is min(800, 2*(source length-start)+120) policy actions, plus four disturbance
actions when applicable. Continue executing policy actions until three consecutive
live native task-success flags, or budget exhaustion. Never reconstruct success
from offline forward kinematics in a live rollout.

Retain all attempts, live pre-action RGB224, exact pre-action state, executed/raw
actions, intervention mask, final state/image, native flags, proposal/noise hashes,
videos and data/config/source/checkpoint hashes. All source IDs must be TRAIN.
No validation/test corrections. Original P saw the full demo pool during pretraining;
prior validation diagnostics informed the targeted stage, so no unseen-generalization claim.

## Gate and bounded follow-through

Keep the existing minimum: four DISTINCT training demos with a successful
disturbed continuation AND same-seed successful undisturbed control, >=5mm actual
eef displacement, no native success during intervention, finite bounded executed
actions and three consecutive native success flags. Do not pool prior generators,
borrow a control from another seed, or lower the threshold. Save every failure.

One L40S, 8 CPU, 96 GiB, one single-use function, no retries; child <=1650s,
whole function <=1800s. Retained resource proxy <=$1.548 requested-function time,
not invoice; build/startup/storage/egress excluded. Only the dedicated LeWAM Volume.

If the gate fails, stop dependent fitting and deliver evidence. If it passes,
independently validate eligible success trajectories, temporal/action masks and
source hashes, then commit a concrete equal-update ordinary-versus-recovery fitting
manifest before either fit. Existing authorized bounded comparison: two <=30min
fits, six <=20min validation calls, thirty familiar starts at both declared seeds;
fixed endpoints and no score-based retries. Sealed test/final four-arm study remain
untouched. No fitting is executable in this feasibility job.

Commit/push the executable milestone before launch, verify artifact readback and
project-only worker shutdown, and provide charts and representative real recordings.

## Pre-launch engineering repair

The first app (`ap-rjb8cK06uhjayDydm2Wjq4`) was rejected before function
submission: adding an image environment layer after the base image's local mounts
is invalid in Modal. No GPU attempt or rollout ran. Preserve its receipt. Set
the deterministic CUBLAS environment in the function before child creation,
with the same fixed plan and original single-use run marker still unused.

The first worker passed all five canonical tests, then failed before its first
policy action: native rendering returns a vertically flipped NumPy view with a
negative stride, which Torch cannot wrap. No attempt outcome exists. Preserve
`self_recovery/`, its source snapshot, app and 53.62s receipt. Copy live rendered
frames into contiguous arrays (identical pixels), and add the corresponding
regression assertion. One corrected `self_recovery_v2/` worker uses new single-use
markers and the same 32-case plan. Its function is bounded to 1740s and child to
1590s, keeping combined retained function time below the original 1800s reservation.
This repairs data transport before inference, not an outcome-based rollout retry.
