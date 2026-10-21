# Targeted recovery data: bounded pilot

The user accepted the proposed failure diagnosis, validated recovery-data collection
and equal-update comparison on 2026-10-21 ("ok let's do that"). Keep the completed
coverage-duration experiment unchanged. New run: `recovery-20261021-v1`.

## Gates and data boundaries

1. Reconstruct grasp/assembly/hanging stages from the sixty existing frozen
   controlled recordings (thirty familiar starts, two flow seeds), without live
   actions or new policy rollouts. Check source/trace hashes, restored initial
   RGB and native terminal-success agreement. Pick the most frequent exclusive
   failure category, with fixed category order breaking ties. Counts describe
   repeated familiar validation recordings, not sixty independent demos.
2. Use training episodes only to develop a demonstration-guided recovery expert.
   Validate ordinary demonstration continuation in the unchanged pinned runtime,
   then execute bounded action disturbances and attempt recovery. Correctness
   requires actual native simulator success after executed bounded finite actions;
   a restored successful state, proxy label, or frozen-policy opinion is insufficient.
   No teleport or state restoration after the correction attempt begins.
   Retain every control, failed expert attempt and successful attempt. A feasibility
   gate requires successful disturbed recoveries and successful matched undisturbed
   controls in at least four distinct training demonstrations. An expert that fails
   this gate cannot supply training labels. Record the dataset 1.4.1/runtime 1.5.1
   limitation and actual controller settings; do not change historical evaluators.
3. If the expert gate passes, collect a small training-only recovery set, validate
   image/action alignment, action units, temporal histories, episode boundaries,
   successful continuations and episode-level train/validation separation. Label
   demonstration-local disturbance recovery separately from recovery of actual
   learner failures; no claim that these distributions are interchangeable.
4. Only after those gates, run two matched P-initialized fine-tunes: ordinary
   examples versus ordinary plus verified recovery examples. Freeze a concrete
   dataset/config/update manifest before either fit; equal updates, same trainable
   parameters, learning rates, seeds and original action normalization. A new
   auxiliary-predictor experiment is not a substitute for corrected action targets.
   Compare both fixed endpoints and frozen P on the same declared starts and both
   controlled flow seeds. Preserve all outcomes; no success-based retries or model
   selection. Commit the executable manifest before launching these dependent fits.

No validation/test trajectory is used as recovery training data. Existing validation
results can guide diagnosis; report that exposure. The original P source saw the
demonstration pool during pretraining. No unseen-generalization claim, sealed-test
access or final four-arm study. Keep the original frozen reference unchanged.

## Bounds and evidence

Use only the separate LeWAM Modal Volume. One L40S at a time, at most 8 CPU / 96 GiB.
Failure audit: 20 minutes. Initial expert feasibility: 30 minutes, at most eight
training demonstrations and 48 bounded continuation attempts. A further bounded
expert repair/collection may use 30 minutes, retaining earlier evidence. Do not
retry scored model evaluations. Conditional fits: at most two 30-minute fits;
conditional evaluation: six calls of at most 20 minutes, thirty familiar starts
per call. A controller may use at most 1 CPU / 2 GiB for six hours, no GPU.
At retained resource-proxy rates this is below a $15 requested-function reservation;
not an invoice or an account-wide cap; build/startup/storage/egress excluded.
Fail closed at an invalid expert/data gate; explain the missing capability and
deliver the completed diagnosis/feasibility evidence instead of training on guesses.

Keep executed source, data/checkpoint/action/trace hashes and failed controls.
Raw arrays, datasets, checkpoints and videos remain outside Git; commit small
receipts, useful scientific figures and representative recorded attempts. Verify
persistent readback and project-only worker shutdown. Commit and verify GitHub
pushes at executable and completed milestones. RLM resources remain untouched.

## Resumed offline verification diagnosis

`audit_v2` preserved all sixty per-record checks: every initial RGB is byte exact,
but two native successes reconstruct as not hanging at their final packed state
(seed 70007 episode_00052; seed 170007 episode_00193). No policy score is revised.
Before dependent fitting, replay only those two stored action streams with their
original initialization and compare every packed post-state exactly. At the end,
compare native task flags/contact arrays before and after a pure `sim.forward()`.
This bounded diagnostic runs no policy inference and records all mismatches; it
does not silently weaken the original agreement requirement. All offline attempts
retain separate markers, sources and outputs within the total audit budget.

One stored-action stream reproduced every state exactly and established that
`sim.forward()` changes native success at unchanged packed coordinates. The second
stream diverged from step zero by 1.11e-16 even in a fresh worker; retain both failed
combined/exact-replay gates. This does not resolve historical evaluation variation.
The primary MuJoCo 3.8.1 integration source shows Euler position integration uses
the updated velocity; robosuite lite_physics checks geometry cached before that
last position update. The new cache proof must (a) reproduce the first full action
stream exactly, (b) recover its cached geometry within 1e-12 with identical contact
pairs and unchanged packed state by reversing only the final 2ms position update,
and (c) recover the other original native terminal flag from its original packed
state. `audit_v3` then applies the verified offline reconstruction to all active
states and still requires every initial RGB and all sixty native terminal flags
to match. No evaluator, live physics, historical score, or agreement threshold is
changed. Primary source:
https://github.com/google-deepmind/mujoco/blob/3.8.1/src/engine/engine_forward.c

The demonstration-guided expert's four fixed cases per training episode are raw
continuation, disturbed raw continuation, undisturbed pose tracking, and disturbed
pose tracking. Eight sorted training IDs, no score selection. Targeted frame
insertion starts sixty recorded steps before first assembly; targeted tool grasp
starts twelve before first tool contact. Disturbance is four bounded translational
OSC commands of magnitude .25 on alternating axes/signs, with recorded gripper
command. Pose tracking composes recorded action with privileged end-effector pose
feedback in the actual controller frame; action bounds remain [-1,1]. Restore
original demonstration initial arm posture as the fixed nullspace reference.
The expert gate additionally requires a displacement of at least 5mm, no success
during the disturbance, and three consecutive live native-success observations.
This stronger teacher-quality requirement does not alter benchmark scoring.

## Recorded expert feasibility and one bounded repair

The initial 32-case expert check completed: raw controls 1/8, disturbed raw 0/8,
hand-path tracking controls 3/8, disturbed tracking 2/8. Only episode_00001 and
episode_00005 satisfy the correction gate; required four. Preserve the failed
gate and all videos; no training starts from these two isolated successes.

Use the already reserved repair/collection window for one fixed object-relative
expert, on the same eight training IDs, sixteen cases (undisturbed and disturbed).
Retarget the recorded held frame relative to the actual stand; retarget the held
tool relative to the actual frame. Use the actual object-to-hand transform to
account for grasp drift. Approach/regrasp poses are retargeted relative to the
actual object. Advance the recorded reference every two executed actions, pause
when an expected grasp is missing or frame assembly has not occurred before its
release, and permit twelve final neutral/open-gripper actions. Contact intervals
use the range from first to last source contact. On actual task success, hold
position/open gripper while checking the same three-consecutive-success gate.
No live state resets, environment changes, extra training IDs, threshold relaxation,
or model-score retry. Bound the repair child to 810 seconds, reserving the other
half of the original 30-minute window for conditional collection. Actual failures
and controls remain evidence; an expert that still fails cannot label training.

The first object-relative implementation had an invalid ordering guard: all eight
source training demonstrations end frame finger contact 3–33 recorded steps before
first assembly, but the guard required assembly before allowing release. Preserve
its full sixteen-case failed gate. Correct the guard to allow the recorded opening
command once object placement is within 1cm and .15rad of the reference placement
pose, without requiring post-release assembly. Keep frame/tool transforms, speed,
IDs, disturbances and the teacher quality gate unchanged. This is a code repair,
not a learned-model score retry. A new `expert_release` marker/output retains both
versions. Bound the corrective child to 450 seconds and require previous repair
runtime +450s +810s collection reserve +60s overhead <= the existing 1800s shared
window. No further expert search is queued if this corrected version fails.
