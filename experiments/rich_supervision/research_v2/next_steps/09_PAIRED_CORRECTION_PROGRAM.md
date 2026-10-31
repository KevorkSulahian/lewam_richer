# Paired correction program — prospective staged execution

User authorized all steps after the encoder-lock result. Local-only work, paid cap $0. The completed encoder-lock variant is closed: 43/48 ordinary, 41/48 rich, versus frozen43/48; no added correction benefit established. No old fit or evaluation is repeated.

## Stage A: record valid same-observation pairs

The new recorder writes an immutable intent before execution and an acknowledgment after the exact applied command returns. Both candidate actions must name the same observation; RGB/state hashes, source checkpoint, base flow seed, teacher memory before/after, execution owner, intervention reason and handback are retained. Unexecuted proposals are counterfactual, never observed failures. Teacher designation is an assumption about preference, not outcome proof. Teacher reference arrays are saved separately; internal counters, targets, phase and indices are retained per pair.

Keep native two-action execution during student ownership. During teacher ownership, clear the student's pending action buffer and re-query at every current observation; this changes query cadence during interventions and must be disclosed. Handback clears pending commands without deleting the actual visual history. Only a first-action pair is available: do not invent an open-loop teacher chunk by concatenating future closed-loop teacher decisions.

Takeover is a predeclared heuristic: after at least40 observations, stable grasp lost after three grasped observations, or less than5mm best distance improvement over20 observations with unchanged grasp status. Distance is hand-to-nut before grasp and nut-to-peg after grasp. Success suppresses takeover. Neither trigger proves the next student command wrong. At most one intervention per episode in qualification.

Handback requires five consecutive teacher/student commands agreeing within0.1 in every clipped raw action dimension, plus a newly grasped state if takeover was ungrasped, or at least2cm nut-to-peg improvement if takeover was already grasped. Distances with different grasp modes are never compared. This is a conservative prospective engineering rule, not a calibrated optimal policy. Record failure to hand back; do not silently let a full teacher demonstration count as a targeted recovery segment.

## Stage B: bounded real logging qualification

Exactly the first four sorted FIT episode IDs, one seed each, at most400 executed steps each,1600 total,30minutes wall time, no retries, zero paid spend. No development/audit examples. Save all outcomes, including no-intervention and failed cases. Require at least20 acknowledged pairs spanning at least2episodes AND at least one actual handback in every intervened episode. This gate checks a nontrivial recording sample and operational handback, not learning benefit or teacher superiority.

If it fails, stop collection expansion and all dependent fits/evaluations. Report which requirement failed and revise the collection design before new cases. Do not choose replacement episodes after seeing outcomes.

## Stage C: matched training, only after usable collection

A full collection contract must identify FIT episodes, source/reference hashes, maximum actions/time/storage and all trigger parameters before expansion. Preserve unsuccessful and partial trajectories; outcome-based sample filtering must be fixed and disclosed. Ordinary-only and conventional-correction arms are new matched controls; old43/48 is contextual, not an interchangeable new control.

Same original architecture, source checkpoint, complete encoder lock, ordinary data schedule, adaptation seed, optimizer, fixed endpoint, action normalization and deployment inputs in three arms:

1. Ordinary native training only.
2. Ordinary plus teacher first-action imitation on the paired observations.
3. Identical imitation plus the paired flow-error preference surrogate below.

World/regularization exposure and pair sampling must match arms2/3. Only the teacher's first command is supervised; later chunk positions are masked, and no unexecuted future teacher actions are invented. Future visual supervision requires observed valid transitions. A frozen machine-readable contract and native parity/resource preflight remain required before training.

### Experimental preference surrogate

For teacher command T and student proposal S at the same observation, compute mean squared flow-velocity error e(theta,a) at a shared noise/time draw, on the first action only. Let theta0 be the frozen source. Define

`m = (e(theta,S) - e(theta,T)) - stopgrad(e(theta0,S) - e(theta0,T))`

and `L_pair = softplus(-m)` (beta1), added with coefficient1 to the same conventional imitation objective. Use eval-mode deterministic downstream forwards for the four preference evaluations, preserving gradient computation for theta. Hold the full source encoder fixed. The reference receives no gradients. This is an experimental relative-error surrogate, not exact log likelihood or a claimed implementation of diffusion DPO/SDP. It can increase student-proposal error and therefore requires the imitation anchor and retention guardrail. Do not label a teacher-designated pair outcome-validated.

The pure scalar objective and gradient-sign/masking checks are implemented. Native per-example flow routing, full collection loader, three-arm trainer and execution contract are not yet validated; no fit may run merely because the scalar loss passes unit tests.

## Stage D: screen and conditional fresh confirmation

Predeclare one development screen after collection/native gates, with fixed endpoints and all three arms plus frozen reference. Require the paired arm to improve over both matched controls by at least5percentage points and retain source competence within5points. Do not tune coefficients, handback thresholds or endpoints on that panel. A failure closes that tested variant.

Fresh confirmation happens only after a useful screen. Lock new initializations and independent adaptation seeds before scoring; reuse neither development outcomes nor sealed audit corrections to select the model. State source-pretraining exposure. No positive result is assumed and no conditional confirmation is launched early.
