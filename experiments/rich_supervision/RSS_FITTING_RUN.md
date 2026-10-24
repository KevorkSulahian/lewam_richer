# Native RSS training and fresh evaluation protocol

This implements G2/G3 of the accepted RSS plan. Human40-pair completion and private
annotation readback, source CPU audit, fresh manifests, and zero-update native
parity ALL precede any optimizer update. No paper-upload permission is implied.
The original geometry/semantic Tool Hang four-arm proposal remains a different,
unfinished study; RSS A/B/C/D below refer to correction source and preservation.

## Engineering before human review

After recovered source audit passes, create30 development and50 sealed confirmation
initializations from the pinned native task factory, using recorded environment
metadata and seeds2026102401 onward. Reject exact state/RGB duplicates against all
old200 initializations and accepted new draws, at most160 candidates. No policy
inference or task-outcome-driven draw selection. Verify finite45D state, no initial
native success and exact reset state/RGB restoration. Persist XML,state,controller/
hidden fingerprints and hashes. Native factory1.5.1 draws do not reproduce the
curated released demonstration distribution exactly; report that distinction.

Fresh development noise8107001/8107002; confirmation9107001/9107002. Full400-action
budget, execute5, history2/stride1, action chunk10, flow8, agent camera only. Old
Square TEST and Tool Hang Q TEST are not opened by these scripts.

Discarded GPU preflight checks actual native loss+gradient equivalence at source
weights, preservation zero at identical deterministic policies, nonzero gradient
after a temporary action-output perturbation, unchanged BN buffers, absent teacher
gradients, and both sources' action/future masks/crops. Restore full source state.
Profile20 compute and10 data-inclusive forward/backward batches with ZERO optimizer
updates. Save no deployable model. A timing estimate is not a completion receipt.

## Fit matrix

| Arm | Supplementary data | Frozen policy preservation |
|---|---|---|
| A | paired successful reset corrections | 0 |
| B | paired successful progress corrections | 0 |
| C | paired successful reset corrections | 1 or5 in development |
| D | paired successful progress corrections | 1 or5 in development |
| ordinary | original TRAIN examples | 0 |
| balanced | paired successful progress corrections | 0; balanced group-loss control |
| frozen | original source, no fit | none |

All copies start from the pinned ordinary Square pass120 state and preserve its
action normalization. Full native parameters train, including BN affine weights;
all BN running means/variances/counters stay fixed at source values in every arm.
Native action/world/SIGReg objectives are unchanged except the separately named
balanced control. No oracle coordinates or task stage enter learned inference.

Each ordinary pass visits all17,180 starts exactly once in stateless seed/epoch
order, batches48 plus16 supplementary examples,358 updates/pass. Supplementary
source cases use a seeded round-robin permutation (counts differ by<=1), then a
stateless uniform eligible-window draw within that case. Same paired case/quantile/
crop offsets across A/B/C/D despite unequal trace lengths. Pre-takeover images
may be history, but learner-prefix actions never start targets. Log actual per-row,
case and whole-demo coverage; overlapping windows are not independent examples.

AdamW1e-5, weight decay1e-4, clip1, two-pass linear warmup then constant. Native fp32.
Preservation matches current/frozen flow predictions on ordinary TRAIN histories,
sharing noisy actions and flow times. Both preservation forwards use deployment
mode (dropout off); gradients still reach current encoder/action model. Teacher
parameters stay frozen. Native supervised forward retains normal training dropout.
This avoids penalizing independent dropout noise at identical source weights.

Balanced control adapts IWR's equal intervention/non-intervention mass to the
native flow loss: ordinary and corrective groups each contribute one half of
action/world MSE, while physical batches and joint SIGReg remain matched. Original
demonstrations substitute for non-intervention data; no learner prefix becomes a
target. This is **IWR-style flow-loss adaptation**, not reproduction of IWR's RNN,
multi-view/proprioceptive policy or its exact sampling/regularization behavior.
Primary reference: [official IWR sampler](https://github.com/UT-Austin-RPL/sirius/blob/master/robomimic/utils/dataset.py).

Development seed7 fits A/B/ordinary/balanced once and C/D twice (weights1/5), each
ten full passes retaining2/5/10 endpoints. Evaluate all endpoints on fresh30 starts
at both development noises. Reuse identical A/B results across coefficient choices.
Select one common duration and coefficient jointly by mean A/B/C/D development
success; ties shorter duration then smaller coefficient. Preserve all candidates.
Offline legacy validation loss is diagnostic only. Confirmation continuations use
seeds0/1 plus selected seed7 checkpoints; they are not independent pretraining runs.

## Locks, resources and final inference

Before fitting, source/config/data/human/fresh-manifest/parity hashes must match.
At the development lock, fix endpoint duration/coefficient, all confirmation
checkpoint hashes, manifest hashes, noise seeds and primary D-versus-frozen contrast.
Confirmation entrypoint refuses cases without this lock and must never select an
endpoint from confirmation outcomes. Every scored case is single-use; failures and
partial attempts are retained, no outcome-driven retries.

Native engineering reservation: fresh8CPU/16GiB1200s+600s startup; parity L40S/
8CPU/96GiB900s+600s; waiting controller1CPU/2GiB11580s+600s. Combined<$1.76
against diagnostics. Source recovery and independent audit remain in collection
allocation. Reserve another10GiB six-month checkpoint storage ($5.40) in overhead,
keeping original12GiB source allowance. No release of old unknown reservations.

Before policy-run submission, profile projected complete stage cost with margin
and validate per-stage caps: development$60, confirmation$110, total$300. Serialize
GPU fits/evaluation with max one worker, min containers0, exact lifecycle/readback.
An executable pipeline is not proof that training or confirmation was performed.

## Canonical fresh-initialization repair

The first fresh-v1 setup stopped before recording any evaluation case or policy
rollout: the raw factory state/RGB did not round-trip exactly. That failed
setup remains preserved. Fresh-v2 defines evaluation inputs after canonical XML/
state import, records raw/canonical state and RGB differences, requires physical
state drift<=1e-12 and then exact repeated reset state/RGB equality. A second
runtime must reproduce all controller/hidden/RGB fingerprints before any fit.
No outcome-driven candidate replacement or scored retry occurs.

Versioned repair runs first the previously unexecuted zero-update GPU parity,
then fresh-v2 generation/cross-runtime verification. Bounds: parity900s+600s GPU,
fresh1800s+600s CPU, controller4200s+600s; reserve<$1.72 in diagnostics.
The original failed fresh-v1/controller evidence is retained; no old policy
rollout, failed score, completed source case or qualification is rerun.

Development reserves the complete eight-fit/three-endpoint campaign plus frozen
reference and setup/selection CPU stages within$60. Confirmation reserves twelve
additional continuations,19 locked models at two noises, CPU lock/report and two
durable controllers within$110. Functions stay below24h each, chained across
confirmation fit/evaluation controllers. All such paid policy runs still require
actual human completion; a reservation alone does not launch them.

## Numerical gradient parity diagnostic

The first GPU check stopped with identical losses but differing gradient byte
hashes, before any optimizer update. Its failed engineering-v1 files are retained.
Engineering-v2 records native repeated-backward and native-versus-full-objective
per-parameter errors, requiring every tensor to satisfy fixed fp32 tolerances
atol1e-6/rtol1e-5. Both hashes and numerical comparisons remain in evidence.
This distinguishes numerical reproducibility from bitwise equality; failures
still block fitting. Another bounded diagnostic reservation of$1.72 includes
fresh-v2 setup, which the stopped first GPU check never submitted.

## Native-renderer evaluation repair

All eight development fits completed ten passes, but the first frozen evaluation
stopped before its first action: CPU-reference OSMesa and native GPU EGL pixels
differed despite equal physical states. See [versioned recovery](RSS_EVALUATION_RECOVERY_RUN.md).
Original physical inputs, CPU hashes, fits and failed evidence remain unchanged.
An auxiliary native-EGL image manifest is fixed and independently restored before
any policy rollout, and its hashes enter the confirmation lock. Evaluation retains
native GPU rendering with exact within-backend pixel checks. No completed fit or
scored outcome is repeated.
