# Square: full-length vanilla versus relative-location supervision

The user's “ok do that” authorizes one matched pair of separate Square specialists
from scratch, whole-demonstration holdout, full-length training, matched native
task-completion inference, visual evidence, archival and GitHub publication.
Run: `square-from-scratch-20261022-v1`. No Tool Hang job is relaunched. Extra fit
seeds, joint multitask training and the earlier Tool Hang four-arm study are not
launched by this contract.

## Source and split

Use proficient-human Square raw data from `amandlek/robomimic`, revision
`74fa018461f479cd9fd15b924a16103012096203`, file
`v1.5/square/ph/demo_v15.hdf5`, SHA256
`3d9d6cadfa9395c5b368c029582dd73f1d4f699c1d82f78f0875e9bded61e596`.
This release is documented for the robosuite1.5 series; its embedded collection
metadata says1.5.0. Runtime starts at pinned robosuite1.5.1/MuJoCo3.8.1 and must
pass explicit simulator/geometry/action-replay checks; do not claim exact original
physics reproduction. The raw source contains200 demonstrations /30,154 actions,
not rendered images. Preserve original XML, controller settings and source hashes.

Group exact identical initial states, initial RGB and trajectories before allocating
120 TRAIN /30 validation /50 TEST demonstrations with seed20261022. Initial state/
RGB fingerprints and trajectory hashes may be computed for split identity; TEST
trajectory geometry, action statistics and training images never enter fitting.
Compute action normalization and geometry normalization from TRAIN only. Render
224px agentview observations on the pinned runtime and join each target to the
same source episode/frame/state/image identity. Both arms use the identical data,
stateless202px crop schedule and native temporal/action masks. Verify representative
live/restored RGB and geometry, native endpoint success, finite bounded actions,
and at least10/12 full TRAIN expert action replays before fitting. No weaker gate
or source replacement after outcomes. If source/runtime gates fail, stop dependent
work and preserve the failure for diagnosis.

## Matched training

Initialize both copies of the native approximately17M-parameter LeWAM TC model
from the same fresh seed42 weights. No Tool Hang or released pretrained weights.
Train ALL native parameters using the unchanged native action flow matching,
latent dynamics and SIGReg objectives. Native TC settings: fp32, batch64,
AdamW1e-4, weight decay1e-4, ten-pass linear warmup, cosine schedule, clip1,
two consecutive scene-camera histories, action chunk10, execute5, eight flow steps.

Both arms receive120 COMPLETE passes over every eligible TRAIN action-start row,
including the final short batch. Permutation, crops, base flow/dropout/SIGReg RNG
and starting weights match across arms. Record exact per-row exposure/order hashes;
save full optimizer/RNG/head/coverage state each pass. Primary endpoint is fixed
pass120, irrespective of validation or rollout results. Save30/60/90 snapshots for
learning diagnostics only. Profile representative updates before launch; stop if
the full schedule does not fit the declared reservation. Do not silently shorten.

Both arms contain the same training-only12D geometry head (192→128→12,
SiLU, separate head LR1e-3). Predict nut minus EEF translation, nut minus square-peg
translation in the peg frame (both scaled by0.1m), and the first two columns of
nut-relative-peg rotation. Geometry is privileged simulator supervision, not human
annotations. In vanilla, compute/train the head but discard every auxiliary native
gradient. In location, add auxiliary encoder gradients capped every update at10%
of native gradient norm in both the trunk/keypoint group and final projector group.
Head gradients stay unscaled. No privileged coordinates/head are used at inference.
Preflight must verify zero disabled-mode native gradient difference, shared initial
state, exact targets/masks/crops and nonzero capped auxiliary gradients. Discard all
preflight weights before the primary pair. No teacher anchoring or recovery mixture.

## Evaluation and interpretation

Evaluate both fixed endpoints on all30 validation starts at both declared flow
seeds70007/170007, then all50 Square TEST starts at both seeds after independent
training/weight/data checks and a frozen endpoint registry. Total320 scored
rollouts; per episode budget400 actions, native task-success predicate, execute5,
isolated per-episode/replan action noise, same XML/state/controller/constructor
initializations across arms. No score-selected endpoint, scored retries, new test
labels or fitting after test access. The existing Tool Hang sealed TEST stays closed.
Report paired successes/gains/losses, per-seed outcomes, train/validation losses,
geometry errors, gradients, exact exposure, full videos and every failed gate.
Square TEST evaluates unseen demonstration initializations within this task's data
distribution, not unseen task/object/camera generalization. One training pair is
exploratory; additional training seeds require a separate declared continuation.

## Compute and lifecycle

Dedicated `lewam-rich-supervision-storage` Volume, `/square/<run>/` preparation,
`/results/rich_supervision/modal/<run>/` receipts, `/checkpoints/square_*` weights.
Never modify RLM jobs/files/volumes/budget ledgers. Reuse its installed Modal SDK
only. No minimum/idle GPU containers. One L40S8CPU96GiB at a time. Preparation
<=5,400s, discarded preflight<=900s, each full fit<=28,800s, each of8 native
evaluation calls<=1,800s, independent CPU check<=600s; controller<=24h.
Requested-function resource proxy bound<$80, not an invoice; image builds,
startup/storage/egress excluded. Check projected full120-pass cost before fits.
No automatic failed-stage retries. Recover completed pass checkpoints only after
recording why an unscored interruption occurred and verifying exact continuation.
Single-use stage receipts prevent duplicate fits. Save source/environment/package/
checkpoint hashes; keep datasets/checkpoints/full streams/videos out of Git.
Commit/push executable milestones before launch. Completion automation submits no
extra ML work, builds/validates reports and players, archives/readbacks artifacts,
stops only exact Square apps, commits/pushes and records a verified GitHub receipt.

## Preserved preparation continuation

The first container failed before stage entry on a missing shared-module mount.
The fixed preparation rendered22,320 TRAIN/validation frames but stopped before
fitting on a live/restored RGB gate. A separate unscored two-episode/six-state
diagnosis measured forward-restoration error0.17–0.69/255 and pixel-exact inverse-
Euler reconstruction at unchanged packed states. Keep one persistent shadow EGL
renderer alive during all twelve expert controls; the first preparation repeatedly
created/closed that renderer during live continuations. Renderer lifecycle is the
inferred source of the original large discrepancy. V2 writes a separate
`/square/<run>/prepared_v2/` cache, retains all failed artifacts and must reproduce
the original split and initial RGB fingerprints exactly. All original source,
RGB<5/255 and10/12 expert-success gates remain unchanged; no fit or scored rollout
was retried. Extra unscored setup remains inside the total resource-proxy bound.

## Final pre-fit implementation lock

A separate discarded32-step native-policy adapter check on two TRAIN starts runs
before the primary fits, bounded to300s and counted in the same total reservation.
Both native and head gradients are clipped separately at1, so the diagnostic head
cannot change vanilla’s clipping factor; real-data preflight verifies the actual
vanilla optimizer update byte for byte. If a final batch has one sample, undefined
unbiased latent-std logging uses population std0; native objectives are unchanged.
Primary inference goes through the original LeWAMPolicy with only explicit native
pixel normalization and isolated episode noise. The geometry head is never loaded.
All320 scored rollouts remain fixed; no additional full fit or training seed is
queued. Preflight projected10,198 seconds per fit with30% timing margin and a
conservative total resource proxy$36.854, not an invoice, inside the<$80 bound.
