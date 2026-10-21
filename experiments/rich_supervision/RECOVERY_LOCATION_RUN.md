# Recovery plus location supervision: ten complete passes

The user authorized combining recovery examples and location supervision, then
explicitly required enough training and repeated exposure to the whole dataset.
New run: `recovery-location-fullpass-20261021-v2`. Earlier pilots remain immutable.

## Question and fixed comparison

Train two fresh copies of original P (SHA
`f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`):
recovery-only versus the identical recovery recipe plus location gradients.
Use the same 120 TRAIN demonstrations and the seven already verified recovery
traces (five source demos, 1,894 actual post-disturbance actions). No new recovery
controller search, validation/test corrections or formal four-arm study.

The eligible ordinary action rows total 56,729; recovery rows total 1,894.
Every one of these **58,623 action-start examples appears once per complete pass,
for ten complete passes per arm**: 586,230 presentations and 9,160 optimizer updates
at batch64, including the final short minibatch. No sampling cap, replacement
sampling or drop_last. Each pass uses a seeded permutation; both arms use exactly
the same order. Record per-row exposure counts, source/episode counts, order hashes
and every optimizer update. Enforce min=max=10 at completion, with all 120 ordinary
demonstrations represented. These are action-start windows, not 58,623 independent
demonstrations. There is no claim that ten passes guarantee optimal training.

## What location information means here

Use the previously defined 15D relative task geometry: frame-tip position and axis
relative to the stand; tool-hole position and orientation relative to the frame.
Translation targets use the existing 0.1m scale. This is explicit location/pose
supervision through an auxiliary predictor, not coordinates added to robot inputs
and not a new bounding-box experiment. Both ordinary and recovery images get labels.
Reuse verified full ordinary TRAIN/validation geometry with exact row joins; derive
recovery geometry from its actual pre-action states using the verified offline
native-cache reconstruction. Never restore states in a live policy evaluation.
Validate fixed recovery start/middle/end reconstructions against their saved RGB:
all 21 mean absolute image errors must be <=1 on the 0–255 scale. Retain the exact
errors and representative overlays; no threshold adjustment after observation.
Validation labels measure learning only. Never generate test labels.

## Learning and gradient controls

Original P weights/config/action normalization are preserved at initialization;
neither arm starts from an earlier supervised checkpoint. Adapt the native action
generator and final visual block, keypoint layer and encoder projector. Freeze
earlier visual blocks and all normalization buffers in both arms. Policy LR1e-5,
visual LR1e-6, location-head LR1e-3; AdamW decay1e-4, norm clip1, fit seed7.
Keep native action flow loss and coefficient1 inference-style teacher preservation
on the first16 histories of each same batch. No task-stage classification loss.

Warm one location head for five complete train-label passes on frozen P features,
then copy its exact endpoint into both arms. During fitting both heads receive
identical labels and updates; the control's features are detached so its diagnostic
head cannot change the policy. In the combined arm, cap added location gradients
to <=0.1 of base gradients independently for the full trainable visual tail and its
projector, on every update before clipping. Verify nonzero location gradients reach
the policy. Head improvement alone is not a robot-success result.

Cache only the immutable early visual blocks in FP32, outside Git. Trainable final
blocks must be recomputed at every update. Test cached-tail outputs and gradients
against the complete native encoder, including after an update. Native checkpoint
structure/inference remain unchanged. Use two-frame histories, stride1, ten-action
targets with exact end masks; recovery histories start after all four disturbance
actions. Native action loss is independent of future state targets for this MSE
state-head configuration; test that invariant before omitting unused future-image
encoding. Keep actual images/targets/source hashes and cache provenance.

## Endpoints, evaluation and evidence

Save full model/head/optimizer/RNG/exposure state each complete pass; retain fixed
pass1/5/10 model snapshots. Primary endpoint is pass10 for both arms, regardless of
loss curves. Show initial and per-pass train/validation action loss, location error
in cm, action drift and exposure counts. Do not choose a simulator-scored checkpoint.
If learning is still moving at pass10, report that instead of declaring training
exhausted. No automatic score-based retries or unbounded extension.

Evaluate the two pass10 endpoints at both controlled flow seeds70007/170007, the
same thirty familiar validation starts:120 new native rollouts. Reference the
completed self-recovery study's frozen21/30 and23/30 recordings, which reproduce
the previous full numeric archives exactly. Clearly label this frozen reference
as reused, not fresh or extra independent evidence. Compare every initial field,
budget and common per-episode noise byte to that reference. Retain all outcomes,
raw composite videos and derived actual-agent clips. No checkpoint promotion from
one favorable seed. Original P saw the whole demonstration pool in pretraining;
prior validation diagnostics informed this recipe. No unseen-generalization claim.

## Bounded execution

Only dedicated Volume `lewam-rich-supervision-storage`; RLM resources/ledgers untouched.
One L40S8CPU96GiB at a time. Preparation <=1,200s, each of two fits <=7,200s,
four evaluation functions <=1,200s each. Single-use markers, no scored retries;
stop dependent stages on failed data, numerical, coverage or checkpoint gates.
A detached1CPU/2GiB controller <=6h sequences work. Retained resource proxy
reservation <$20, not an invoice; build/startup/storage/egress excluded. Persist
per-pass checkpoints to permit an evidence-preserving recovery from interruption;
do not silently restart completed fits. Commit/push the executable milestone before
launch, verify startup, and provide automated small-receipt progress plus visual
reports/inference, source/checkpoint hashes, readback and project-only shutdown.

## Preserved preparation-only engineering failure

Run `recovery-location-fullpass-20261021-v1` stopped at the strict encoder-gradient
parity gate, before either fit or any scored rollout. It compared four-image native
execution with early features cached in128-image batches; different GPU reduction
rounding exceeded the fixed gradient tolerance (largest shown error1.28e-5).
The corrected v2 checks both paths with the SAME128-image batch, before and after
an update, without loosening tolerances. It reuses the complete immutable v1 cache
with byte hashes and preserves its failed logs/source/cost receipts. All21 recovery
RGB reconstructions were pixel-exact and nine remote canonical tests passed.
This is a preparation repair, not a scored retry or completed-fit rerun.
