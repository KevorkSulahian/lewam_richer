# Square: qualified pickup corrections and matched fine-tuning

The user's “do all4” authorizes all four steps: keep the measured best five-action
policy; qualify and collect TRAIN corrections; fine-tune two copies; compare native
task completion and publish visual evidence. Run `square-corrections-20261023-v1`.
No completed study is relaunched; no Tool Hang/final A-B-C-D study or TEST access.

## Locked source and inference

Start both fits from ordinary Square pass120, SHA-256
`9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`;
The initial pre-inference collection gate caught and preserved a pass60-hash
transcription error; this corrected pin is independently recorded in the prior
checkpoint audit. The intended pass120 source file was never changed.
Configuration SHA-256 `44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b`.
Preserve the original120/30/50 whole-demo split and TRAIN normalization. Learned
inference remains image-only, history2/stride1, prediction10, execute5, eight flow
steps and400-action budget. Do not overwrite source weights/configs. Native54-file
source verification and source hashes gate every remote stage.

## Action-source qualification

Use first16 sorted TRAIN demonstrations, never the12 validation failures. A
simulator-guided corrector follows the TRAIN human hand/object trajectory: object-
relative approach, verified contact and6cm pickup, peg-relative object transport,
level alignment at the source-demonstrated reachable square orientation above the
peg, centered descent and release, then open-hand retreat. Failed reference-tilt
engineering versions are retained; the qualified generator uses human approach
references and geometric placement feedback. Object
poses are privileged collection supervision only. It is a new engineering
controller, not a claimed ready expert or a full MimicGen reproduction.

Retain16 clean controls and16 physically disturbed pregrasp attempts. In the
disturbed arm execute eight bounded sideways actions (magnitude.15, alternate
axis/sign by source index) before grasp, then restart the corrector's internal
approach from the actual state. Never restore/teleport a live attempt after it
starts. Success requires the native task flag for at least three final steps,
open command for at least12 steps, no final grasp and hand/nut distance>8cm;
400-action maximum. Require14/16 controls,12/16 disturbed successes and12 distinct
successful matched pairs with measured hand displacement>=5mm. No threshold
relaxation after outcomes. Preserve every failed engineering attempt/version.

## Natural TRAIN failures and curation

After source qualification passes, run the frozen source policy on the first48
sorted TRAIN starts at noise seeds70007/170007 (96 fixed attempts). At action120,
take over only if no native success or4cm nut raise has occurred. Corrections
must finish within the original total400-action budget and pass the stricter
source-success conditions above. First16 source clean controls may be reused
from qualification; record additional clean controls for the other32 source demos.
Keep all prefixes, noise draws, actions, states, RGB, metadata, failures and videos.

Only successful independent-controller continuations with successful same-demo
clean controls enter fitting. Require at least12 traces across eight TRAIN demos
and512 distinct eligible starts. Select at most the first24 qualifying traces by
episode/seed; retain all source attempts. Eligible fitting starts cover expert
takeover through first verified4cm lift+10 steps, at most256 uniformly spaced
starts per trace. Save full successful continuation for future targets and masks.
Include two pre-takeover history frames/actions for alignment, but exclude those
learner actions as fitting starts. No validation or TEST correction examples.

## Matched fits

Fine-tune two full-model copies, shared fit seed7. Both see all17,180 ordinary
TRAIN starts once per pass for20 complete anchor passes (48 ordinary rows per
batch, final short batch retained), plus16 supplementary rows. Control's extra
rows are existing successful demonstration pickup windows; treatment's extra
rows are verified corrective windows. Each uses the same update count, ordinary
anchor order/crops, native action-flow/dynamics/SIGReg objectives and fixed source
normalization. The supplementary-source difference is the intervention; do not
claim identical data exposure across the two supplementary sources.

Learning rate1e-5, two-pass linear warmup then constant; AdamW weight decay1e-4,
native clip1/fp32. No new geometry/semantic objective or privileged inference input.
Round-robin supplementary coverage must give every selected correction start at
least ten presentations (the24x256 cap ensures at least18 over20 anchor passes).
Record real coverage, optimizer updates, component losses, hashes and peak memory.
Save pass10/pass20 and resumable pass-boundary optimizer/RNG/coverage state.
After infrastructure preemption, resume only from a verified completed pass and
preserve any uncommitted partial-pass work; never describe lost compute as extra
retained learning. Source/normalization/window/mask/gradient checks precede fits.

## Native evaluation and decision

Evaluate both arms at pass10 and pass20, each on the same30 validation starts and
two noise seeds:240 new rollouts total. Reuse frozen pass120's60 existing ordinary
validation references (24/30 at each seed). Primary contrast is corrective pass20
versus control pass20; pass10 is a declared learning diagnostic. Report every
gained/lost case and training/validation curves, not only the best result. An
exploratory candidate ranking uses mean completion across both seeds; ties prefer
frozen, then fewer fine-tuning passes. No automatic promotion or new TEST call.
Repeated validation and one training seed do not establish independent improvement.

## Bounds and completion

Qualification aggregate CPU<=2400s plus at most two GPU-rendered versions<=900s each,
collection GPU<=5400s, independent preparation<=1800s,
native parity GPU<=600s, each fit GPU<=5400s, each of eight validation jobs<=1800s.
At most one GPU at a time; total requested-function proxy<$30, not invoice,
excluding startup/build/storage/egress. The source gate stops dependent fitting
on failure. Run the queue on Modal with durable ownership/child-call claims,
not a workspace-only supervisor. Preserve independent job/snapshot hashes and
project-only Volume paths. Cloud CPU report/archive generation follows ML; final
browser/readback/Git publication and exact-app shutdown are verified explicitly.
No minimum idle GPU, no RLM resources/ledgers touched. Commit/push milestones.
