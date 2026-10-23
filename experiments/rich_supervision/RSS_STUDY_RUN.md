# RSS 2027: progress-preserving corrective learning

User authorized implementation of the accepted plan on 2026-10-24 local time.
Run `rss-progress-20261024-v1`; $300 additional ceiling for the ENTIRE study,
including any April extension. No guaranteed improvement or acceptance.
This is a new study; completed Square/Tool Hang runs remain immutable.

## Scientific scope and gates

Question: do successful corrections that discard existing task progress teach
worse visual control, and does frozen-policy preservation mitigate regressions?
Square is primary. Old Tool Hang results are exploratory supporting evidence,
not an independent confirmation. Semantic C/D, a new planner, real robots and
the original twelve-fit experiment are deferred, not marked complete.

Read [novelty assessment](RSS_RELATED_WORK.md). DAgger, intervention weighting
and distillation are prior art; a matched correction-content experiment is the
candidate contribution. Novelty is provisional, not proven by this search.

Source is ordinary Square pass120:
`/checkpoints/square_vanilla_square-from-scratch-20261022-v1/lewam_best.pt`,
SHA256 `9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`.
Config SHA256 `44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b`.
Use existing immutable dataset/split/statistics; no further old TEST access.
Existing prepared TRAIN/validation arrays may be loaded by the shared native
initializer, but every diagnostic sample is explicitly allowlisted to TRAIN.

### G0: diagnostics, before new collection

One L40S /8 CPU/96 GiB, 1,860s function limit plus600s startup, subprocess1,800s.
No automatic retries. Protected54-source check, source hashes, exact image/crop/
action/history alignment, fixed-seed native loss/gradient parity, finite nonzero
gradients, native attention perturbations and discarded tiny optimization.
No policy rollout or deployable training checkpoint.

Tiny check: eight mid-trajectory examples from eight TRAIN demonstrations,
four fixed flow RNG seeds8801..8804,400 AdamW updates1e-4, no weight decay,
clip1, action objective only; full native model in eval mode (BN/dropout fixed).
Threshold: mean fixed-noise action loss falls at least50%, both encoder and
nonencoder weights change, all gradients finite. This is memorization, not task
learning. Restore source and verify full state hash afterward. A failed gate
requires diagnosis; no downstream collection launch or post-outcome relaxation.

BN diagnostic: same32 TRAIN observations/fixed inference noise, cross original
and prior tuned weights with original and tuned BN buffers for BOTH prior arms.
Record action RMSE from frozen/demo. No claim about closed-loop recovery.

Observability diagnostic:120 TRAIN demos hash-ordered with seed20261024 into
96 fit/12 development/12 audit,12 evenly spaced valid action starts per demo.
Frozen visual-history features versus privileged simulator state+geometry,
same padded input width and linear ridge readouts predicting five normalized
actions. Ridge alpha{.1,1,10}, choose on development, smallest alpha tie.
Report per-audit-demo MSE and training-mean-action floor. All these episodes
were in original policy training: only probe fitting is held out. Unequal
information and representation quality prevent a causal observability claim.

### G1: paired corrections and human audit

Fixed cap240 takeover states across120 TRAIN initializations. Count a takeover
state once; evaluate BOTH collection controllers from that state. Store complete
simulator/controller state and verify paired restoration before continuation.
No scored replacement attempts. Existing reset/reapproach controller stays fixed;
new controller retains stable grasps and resumes lift/place/release from progress.
Qualify before bulk collection. Source selection requires30 paired completions
from20 distinct TRAIN initializations, with identical native400-action budget.
All failed/partial continuations retained. Report strict source completion and
native completion separately. Physically grounded heights use settled reference,
not floating initial height. Full executable trigger/qualification contract must
be frozen before first collection call, using G0 evidence, not final outcomes.

User reviews40 randomized blinded TRAIN clip pairs, including failures sampled
independently of controller scores. Labels: preserved/discarded/ambiguous progress.
Single reviewer, no inter-rater claim. Review interface must not expose condition
names; keep the assignment key separate. Human completion cannot be automated.

### G2: development and fixed factorial

A=reset/no preservation; B=progress/no preservation; C=reset/preservation;
D=progress/preservation. Plus frozen, ordinary continued training and a documented
IWR adaptation. Same source, images-only native inference, native action/world/
SIGReg losses, original normalization, matched ordinary examples/crops/updates.
Supplementary sampler selects a trajectory before a start; report exposure.
Preservation compares frozen/student action-flow outputs on ordinary TRAIN only,
sharing noisy action/time inputs. Preserve all data and failure receipts.

Development seed7: durations2/5/10 COMPLETE ordinary passes, coefficient1/5.
Select (coefficient,duration) jointly by mean four-arm development success;
ties shorter duration then smaller coefficient. A/B checkpoints are shared across
coefficient comparisons. One common duration for ALL final arms; frozen has no
updates. Default optimizer AdamW1e-5/weight_decay1e-4/clip1, two-pass warmup then
constant. BN handling identical across arms, fixed prospectively after G0.
Final fit seeds0/1/7 are continuation seeds from ONE pretrained checkpoint.
No claim of independent pretraining robustness. Preserve all candidates/results.

### G3: fresh confirmation

Before fitting, generate/hash30 development and50 confirmation initializations
from native distribution; validate physical validity without policy outcomes;
reject exact duplicates across manifests and previously used initializations.
Keep confirmation inaccessible to selection. Two fixed noise seeds per group,
different from prior studies and each other; explicit manifests precede inference.
Only final locked models enter confirmation, no outcome-driven retries.

Primary endpoint native success. Secondary: paired gained/lost successes,
grasp retention, source completion, intervention length, compute. Report factorial
main effects and interaction, per-fit-seed outcomes, paired intervals clustering
noise repetitions within initializations. Primary improvement contrast D-frozen;
secondary contrasts descriptive with simultaneous intervals if inferential claims.
Positive-performance target >=5 percentage points, same direction at all three
fit seeds, paired95% interval excluding zero. Conditional on this source model;
three continuation seeds do not establish population-wide seed robustness.
Small differences may be unresolved with50 initializations. No result suppression.

## Budget and operations

Allocations: diagnostics30, collection40, development60, confirmation110,
extension40, overhead20 dollars. No transfer from extension without user direction.
Reserve worst-case requested CPU/GPU/memory/runtime INCLUDING startup before
each submission. Unknown costs keep reservation. Track incremental storage/
egress separately at public rates without assuming free credits; account-level
invoice reconciliation remains explicit, not a claim of enforced provider billing.
Stop before projected bounds exceed an allocation; report rather than silently
reducing confirmatory evidence or exceeding budget. RLM resources untouched.

Durable single-use claims; ambiguous submission blocks duplicates. Failed stages
preserved; corrections receive new version IDs only after documented diagnosis.
GPU min containers0, bounded wall time, explicit exact-app shutdown. Save code,
source/checkpoint/dataset/RNG/config hashes, raw evidence outside Git in dedicated
LeWAM Volume. Commit/push executable milestones before paid execution and verify
remote HEAD. Archive and independently read back reports/artifacts before closeout.

## Publication

Official [RSS2027 call](https://roboticsconference.org/information/cfp/) inspected
2026-10-24 local: December4 initial six-page PDF (five content+one references),
April16 final paper if invited. Initial submission must stand alone without
external identifying links or supplementary material; use an anonymous PDF copy.
The conference values informative negative results; this is not acceptance assurance.
No fabricated citations or automatic conference upload. User handles authorship,
OpenReview and final submission. Recheck official requirements before submission.

Targets: October31 diagnostics/novelty, November10 paired data/review, November20
development lock, November27 evidence/draft, December2 QA. Dates are targets,
not reasons to skip quality gates. Keep scientific figures and full paired
inference viewer; report pending stages separately from measured results.
