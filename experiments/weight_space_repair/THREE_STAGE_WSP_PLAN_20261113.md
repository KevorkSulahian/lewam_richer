> **Current planning authority (2026-11-13):** [Paper 2 completion plan](PAPER2_COMPLETION_PLAN_20261113.md). Astra-led A–F weight repair is the core study. Helper qualification gates only the optional recovery extension, not E/F. User requested planning before further runs; no new launches. The $50 ceiling is a pilot budget, not a full-paper budget. Historical plans below retain their evidence but not the superseded dependency ordering.

# Three-stage research plan, including Astra weight-space programming

Status: **planning only, execution disabled**. Requested2026-11-13. This operationalizes the [automatic recovery approach](AUTOMATIC_RECOVERY_TO_POLICY_REPAIR_20261113.md) and makes Astra weight-space programming a core comparison, not an optional footnote. No new run, API spend or training is authorized by this document. Existing consumed scopes remain closed.

## Objective

Test three distinct claims in order:

1. A frozen automatic helper repairs failures while preserving successful behavior on new starts.
2. Its verified recovery evidence enables useful policy changes through either conventional training or Astra-directed weight-space programming.
3. The resulting policy improves independently **with the helper disabled**, relative to matched alternatives.

A positive claim at one stage does not establish the next. Preserve failed stages and negative arms. Current original4/4 is exposed development evidence; rich has no demonstrated repair. Use original and retrained-rich checkpoints as separate sources, never pool their outcomes or equate retrained rich with the deleted Paper1 checkpoint.

## Split and information boundaries

| Partition | Permitted use | Forbidden use |
|---|---|---|
| Historical discovery | Motivate hypotheses, reproduce engineering fixtures | New confirmation, automatic admission to training |
| H: new helper assessment | Once-only assessment of the already-frozen helper | Recovery fitting or Astra practice feedback |
| C: collection TRAIN | Build paired failure/recovery/preservation bank; construct targets | Claims of independent improvement |
| D: repair development | Bounded practice feedback and declared endpoint selection | Supervised correction targets or new helper tuning |
| V: final-submission validation | One gate on frozen candidate; no editor feedback | Further edits or checkpoint selection |
| T: final TEST | Once-only independent comparison after all candidates frozen | Training, prompting, editing, tuning or retries |

Generate and lock initialization IDs and hashes before relevant outcomes. Keep all branches and noise repeats of an initialization in one partition. Exclude known starts and demonstration initial-state duplicates; disclose unknown source-pretraining exposure. Do not move cases across partitions to satisfy support requirements. Partition H validates the current helper, not every subsequent edited model. An edited model's performance belongs to V/T.

Proposed planning sizes: H64shared starts, C128shared starts, D32shared starts, V16shared starts, T64shared starts; each shared across original/rich where both sources are eligible. These are starting budget proposals, **not a power calculation or accepted run contract**. Before execution, justify/freeze sizes and precision goals using the observed rarity of eligible failures. Freeze T's multiple flow seeds, if used, before outcomes; repeated seeds are clustered within the same physical start. Do not extend a panel because its results are unfavorable or insufficient.

## Stage1 — validate automatic intervention on new starts

**Astra: no.** Use the exact [frozen candidate](grasp_only_run_20261112/CANDIDATE.json): progress-aware trigger, grasp-loss handback,60teacher actions maximum,400episode actions. Do not tune its thresholds during H.

For every H start/source, compare:

- Frozen policy alone.
- Frozen policy plus candidate.
- Frozen policy plus release-only control at the candidate's trigger time.

Use shared starts/noise, exact prefix checks, bounded single takeover, all-outcome reporting and explicit no-trigger/late-trigger accounting. Score full-population paired success; repairs among baseline failures; regressions among baseline successes; specificity versus release; and intervention count/duration. Report confidence/uncertainty with initialization as the unit. Avoid reporting only selected triggered successes.

Progression requires source-specific causal benefit, acceptable prespecified preservation, and enough distinct eligible failure/preservation cases to support the next stage. Freeze numerical criteria and precision requirements before H; the existing two-repair/zero-regression engineering rule is a development check, not sufficient statistical confirmation or a paper requirement. Insufficient coverage is a separate status from negative effect. If rich remains unsupported, do not manufacture a rich recovery bank or call abstention a repair; report it separately.

**Deliverables:** H split lock and immutable contract, all paired native receipts, qualification result per source, figures and frozen helper identity. With proposed sizes, full H is384episodes across two sources and three arms (maximum153,600actions). This is an accounting estimate, not execution permission.

## Stage2 — collect evidence, then compare repair routes

### 2A. Build a qualified collection-only bank

**Astra: no.** Only a source that passes helper qualification proceeds. On disjoint C starts, execute unchanged and assisted branches; record every attempt, including failure, nonintervention and regression. With128starts and both sources, this is512episodes (maximum204,800actions), excluding any separately frozen controls. Never collect until an outcome target is met.

Implement a manifest/window exporter using existing trace and recovery infrastructure. Preserve raw pre-action images/history, executed actions versus policy proposals, normalization/config bytes, validity masks, ownership phases, trigger/stop times, native outcomes, seeds and source hashes. Mark privileged-state measurements as audit/teacher-only fields. Split teacher and post-handback continuation segments: successful continuation is self-imitation, not an expert demonstration. Verify native input/action round trips and whole-episode boundaries.

Prespecify quality masks and inclusion rules. A successful episode is not proof that every action is a useful target. Keep excluded actions, unsuccessful attempts and exclusion reasons available. Maintain ordinary-success anchor data so repairs cannot be optimized solely for failures. Build three joined views of the same eligible bank: student-training windows; compact failure/recovery evidence for Astra; and layer-target inputs for compatible deterministic compilers. They must share provenance, not necessarily force incompatible target representations.

**Collection gate:** verified split/hashes/alignment, sufficient independent physical starts, paired causal labels, and source-specific preservation support. No training from H/V/T or the exposed4/4 panel. If no adequate bank is produced, retain the null result and stop dependent repair work.

### 2B. Core repair arms

All arms start from the same source checkpoint, use declared source-specific data, and are evaluated without the helper. Neither source sees the other's outcomes to select settings.

| ID | Arm | Uses Astra? | Purpose |
|---|---|---|---|
| F0 | Unchanged policy | No | Frozen reference |
| H0 | Frozen policy plus helper | No | Assisted reference, reported separately from learned repair |
| G0 | Ordinary-data continued training | No | Extra-optimization control |
| G1 | Ordinary anchors + matched successful self-rollout data | No | Extra autonomous data control |
| G2 | Ordinary anchors + verified recovery data | No | Conventional recovery-supervised repair |
| W0 | Astra weight-space programming with failure/preservation evidence, without recovery demonstrations | **Yes, direct API** | Baseline WSP condition |
| W1 | Astra weight-space programming with the same failures/anchors plus verified recovery evidence | **Yes, direct API** | Does the new recovery pipeline improve WSP? |

W0 and W1 receive identical tool capabilities, parameter support, request/output/native budgets and compact feedback format. Only the declared recovery evidence differs. Do not give W1 a larger practice panel or hidden extra evaluations. Never transfer W0's proposals or outcomes into W1's independent sessions. Ordinary-anchor and recovery information differences must remain visible in the information-access table.

For G0/G1/G2 match training steps, optimizer, batch size, source checkpoint, trainable support and total sampled windows; disclose differing data composition and distinct-trajectory counts. Proposed replication is three predeclared training seeds and three independent sessions per WSP condition/source. This is a planning choice, not a universal sufficiency threshold. Report all replicas; do not select the best seed/session. If costs reduce replication, narrow the claim prospectively rather than quietly discarding runs.

### 2C. Astra weight-space programming procedure

Use the historically intended **Astra/max direct-API route**, not subscription. Before launch, resolve and freeze the actually callable model identifier, settings, transport version and price/accounting basis; the plan does not assert that a particular alias is currently available. Paid hold remains: a fresh concrete dollar cap is required before any call.

1. Freeze source tensors, permitted edit support and tensor/parameter limits. Start with a genuinely matched action-head support shared with deterministic baselines; a broader-support condition must be separately labelled. Do not silently expand XY-only tooling to seven-coordinate edits. Do not claim direct decoded-action commands are flow-head velocity targets.
2. Provide checkpoint architecture/action-unit documentation, failures plus matched successful controls, stage trajectories and relevant activations. W1 additionally receives verified teacher/continuation windows and their quality/provenance labels. Make unknowns and unsuccessful interventions visible.
3. Preserve the reference WSP tool/prompt structure where executable, with a line-by-line adaptation note for robotics, larger model access, tool restrictions, evidence and budgets. Use the complete compact outcome formatter: every requested case, candidate ID and score must fit before optional details. Do not repeat the earlier truncated-feedback condition or call this an exact reference replication.
4. Astra inspects permitted tensors and proposes bounded weight changes using the sandbox. Declare whether numerical optimization is allowed; if it invokes a solver, retain that provenance rather than describing it as unaided manual editing. No source-code/controller modifications, data leakage, extra files or external tool execution beyond the frozen interface.
5. Evaluate candidates only within the declared D practice budget. Use fixed seeds and report repairs/regressions for every requested start. Check finite tensors, dtype bounds, unchanged prohibited tensors, checkpoint reload and exact no-op behavior. Roll back invalid edits while retaining their receipts.
6. Reserve final-validation capacity. Freeze the submitted patch/hash before V; a V failure means no deployable candidate for that session. Do not send V outcomes back for another edit. Abstention, invalid final, budget exhaustion and unchanged submission remain distinct outcomes, not silently dropped sessions.
7. Evaluate all prespecified valid final replicas on T; retain session validity rates and all failed/abstaining sessions in the editor-level denominator. Separate conditional performance of valid patches from overall method reliability.

Proposed per-session ceiling:12API calls,16,000output tokens/call,16snapshot units and16native practice episode-policy units, with at least4 of those16 reserved for a final check (so at most12exploratory units). The separate V panel is independent of that within-session final practice check and is never returned to the editor. A paired original/candidate request costs2episode-policy units. Fewer calls are possible if the dollar cap binds; reserve funds and native capacity before accepting an exploratory call. Price lookup/admission and failure accounting must be tested before launch. These are proposed caps, not authorization.

If both sources qualify:2sources ×2WSPconditions ×3sessions =12sessions, at most144API calls,192snapshot units and192within-session native episode-policy units before V/T. Source-specific qualification may reduce the run count; do not substitute a different source or retry a failed session. Token upper bounds do not replace a monetary cap; input/context costs also count.

### 2D. Deterministic weight-space baselines

Add LP, ridge and bias-only arms once targets are mathematically compatible with the chosen layer; include a matched norm/support random-edit control if claiming localization or sparse-edit specificity. These are **not Astra WSP**. Keep target bank, preservation anchors, support, edit magnitude, candidate-evaluation budget and dtype/reload checks matched where meaningful.

Do not copy a privileged stateful controller into weights by assumption. Demonstrate that the intended corrections are representable/observable from the policy's own inputs at the edited layer. For flow heads, derive valid intermediate targets or use an explicitly verified differentiable mapping; do not regress raw executed actions directly onto a flow-velocity head. If this gate fails, mark compiler arms blocked and preserve WSP/gradient results separately. No fabricated “zero-shot” label for data-fitted compilers.

Gradient updates, API calls and native feedback are different resource types. Publish all three rather than claiming equal compute from equal rollout counts. Any broader fine-tuning arm is a practical baseline with disclosed support, not a support-matched causal comparison to a tiny sparse edit.

**Stage2 deliverables:** bank manifest/quality audit; frozen arm registry and access matrix; prompts and adaptation diff; budget/feedback/rollback tests; all training/session receipts; candidate checkpoints or explicit abstentions; no TEST access.

## Stage3 — independent comparison with helper off

**Astra: no new reasoning or edits.** The evaluator loads already-frozen G/W/compiler candidates and scores them identically. WSP candidates originate from Astra, but evaluation must not let Astra adapt to final outcomes.

Use locked V/T with paired physical starts and fixed flow seeds. Separate helper-assisted H0 from every unassisted policy. Primary comparisons: G2 versus G0/G1/F0; W1 versus W0/F0 and matched deterministic editing; G2 versus W1 as a practical comparison with disclosed resource/support differences. Report all planned contrasts and account for multiplicity before emphasizing a winner.

Metrics: native success, paired repairs and regressions, failure-stage distribution, intervention burden for H0, student action drift, changed parameters/norm/support, collection yield, wall time, GPU resource use and API spend. Distinguish tracked cost from invoices. Confidence intervals cluster by physical initialization; report variability across training/editor replicas without treating each rollout as an independent training replication. Keep failed sessions and invalid candidates visible in method-level reliability results.

Proposed T64starts ×2flow seeds gives128episodes per evaluated candidate. This is **per candidate**, not an aggregate budget:15adaptive candidates/source for five core adaptive arms with three replicas would already mean1,920T episodes/source, before references, V or optional compilers. Freeze the full cost table and appropriately powered scope before execution; the plan must not accidentally launch a large grid. No winner-only testing or outcome-driven endpoint selection.

Progression to a positive policy-repair claim requires reproducible helper-free gains with preservation over matched controls on the independent panel. A WSP-specific claim additionally needs valid retained edits and evidence that W1 improves on W0/appropriate editing controls. A mechanism claim requires additional targeted causal evidence; success alone is insufficient. A positive runtime-helper result with negative learning/editing results remains valuable but supports a narrower paper.

## Implementation work packages and order

| Order | Work package | Reuse | Done when |
|---|---|---|---|
| 1 | Partition registry and immutable run-contract validator | Existing split locks/hash/replay utilities | Rejects overlap, old exposed starts, reused outputs and unfunded execution |
| 2 | H native comparison runner/readback | Frozen grasp-only adapter and release-at-new-trigger control | Full fixed-cohort output, exact prefixes and qualification receipt |
| 3 | Recovery manifest/window exporter | Existing native traces and rich-supervision loaders | Executed-action alignment, native round-trip and provenance tests pass |
| 4 | C collector and bank quality audit | Bounded detached workers and receipts | All attempts retained; training-only qualified bank and anchors |
| 5 | G0/G1/G2 matched training adapters | Existing recovery fitting infrastructure | Same normalization/budgets, explicit ownership masks, complete coverage accounting |
| 6 | W0/W1 prompt bundles and direct-API driver | Prior sandbox, patch/reload checks, complete feedback | Synthetic/offline integration tests, reserved final capacity and explicit paid cap |
| 7 | Compatible LP/ridge/bias controls | Existing target compiler/materializer | Target/support/dtype/provenance gates pass |
| 8 | V/T evaluator and paper report | Paired native evaluator and visual readbacks | Frozen candidates, no feedback leakage, every arm/replica accounted for |

WSP driver and exporter engineering can proceed before real collection using synthetic fixtures and clearly exposed debugging data. Do not present that as native evidence or allow those fixtures into real fitting. Stages6/7 depend on the bank for real repair execution, not for implementation preparation.

## Freeze checklist and stop rules

Before any live stage, resolve sample sizes/power, checkpoint and split hashes, quality rules, source qualification, support/norm limits, all arm budgets, training recipe, candidate selection, validation criteria and monetary cap. Freeze a machine-readable execution contract with exclusive output and terminal receipts. DRAFT/null entries must block launches.

Stop dependent stages on hash/replay/split failure, unreliable helper, insufficient bank, incompatible targets or failed final checks. Preserve negative results, ambiguous interrupted intents and consumed reservations; no automatic retries or silent restarts. Never interpret a planning document as paid-compute permission. No physical robot action is included.

## Paper integration and current state

The paper tests whether causal recovery evidence helps repair visual policies, comparing runtime assistance, recovery fine-tuning and Astra weight-space programming. The new recovery loop strengthens the experimental question; it does not retrospectively convert earlier failed WSP sessions into successes. Keep those records, the earlier negative self-recovery fit and original-versus-rich differences.

Current: candidate developer-tested; new-start helper validation, qualified bank, recovery training and new WSP repair sessions all pending. This planning milestone makes no acceptance promise and runs0new inference/actions/API/paid jobs.
