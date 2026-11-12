> **Unified three-stage plan:** [THREE_STAGE_WSP_PLAN_20261113.md](THREE_STAGE_WSP_PLAN_20261113.md) makes Astra WSP a core repair comparison (failure-only W0 vs recovery-informed W1), alongside matched fine-tuning and compatible deterministic compilers. Independent helper validation → disjoint recovery bank/repair → helper-free evaluation. Planning only; all execution disabled and API spend unauthorized. This supersedes the earlier optional-only framing of weight-space repair.

# Automatic intervention → recovery collection → policy repair

Added to Paper2 at the user's request on2026-11-13. This extends the existing diagnosis, bounded-intervention, preservation and weight-editing program; it does not retrospectively change its protocols or turn its negative results positive. This document is a proposed research approach and implementation plan. No collection, training or paid job is launched by this addition.

## Research question and claim boundaries

Can a validated bounded intervention automatically produce useful recovery data from a visual policy's own failures, and can that data improve the **unassisted** policy while preserving its successful behavior?

Keep three endpoints separate:

| Endpoint | What executes | Evidence needed | Current status |
|---|---|---|---|
| Assisted execution | Frozen policy plus privileged helper | New-start paired native success, repairs, regressions, coverage and intervention burden | Original4/4 versus baseline2/4 on exposed development cases; rich1/2 with no intervention |
| Recovery-data production | Frozen helper and policy, with complete provenance | New collection-only starts, verified outcomes, aligned action histories, segment quality and yield | Raw trace infrastructure exists; no new qualified training bank produced |
| Policy repair | Updated policy alone | Matched training controls and independent native evaluation with helper disabled | Not run for this candidate |

A fourth, optional comparison is compiling qualified correction targets into sparse weight edits instead of ordinary gradient fitting. Existing LP/ridge/bias tools remain relevant, but a stateful seven-coordinate helper is not automatically representable by the current restricted XY edit interface. No claim of neural mechanism or successful weight-space programming follows from controller success.

“Automatic” means simulation collection, intervention and logging after a human-designed protocol is frozen. The current helper uses privileged simulator poses/grasp information and human-engineered trigger/teacher rules. Do not claim no human design, no simulator privilege, autonomous real-robot resets, or camera-only intervention. The student must use its ordinary deployable inputs; privileged state may audit or label data but must not leak into its evaluation inputs.

## What we already have

- Frozen [candidate and provenance](grasp_only_run_20261112/CANDIDATE.json), [six-case result](grasp_only_run_20261112/REPORT.md): original repairs051/059 with both preservation controls intact; rich no repair. These cases informed design and stay exposed diagnostics.
- Versioned native adapters in `weight_space_repair/grasp_only_screen.py`, deterministic replay, seeds, hashes, full state/RGB/action traces, policy commands, phase/stop logs and model features. These are collection building blocks, not an already qualified training dataset.
- The preceding [guard comparison](placement_guard_run_20261112/REPORT.md) and [trace audit](enriched_oracle_20261112/trace_audit/REPORT.md) separate trigger timing, grasp-loss handback, harmful timeout and policy continuation. Keep all failed helpers and controls.
- Existing optional recovery machinery in `lewam/rich_supervision/self_recovery.py`, `recovery_fitting.py`, `recovery.py`, and collection/evaluation scripts under `scripts/rich/`. Audit schemas and native equivalence before adapting them; their old contracts and results are not authorization to rerun them.
- Existing sparse-target/provenance checks and LP/ridge/bias implementation as a later alternative repair route. These are not a substitute for qualified targets or helper-free gains.

The earlier [self-recovery fitting report](../rich_supervision/SELF_RECOVERY_FIT_REPORT.md) is an important negative baseline: recovery fine-tuning scored20/30 and23/30 versus frozen21/30 and23/30 on the two tested action seeds. It used seven successful disturbed continuations across five TRAIN demonstrations, not verified corrections of actual learner failures. The proposed intervention-generated bank differs in source and causal controls, but its superiority remains a hypothesis. Do not merge the old study into this one or imply that successful recovery collection guarantees successful training.

## Proposed pipeline

```mermaid
flowchart LR
    A[Policy attempt on collection-only start] --> B[Past-only stall trigger]
    B --> C[Bounded helper with grasp-loss handback]
    C --> D[Ordinary policy continuation]
    D --> E[Outcome and segment verification]
    E --> F[Versioned recovery bank plus ordinary anchors]
    F --> G[Matched-budget policy adaptation]
    G --> H[Independent evaluation with helper disabled]
```

Retain every failed attempt and every successful baseline, not just selected recovery clips. A matched unchanged-policy branch establishes whether an assisted success repairs a baseline failure or merely preserves a success. A positive trajectory-level outcome does not certify every teacher action as a high-quality label. Both current repairs complete after ordinary policy resumes, so capture and distinguish the teacher and continuation phases.

### Stage1 — independently assess the frozen helper

Freeze new starts, seeds, horizon, source checkpoints, scope and sample size before outcomes. Exclude every known initialization and demonstration initial-state hash; disclose that source-pretraining novelty is not thereby guaranteed. Compare unchanged policy, exact candidate and release control at the same trigger. No outcome-dependent stopping, extra starts until success, or tuning on the assessment panel. Record native success, paired repairs/regressions, no-trigger and late-trigger outcomes, teacher actions and continuation success. Keep original and retrained rich separate.

Assessment starts never become training corrections. A small eligible-failure count is insufficient coverage, not evidence that the helper works generally. Quantitative decision rules, resource caps and replication scope must be fixed in the concrete run contract; do not describe our engineering thresholds as paper requirements. Current4/4 development evidence is motivation only.

### Stage2 — construct a separate training collection

Freeze a disjoint collection-only pool before collection. Use the qualified frozen candidate; do not use assessment/final-test trajectories to build the bank. Repeated actions/windows from one episode are correlated samples, not independent recoveries. Keep initializations, attempts, successful repairs and action-window counts separately.

Each episode manifest should record source/model/config/candidate hashes; data lineage and split; environment/flow seeds; initial state and image hashes; attempted arm and matched-baseline outcome; full success/horizon/stop reasons; intervention start/end; and persistent paths/hashes for arrays. Use exclusive run IDs, atomic receipts, bounded worker resources and no automatic scored retries.

Each potential training window should retain:

- Pre-action RGB/history, action index and history validity; maintain camera ordering and flow/chunk conventions.
- **Executed** seven-coordinate command with units and clipping, plus original policy proposal separately. Never substitute the policy proposal for the action the helper actually executed.
- Phase ownership: ordinary policy, teacher, or post-handback continuation; whether/when grasp was lost; future targets and masks that never cross episode boundaries.
- Outcome/provenance labels and a declared quality mask/weight. Teacher and successful continuation actions are different supervision sources; the latter are success-filtered self-imitation, not independent expert labels.
- Exact mapping into the checkpoint's action normalization, action chunks and native loader. Verify conversion and round trips; a low loss is not evidence of correct action units.

Prespecify segment inclusion and quality rules before training. Preserve excluded segments and reasons. Do not label contact-loss actions “expert optimal” simply because eventual success followed. Compare teacher-only versus teacher-plus-continuation targets only under a predeclared ablation with equal budgets. A downstream formatter/exporter must fail closed on missing provenance, invalid masks, split violations or ambiguous outcomes. No current exposed case is automatically admitted to the bank.

### Stage3 — test unassisted policy repair

Start all adaptive arms from the same checkpoint per source. Preserve normalization, ordinary-data access, optimizer/update budgets and endpoint selection rules. Primary comparisons:

| Arm | Role |
|---|---|
| Frozen policy alone | Unchanged reference |
| Frozen policy plus helper | Assisted-execution reference; cannot stand in for student learning |
| Ordinary-data continued training | Controls for extra optimization |
| Ordinary anchors plus matched successful self-rollout data | Tests whether recovery targeting adds value beyond extra success data |
| Ordinary anchors plus verified intervention recoveries | Proposed repair method |
| Optional qualified sparse LP/ridge/bias edit | Separate weight-space route after target compatibility is demonstrated |

Match total sampled action windows and update budget when comparing adaptive arms; report distinct underlying trajectories, reuse, original/recovery mixture and collection cost. Define coverage/power, independent training seeds and final-evaluation size before launch, rather than claiming universal minimum counts. Retain every seed and checkpoint outcome; do not promote the best one post hoc.

Evaluate the student **without the helper**, using only normal policy inputs on fresh independent starts. Report paired success, repairs and regressions, uncertainty clustered at the physical initialization, and seeds separately. Repeated noise draws are not new initializations. A separate helper-on evaluation can measure remaining intervention burden; it is secondary and must not hide lack of helper-free learning. Improvement over frozen alone is insufficient if matched ordinary continuation or self-rollout training explains it.

## Proposed paper structure

Retain diagnosis and failed direct-weight-edit findings as motivation and limits. Add a connected methods/results path: causal controller diagnosis → bounded automated recovery → training-data qualification → conventional and, when compatible, sparse policy repair → independent preservation evaluation. The plausible contribution is **causally checked, preservation-aware recovery supervision for LeWAM**, with an explicit comparison of assisted execution and learning without assistance. It is a hypothesis to establish, not a demonstrated novelty claim.

A working expanded title is “From Failure Diagnosis to Automatic Recovery and Policy Repair in Visual Robot Policies.” Avoid promising mechanistic interpretability or sparse weight repair in the title unless the final experiments establish those contributions. The earlier outline remains available; do not silently relabel an intervention-controller paper as an exact replication of Weight-Space Programming.

## Acceptance and related-work assessment

This direction strengthens a research story, but current evidence is not enough to conclude that a paper will be accepted. We have a selected, exposed four-case original-policy result, one simulator task, no rich repair, no independent helper validation and no student-policy improvement from this bank. Acceptance also depends on venue fit, novelty, experimental breadth and reviewer judgment; no venue decision is implied here.

The broad idea already has close precedents. Primary-source abstracts/pages checked2026-11-13 (targeted positioning check, not a complete literature review):

- [Autonomous Improvement of Instruction Following Skills via Foundation Models (SOAR, CoRL2024)](https://arxiv.org/abs/2407.20635) studies learning from autonomously collected robot experience and evaluates policy improvement in unseen environments. Autonomous collection alone is therefore not a novelty claim.
- [Recursive Self-Improvement of Visuomotor Policies through Local Recovery Supervision](https://arxiv.org/abs/2610.05151) describes failure audits, teacher recoveries, student continuation, quality-weighted windows and matched-update student post-training. This is particularly close to the proposed loop; a full method/protocol comparison is needed before claiming a distinct contribution. Treat it as a preprint unless publication status is verified separately.
- [WM-DAgger: Enabling Efficient Data Aggregation for Imitation Learning with World Models](https://arxiv.org/abs/2604.11351) proposes world-model synthesis of recovery data with physical-consistency filtering. Our current helper uses actual simulator execution and privileged state; it does not synthesize recovery with LeWAM's learned dynamics. Calling LeWAM a world model does not erase that distinction.

The strongest missing evidence is: independent helper benefit and preservation; useful disjoint recovery data; statistically interpretable helper-free gains over matched controls; replication that supports the scope of the claim; and a specific methodological distinction from close prior work. These are research objectives, not guarantees or venue-mandated numerical gates. A narrower, carefully bounded negative/controller study is possible if the learning gains fail, but it would need correspondingly narrower claims.

## Implementation sequence and current authorization

1. Freeze and evaluate the existing candidate on new assessment starts.
2. Add a provenance-enforcing manifest/window exporter and native conversion checks; validate with saved synthetic/engineering fixtures without promoting exposed cases into training.
3. Freeze disjoint collection, bounded resource accounting and segment-quality rules; collect all outcomes and build the qualified bank.
4. Freeze and run matched training comparisons, then helper-free independent evaluation.
5. Add sparse compilation only if the target interface and observability prerequisites pass; preserve the original WSP and rich-supervision evidence.

The current request adds this research approach to the plan. This documentation milestone uses0new inference/actions/API/subscription/paid compute. It does not launch autonomous collection, training, physical hardware, or paid jobs; existing completed scopes remain closed. Concrete new runs require their own frozen scope and accounting under the project rules.
