# Paper 2 completion plan: Astra-led weight repair

Status: planning/review only, 2026-11-13. User asked to plan before running. No new inference, training, collection, API call or submission is authorized by this file. The existing $50 direct-API ceiling remains recorded, unspent; it is not a promise that the full paper fits that budget. No subscription, paid Modal or physical robot operation.

This is the current planning entry point. It supersedes the ordering in THREE_STAGE_WSP_PLAN_20261113.md for future WSP work, not historical contracts or results. The original specification's A–F comparison is restored. Helper qualification is NOT a prerequisite for ordinary Astra editing. It remains a prerequisite for the separate recovery-data extension. All numerical choices below are proposed study-design choices, not requirements from the reference paper or guarantees of acceptance.

## 1. The question and the contribution

Can Astra inspect a visual manipulation policy, identify a failure-relevant computation, and write a persistent weight edit that repairs natural motor failures without unacceptable regressions? Does causal diagnostic evidence improve editing over the same editor without those diagnostics, and how does it compare with simple calibration and gradient adaptation?

Astra proposes the changes. Scripts only collect evidence, constrain/apply edits, and measure results. The tested helper temporarily replaced robot actions; it did not edit weights. No runtime teacher/helper is used in the main repair evaluation.

Candidate contribution: a reproducible, controlled study of natural motor-policy weight repair, distinguishing artificial-fault localization, natural-failure repair, and preservation, across original and retrained-rich LeWAM. Do not claim first robotic WSP, general world-model repair, or an independent replication across training seeds from these two related checkpoints. Direct predict_actions evaluation tests policy behavior, not latent dynamics/planning quality.

Working title: **Can Weight-Space Programming Repair Natural Failures in Visual Robot Policies?** Use “mechanistic” in the final title only if causal evidence supports it.

## 2. What is already established

| Item | Evidence/status | What it does not establish |
|---|---|---|
| Native GPU/rendering, paired rollouts, checkpoint/seed provenance | Implemented and exercised; exact replay and hash checks | A successful repair method |
| Iterative Astra numerical interface and weight materialization | Existing sessions and tests; some earlier runs had runtime/feedback/budget failures | A clean new comparison or robust Astra success |
| Natural-failure Astra attempts | Earlier candidates failed/reverted or were not accepted | Impossibility of repair; full reference reproduction |
| Artificial-fault diagnosis | Some localized injected faults; retained repair/final-validation weaknesses remain documented | Natural motor-failure localization |
| Scripted helper H assessment | 384 episodes; original 46/64→47/64, two repairs/one regression; rich 50/64→50/64, zero repairs/regressions | Astra repair or learned policy improvement |
| Recovery training from the new helper | Not run; neither source admitted | Qualified recovery targets |
| Original/rich comparison | Original and newly retrained rich checkpoint available | The deleted Paper 1 rich checkpoint, or an isolated causal effect of “richness” |

H is closed. Keep all earlier failed sessions, unknown interrupted original034, and negative rich-supervision results. No historical runs are repeated to clean up the story. H data remains assessment-only: no Astra practice/prompt examples or training targets. Aggregate H findings can motivate a new protocol, with that exposure disclosed.

## 3. Experimental arms: required core versus extensions

| Arm | Proposer/update | Information and purpose |
|---|---|---|
| A | Frozen source | Paired reference, evaluated on the same starts/noise |
| B | Norm/support-matched random edits | Tests whether direction chosen by the editor matters; generated without test feedback |
| C | Simple action-head/bias calibration | Small mechanical alternative using discovery/development only |
| D | Controlled gradient adaptation | Practical adaptation baseline; ordinary TRAIN anchors, disclosed data and update budgets |
| E | Astra weight edits, standard evidence | Architecture, accessible tensors, failures/successes, action semantics and practice feedback |
| F | Astra weight edits, added causal diagnostics | Same access/budgets as E plus independently prepared diagnostic results, including null results |

E versus F is the central information ablation. Neither requires a successful helper or a positive diagnostic result. If diagnostics are null, F receives the null table; it is not silently cancelled. Do not call F “mechanism-guided success” merely because it received diagnostics.

D must not be a deliberately weak baseline. Specify its ordinary demonstration windows, action loss, preservation anchors, eligible modules, steps and learning-rate candidates before development. A support-matched version is useful; broader adaptation is a separate practical comparator. D uses gradients and targets; E/F do not, so report this access difference rather than claiming identical compute.

Optional, outside the minimum core: recovery-informed Astra, recovery fine-tuning, LP/ridge compilation, a redesigned helper, planning/world-model evaluation, and physical deployment. LP/ridge requires a verified mapping from targets to the flow head; raw executed actions are not flow-velocity targets. These extensions cannot delay E/F or be advertised as completed.

## 4. Exact work sequence and completion receipts

### P0 — freeze the scientific and information contract (no paid calls)

Deliver `CORE_PROTOCOL.json`, `ACCESS_MATRIX.md`, `REFERENCE_ALIGNMENT.md`, and `BUDGET_TABLE.json` for review. They must enumerate sources/hashes, all arms/replicas, split roles, module support, edit norms, prompt versions, API/native budgets, endpoint rules, exclusions and stop behavior. No null values in a launchable contract.

Resolve reference alignment against pinned Experiment 4/8 prompts and logs: retain the repair/preservation objective and large-model numerical workspace; explicitly disclose direct API transport, flow-model architecture, available visuals/activations, inspection/edit restrictions, and much smaller feedback budgets. Never say “exactly the same protocol.” Existing arbitrary 64-coordinate constraints must not silently reappear; freeze a justified sparse/action-stream support using existing operational limits and layer scales before outcomes. The encoder remains frozen in the core study. Weight changes outside the support fail validation.

### P1 — make the evidence and harness genuinely usable

Deliver `EVIDENCE_MANIFEST.json`, example E/F bundles, a complete feedback example, and `HARNESS_ACCEPTANCE.md`.

Each case includes timestamp-linked RGB/history, predicted and executed actions, action normalization/signs, replanning/chunk position, flow timestep/noise, stage/outcome timeline, and selected activations. Document exactly what Astra can see, including privileged simulator diagnostics. Deployment stays image-only. Include failures and ordinary successful behavior; disclose deterministic case-selection rules and omitted cases. Do not select a “nice” case by editor response.

Astra must be able to inspect tensor values through the existing isolated numerical interface, not just receive hand-written guesses. Diagnostics distinguish predictive correlations, fixed-input action effects, and closed-loop effects. F gets causal tables with matched random/negative controls; E gets matched descriptive evidence without those tables. Preserve E/F differences in a machine-readable access audit.

Required local checks: full feedback retains every case; saved edits reload byte-exactly; rollback restores source; no-op actions/rollouts match; action/flow units are correct; sandbox refusals are explicit; final candidate validation has reserved resources; incomplete/ambiguous API charges remain debited; no hidden fallback/retry. Reuse historical injected-fault artifacts for offline acceptance, not as fresh success. A deterministic known inverse tests the materializer, not Astra's intelligence. If a fresh blind injected-fault benchmark is added, give it a separate scope and report it separately; do not consume all natural-repair budget on calibration again.

### P2 — bounded E/F feasibility pilot under the existing $50 ceiling

Proposed pilot: original/rich × E/F, one independent session per cell, four sessions total. Allocate equal $10 session ceilings, with $10 left unallocated; do not give the remaining dollars to a favorable arm or automatically retry failed sessions. This is a feasibility pilot, not the three-replica paper comparison.

Preserve the existing proposed session ceilings as upper bounds for scoping: at most 12 API calls, 16k output tokens/call, 16 snapshot units, 16 native episode-policy units, four native units reserved for final practice validation. Before launch, show a worst-case affordable multi-turn schedule and reserve input/output plus final-response capacity. If these ceilings cannot support meaningful sessions at $10, reduce the planned scope transparently or return a revised budget proposal BEFORE calls; do not silently degrade reasoning or change the model. Use Astra/max, standard direct API, no subscription.

Existing APIBudget reserves the full 1.05M context: at $25/M input +16k×$75/M output it reserves $27.45 per request. Therefore the current transport cannot admit a $10 session. A tested bounded-request accounting implementation is a prerequisite: count/upper-bound the actual serialized request including images and history, enforce that bound at dispatch, cap output, share atomic total/session ledgers, and retain uncertain charges. If a safe bound cannot be established, keep the larger reservation and revise the pilot scope rather than weakening accounting. Published pricing and endpoint/tier must be verified at freeze.

No final T outcomes during this pilot. Use exposed historical discovery (excluding H and old final-test material) and bounded D practice. Run all four declared sessions regardless of early outcomes; report valid edited, valid unchanged, rejected, infrastructure-stopped and budget-stopped separately. All attempted edits are retained in the ledger.

Pilot completion is an honest report, not necessarily a gain. If the harness works but all sessions abstain or fail, record that as bounded negative evidence; do not repeatedly launch until one wins. Decide once whether the full study addresses a sufficiently distinct, testable hypothesis to justify replication.

### P3 — freeze and run the full controlled comparison

Proposed core: E/F × original/rich × three independent editor sessions =12 sessions, with fixed prompts/access/budgets. Three is an initial replication design, not a statistical guarantee. Sessions are separate fresh conversations starting from the exact source; all endpoints retained. Full-core sessions must use a common frozen recipe. If the pilot leads to protocol changes, pilot sessions are not quietly counted as identical replications.

A once/source; C and D with three independently initialized adaptation/search runs each; B with three independently drawn controls per E/F endpoint, matched in support and per-tensor norm, no selection by TEST. Abstained endpoints are unchanged in the intention-to-run method comparison; never pretend they are nonzero edits. Invalid endpoints are reported as failures to produce a candidate, with any fallback scoring stated explicitly. No random nonzero “match” for an unchanged edit.

Freeze C/D search recipes and budgets using TRAIN/D only. Quantify differing demonstration access, GPU updates, snapshots, native feedback, tokens and wall time rather than claiming all resources are equivalent. The full-core monetary/native budget is not yet authorized or known; quote it after P1/P2 accounting. $50 is not the full-paper commitment.

### P4 — independent helper-off confirmation

Partition handling: preserve H64/C128/D32/V16/T64 registry. C remains reserved for optional recovery collection; do not repurpose it silently. Historical permitted discovery and ordinary TRAIN demonstrations support P1/P3. D32 is editor/adaptation practice; specify a balanced four-case practice subset by a rule frozen before E/F. V16 checks only numerical integrity, replay and candidate loading; outcome labels must not select or revise candidates. T remains sealed. All branches/flow repeats of a start stay together.

The existing T64 reservation is too small to promise precise modest gains. Before opening ANY T outcome, freeze a larger independent confirmation registry if required, excluding all historical/H/C/D/V starts; archive rather than overwrite the old reservation. Proposed planning target: 300 independent physical starts per source, one fixed paired flow seed each. With paired discordance q≈0.20, an approximate 95% half-width is 1.96√(q/n): about 11pp at64 and 5.1pp at300. This is a planning approximation, not a completed power analysis. Use prespecified discordance/effect scenarios and exact/simulated power to choose final n before test; do not extend after an unfavorable test. Repeated flow seeds do not replace independent physical starts.

Full proposed worst-case T inventory per source: A1+C3+D3+E3+F3+B18=31 endpoints. At300 starts:9,300 episodes/source;18,600 total, before development, V or causal follow-ups. At the measured H mean of27.56s/episode this is ~142 serial hours; conservative180s caps imply up to930 serial hours. H timing is only a planning proxy. Identical endpoint hashes can reuse outcomes with explicit accounting. A smaller comparison requires an explicit narrower claim and revised preregistration, not accidental omission of controls.

Primary proposed contrasts: F−A and F−D on original, F−E as the causal-information contrast; repeat source-stratified on rich. Freeze multiplicity correction, meaningful-effect and acceptable-regression margins before test. Report paired success differences, repairs/regressions, exact discordant tests and initialization-clustered uncertainty, alongside all editor-replica outcomes. Three editor sessions do not support precise editor-population variance estimates: show each, not pooled pseudo-replication. Original/rich share ancestry and are not independent source-training seeds. No cross-source result may choose settings for the other after evaluation starts.

No runtime helper. No Astra reads V/T outcomes to revise a candidate. After final T, any revisions need a new study/panel and cannot retroactively improve the first result.

### P5 — establish what an effective edit actually does

For any promising edit, use discovery/D for full-versus-reverted, component-only and norm-matched random intervention comparisons, with fixed observations/flow noise and paired native branches. Predeclare the mechanism prediction (which action, stage, preservation behavior changes). Demonstrate necessity/sufficiency only to the extent these interventions support it. Freeze a new independent mechanism panel if confirmation is needed; T cannot become development data. Failure to establish mechanism narrows the claim to empirical editing.

For a negative result, separate: evidence uninformative, proposed hypothesis wrong, intervention changes actions but not outcomes, preserved gain absent, and interface/resource failure. A convincing negative paper needs a calibrated functioning interface and bounded conclusion, not just unsuccessful API calls. Do not infer lack of observability from a failed trigger.

### P6 — replication, manuscript and reproducibility

For a broad natural-policy repair claim, add a genuinely independent checkpoint seed or another suitable manipulation task with a frozen protocol; original/rich alone is a within-lineage comparison. Audit available assets before promising a second task or funding training. This is recommended scientific breadth, not a stated RSS rule. If unavailable, present a one-task case study and narrow all generalization language.

Deliver a paper draft, claim-to-evidence table, complete experiment inventory, paired-results tables, failure taxonomy, source lineage, API/native resource ledger, reproducible analysis commands, anonymized artifact manifest, and selected paired videos. Figures: study workflow, A–F gains/regressions by source/replica, edit locations/magnitudes, representative causal tests, and runtime-helper results clearly separated in an appendix/discussion. Keep failed runs visible. Do not copy a long chronological development log into the main paper.

## 5. What supports which paper claim?

| Outcome | Defensible claim | Still insufficient for |
|---|---|---|
| Independent E/F gain with preservation, replicated and compared with controls | Bounded successful motor-policy weight repair | Mechanistic understanding without interventions |
| F consistently exceeds E with matched access/budgets | Added diagnostic information helps in this setting | Universality across models/tasks |
| Gain explained by simple C or random B | Calibration/search result; limited added Astra value | Distinct Astra advantage |
| Correct fault localization but no natural gains | Gap between artificial faults and natural motor repair | General policy-repair method |
| Valid natural sessions yield no convincing gains | Controlled limitations study if design/explanations are informative | “WSP cannot work” |
| Harness/budget failures dominate | Engineering report | Scientific falsification of natural WSP |

Acceptance cannot be promised. Current evidence does not yet justify a positive repair paper. A strong negative study is possible, but “we tried and it failed” alone is not enough.

## 6. Venue and calendar

Assumption pending user answer: RSS2027, as in the specification. Official CFP checked2026-11-13: Stage1 is a six-page extended abstract (five content +one references), due December4,2026 AoE; methods/hypotheses must be developed but experiments may be preliminary. Stage2, if invited, final paper due April16,2027. The CFP values rigorous negative findings under the extension process; this is not an acceptance guarantee.

Suggested schedule (targets, not guaranteed job runtimes): Nov13–16 P0/P1 and paper skeleton; Nov17–21 affordable P2 plus local controls; Nov22–27 pilot analysis, limited causal follow-up and Stage1 draft; Nov28–Dec3 internal scientific/anonymity review; Dec4 submission only after user approval. Full P3/P4/replication needs a separate resource decision and, if invited, alignment with the Extension Charter. Do not promise to complete the large confirmation grid before the abstract deadline.

Verify Paper1 overlap and current submission status, use anonymized self-citation, remove identifying links/metadata according to CFP, validate all citations and follow the venue's dual-submission policy. The two papers need distinct questions and new evidence, not recycled success tables. No submission action is part of this planning task.

## 7. Literature anchors and scope distinctions

- Original WSP released Experiment8 implementation/logs: https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md — numerical weight workspace, recorded edits and evaluation; adapt with an explicit capability/prompt diff rather than assert exact replication.
- Can LLMs Debug Robots by Editing Their Weights?: https://arxiv.org/abs/2611.09376 — author-reported lexical repair on pi0.5; motor-policy investigations mostly declined/failed to establish gains. This directly limits first-robotics novelty and motivates the natural-motor distinction. Not independently reproduced here.
- Local Recovery Supervision: https://arxiv.org/abs/2610.05151 — relevant to the optional recovery-learning extension, not a substitute for our A–F weight-edit comparison.
- RSS2027 requirements: https://roboticsconference.org/information/cfp/ — recheck before submission.

## 8. Immediate next milestone

Prepare P0/P1's concrete reviewable protocol, E/F evidence examples, safe budget schedule and harness acceptance report, with no new paid calls. Then review the four-session pilot scope. Do not resume the failed-helper dependency chain, launch the entire paper grid, or represent this document as a frozen executable contract.
