# Paper 2 research completion plan

Current status (10 November): see [completed-work and remaining-work roadmap](RESEARCH_ROADMAP_20261110.md)
and [offline trajectory audit](trajectory_audit_20261110/REPORT.md). Calibration
practice improvement failed to replicate on8 fresh starts. No run is active.
Historical plans/results below retain their original scope; this update does not
execute the full confirmation protocol or authorize new compute.


Prepared 9 November 2026 from the reviewer handoff and review of its appended answer.
Status: **implementation and experiment plan; no new execution authorization**.

## Objective and current evidence

Complete a defensible study of whether diagnostic-informed LLM weight edits can repair natural Square failures while preserving successful behavior. Original pretrained LeWAM and new FIT-rich s7/pass5 are distinct frozen sources. The missing historical Paper 1 D checkpoint is not substituted. Current evidence demonstrates working infrastructure and two rejected native-tested candidates, with no successful repair or validated natural failure mechanism.

Primary deliverable: a reproducible empirical paper with bounded claims, including negative results. Successful repair cannot be promised. If calibration or development fails under the prospectively fixed scope, close that variant and assess whether the negative evidence supports publication; do not keep searching until a favorable result appears.

The appended answer in [the handoff](REVIEWER_HANDOFF_20261109.md) supplies suggestions, not measured evidence or an adopted protocol. Retain the original text. In particular:

- McNemar p=1 does not establish identical mechanisms or policy equivalence.
- The editable action stream includes QKV, attention outputs and MLPs across blocks; it is not restricted to a terminal affine decoder.
- Perceptual failure, missing recovery skill and covariate shift remain hypotheses. Flow velocity is an action-generation update, not physical gripper speed.
- Random activation replacement and random weight edits are different controls.
- Three mandatory faults, 100 random edits, 120 trials and zero regressions are not inherited requirements. Final counts and thresholds require prospective justification.
- Closed-form fitting is an additional adaptation method, even without backpropagation. It requires explicit target provenance and budget accounting.

## Execution order and deliverables

| Stage | Work product | Dependency / exit decision |
|---|---|---|
| 0. Evidence and protocol reconciliation | Corrected claim ledger, implementation backlog, source identities and exposure registry | Completed historical attempts remain immutable; unresolved choices named |
| 1. Prepare calibration and usable feedback | Disabled run contracts, fault/oracle manifests, temporal evidence packs, tests and budget calculator | Interfaces and accounting verified locally before fresh model/simulator calls |
| 2. Run bounded calibration | Fresh blinded damaging-fault and unchanged audits, with separate oracle qualification | Establish useful recovery and healthy-copy behavior, or diagnose/close the interface variant |
| 3. Test causal rescue | Predeclared natural-failure hypotheses, paired interventions and controls | Demonstrate a useful corrective effect before compiling it into weights; retain nulls |
| 4. Implement optional target compilation | Separate direct-edit and closed-form-fitting conditions, matched baselines | Admit only targets with valid discovery/FIT provenance and measured corrective value |
| 5. Run matched development | A–F comparison with replicated editor attempts and fair selection budgets | Freeze selected methods/patches or close the variant under a declared stopping rule |
| 6. Independent confirmation | Once-opened locked evaluation, paired uncertainty and preservation assessment | Report outcome regardless of sign; no tuning on confirmation |
| 7. Paper and artifact release | Manuscript, figures, reproducibility package and claim audit | Submission readiness review; record actual submission only after upload |

## Stage 1: implementation backlog

Use existing `weight_space_repair/` modules and explicit `tests/` paths. These are planned changes, not claims that they already exist.

| Task | Existing implementation to extend | Acceptance evidence |
|---|---|---|
| Exposure registry | `wsp_evidence_index.py`, `wsp_service.py` | Every case has source, initialization, flow seed, partition and prior exposure; confirmation requests rejected during development |
| Temporal failure pack | `wsp_feedback.py`, `wsp_snapshot_report.py` | Saved frames around approach/contact/lift/loss/release; actual versus predicted actions; channel units/signs; episode/replan mapping; source-policy outcomes explicitly scoped |
| Fault/oracle manifest | `wsp_controls.py`, `wsp_qualification.py` | Exact forward fault and inverse on isolated copies; known clean source private to evaluator; edited-state hashes and dtype-aware restoration verified |
| Blinded calibration protocol | `wsp_suite.py`, `wsp_session.py` | Neutral labels and identical interfaces for damaged/unchanged copies; explicit abstention; correct final-patch binding and no automatic retries |
| Resource admission | `wsp_live_pilot.py`, `wsp_timing_qualification.py` | Separate turn, kernel, prediction, episode and wall-time limits; paired requests cost both policies; qualification checks remaining budget before starting |
| Corrective intervention API | `wsp_native.py`, `wsp_attention.py`, `wsp_feedback.py` | Read-only observational hooks preserve parity; interventions specify layer, token/time, magnitude and support; fresh native state reset for comparisons |
| Optional target compiler | New focused module beside `wsp_directions.py` | Fixed eligible targets, regularized solve, shape/rank checks, source-copy protection, edit-budget validation, no held-out target access |
| Comparison and reporting | Existing comparison/baseline modules and `wsp_pilot_evaluation.py` | All attempted candidates retained; matched starts/noise; repairs and regressions separate; missing/incomplete outcomes never scored as ordinary task failures |

Do not add a new model/runtime stack. Preserve pinned simulator dependencies, archived prompts and original checkpoint/configuration hashes. A visual-input condition would require an explicitly different proposer interface: current sessions received text and arrays, without image/video attachments. Do not imply that publishing a viewer gives the editor vision.

## Stage 2: calibrate before interpreting more natural failures

Start from the already demonstrated damaging output-bias family. Do not reuse the scored audit as a fresh experiment. Prepare a fresh contract specifying fault magnitude selection independently of its scored outcomes, eligible source copies, private identity key and fixed evaluation cases.

Separate two questions:

1. **Oracle solvability:** can the known inverse recover source tensors and native behavior? This validates the planted task and implementation. The evaluator can know the clean source; the blinded editor cannot receive that identity through `load_original`, filenames or metadata.
2. **Editor recovery:** can the editor diagnose and correct the fault from the declared evidence? Explicitly state whether paired clean-output residuals are provided. Providing them creates an easier supervised calibration condition and must not be confused with blind natural diagnosis.

Include unchanged copies to measure unnecessary edits and abstention. Use a neutral interface and adequate qualified episode timing. Define recovery and preservation criteria before outcomes; exact inverse restoration is an oracle check, not the only admissible beneficial editor patch. A single successful calibration does not establish reliability: define the number of independent editor sessions in the run contract.

Additional permutation or scaling faults are optional subsequent conditions. Qualify behavior and expressibility first; current anti-global-rescaling rules may conflict with a scaling task. Never silently modify the whitelist or constraints to rescue a scored attempt. If calibration fails, inspect the evidence, refusals and inference allocation, then close the variant or prepare a clearly labeled new condition under fresh scope.

## Stage 3: establish a corrective mechanism

Select a narrow hypothesis from eligible discovery data. For example, premature opening may cause grasp loss, or it may follow loss already caused elsewhere. Evidence must distinguish the order and test an intervention; neither interpretation is currently established.

Define an intervention at the proposed component/time, its predicted immediate action effect and its predicted native behavioral effect. Compare source/no-op, corrective intervention, converse intervention and matched random alternatives. Keep original and edited observation/noise fixed for prediction probes. For closed-loop tests, share initial state and noise and report subsequent state divergence rather than claiming time-local causation from whole-trajectory differences.

Where feasible, branch from a saved pre-event simulator state with identical policy history and action-buffer state. Verify exact restoration before interpreting rescue. Prefer several comparable cases/stages over one selected anecdote. A reverse intervention need not always reverse success because of saturation and redundancy; absence of reversal limits the specific mechanism claim. Random controls need not have zero effect: compare distributions and effect specificity under a prospectively chosen number of draws.

State-output controls remain specific to direct action inference. Predictive-dynamics or planner repair is a separate research scope, not required to finish this direct-policy paper.

## Stage 4: distinguish direct editing from target fitting

Retain the current direct WSP condition. Add analytical compilation only as a separately named condition when a useful corrective intervention or eligible target is available.

A closed-form solve should translate a justified activation/action target into a bounded parameter update. Record target generator, source episodes, state/action units, selected layer, regularization, rank, support and all selection attempts. Check preservation targets separately. Expert corrections, original-policy targets and heuristic kinematic targets have different meanings; original behavior alone is not a correct target on failed states.

A regression fit minimizing supervised residuals is fitting even without an optimizer loop. Compare it with a non-LLM solver using the same targets and with gradient adaptation under declared data/parameter budgets. This reveals whether benefit comes from LLM diagnosis, target design, the solver or extra supervision. Do not broaden parameter access implicitly. Dense low-rank updates and sparse coordinate edits require separate accounting for trainable degrees of freedom versus actual changed deployed entries.

## Stage 5: fair development comparisons

| Arm | Required condition |
|---|---|
| A | Frozen source, identical native evaluation |
| B | Random sparse edits matching declared support/count/norm constraints and selection opportunities |
| C | Simple action-head/bias calibration using eligible development information |
| D | Gradient adaptation with explicit FIT target provenance, parameter scope and update budget |
| E | Plain LLM with architecture/full tensor access, task context and matched outcome feedback |
| F | Same LLM/interface plus diagnostic evidence; match other data and search opportunities |

E should not be artificially reduced to an unusable text-only summary while F receives a working inference service. Diagnostic generation costs belong to F's total accounting. Optional analytical compilation is a separate variant, not silently merged into F. Exact FLOP equality between LLM reasoning and backpropagation may be impractical: report separate data, inference, optimization, wall-time and financial budgets and state which dimensions are matched.

Evaluate original and FIT-rich on matched case distributions and hypotheses. Independent editor searches are distinct from turns within a session. One training seed supports a checkpoint comparison; a claim about rich fine-tuning as a method requires independently trained replications. Start with the narrower checkpoint claim unless broader replication is explicitly funded.

Declare candidate-selection criteria, maximum attempts, permitted adaptations and stopping rules before launch. Useful tradeoffs can include preservation, data efficiency or interpretability; beating D on every metric is not a universal requirement for a meaningful contribution.

## Stage 6: sample sizing, confirmation and inference

Prepare a power/sensitivity worksheet before choosing sample size. Inputs include minimum meaningful paired improvement, anticipated repaired and regressed proportions (discordance), desired power/error rate, multiple selected comparisons and clustering over initializations. Use a range of plausible discordance rates rather than inferring them reliably from three discordant discovery pairs. Validate the calculation with exact paired-test simulation where appropriate. This worksheet performs no robot rollouts.

The 16 discovery cases and historical 200-start panel are exposed. The eight unopened pilot seeds are still unused but are not automatically the full-paper confirmation set. Select and lock fresh populations before opening outcomes, explicitly document pretraining/source-data exposure, and freeze all chosen patches and primary contrasts before releasing any confirmation result. Do not open the same panel sequentially for new candidates after seeing earlier results.

Primary outcomes: paired task-success difference and interval, repaired/regressed counts, conditional preservation. Secondary outcomes: stage-specific recovery, support/fraction, norm, command divergence, latency, compute and usage. Cluster repeated flow draws by initialization; disclose editor-search dependence and multiplicity. Timeouts are missing/incomplete execution, not automatic task failures. Any missing-outcome handling must be declared before scoring.

## Stage 7: finish the research record and manuscript

Positive path: demonstrate replicated corrective effects and independent repair benefit with preservation, then write claims no broader than the task/checkpoint evidence.

Negative path: if calibrated, adequately budgeted and repeated attempts fail, report the tested conditions and uncertainty, including successful oracle checks and unsuccessful searches. Avoid a universal impossibility claim. If evidence remains too limited, finish a reproducible technical report and decide whether additional study is worthwhile rather than label it submission-ready.

Required handoff assets:

- Complete attempt ledger, all failures/abstentions and original/rich lineage.
- Fixed protocol and exposure registry; native reset/noise/source checks.
- A–F and optional compilation results with selection and compute accounting.
- Mechanism figures distinguishing observations, interventions and native outcomes.
- Confirmation analysis or explicit record that the development stop prevented confirmation.
- Artifact manifest, archived code/prompts, lightweight reproducibility instructions, access limits and exact source hashes.
- Related-work/novelty audit focused on direct robot WSP; no first-robot-editing claim.
- Final manuscript claim audit, venue requirements, and actual submission receipt only after submission.

## Resource and authorization boundary

This request authorizes preparing the plan. It does not assign a new experiment budget. No existing completed attempt is pending work. No new calls, training or simulator evaluation are launched here.

Each future execution contract must specify: checkpoint/config/data hashes; code/prompt revisions; sources and partitions; sessions and candidate counts; inference/episode/turn caps; timing qualification and total deadline; allowed fitting; local versus cloud route; paid spend cap; stop/abstention rules; immutable output root; readback and shutdown checks. Compute estimates should be ranges based on saved timings, with variability disclosed. Fresh paid work requires explicit scope and spend authorization under AGENTS.md.

**Next implementation milestone:** prepare the exposure registry, temporal evidence schema, bias-fault oracle and blinded calibration contracts, plus scoped tests and a resource estimate. Keep execution disabled until the concrete scope is reviewed and authorized. This milestone should end with reviewable files and test results, not another exploratory model run.
