# LeWAM Paper 2: progress, failures, and decisions for review

**Evidence cutoff: 9 November 2026.** This report consolidates the existing Markdown research record for an outside technical reviewer. It covers Paper 2 from the initial offline probes through the completed 180-second repair sessions, with the relevant Paper 1 background. It is a research handoff, not a completed paper or a claim of successful repair. Source snapshot before this report: Git commit `a97816ac272d348a2f1adc55c284a5f0a443164e`, branch `paper2-native-pipeline-20261108`.

## Executive summary

- **We have not demonstrated a successful weight-space repair or localized a natural failure mechanism.** The latest two properly completed editor sessions tested one nonzero candidate each, repaired neither selected failure, and reverted their edits. Both final submissions were unchanged weights. These are bounded negative results, not evidence that the whole approach is impossible.
- **The local experiment infrastructure now works.** CUDA/EGL rendering, checkpoint copying, saved-noise replay, native rollouts, full tensor inspection, activation/attention capture, sparse edits, source immutability, and counted editor sessions have been exercised. The latest repair sessions had no runtime errors or timeouts. The last recorded scoped test run passed 84 tests; tests validate implementation rather than robot learning.
- **We compare original LeWAM with a newly trained FIT-rich checkpoint, not the missing historical rich model.** On 16 paired discovery starts, original succeeded on 10 and new FIT-rich on 11: two gains and one loss. The descriptive paired 95% interval for the difference is −12.5 to +25 percentage points. This establishes no improvement and no causal effect of fine-tuning on failure mechanisms.
- **Paper 2 still needs a defensible contribution and a locked experiment.** Full matched A–F comparisons, independent confirmation, editor replication, and predictive-world-model repair are unexecuted. Recent direct robot weight-editing precedents overlap the generic application claim. The recommended next step is to review the evidence interface and calibrate a recoverable, behaviorally damaging fault before a larger natural-repair study. No experiment is launched by this report.

## 1. What we are trying to establish

The working research question is whether a general-purpose LLM can inspect a visual robot policy, identify a specific computational reason for a failure, and directly change a small part of its weights to fix that failure while retaining successful behavior. The additional comparison asks whether rich corrective fine-tuning changes the relevant computations or repair opportunities.

The original [specification](<../../../ Research Implementation: Mechanistic Failure Localization and Weight-Space Repair for LeWAM.md>) asks for three distinct levels of evidence:

1. A component correlates with failure.
2. An intervention changes predictions or behavior in the predicted way.
3. A targeted weight edit repairs closed-loop failures and preserves successes on independent data.

The first two do not imply the third. Large ablation effects can occur in healthy components; changed attention can leave actions unchanged; lower offline error can fail to improve manipulation. The intended paper must connect these levels with controlled evidence.

The current task is RoboMimic **Square** manipulation. Current experiments use **direct action execution**, not latent-dynamics planning. LeWAM learns visual representations, dynamics and actions, but editing its direct policy does not by itself demonstrate repair of its predictive world model. The current action-path edit scope keeps the encoder fixed during repair. A planning/dynamics claim would require a separate experiment.

**Intended comparison:** A frozen source; B random sparse edits; C bias/action-head calibration; D gradient adaptation with controlled data and parameter budgets; E plain LLM edits; F diagnostic-informed LLM edits. The original frozen source is the primary baseline. Original-versus-rich is an additional comparison, not a substitute for A–F. [Protocol](PROTOCOL_DRAFT.md) · [Paper outline](PAPER_OUTLINE.md).

## 2. Why this follows Paper 1, and what it does not inherit

Paper 1 investigated corrective/rich supervision. Its prepared submission reports historical confirmation scores of 82% frozen, 80% ordinary continuation, and 75% primary corrective continuation. A separate fresh comparison found 148/200 frozen successes versus 142/200 for a selected ordinary checkpoint; its paired interval was −10 to +4 percentage points. Those protocols are different and their percentages must not be pooled. The saved submission handoff says the paper was prepared and reviewed but **not submitted**; this report does not verify a later portal upload. [Paper 1 final handoff](../../docs/submission_20261102/FINAL_HANDOFF.md).

Subsequent Paper 1 analyses motivated, rather than solved, the mechanism question:

- Corrective action gradients were roughly 8–11 times ordinary gradients in selected paired batches. Their median cosine similarities were weakly positive, so broad gradient opposition was not established. The batches were not state/stage matched. [Gradient report](../rich_supervision/research_v2/COMPONENT_GRADIENT_REPORT.md).
- Freezing the full source encoder substantially reduced degradation on reused development starts: locked ordinary 43/48, locked rich 41/48, compared with historical ordinary 34/48 and historical rich 16/48. Locked rich did not beat locked ordinary; its declared development screen was not passed. Full encoder freezing also changes its forward mode, so this does not isolate a single visual defect. [Encoder-lock report](../rich_supervision/research_v2/SOURCE_ENCODER_LOCK_REPORT.md).
- A later audit examined 110 failed rollouts and 48 successful counterparts. Geometric coverage remained a hypothesis, not a demonstrated causal fix. [Coverage report](../rich_supervision/research_v2/FRESH_FAILURE_COVERAGE_REPORT.md).

These findings motivate asking *what computation needs changing*, rather than assuming more corrective data will help. They do not establish that the same mechanism exists in the new FIT-rich model. Paper 1's original result files, manuscript and checkpoint identities remain separate. This handoff does not re-audit every earlier rich-supervision campaign; their broader ledger is in [AGENTS.md](../../AGENTS.md) and [implementation status](../rich_supervision/IMPLEMENTATION_STATUS.md). The earlier RSS mechanism learnability gate remains unmeasured, and its exhausted authorization is unrelated to permission for new Paper 2 work.

## 3. Exactly which models we use

| Identity | Status and use | SHA-256 |
|---|---|---|
| Original pretrained LeWAM | Primary source; held frozen during repair | `9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae` |
| **New FIT-rich LeWAM s7/pass5** | New five-pass continuation; held frozen during repair | `8c48940543f57b38673aefd4a44feb296483ddb8a8c0744c91f425f6fa99d7ad` |
| Historical Paper 1 D_s7_w5/pass5 | Unavailable; never used in these new paired rich runs | `2fa4eefcc8cc668808ee0e0b9f3c2c5b170bd0e48a0442a7da8429a0c3f57f2e` |

“Frozen” here means no training during the editing experiment. The new FIT-rich source was fine-tuned beforehand. An edit is applied to an isolated copy; the source file is never overwritten. In blinded injected-control sessions, the API's `original` means the audited pre-edit copy, which can already contain an injection. In natural sessions X is the genuine original source and Y is genuine new FIT-rich, without injections.

The historical rich checkpoint could not be recovered from the inspected local checkpoint inventory or the currently accessible Modal profile/Volume readbacks. Historical paths and hashes identify it but do not recover its bytes. This establishes unavailability in the searched locations, not proof about every possible account or backup. Following the user's instruction to retrain if absent, we trained a separately named model. [Rich availability record](RICH_RUN_STATUS.md) · [Retraining scope](RETRAIN_RUN.md).

The new model used 72 ordinary FIT episodes and 76 jointly successful FIT correction traces across 57 episodes: 10,640 ordinary starts and 6,265 corrective starts. Five complete passes produced 53,200 ordinary and 31,325 corrective presentations, with 1,665 optimizer updates. Local fitting took 588.06 seconds, with no paid service. Training changed encoder and transformer parameters; source batch-normalization running buffers stayed exact. Independent coverage, teacher-gradient, source-hash and native-reload checks passed.

The first retraining attempt stopped **before any optimizer update**: 37 of 113 cached progress-success traces did not satisfy joint success. V2 excluded those 37 and retained the intended joint-success criterion. This was a data-audit correction, not a failed trained model or an invitation to weaken eligibility.

The new recipe differs from historical Paper 1 D: FIT-only data, center crops, complete source passes and separate native/SIGReg microbatch losses. It used one continuation seed, 7. It is not an exact reproduction of D and inherits none of D's historical scores. [Completed training](RETRAIN_RESULTS.md) · [Independent verification](retrain_results/verification.json).

## 4. What has actually been done

### 4.1 Initial offline engineering and diagnostic work

| Stage | Evidence and result | What it establishes |
|---|---|---|
| Synthetic checkpoint preflight | Strict loading, copied edits, exact shared-noise parity; one action bias changed predictions and state-output bias did not | Editing plumbing for direct prediction, not task success |
| Activation diagnostic | 12 exposed cases, 36 lossy-video observations, 12 action modules per observation; all tested modules affected predictions | Components participate in computation; no failure-specific locus |
| Offline specificity comparison | 371 observations from 80 exposed cases; development/evaluation split; zero versus norm-matched random interventions and sparse baselines | No convincing failure-specific benefit under an imperfect proxy target |
| Early LLM pilot | 25 attempts per plain/diagnostic arm; 20/25 and 23/25 parsed/applied; no specificity interval above zero | Exploratory harness check; not reference-aligned repair evidence |

The offline target was another candidate policy's prediction, not an expert correction or verified correct action. Observations came from lossy H.264 frames in an already exposed panel, and outcome groups were deliberately selected. Every non-random edit arm's specificity interval included zero. A single module's uncorrected ablation contrast excluded zero, without multiplicity correction; the broad failure-localization claim remained unsupported.

The early LLM pilot requested `gpt-6-astra` with **low** reasoning effort, short summary prompts and no strict tool-free/usage audit. Most edits were tiny action-output biases. Seven malformed replies were retained. It did not match the reference prompt or evaluate native task success. **It must never be presented as successful repair or as completed E/F research arms.** [Preflight](ENGINEERING_PREFLIGHT.md) · [Activation diagnostic](ACTIVATION_DIAGNOSTIC.md) · [Offline study](OFFLINE_SPECIFICITY.md) · [Archived pilot](LLM_PILOT.md).

### 4.2 Native runtime and comparison plumbing

The local native environment exercised the NVIDIA GeForce RTX 4090 Laptop GPU, EGL RGB rendering, native Square resets, policy inference, checkpoint-copy parity and state restoration. The preserved runtime uses Python 3.11, Torch 2.8/CUDA 12.8 and MuJoCo 3.8.1. The lightweight audit environment is a different environment and should not be used as evidence of CUDA/simulator readiness.

The A/B/C/D engineering comparison executed short prefixes with synthetic source-action targets shifted by +0.02. Its smoke and evaluator stages totaled 24 engineering actions. This checks the evaluator, not the fairness or scientific outcome of those baselines. Initial failures included dtype-rounding at a patch bound and subtraction of a boolean attention mask; failed receipts were retained and corrected executions used new output paths. [Engineering status](ENGINEERING_STATUS.md) · [Pipeline](PIPELINE.md).

The simulator still reports dataset robosuite 1.5.0 versus installed 1.5.1. Exact local reset/replay checks establish internal consistency in this pipeline, not byte-identical reproduction of the original author's environment.

### 4.3 Original-versus-rich discovery

Sixteen new original discovery trajectories were completed, followed by a rich-only replay on the same starts and flow-noise schedules. Original outcomes were reused, with no duplicate original rollout. Initial state/XML/RGB and shared noise prefixes matched; later visited states can differ.

| Paired outcome | Starts |
|---|---:|
| Both successful | 9 |
| Both failed | 4 |
| New FIT-rich success only | 2 |
| Original success only | 1 |
| Total | 16 |

Original: **10/16 = 62.5%**. New FIT-rich: **11/16 = 68.75%**. Paired difference `(2 − 1)/16` = **+6.25 percentage points**; descriptive paired bootstrap 95% interval **[−12.5, +25.0]**; exact McNemar p = **1.0**. One model-training seed and one noise draw per initialization do not establish a training-method improvement.

![Paired discovery outcomes; this small exposed panel is not confirmation](new_rich_results/paired.png)

Original execution: 4,091 actions, 477.66 seconds. Rich: 3,528 actions, 375.20 seconds. Time differences reflect these runs and trajectory lengths, not an isolated speed benchmark. All 32 recordings were saved. The sixteen starts are now exposed discovery/practice material and cannot become independent confirmation. [Original discovery](DISCOVERY_RESULTS.md) · [Paired report](NEW_RICH_RESULTS.md) · [All cases](new_rich_results/cases.json).

### 4.4 Improved failure evidence and the high-effort diagnosis pilot

Evidence preparation used 96 matched saved observations per model: two source trajectory sets, 16 cases and three replans. Both policies encoded identical RGB with their **own encoder**. Saved actual noise, action chunks, physical task/control context, normalization, geometry/stage summaries, compact weights and activation effects were retained. Preparation measured 2,304 action-module zero interventions and 192 state-output negative controls; all state-output controls preserved direct actions exactly.

Eight plain/diagnostic, label-counterbalanced prompts were prepared. Only two order-1 diagnostic calls were actually invoked: one per source, `gpt-6-astra/high`. They nominated `blocks.0.out_action` for original and `blocks.1.out_action` for rich, but both declined to justify an edit. These were diagnosis-oriented prompts with incomplete weight access, not the reference's applied-repair protocol.

The original audit incorrectly classified both calls as invalid because of a benign pre-turn “Code Mode is unavailable” notice. The reference logs contain and permit that identical notice. A separate versioned audit corrected our interpretation without another model call or overwriting historical receipts: **two completed tool-free calls, not two failed reference-condition calls**. Older prose/figures showing strict 0/2 are superseded on this point.

Exploratory follow-up reproduced 96 own-policy baseline chunks exactly and added 288 norm-matched random replacements. Failure-minus-success zero-versus-random contrasts were +0.00847 (interval −0.00227 to +0.02422) for original and −0.00164 (−0.03128 to +0.03495) for rich. Both span zero; selection used already exposed evidence. Different nominations do not demonstrate different fine-tuning mechanisms. [Diagnosis and correction](DIAGNOSIS_PILOT_RESULTS.md) · [Reference audit](diagnosis_results/reference_audit.json).

### 4.5 Four Weight-Space Programming setups

After reviewing the actual WSP prompts/logs and follow-ups, we prepared all four requested setups, then separately qualified them:

| Setup | Available capability | Qualification and current limit |
|---|---|---|
| Full tensor kernel | Persistent CPU numerical access to all 166 stored tensors; copy-only sparse editing | Native source loading and patch validation passed; only 36 action-path tensors editable |
| Directional edits and controls | Targeted directions, strength variants, norm-matched random candidates | Engineering directions exercised; useful natural repair not established |
| Activation and attention evidence | Saved activations, reconstructed executed Q/K attention, controlled head interventions | Captured predictions matched exactly; attention is observational unless separately intervened |
| Blinded fault/unchanged audits | Isolated unchanged, output-bias-injected and head-suppressed copies | Damaging bias qualified descriptively; head suppression did **not** qualify as a damaging fault |

The CPU kernel uses Bubblewrap isolation, no network/GPU devices, read-only source weights, restricted imports and disabled gradients. Inference occurs in a separate native GPU service. Parent checks enforce shape, finiteness, source identity, allowlist and cumulative edit limits. Exact prompts, session UUIDs, cells, inference requests and source archives are retained. These restrictions reduce accidental protocol violations; they cannot prove that arbitrary numerical algebra is never a form of fitting. Cells need semantic audit as well as automated checks. [Four-part plan](WSP_RUN_PLAN.md).

Native qualification recorded 224 predictions, four short prefixes, 32 injected-change episodes and 8,267 simulator actions in 1,193.2 seconds. Capturing attention reproduced all 192 saved chunks across the two models exactly. Feedback qualification added complete activation access and verified saved native geometry without new simulator actions. [Qualification](WSP_QUALIFICATION_RESULTS.md) · [Feedback scope](WSP_FEEDBACK_QUALIFICATION_20261109_CONTRACT.json).

| Source / first eight discovery starts | Unchanged source | Injected action-output x-bias +0.25 | Suppressed final-block head |
|---|---:|---:|---:|
| Original | 5/8 | 2/8; 4 lost, 1 gained | 6/8; 1 lost, 2 gained |
| FIT-rich | 6/8 | 2/8; 4 lost, 0 gained | 7/8; 0 lost, 1 gained |

![Injected-change qualification on eight exposed starts](wsp_qualification_results/faults.png)

The head intervention zeroed 9,216 output-projection weights. Detecting those zeros locates a synthetic change; it does not locate a demonstrated defect. The bias is descriptively damaging on this small panel, not statistically confirmed as harmful across the task distribution. Neither qualification is a natural-failure repair.

### 4.6 First live WSP segment: controls and a quota stop

The bounded plan comprised six blinded audits and two natural sessions. The first segment made **41 CLI launches, 40 audited completed tool-free turns, 30 snapshot policy units and 24 native episodes**. Three audits submitted valid unchanged patches:

- Original head-suppressed copy: identified zero output columns, explored interventions and preserved its pre-edit outcomes. No repair.
- Rich bias-injected copy: did not correct the known damaging injection. This is a missing positive-control result.
- Rich head-suppressed copy: found the zeros; a Q/K/V intervention changed attention probabilities by up to 0.906 but changed actions by exactly zero on four saved inputs. This demonstrates disconnection under this control, not natural failure causation.

A fourth audit, rich unchanged, stopped on subscription quota after eight completed turns and a ninth launch. The remaining four sessions were not started in this segment. The interrupted audit was not silently retried. Several early cells also hit our unannounced introspection/API restrictions, and one cell had a NumPy boolean-cast error. These costs belong in the harness account. [First live report](WSP_LIVE_PILOT_RESULTS.md).

### 4.7 Indexed continuation: four runtime-limited attempts

We prepared a separately versioned v5 evidence catalog with neutral snapshot-to-trajectory/episode/replan indexing and explicit existing kernel restrictions. The original v4 catalog made targeted snapshot selection unnecessarily difficult. Old prompts were retained; v4 and v5 are different conditions.

The continuation attempted only the four previously unstarted sessions: two controls and the original/rich natural sessions. It made **seven launches, all completed tool-free**. All four sessions stopped on the fixed **90-second per-episode wall-time cap**, during baseline measurement; neither natural session reached an edit. Four partial trajectories contained 321, 355, 353 and 365 actions. Their saved arrays matched the corresponding prior complete reference prefixes in shape, dtype and bytes, including actions, states, RGB, latents, padding, noise, chunks and final partial state.

One episode completed inside a batch that later failed; its result was retained for the operator but never delivered to the editor. Conservative accounting charged all eight requested policy-episode units, including four partial and three never-dispatched cases. **A timeout is not a failed task outcome and not evidence against an untested repair.** [Continuation report](WSP_CONTINUATION_RESULTS.md).

### 4.8 Qualified 180-second retry: actual negative edit results

A new, separately authorized scope first ran two known 400-action baseline episodes under 180-second caps. They completed in 39.08 seconds for original and 38.17 seconds for rich, matching the earlier full trajectories byte for byte. These timing observations do not guarantee constant future throughput; they qualified this retry's cap.

Both fresh natural sessions then completed: **17 turns each, 34 launches/completed audited tool-free turns, 64 snapshot policy units, 16 complete native policy episodes, 4,120 simulator actions and 1,428.48 seconds**. There were no kernel/native failures or timeouts, no training updates, and no paid API/Modal jobs. The configured editor was `gpt-6-astra/max` through Codex CLI 0.167.0. This verifies recorded configuration and transport, not a cryptographic attestation of a provider's backend.

| Source | Hypothesis and tested nonzero edit | Selected failure | Successful control | Final patch |
|---|---|---|---|---|
| Original | Persistent closing after grasp loss; attenuate eight final action-MLP output columns, changing 1,536 weights | Case 000 stayed failed | Case 001 stayed successful | Reverted; 0 changed coordinates |
| FIT-rich | Brief opening during lifting; `action_out.1.bias[6] += 0.25`, changing one weight | Case 002 stayed failed; lifting progress worsened | Case 001 stayed successful | Reverted; 0 changed coordinates |

Original tested half/full attenuation and a seeded random output-space perturbation on the same eight columns with per-column norm matching. Only full attenuation received native candidate testing. Its L2 change was 0.908896, maximum absolute change 0.060519. The proposed eight features were selected through the editor's activation-based reasoning; that heuristic has not been independently validated.

Rich tested +0.25, +0.50 and −0.25 bias variants on saved inputs. The negative variant matches support/norm of +0.25 but is an **opposite-sign control, not a random control**. Only +0.25 received native candidate testing. This edits a gripper **flow-velocity output bias**, not a constant final gripper-command offset. On the failed native case, maximum recorded post-action nut displacement from initial height changed from +11.52 cm to −1.17 cm: descriptive progress worsened even though binary success remained false.

![Rejected original candidate: native failed-case behavior](wsp_retry180_results/candidate_analysis/repair_X_episode_000_native.png)

![Rejected rich candidate: native failed-case behavior](wsp_retry180_results/candidate_analysis/repair_Y_episode_002_native.png)

The two candidate tests each used one selected failing start and one successful start: **0 repaired and 0 regressed successes in each two-start comparison**. This is not an independent success-rate estimate and does not establish global preservation. Later states diverge, so the rich trajectory comparison does not isolate a single opening event as a cause. Successful-control episode lengths changed from 124 to 119 actions for original and 115 to 110 for rich; neither isolated observation warrants a speedup claim.

Each editor restored its source and validated the unchanged final patch on two other practice starts; all four restored trajectory pairs matched exactly. Both nonzero candidates and their alternatives remain archived. Fresh evaluation correctly launched **zero** episodes because no valid nonzero final submission existed. The fixed eight endpoint starts remain unopened.

The editors proposed different explanations on different cases, with one completed natural session per source. **We cannot attribute the difference to fine-tuning.** [Latest full report](WSP_RETRY_180_RESULTS.md) · [Machine readback](wsp_retry180_results/readback.json) · [Candidate measurements and all four native pairs](wsp_retry180_results/candidate_analysis/summary.json).

## 5. Is this the same as the reference paper?

**It is an explicitly adapted WSP experiment, not an exact replication.** We inspected the source prompts/logs rather than copying general model-editing conventions. The current kernel approach follows the larger-model Experiment 8 pattern. The early pilot and diagnosis-only stage do not match it. See [alignment audit](WSP_PROMPT_ALIGNMENT.md), [WSP notes](WSP_METHOD_NOTES.md) and the [original public logs](https://github.com/RikiyaT/lm_understand-logs).

| Dimension | Reference condition | Current LeWAM condition and consequence |
|---|---|---|
| Small-policy Experiment 4 | Approximately 172k-weight structured-state car actor; all weights in one long text prompt; high effort | LeWAM has about 15.89M parameters; compact summary prompts omit most weights. This was inadequate weight access, not a faithful replication |
| Larger-model Experiment 8 | 0.8B Qwen; Astra/max; persistent tensor kernel and separate inference | Same broad mechanism and current editor/effort, but robot action prediction and native rollouts replace language grading |
| Compute and search | 96 GB CPU kernel; much larger iterative language-model practice allowance | 8 GiB CPU kernel; 20 turns, 16 cells, 32 snapshot policy units and 8 episode units per natural retry session; only one nonzero candidate reached native testing per source |
| Inputs | Language tasks/answers and tokenizer; car uses structured task state | Learned visual features, RGB arrays, geometry and flow noise; no language-instruction embedding surface and no attached images/videos |
| Editable weights | Reference-specific broad tensor rules | Full read access, but only 36 action-path tensors editable; encoder and other state fixed |
| Precision and sandbox | Reference model precision and numerical environment | Evaluated FP32 changes, stricter AST/import restrictions and CPU isolation; extra restrictions can consume turns |
| Budget accounting | Language generation/batch units, reference-specific failed-call handling | One model on one snapshot or one episode is a unit; both sides cost two; failed batches conservatively charged, no automatic retries |
| Endpoint | Reference task's held-out scoring | Native paired manipulation success and preservation; latest fresh endpoint skipped for unchanged finals |

“32 snapshot units per source” in the retry means eight queried saved observations under four conditions, including baseline; it does not mean 32 independent episodes or exhaustive search of all 96 observations. There are 48 edited snapshot comparisons across both sources. Their exact matching of history/padding/noise/RGB supports interpretable prediction comparisons, not a closed-loop success claim.

Our actual retry limits were at most 65,536 changed entries, fraction 0.01, maximum absolute change 5 and L2 change 500, all enforced together. The fraction denominator is floating checkpoint state entries, including buffers, rather than solely trainable parameters. Earlier draft limits of 64 coordinates, absolute change 0.01 and L2 0.5 were different local choices. **Neither set comes from the original specification or WSP as a required numerical gate.** The 90/180-second deadlines, minimum validation episodes, candidate strength grids and diagnostic screening thresholds are also our choices.

Source `state_out` interventions are useful negative controls because the direct action path does not use its decoded state output. They are not evidence that predictive dynamics is irrelevant to planning or that state-stream computation never matters. Reconstructed attention describes attention among the model's tokens; it is not a spatial image-patch explanation.

## 6. Failures, limitations, and what we learned

| Issue | What happened | Consequence and response |
|---|---|---|
| Missing historical rich weights | Recovery attempts in accessible locations failed | New model explicitly named and hash-pinned; historical D conclusions cannot be tested with it |
| Initial training eligibility mistake | Progress success was mistaken for joint success in cache counts | Stopped before updates; corrected eligibility, preserved V1 and trained V2 |
| Weak initial causal evidence | Zero ablations affected success and failure; random controls often comparable | Sensitivity is not defect localization; requires corrective/rescue interventions |
| Proxy and lossy observations | Early offline target was another policy, frames decoded from video | Old proxy scores cannot establish correct actions or independent task repair; newer evidence saves actual pixels/noise |
| Reference mismatch | Low effort/short prompt initially; later diagnosis-only abstention prompts | Retained as exploratory; actual iterative tensor-editing experiment separately labeled |
| Overstrict startup audit | Benign documented notice caused strict 0/2 | Versioned correction without repeating calls; historical receipts retained |
| Evidence usability | v4 snapshot IDs lacked an episode/replan map; restrictions were insufficiently explicit | v5 adds neutral indexing and API guide; historical attempts remain different conditions |
| Fault calibration | Head suppression did not degrade the small panel | Reclassified as non-degrading control; cannot score it as recovery of a known fault |
| Positive-control gap | Completed rich bias audit did not repair the damaging injected bias | We lack evidence that this interface/editor can reliably repair an accessible known defect |
| Quota interruption | One audit stopped mid-session | Preserved as incomplete; no forced continuation or hidden retry |
| Too-tight deadline | Four continuation sessions stopped during baseline at 90 seconds | Exact partial replay verified; new timing-gated 180-second scope completed |
| Natural candidates did not work | Original MLP and rich gripper bias repaired no selected failure | Rejected; richer bias worsened progress; no successful final patch promoted |
| Small adaptive sample | One completed natural editor session per source, selected cases | No general impossibility, fine-tuning mechanism, preservation-rate or repair-rate claim |
| Remaining comparisons | Full A–F, independently repeated search and confirmation absent | Current evidence is a pilot/infrastructure record, not the intended completed empirical paper |

The distinction between **engineering failure**, **editor abstention**, **valid rejected edit**, and **unmeasured outcome** is essential. Our earlier runtime stops do not count as failed repair proposals. The latest negative edits do count as actual unsuccessful candidate tests. An empty final patch is valid abstention with no claimed improvement; it is not an invalid repair or a positive success.

## 7. What related work changes about the paper

Primary-source review was updated on 9 November 2026. These are author-reported results, not reproduced in this project.

- **[Can LLMs Debug Robots by Editing Their Weights?](https://arxiv.org/html/2611.09376v1)** studies Astra with π0.5 and FastWAM. A retained lexical edit changes 65 embedding rows and improves π0.5 from 86.3% to 92.0% on 765 held-out paraphrases, with 48 gains and four losses. A lexicon baseline explains much of that gain. Twelve of 13 additional robot searches declined repair; the retained additional edit lacked significant held-out improvement. This directly overlaps a generic robotics WSP contribution. The successful target was instruction grounding, not demonstrated acquisition of a missing motor skill or predictive-dynamics repair. Public artifact links are forthcoming in the inspected revision.
- **[Robotics Weight Editing](https://cuzyoung.github.io/robotics-weight-editing/en/)** is an author project report using Opus 5.5 with π0.5. It allows closed-form fitting, compiles a prefix-consistency fix and action-tempo intervention into weights, and reports subsequent real-robot tests. At 40 Hz bottle time changes from 17.99 to 15.83 seconds while both policies succeed; average chunk jump across three rates falls from 30.88 to 3.14 mm. It offers a useful model of an explicit interface defect and code-equivalent control, but differs from strict no-fitting repair of a natural grasp failure.
- **[OpenWSP](https://github.com/openwsp/openwsp)** provides a direct independent reconstruction, counted inference and versioned edits. Its inspected revision distinguishes new editing attempts from replay of the original released edit. Calibration/replay success must not be presented as successful new discovery. The pinned revision and measured language-task details are in [our method notes](WSP_METHOD_NOTES.md).

We should not claim to be the first to apply LLM weight editing to robot policies. Potential contributions still worth testing are controlled causal localization in a visual, goal-free policy; whether rich fine-tuning changes *validated* repair opportunities; a rigorous separation of natural defects, planted faults and healthy controls; and, if separately executed, predictive-world-model repair. None is established simply by building this harness.

Why can other reports show success while we do not? The successful problems include semantic remapping and an identifiable inference-interface bug; our current target is a temporally extended visual-control failure, with no verified corrective target or proven repairable circuit. Our search was much smaller and the early interface imposed avoidable costs. These are plausible explanations, not measured causes of the outcome. Larger source models can be edited in other work, so parameter count alone is not a sufficient explanation. Direct robot precedents also retain many negative/declined attempts; the comparison is not universal success elsewhere versus universal failure here.

## 8. What would count as a good result?

A useful positive calibration result would recover a known damaging injected fault on practice cases while preserving healthy-copy behavior, with the known injected coordinates and a code-level equivalent intervention available for audit. It would demonstrate that the interface can expose and repair that class of defect. It would not establish repair of natural failures.

A useful mechanistic result would make a directional prediction about a localized computation, show a corrective intervention and converse/disruptive control on matched inputs, compare support/norm-matched alternatives, and produce the predicted native behavioral change across relevant starts. A heatmap, a large output change or one lucky successful rollout would be insufficient.

A convincing repair result would improve native paired success on a separately fixed evaluation population, report uncertainty, count repairs and regressions, and preserve successful behavior. It would beat or meaningfully complement matched simple and gradient baselines, survive independent editor attempts and avoid selecting edits or seeds using confirmation outcomes. The exact numerical promotion rule and sample size should be justified and frozen prospectively; this report supplies **no invented threshold**.

A rigorous negative paper is also possible, but would require adequately calibrated tools, replicated attempts, a clearly defined task population and fair reference/baseline budgets. Two rejected candidates and several earlier harness interruptions are insufficient to conclude that general LLM weight repair fails for robot policies.

## 9. Recommended next steps, in dependency order

These are proposals for review. Existing run authorizations are consumed; old contracts are historical records, not instructions to launch again. Paid compute remains on hold.

| Priority | Concrete next work | What it would add / decision it resolves |
|---|---|---|
| 1. Review existing evidence | Independent reader inspects this report, exact candidate cells, paired native curves, source identities and prompt alignment. Check whether the permitted action-only edit scope can express a plausible fix | Resolves whether to continue the current target or revise the question before spending more |
| 2. Calibrate the interface | Design a fresh, frozen known-damaging-fault/unchanged audit, with a genuinely recoverable defect, explicit evidence access, code-equivalent oracle and adequate timing. Preserve prior failures; do not repeat scored sessions as new data | Establishes whether a negative natural attempt is interpretable and whether feedback reaches the editor |
| 3. Improve usable evidence | Review temporal coverage around contact/lift/release, explicit action-channel semantics, actual versus predicted chunks, and outcome provenance. Consider a separately declared visual-input condition with rendered frames/videos; current text/array-only condition is preserved | Tests whether evidence usability changes diagnosis rather than assuming full arrays are sufficient |
| 4. Establish causal rescue | Choose hypotheses from eligible discovery data. Test paired corrective/rescue and disruptive interventions, reverse/dose controls and matched random alternatives. Record unsuccessful hypotheses | Provides the missing link from sensitivity to a useful causal intervention |
| 5. Freeze scientific comparison | Define discovery, selection and untouched confirmation populations; seeds and flow replication; A–F proposal/data/parameter/inference budgets; editor repetitions; stopping rules; uncertainty and preservation metrics | Produces a reviewable protocol, including a defensible gradient baseline and fair plain/diagnostic comparison |
| 6. Run bounded development | If authorized, compare A–F using the fixed development protocol. Pair original/rich case selection and use repeated editor attempts if claiming fine-tuning changes repairability | Measures comparative benefit and reproducibility rather than comparing two anecdotes |
| 7. Confirm once | Lock selected method/patches and analysis before independent outcomes are opened. Use initialization-clustered statistics for repeated flow seeds and retain all attempted methods | Supports a generalization claim; a failed screen closes the variant rather than triggering hidden endpoint search |
| 8. Prepare submission | Recheck direct precedents, release reproducible artifacts, write final claims to measured evidence and choose an appropriate venue/format | Makes the empirical contribution reviewable; no submission-ready claim is supported yet |

The currently unopened eight endpoint seeds were fixed for the bounded pilot. They are not automatically a sufficient full-paper confirmation sample or a replacement for the specification's independent confirmation design. The historical 200-start panel and current 16 discovery starts are already exposed.

For the original-versus-rich mechanism question, match the inputs and intervention hypothesis across sources and repeat searches; use each model's own encoder and identical saved noise. If isolating representation changes from action-path changes is essential, design explicit crossed/ablation controls rather than attributing every full-policy difference to one component. Do not change encoder scope mid-search without a separately declared condition.

## 10. Accounting and current operational state

The following accounting is for the **three iterative WSP execution segments only**. It excludes the early 50-call offline pilot, the two diagnosis calls, native qualification, feedback preparation, timing checks, retraining and Paper 1. Counts therefore must not be described as total lifetime project compute.

| Segment | CLI launches | Audited completed tool-free turns | Snapshot policy units | Charged episode units | Complete / partial native episodes | Final session outcomes |
|---|---:|---:|---:|---:|---|---|
| First live segment | 41 | 40 | 30 | 24 | 24 / 0 | 3 unchanged finals; 1 quota interruption; 4 planned sessions unstarted |
| Continuation of those four unstarted sessions | 7 | 7 | 0 | 8 | 1 / 4 | 4 runtime stops; 3 requested episodes never dispatched |
| Fresh timing-qualified natural retry | 34 | 34 | 64 | 16 | 16 / 0 | 2 unchanged finals after rejected candidates |
| **These three segments combined** | **82** | **81** | **94** | **48** | **41 / 4** | **5 valid unchanged finals; 5 incomplete sessions** |

The first two segments together executed 8,236 actions; retry executed 4,120: **12,356 actions in these three segments**. Charged episode units include complete, partial and never-dispatched cases; they are not the count of observed outcomes. Repeated turns within one session are not independent editor replications. Earlier `wsp_current_summary.json` covers only the first two segments; this report adds the retry explicitly rather than silently treating that receipt as a lifetime total.

The new rich training is the only training described in the Paper 2 continuation above. The iterative editor sessions used zero optimizer updates. “$0 paid API/Modal” means no metered API/Modal jobs in these local scopes; it does not mean subscription access, local hardware, electricity or human effort are free. There is no reconciled lifetime monetary invoice in this report.

The latest saved readback has no owned editor/kernel process IDs and no queued follow-on experiment. This report launches no model, simulator or training job. Before any future execution, inspect live status and applicable rules again. Fresh concrete authorization is required for a new run scope and spend cap, especially for any paid compute. Do not reuse exhausted RSS or Paper 2 permissions, delete evidence, or automatically retry ambiguous calls.

## 11. Reviewer reading order and evidence map

Read this report first, then use the linked measured results rather than older “next” statements. Many source documents deliberately retain chronological entries: a newer terminal note supersedes older “running”, “not invoked”, “pending timing”, or strict 0/2 text. That history is retained, not silently rewritten.

| Review question | Start here | Machine-readable / detailed evidence |
|---|---|---|
| What is the intended claim? | [Protocol](PROTOCOL_DRAFT.md), [paper outline](PAPER_OUTLINE.md) | Root specification linked above; [project ledger](../../AGENTS.md) |
| Which source and rich data? | [Training result](RETRAIN_RESULTS.md), [training differences](RETRAIN_RUN.md) | [Coverage/weight verification](retrain_results/verification.json), [completion](retrain_results/completion.json) |
| Was rich actually better? | [Paired discovery report](NEW_RICH_RESULTS.md) | [Summary](new_rich_results/summary.json), [all 16 cases](new_rich_results/cases.json) |
| What did early pilots measure? | [Offline specificity](OFFLINE_SPECIFICITY.md), [early LLM pilot](LLM_PILOT.md) | External raw paths and result hashes in those reports |
| Did the diagnosis calls fail? | [Diagnosis report](DIAGNOSIS_PILOT_RESULTS.md) | [Corrected reference audit](diagnosis_results/reference_audit.json) |
| What reference was followed? | [Alignment](WSP_PROMPT_ALIGNMENT.md), [method notes](WSP_METHOD_NOTES.md) | [WSP source manifest](WSP_SOURCE_MANIFEST.json), [larger-model source manifest](LARGE_MODEL_SOURCE_MANIFEST.json) |
| Were native hooks/faults qualified? | [Qualification report](WSP_QUALIFICATION_RESULTS.md) | [Native qualification summary](wsp_qualification_results/summary.json) |
| Which stops were our engineering failures? | [First live](WSP_LIVE_PILOT_RESULTS.md), [continuation](WSP_CONTINUATION_RESULTS.md) | [First-two-segment aggregate](wsp_current_summary.json) |
| What edits actually reached native testing? | [Retry result and all plots](WSP_RETRY_180_RESULTS.md) | [Full retry summary](wsp_retry180_results/summary.json), [candidate analysis](wsp_retry180_results/candidate_analysis/summary.json), [readback](wsp_retry180_results/readback.json) |
| What were actual resource caps? | [Frozen retry contract](WSP_RETRY_180_20261109_CONTRACT.json) | Earlier segment contracts retained alongside their reports |
| Can these claims be traced to unchanged inputs? | This report's checkpoint table | [Handoff evidence index](reviewer_handoff_20261109/evidence_index.json), source manifests and external run archives |

### Local artifact map

Paths below are relative to workspace `/home/hero/lewam_richer`, **outside** the Git checkout unless prefixed `lewam/`. Large checkpoints, raw prompts/transcripts, tensor arrays, videos and archived runtime/source snapshots are not included in the repository report. A reviewer with only the checkout can inspect the tracked small evidence; full independent raw-data auditing requires these external files.

| Workspace path | Contents |
|---|---|
| `artifacts/research_v2/preflight_inputs/` | Original checkpoint and configuration |
| `artifacts/research_v2/native_runtime/` | Native local interpreter/runtime |
| `artifacts/research_v2/weight_space_repair_{activation,offline,llm}_v1/` | Early diagnostic/proxy/pilot outputs |
| `artifacts/research_v2/weight_space_repair_retrain_20261108_v2/` | New FIT-rich model, optimizer/RNG/coverage/source evidence |
| `artifacts/research_v2/weight_space_repair_llm_ready_20261108_v2/` | Balanced diagnosis evidence packs |
| `artifacts/research_v2/weight_space_repair_diagnosis_20261108_v1/` | Diagnosis prompts/replies/usage and random controls |
| `artifacts/research_v2/weight_space_repair_wsp_setup_20261109_v{4,5}/` | Original and indexed WSP setup snapshots |
| `artifacts/research_v2/weight_space_repair_wsp_qualification_20261109_v1/` | Native parity, attention, direction and injected-change traces |
| `artifacts/research_v2/weight_space_repair_wsp_feedback_qualification_20261109_v1/` | Grounded activation/geometry qualification |
| `artifacts/research_v2/weight_space_repair_wsp_live_20261109_v1/` | First audit segment, including quota interruption |
| `artifacts/research_v2/weight_space_repair_wsp_continuation_20261109_v1/` | Indexed continuation and exact timeout prefixes |
| `artifacts/research_v2/weight_space_repair_wsp_timing180_20261109_v1/` | Two full-horizon timing/replay checks |
| `artifacts/research_v2/weight_space_repair_wsp_retry180_20261109_v1/` | Complete natural sessions, candidate patches, native traces and source archives |
| `artifacts/research_v2/weight_space_repair_wsp_retry180_endpoint_20261109_v1/` | Explicit skipped fresh endpoint receipt |
| `artifacts/square/source/demo_v15.hdf5` | Native source metadata; SHA-256 `3d9d6cadfa9395c5b368c029582dd73f1d4f699c1d82f78f0875e9bded61e596` |

The shared model configuration SHA-256 is `44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b`. Source manifests and contracts pin the exact files used by each run; current working source can legitimately differ from historical archived code. Never substitute current source for a historical implementation when reproducing a claim.

### Implementation navigation and validation limits

The package is [weight_space_repair/](weight_space_repair/) with scoped [tests/](tests/). Key modules are `checkpoints.py`/`proposals.py` (strict copied edits), `wsp_store.py`/`wsp_kernel.py` (tensor access and isolation), `wsp_attention.py`/`wsp_feedback.py` (observational evidence), `wsp_service.py`/`wsp_native.py` (counted native inference), `wsp_session.py` (editor transport/audit), `wsp_live_pilot.py` (bounded orchestration), `wsp_pilot_evaluation.py` (fixed-patch endpoint) and `wsp_snapshot_report.py` (saved-candidate analysis).

The last recorded test result is **84 passed**, including the latest candidate-report checks; that is not a fresh test run performed to create this document. Historical counts of 35, 46, 63 and 80 describe earlier code milestones. Optional ALE-backend warnings do not establish a Square failure. Native evidence comes from the receipts above, separately from synthetic/unit tests.

For this handoff, we independently recomputed the paired outcome counts and three-segment accounting, rehashed both current checkpoints and their configuration, checked local source links, parsed all 12 Markdown tables and inspected the included figures. The evidence index records file hashes and explicitly distinguishes these checks from a new raw-transcript audit or experiment. Its [builder](reviewer_handoff_20261109/build_evidence_index.py) uses saved files and hashes only; it launches no model or simulator. The reported bootstrap interval was checked against the saved result, not regenerated for this report.

For an authorized reviewer who wants to check the current implementation, the scoped command from `lewam/` is:

```bash
MUJOCO_GL=egl PYTHONPATH=.:experiments/weight_space_repair \
  ../artifacts/research_v2/native_runtime/bin/python -m pytest \
  experiments/weight_space_repair/tests -q
```

Do not run unscoped recursive pytest: archived source/test snapshots can cause duplicate collection. Do not execute historical run commands as review checks; completed jobs and observed outcomes must not be silently repeated. No hardware/real-robot validation has been performed by this Paper 2 study.

## 12. Questions for the reviewer

1. Is there a sufficiently distinct contribution after the direct robot weight-editing precedents, and should it focus on natural-failure mechanisms, fine-tuning differences, or calibrated negative findings?
2. Does the current action-only edit scope include a plausible repair for the chosen failures, or is the hypothesized problem upstream in perception, memory, training coverage or deployment semantics?
3. What evidence would distinguish “closing/opening caused failure” from “the command changed after grasp was already lost”? Which rescue and converse intervention would test that?
4. Is the interface adequately calibrated, given the unrepaired damaging bias and the formerly hidden restrictions? What smallest new positive control would settle that?
5. How should data access, editor/search opportunities, sparse parameter scope and native evaluation budgets be matched across A–F, particularly the gradient baseline?
6. What independent sample and repetitions are required for the intended preservation/repair claim, and which outcomes must remain sealed until selection is frozen?

**Current defensible statement:** We built and exercised an auditable local WSP adaptation for original and newly FIT-rich LeWAM. Earlier analysis found sensitivity without a validated natural failure locus; later properly completed sessions rejected two native-tested sparse candidates and submitted unchanged weights. Whether a well-supported, generalizing repair exists remains open.
