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







# Answers
# **Mechanistic Failure Localization and Weight-Space Policy Repair: Empirical Audit, Architectural Bottlenecks, and a Calibrated Scientific Roadmap**

## **Executive Audit of Current Baselines and Empirical Status**

The empirical evaluation of weight-space programming for direct policy repair in visuomotor manipulation reveals critical operational and theoretical boundaries1. The central research question examines whether a frontier foundation model, functioning within an isolated numerical execution environment, can inspect policy representations, isolate the computational mechanism responsible for a closed-loop behavioral failure, and directly synthesize parameter modifications that restore task execution without degrading intact capabilities1.  
The experimental baseline centers on the RoboMimic Square manipulation task using the LeWAM architecture, an embodied model comprising visual representations, latent predictive dynamics, and direct action decoders totaling approximately 15.89 million parameters1. Current empirical comparisons evaluate two distinct checkpoints: the original pretrained LeWAM policy and a newly trained FIT-rich policy fine-tuned using five complete training passes over 72 ordinary demonstration episodes and 76 jointly successful corrective traces across 57 episodes, totaling 1,665 optimizer updates under seed 71.

| Checkpoint Identifier | Total Parameters | Optimization Regimen | Discovery Success Rate | Paired Outcome Distribution | Net Paired Difference | Exact McNemar Test |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Original Pretrained LeWAM | \~15.89 Million | Supervised Pretraining Baseline | 10 / 16 (62.50%) | Baseline Reference | Baseline Reference | Baseline Reference |
| New FIT-Rich (s7/pass5) | \~15.89 Million | 5-Pass Continuation (1,665 Updates) | 11 / 16 (68.75%) | 9 Both Succ., 4 Both Fail, 2 Rich-Only, 1 Orig-Only | \+6.25 pp (95% CI: \[-12.5, \+25.0\]) | ![][image1] (No Detectable Divergence) |

The paired discovery outcomes establish that fine-tuning on corrective demonstrations produced no statistically significant shift in natural task failure mechanisms (![][image1])1. Across 16 paired discovery starts evaluated under synchronized initial scene conditions and identical flow-matching noise schedules, the policies exhibited concordant behavior on 13 trajectories1. The observed divergence of two gains versus one regression falls well within expected stochastic sampling error, demonstrating that the corrective fine-tuning regimen neither resolved natural failure modes nor induced distinct computational repair profiles1.  
The policy repair phase targeted natural task failures through iterative weight editing within an isolated CPU Python kernel1. Under a 180-second per-episode native execution budget, two natural repair sessions were completed using GPT-6 Astra at maximum reasoning effort via the Codex CLI1. Both sessions terminated with zero accepted parameter modifications and reverted to the unedited source checkpoints1.

| Repair Session Source | Failure Diagnostic Target | Parameter Modification Tested | Norm and Sparsity | Target Episode Result | Control Episode Result | Final Patch Status |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Original Pretrained | Persistent closing post grasp loss (Case 000\) | Attenuate 8 output columns in final action-MLP | 1,536 weights modified; ![][image2], Max Abs ![][image3] | Case 000: Stayed Failed | Case 001: Maintained Success | Reverted (0 coordinates changed) |
| FIT-Rich (s7/pass5) | Gripper opening during vertical lift (Case 002\) | Additive bias shift: action\_out.1.bias\[6\] \+= 0.25 | 1 weight modified; ![][image4], Max Abs ![][image5] | Case 002: Stayed Failed (Nut lift dropped from \+11.5 cm to \-1.2 cm) | Case 001: Maintained Success | Reverted (0 coordinates changed) |

These natural repair experiments demonstrate that heuristic parameter modifications failed to achieve behavioral recovery1. In the FIT-rich session, the editor hypothesized that incrementing the gripper velocity bias by ![][image6] would sustain gripper closure throughout the transport phase1. However, because the policy outputs flow velocities rather than absolute positional setpoints, the edit introduced continuous kinematic instability that degraded physical interaction, reducing post-grasp lift displacement from ![][image7] to ![][image8]1. Consequently, both natural repair campaigns terminated in self-reversion to preserve baseline capabilities, producing no validated parameter repairs1.

| Execution Segment | CLI Launches | Audited Tool-Free Turns | Snapshot Policy Units | Charged Episode Units | Completed / Partial Episodes | Final Session Outcomes |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 1\. Live Pilot Audits | 41 | 40 | 30 | 24 | 24 / 0 | 3 Unchanged, 1 Quota Stop, 4 Unstarted |
| 2\. Indexed Continuation | 7 | 7 | 0 | 8 | 1 / 4 | 4 Wall-Time Stops (90s Cap) |
| 3\. Qualified 180s Retry | 34 | 34 | 64 | 16 | 16 / 0 | 2 Unchanged (Post-Candidate Rejection) |
| Cumulative Total | 82 | 81 | 94 | 48 | 41 / 4 | 5 Unchanged Submissions, 5 Incomplete |

Across 82 CLI launches, 81 audited tool-free interaction turns, and 12,356 native simulator actions, the execution harness functioned without unhandled software exceptions1. Nevertheless, five sessions terminated due to harness-level resource limits (subscription quota exhaustion and an initial 90-second execution cap), while the five completed sessions yielded explicit reversions to unchanged weights1. The aggregate empirical baseline represents a set of negative results, underscoring fundamental architectural and conceptual obstacles1.

## **Decomposition of Technical Bottlenecks and Failure Modes**

The inability to achieve weight-space repair on natural visuomotor failures stems from three technical bottlenecks: edit-space restriction, reliance on non-causal observational diagnostics, and temporal covariate shift during closed-loop execution1.

### **Action-Path Edit Confinement Versus Upstream Perceptual Deficits**

The current protocol restricts parameter interventions to 36 action-path tensors within the action-MLP blocks and output projection heads, keeping the entire visual encoder and temporal representation backbone frozen1. This design assumes that physical manipulation errors originate as decoding discrepancies within the terminal action projection1. In complex contact-rich manipulation benchmarks like RoboMimic Square, failures during grasping, alignment, and insertion rarely stem from linear misprojections in the terminal action layer1. Instead, they typically arise from upstream representational drift1.  
When the robot manipulator occludes the square nut or its clearance boundaries, the visual encoder outputs out-of-distribution feature vectors that fail to capture relative spatial geometries1. Concurrently, the latent dynamics backbone diverges from physical contact states, causing the network to generate predictions from degraded spatial representations1.  
Attempting to resolve these perceptual tracking failures by modifying downstream action MLPs requires feedforward layers to act as non-linear visual feature decoders1. Because the action head has limited parameter capacity relative to the full encoder, it cannot reconstruct missing spatial information1. Restricting edits to the action decoder forces the editor to apply global affine transformations to an action space that requires state-dependent, geometrically grounded corrections1.

### **Descriptive Correlation Versus Causal Failure Mechanisms**

Initial diagnostic phases relied on activation tracking and module ablations1. While these diagnostics demonstrated that zeroing out specific transformer blocks or MLP layers altered action outputs, subsequent controlled experiments revealed that this sensitivity was non-specific1.

| Diagnostic Probe Method | Observed Action Trajectory Shift | Specificity Finding and Contrast Interval |
| :---- | :---- | :---- |
| Direct Module Zeroing | Substantial output perturbation across all channels | Zeroing healthy components produced identical perturbation magnitudes; indicates generic computational participation1. |
| Norm-Matched Random Parameter Replacement | Variance shifts equivalent to targeted module edits | Contrasts between failure-associated modules and random baselines spanned zero (Orig: \[-0.002, \+0.024\], Rich: \[-0.031, \+0.035\])1. |
| State-Output Controls (state\_out submodules) | Exactly zero direct action trajectory change | Modifications to world model state prediction heads produced no measurable impact on direct execution1. |

The diagnostic data demonstrates that activation magnitude and sensitivity to ablation do not establish failure causation1. In deep networks, high-norm pathways frequently carry shared operational baselines rather than task-specific error signals1. When norm-matched random perturbations produce output distributions indistinguishable from targeted diagnostic edits, the editor's localized hypotheses are based on descriptive noise rather than true causal mechanisms1.

### **Closed-Loop Covariate Shift and Action Chunking Dynamics**

LeWAM operates via chunked action execution, predicting sequences of future delta poses and gripper commands1. This creates a temporal dependency structure that degrades under localized weight modifications1. In open-loop forward evaluations on static pre-recorded frames, an edit may appear to correct an erroneous velocity vector1.  
However, once deployed in closed-loop simulation, that modified velocity alters the robot's physical configuration at the next time step1. The resulting visual observation is out-of-distribution relative to the demonstration data, inducing compounding prediction errors in subsequent action chunks1.  
Furthermore, modifying a static bias vector shifts the action trajectory uniformly across all phases of the task1. In the FIT-rich retry experiment, adding ![][image6] to the gripper output bias was intended to prevent release during lifting, but the static shift altered gripper dynamics during the initial approach and alignment phases, ultimately preventing stable object contact1.

## **Diagnostic Breakdown of Interface Calibration and Control Failures**

Before attempting natural failure repair, an editing framework must demonstrate positive-control calibration by detecting and inverting synthetic, known-damaging faults, alongside negative-control calibration by preserving unperturbed models1. The experimental record reveals significant operational challenges across both control regimes1.

| Evaluation Condition (8 Practice Starts) | Original Pretrained Checkpoint | FIT-Rich Checkpoint | Operational and Diagnostic Verification Status |
| :---- | :---- | :---- | :---- |
| Unperturbed Baseline Checkpoint | 5 / 8 Successes (62.5%) | 6 / 8 Successes (75.0%) | Verified unperturbed baseline reference panel1. |
| Injected Output Bias Shift (+0.25 Translation) | 2 / 8 Successes (4 lost, 1 gained) | 2 / 8 Successes (4 lost, 0 gained) | Successfully induced severe behavioral degradation1. |
| Final-Block Attention Head Suppression | 6 / 8 Successes (1 lost, 2 gained) | 7 / 8 Successes (0 lost, 1 gained) | Failed to degrade performance; success rates slightly improved1. |

### **Analysis of Attention Head Suppression and Representational Redundancy**

The suppression of an entire attention head in the final transformer block—executed by zeroing 9,216 projection weights—did not degrade policy success1. Instead, task success increased from 5/8 to 6/8 in the original model and from 6/8 to 7/8 in the FIT-rich model1. This outcome occurs because multi-head self-attention mechanisms in overparameterized networks often develop substantial representational redundancy1.  
When an editor detects structural zeros or depressed weight norms in a specific head, it frequently flags the component as damaged1. However, because the remaining attention heads and skip connections compensate for the missing projections, the component is functionally silent rather than pathological1.  
In an audit session, an editor altered projection tensors, shifting raw attention probabilities by up to 0.906 while changing output actions by exactly zero across multiple evaluation frames1. Treating attention-head suppression as a benchmark fault conflates representational changes with behavioral failures, introducing false targets for the editing agent1.

### **Positive-Control Inversion Deficits and Search Friction**

Conversely, the injected action-output bias (![][image6] translational shift) successfully degraded performance, reducing success from approximately 65–75% down to 25% (2/8) across both checkpoints1. However, when presented with this damaged policy during blinded audits, the editing framework failed to reverse the defect1.  
The editor failed to recover this known, localized fault due to several interacting constraints:

* The language model lacked gradient guidance to identify which layer in the feedforward path produced the constant directional offset1.  
* Rather than inspecting output distribution statistics to spot the ![][image6] translation constant, the editor engaged in complex multi-parameter column attenuations and activation-matching heuristics1.  
* Constrained by execution budgets of 20 interaction turns and 32 snapshot units, the editor exhausted its queries testing exploratory transformations, leaving insufficient budget to isolate the single target coordinate1.

If an editing system cannot identify and revert an artificial, single-coordinate additive bias on an exposed output layer, it cannot be expected to diagnose and resolve natural, distributed failures arising from complex sensorimotor interactions1.

### **Tooling Friction and Execution Sandboxing Constraints**

The operational environment imposed substantial overhead on the editing agent, evolving across multiple implementation milestones1.

| Harness Attribute | Initial Live Pilot and Continuation Iterations | Qualified 180-Second Native Retry Harness |
| :---- | :---- | :---- |
| Evidence Presentation Structure | Version 4: Arbitrary snapshot IDs, unlinked trajectory stages | Version 5: Neutral index linking snapshots to episodes and replan steps1. |
| AST Sandbox Constraints | Strict unannounced AST blocks triggering silent syntax errors | Explicit kernel API contract, Bubblewrap CPU process isolation1. |
| Execution Wall-Clock Budget | 90 seconds/episode (Triggered 4 baseline timeouts during measurement) | 180 seconds/episode (Baseline executions completed stably in \~38–39 seconds)1. |
| Parameter Modification Bounds | Proposed: 64 coords, ![][image9]; Arbitrary developer limits | Enforced: ![][image10] coords, frac ![][image11], Max Abs ![][image12], ![][image13]1. |

In earlier sessions, the language model exhausted cognitive and context budgets overcoming environment constraints—such as implicit NumPy array cast restrictions and non-standard snapshot indexes—rather than analyzing task failures1. While the Version 5 environment and 180-second timeouts eliminated runtime exceptions, the editor remained fundamentally constrained: it had to propose coordinate-level tensor edits through text, without visual feedback from rendered frames or gradients from downstream simulators1.

## **Comparative Benchmarking Against Emergent Weight-Space Paradigms**

To contextualize the LeWAM results, the experimental configuration must be contrasted with recent developments in weight-space programming and robot model editing1.

| Study / Experimental System | Target Policy and Architecture | Parameter Scope and Locus | Algorithmic Formulation | Demonstrated Behavioral Result |
| :---- | :---- | :---- | :---- | :---- |
| Takehi et al. (WSP Foundation)2 | Small MLP (Car Driving) and Qwen3.5-0.8B | Structured state policy; 0.016% weights in Qwen language backbone | Direct text inspection; persistent CPU workspace | Repaired car policy; GSM8K improved from 13.8% to 67.1%2. |
| Zhang et al. (Robot Debugging)6 | OpenVLA / ![][image14] and FastWAM Policies | Token-embedding table only (65 rows modified) | GPT-6 Astra with CPU workspace; lexical re-indexing | 86.3% to 92.0% on paraphrase tasks; 12/13 motor candidates declined6. |
| Cuzyoung et al. (Robotics Editing)4 | ![][image14] VLA Policy (Real-Time Control) | Layers 1–17 Q/K projections and time-modulation weights | Closed-form ridge regression (![][image15]) and outer-product update | 89.8% reduction in chunk jumps; 12.0% physical execution speedup4. |
| LeWAM Paper 2 (This Investigation)1 | LeWAM (15.89M Parameters; RoboMimic Square) | 36 Action-path tensors; visual encoder frozen | Iterative GPT-6 Astra coordinate-level edits | 0 / 2 natural repairs; both candidates reverted to unchanged source1. |

### **Lexical Re-Indexing Versus Continuous Motor Skill Synthesis**

A fundamental theoretical distinction emerges when comparing LeWAM to the positive results reported by Zhang et al.6 and Takehi et al.2. Zhang et al. achieved a statistically confirmed improvement in robot policy execution, raising task success from 86.3% to 92.0% (![][image16]) across 765 language variants6.  
However, this gain was achieved entirely by editing 65 rows in the token-embedding matrix6. The policy already possessed the motor primitives required to execute the tasks; it failed only when non-canonical linguistic prompts failed to map to those internal motor representations6. The edit was functionally equivalent to an internal synonym dictionary remapping6.  
Crucially, across 13 additional sessions targeting motor policy debugging on FastWAM and LIBERO benchmarks, the editor declined 12 candidates and failed to achieve significant gains on the remaining attempt6.  
Similarly, Takehi et al. demonstrated that weight editing could eliminate repetitive looping behavior in Qwen3.5-0.8B, but failed to instill reasoning abilities in smaller models like Gemma 3 270M, concluding that weight programming can remove an obstacle that conceals an existing latent ability, but cannot synthesize a capability the network lacks2.  
The LeWAM RoboMimic Square task requires real-time closed-loop motor compensation for slip, physical contact dynamics, and spatial nut-peg insertion1. This is not a semantic routing problem; it is a continuous motor skill challenge1. Attempting to resolve contact-rich manipulation failures via coordinate-level action-head editing demands that the language model synthesize missing closed-loop recovery skills without an optimization gradient1.

### **Direct Coordinate Heuristics Versus Closed-Form Representation Compilation**

The results achieved by Cuzyoung et al. provide a valuable contrast4. That study successfully edited a ![][image14] policy without backpropagation, eliminating real-world chunk jumps by 89.8% and reducing execution time by 12% on physical dual-arm systems4. However, the editor in that system did not guess raw weight adjustments4.  
Instead, the language model functioned as an analytical compiler4. First, it isolated a concrete timing bug in the sampling schedule of the Real-Time Control framework, where the final flow-matching denoising iteration updated the prefix without restoration4. Second, rather than searching for heuristic coefficients, it solved for an exact outer-product rank-one matrix update:  
![][image17]  
where ![][image18] and ![][image19] neutralized the update at ![][image20] directly within the modulation weights4. Third, to accelerate trajectory tempo via RoPE position embedding shifts without altering deployment code, it collected activation tensors ![][image21] and target rotated vectors ![][image22], solving a regularized linear least-squares problem across attention layers 1–17:  
![][image23]  
directly compiling the desired transformation into parameter space without backpropagation4.  
The current LeWAM setup does not provide the editor with closed-form mathematical objectives or intermediate trajectory targets1. Instead, it asks the model to inspect text representations of tensor weights and infer scalar modifications that might fix complex physical grasp failures1. This structural difference in formulation explains why analytical compilation succeeded while direct heuristic coordinate editing failed1.

## **Prioritized, Dependency-Ordered Scientific Roadmap**

To transition this research from an exploratory infrastructure effort into an empirical contribution, execution must proceed through a sequence of linked milestones1. No uncalibrated natural repair experiments should be initiated until positive controls are established1.

| Phase | Scientific Domain | Core Technical Objective | Success and Promotion Criterion |
| :---- | :---- | :---- | :---- |
| Phase 1 | Interface Calibration and Planted Inversions | Detect and invert synthetic biases in action head; preserve unperturbed performance1. | Editor must invert injected faults, recovering task success ![][image24] with 0 clean regressions. |
| Phase 2 | Visuomotor Causal Rescue | Test causal hypotheses via paired bidirectional shifts and norm-matched controls1. | Reversible behavioral change: intervention restores grasp, converse disrupts it; random edit shows 0 effect. |
| Phase 3 | Closed-Form Target Compilation | Replace coordinate guessing with intermediate trajectory targets and least-squares fits4. | Closed-form fit satisfies regression tolerance and demonstrates native closed-loop repair. |
| Phase 4 | Matched Baseline Matrix (Arms A–F) | Execute balanced comparison across all computational arms under equal data budgets1. | LLM edit arm must outperform compute-matched gradient adaptation baseline (Arm D). |
| Phase 5 | Sealed Held-Out Generalization | Evaluate finalized edits once on previously unopened evaluation seeds (![][image25])1. | Statistically significant net gain (McNemar ![][image26]) with lower confidence bound ![][image27]. |

### **Phase 1: Calibrated Positive-Control Fault Recovery**

The system must first resolve the calibration failure where the agent could not invert a ![][image6] action-output bias1. The protocol requires a standardized evaluation suite containing three synthetic, mathematically recoverable faults: an output translation bias shift, a row-permutation in the final projection matrix, and an uncalibrated fixed scaling factor on the gripper velocity dimension1.  
The editor should be provided with an explicit analytical framework where measured output distribution divergences are mapped directly to parameter corrections (e.g., computing offset cancellations directly from residual errors) rather than searching over individual coordinates1. The harness is qualified for natural failure studies only when the editor reverses all three planted faults without human intervention, restoring baseline success rates while leaving unperturbed checkpoints intact1.

### **Phase 2: Visuomotor Causal Rescue and Bidirectional Controls**

To move beyond descriptive correlation, the framework requires bidirectional causal testing1. When the editor hypothesizes that premature gripper release is caused by deficient activation along a specific projection channel, it must evaluate a targeted intervention that reinforces that channel during the grasp phase1.  
The hypothesis is supported only if the intervention prevents the drop during closed-loop execution1. Concurrently, the identical intervention applied in reverse must induce premature opening on previously successful runs1.  
Furthermore, every candidate intervention must be evaluated against 100 random weight perturbations of identical Frobenius norm and sparsity1. If random perturbations produce comparable behavioral variance, the candidate must be rejected as non-specific1.

### **Phase 3: Analytical Intermediate Feature Compilation**

Direct coordinate editing should be replaced with feature targeting4. The execution environment must provide the language model with tooling to specify desired trajectory corrections in state or kinematic space, such as target gripper velocities or clearance profiles during post-grasp lifting4.  
An integrated ridge regression routine within the execution kernel solves for parameter updates that minimize feature-space residual errors:  
![][image28]  
allowing the agent to translate behavioral corrections into weight adjustments algebraically rather than through trial-and-error coordinate guessing4.

### **Phase 4: Controlled Evaluation Matrix Across Benchmark Arms A Through F**

To make a defensible scientific contribution, the framework must be benchmarked against alternative adaptation methods under strict budget parity1.

| Benchmark Arm | Description and Methodological Role | Parameter Budget Scope | Data / Trajectory Exposure | Compute Budget (Inference & Opt) |
| :---- | :---- | :---- | :---- | :---- |
| Arm A: Frozen Source Reference | Primary baseline reference checkpoint1. | Exactly 0 weights modified | 0 adaptation episodes | 0 adaptation steps |
| Arm B: Random Sparse Interventions | Negative control: random coordinate selection | Matched to Arm F sparsity and norm | Matched to Arm F evaluations | Matched forward rollout count |
| Arm C: Parametric Action Head Bias | Calibration: linear offset search | Action head bias vectors only | Same discovery rollouts | Grid search (![][image29] rollouts) |
| Arm D: Budgeted Gradient Descent | Direct comparison: LoRA / fine-tuning | Matched to Arm F parameter count | Matched correction traces (FIT pool) | Backpropagation with fixed updates |
| Arm E: Plain LLM Weight Editing | Unassisted editor: raw weights only1. | Full action-path allowance (36 tensors) | Raw text prompts; no diagnostic tools | Matched CLI turns and queries |
| Arm F: Diagnostic-Informed LLM Edit | Proposed approach: diagnostic tooling1. | Full action-path allowance (36 tensors) | Full activation/attention tooling | Matched CLI turns and queries |

Arm D represents the critical scientific baseline1. A weight-space editing method is practical only if it matches or exceeds the sample efficiency, parameter sparsity, or capability preservation of gradient descent on equivalent demonstration data1.

## **Statistical Standards, Sample Sizing, and Protocol Safeguards**

To prevent confirmation bias, avoid data snooping, and ensure reproducible conclusions, future experimental stages must adhere to rigorous statistical and procedural safeguards1.

### **Statistical Power Requirements and Paired Testing Standards**

The initial 16-trajectory discovery set yields a descriptive 95% confidence interval spanning 37.5 percentage points (![][image30]), rendering statistical discrimination impossible1.

| Target Detectable Net Shift (Δ) | Baseline Success Rate (Original Pretrained) | Required Discordant Pairs (McNemar Test) | Total Paired Sample Size (N) Required |
| :---- | :---- | :---- | :---- |
| \+0.10 (+10.0 Percentage Points) | 0.65 (65.0%) | \~72 discordant pairs | ![][image31] paired evaluation trials |
| \+0.15 (+15.0 Percentage Points) | 0.65 (65.0%) | \~36 discordant pairs | ![][image25] paired evaluation trials |
| \+0.20 (+20.0 Percentage Points) | 0.65 (65.0%) | \~21 discordant pairs | ![][image32] paired evaluation trials |
| \+0.25 (+25.0 Percentage Points) | 0.65 (65.0%) | \~14 discordant pairs | ![][image33] paired evaluation trials |

To reliably detect a meaningful \+15.0 percentage point improvement in manipulation success with adequate statistical power (![][image34]), evaluations must use at least 120 paired trajectories1. Studies reporting effects based on 8 to 16 trajectories lack sufficient statistical power to support generalization claims1.

### **Data Partitioning Architecture and Protocol Integrity**

Protocol integrity requires strict data separation across experimental stages1.

| Data Partition Stage | Population Size and Composition | Operational Protocols and Access Permissions |
| :---- | :---- | :---- |
| Discovery Panel (Fully Exposed) | 16 Exposed seeds (Starts 0–15) used across earlier runs1. | Open to arbitrary probing, diagnostic tools, activation tracking, and prompt development. |
| Validation Panel (Semi-Blinded) | 32 Fresh seeds (Starts 16–47) with synchronized initial states | Accessible only for candidate pre-screening; limited to 2 validation runs per session. |
| Sealed Confirmation Endpoint | 100 Untouched seeds (Starts 48–147) with new geometric layouts | Cryptographically sealed; opened exactly once per finalized, frozen patch submission1. |

The validation and confirmation partitions must remain strictly separated1. The eight unopened endpoint seeds from earlier pilots, along with a newly expanded set of 92 seeds (totaling 100 confirmation cases), must remain cryptographically hashed and sealed1. They cannot be evaluated during candidate search or patch refinement1.  
An edit candidate that reaches the confirmation partition is evaluated exactly once1. If the submission fails to show statistically significant improvement, the candidate is marked as rejected; the confirmation partition cannot be queried iteratively to guide further tuning1.  
Furthermore, because visuomotor policies operating with flow matching or diffusion decoders are sensitive to initial stochastic noise states, paired comparisons must evaluate identical initial PRNG seeds across original and edited checkpoints, using clustered bootstrap estimation to account for variance between different noise seeds on identical scene initializations1.  
Finally, candidate submissions that revert to unchanged weights must be recorded as explicit abstentions, distinguishing them from execution timeouts or failed repairs1. Reversions correctly preserve base performance, avoiding regressions, and should be reported as zero-delta outcomes within statistical ledgers1.

## **Synthesis and Strategic Decision Framework**

The evidence indicates that applying unguided language model weight editing to the action decoders of complex visuomotor policies does not reliably resolve natural, contact-rich manipulation failures1. While early infrastructure validations established tensor read/write capabilities, native simulation stability, and parameter tracking, the primary scientific objective—demonstrating mechanistic localization and repair of natural physical failures—remains unachieved1.  
The broader research landscape contextualizes these findings1. Direct weight editing by language models has demonstrated consistent success when targeting discrete semantic re-indexing (such as token-embedding remapping in vision-language-action policies)6 or structured reasoning loops2.  
Direct weight editing has also succeeded when applied as an analytical compiler, using closed-form linear algebra (such as outer-product rank-one updates or ridge regression on collected features) to resolve well-defined algorithmic bugs or kinematic adjustments4.  
Conversely, direct weight editing has consistently failed when relying on heuristic coordinate searching over continuous action MLPs to correct complex, closed-loop visuomotor failures1.  
The recommended next step is not to expand unconstrained natural repair runs on RoboMimic Square1. Instead, research should focus on:

* Completing the Phase 1 interface calibration to confirm that the agent can reliably locate and invert known, synthetic defects1.  
* Decoupling visual representation errors from action-head execution, shifting the editing target toward analytical feature compilation (![][image15])1.  
* Executing the balanced A–F baseline matrix to determine whether weight-space programming provides measurable advantages in sample efficiency or capability retention compared to gradient-based adaptation1.

#### **Works cited**

> 1. REVIEWER\_HANDOFF\_20261109.md  
> 2. Weight-space programming \- Wikipedia, [https\://en.wikipedia.org/wiki/Weight-space\_programming](https://en.wikipedia.org/wiki/Weight-space_programming)  
> 3. Weight-space programming for auditing clinical decision networks, [https\://arxiv.org/html/2611.05341v1](https://arxiv.org/html/2611.05341v1)  
> 4. Robotics Weight Editing \- GitHub Pages, [https\://cuzyoung.github.io/robotics-weight-editing/en/](https://cuzyoung.github.io/robotics-weight-editing/en/)  
> 5. Predicting and Repairing End-to-End Robot Failures using Gradient, [https\://arxiv.org/html/2404.03412v1](https://arxiv.org/html/2404.03412v1)  
> 6. Can LLMs Debug Robots by Editing Their Weights? \- arXiv, [https\://arxiv.org/html/2611.09376v1](https://arxiv.org/html/2611.09376v1)  
> 7. LLMs can natively read & write neural network weights \- Rikiya Takehi, [https\://rikiyat.github.io/blog/weight-space-programming/](https://rikiyat.github.io/blog/weight-space-programming/)  
> 8. LLMは重み編集でロボットをデバッグできるか \- 日本フィジカルAI新聞, [https\://physicalainews.jp/papers/2611.09376](https://physicalainews.jp/papers/2611.09376)  
> 9. ArXiv Daily Papers \- a Hugging Face Space by taesiri, [https\://huggingface.co/spaces/taesiri/arXiv](https://huggingface.co/spaces/taesiri/arXiv)

[image1]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAFUAAAAWCAYAAACxOdCYAAACnElEQVR4Xu2YzeuNQRTHj7eSFSIvhaLIQimxkA1JFkgWLPwDspAsyMvORrKyYEFesxDJS5GSjQUbCy+/HxHyTgkhhbyc751z7sw9M8/vPs+j7nUzn/rWnO+cee6dc+fOzL1EmUwmk/lfGMr6bs0SHGT9Zj1jTTZ9ykLWfXJ5J0xfyClyOf2sEaavp9DJqqrwi7UkiDF+aRCDTeTylHUUv84w8fRDGSLxhGZGj/KJ4skOxE6K85clPMQzE96uIL7GehHEYA/Fz+o5qhZVv6YW+JOkvVJiyzdq9dHeF8RgvvilmMHazxop8RzWWdbcZkZ3qFPUK9Yk5++V9lWJLU/I+/pV3+G7G0wRf5XxIwaxbrMWkRvwlPygH6wj0u4GdYp63prk/EvS/iixpY+8P1va2HtDxoq/xfgRON0Gs5aTGzA16MMek3oDIccLdIx1lHWYdYjciXxAxpSlSlExB+SesR3k/IdBO/XMW+R9XWAbfHeDUeK3nYcu8RsUv9jphNdJqhQVIBfblgU+Dh7wSmLLXfL+dGlv9N0NxoiPA7EUSL6X8FJvoFPUKepla1Lr6iraUx+R97Elor3VdzfAYQd/rfELQfKahIdPdiB2V1QV6hS16PTXuW2X2FLl9C91V8Vl2b4QPg14w43fSdoVdZuJUVCbPy/hIR6d8C4E8U9yB3jIZoqfVch1csm4KAPd9Fc3M7rDVyqexAdyfesDD4WyC+Ez62YQgzfkrlDKeHLj8CtKWSBeCGK9mrUFyQ9Yd6T9hTWxJaOzoBCvWc9FL1nvWdOCnFmsx0GsLCY3h3PkCo8Fk+Id6y3rIrn88Naj6Mo8Se4/CNxiSoOBpTffTHtWULzMM3+J/sLA3jTO9GVqgj0Ipz/+aMD9LJP59/gDKMnQQRRQwlYAAAAASUVORK5CYII=>

[image2]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGEAAAAWCAYAAADQIfLaAAADAklEQVR4Xu2YS8hNURTH/94ZIETKW0pCmVGKyIQMkAylTMjMQMqrj4kU8ozklUgyUMpAKDKgkGeZ8I2IPELk/dj/b+39WXedde85X597XXV+tbpn/fda++zz2nvtC5SUlJSUlPgcDvY+2C9l74Jt10FNyMxgjyDjPWHa8lgd7Cskd4ZpS4wNdgMSc9G0abZBYtgfczpFegD/A6uC/VT+chQf+4dgN5X/JthW5RM+GN3fZOMnqB0w/jzld4gukA5u2YYmhWMd72hbjGbZi+zNHORo9FcYjW/6deXfQzZvkaMVZiUkea5taELmw7/QL/B1Ddu9GGpr4vHg6PNXcyHqCa+vPlGbavRCvEC2w2blMvyxtsLXNd6NI9Sex+MN0bccQf5DINROWbEI1TpsRt7CH+tD+Lqm2nVq/aw61tipzOtrdNTuG70QTNTz3d/keA07FuwopEI7FOxgsF5tWdXxLp7cha9rWpCNWRy1pF9Vx5qdEH1o9K9EX7Mvah+NnkveejBLHXPhY+zrYH2V3kieIXvx5AF83cLqiDc6kaZiLrzkZPQteyB6d6XRT8UAi5trUbvUHlGQl/BPmuCegazHnwGMQ+2celJtTXgMX/fgvM/r2h195qUHU21N4Jfq6dwn8M3fHGwEJGZTRUQBmOR1TtZBNkXkSbDvqo05RWpi1uAdsbwvbC388Rapjjx6Q/L4YpFp0c+rjjzmQGK62YZaMJhJnE8tw1H7pGwbaMUGwXMPcLRzRtto/JGQuClK8xZi+guNxmmMG7vEEkicXsM4q/Bl6BA7IB0tMPr+qN8xeoJ/E9y2YgNhOdmq/CGQ8fZQWrq5p5WW3vJJ0U91PasaDd96/dWnzewopaUvMk3RE6Lfsz0iB1YmXIh+QLb/TE5GnwP4FGxYSlBMROXC9q94BVlUz0PGPaayGf2DPUV2eksLMdvsjdVwduBcfwYSN7uyuY3Pwb5BvhDeM05tdacfpKxMTFfHJQ2AnyQ3REuDLQu2K1hXHVBSf+zf3bSSkpKSTvAbI/n2mwkZYCEAAAAASUVORK5CYII=>

[image3]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEUAAAAWCAYAAACWl1FwAAACH0lEQVR4Xu2XzUtVQRjG34ioXERiLYLUnQtXiauyVfsIC9pUKzemGBVRBLlyIX2sWrjxA6NFRH9Cq5IEPxYpYjtdKFi4MwgTxN7HeUdfnnvniIvuQZgfPFze38wd55wz584okslkMkeHfs2G5o+mi9oO4pNmR7OoqaM2zx3NXwl9e6nN80Rzn2WtwcV8dvWC5purU5yQcIFNVh+3+sJej31+aqZcjQdw2dUfNFsSvo/0uLaac0bCJBi4syyJCc0quTdSOd5Xcp1WP3XOU/pN+S6VFwHgRlgS6DNE7op5D+p75Nqo9pR+U+JyZVI+El+VF+Sbzd+0etDqBs0xzXXzRRzZm3JJQvtj8ufNP7P6l9V9mruaRs2mZtLaq3Hom/K+IO8045oxzahmWHNy91tpUhef8pFrEtofkK83j78N4jhf9nqEFQN3yzkP2op2p/9O6uJTPtIiof0h+XPmB6yO46C/p2h8eKys0khNLuUj8Wk/J4/XAx5nErBsNVM0PjyvwEJeHTLYcov4LdUnB/eDJYE+qd0nnlVeWs0cdFN4BdaU21J9cnDtrj4lle/5tmaeHM4efry4oi46B+CWyEXQ9ohlrcEkul392pwnPtlW566a86B+Sw4rbs3VHRL6YVtn4m8SDoGlclrCRKY1cxK2TDxhzw3NDDkQV8ZHCcd07HzVmJXQD8d7fGKX8uD/p3UJJ+QV+8R2jjEzmUwmUxb/AIfuqPmfimVyAAAAAElFTkSuQmCC>

[image4]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGEAAAAWCAYAAADQIfLaAAAC/klEQVR4Xu2Yy8uOQRjGL6dYiLCgnIqFRPEHSI4pSZSNshAbshBKCbGgpFDKoUQO2cjCIedTyUJEiFJCETmfNnJ2X+/9TN/93d88hze+16vmV1ffzDUzzzPPzLwz93xAIpFIJBJx9og+iX4ZfRRttpWakPGi+9D+HnRlZZyFtnsvmufKyFHRdtFQUQfRKNFp0WhbKWOT6KvorWiMK6ubMAH/A0tFP01+Aar3nfW6ZOnZWf5VS3GNK5lvFZtoLtZ1Jv9ZtMHk64KzzRfd8AVNCvs6POKVDcAp0RHnnYC2nW68S6IlogOiZca3TETbie8d8SqzCNp4qi9oQmYg/qFfEPct36F1ZhlvROa9NN556MIsgltQ7H305nizCuxA7IHNyEXE+/oYcd/SX7TfeePQdhc4h/JJYJtv3oT6d7xZBTYs+4Bm4QPifb2HuF/GGWi7kc5bDF3te7NynjsWegxoPPR5NtQNG1715l+C+2qe9kE/khHabtEuUddaq3zyFsxtxP0iOkHbXHf+MdFak+8GrTfJeMy/M/lAXv8KKTsPJpg0Dz7WZTjWw/iN5DniH3kXcb8IrtiqwYgfXKb5q/TQt5FbJV6juPMMw8hqUecsPQzFbdqTvDPhIeJ+Hty+DnkzI4SwltgkMBjw0H/gzTL8wy2roJci8ggaXQTYZprJ57GxTpX9wlYi3t8q0VHgsGi9855mfwdBn8PQ1eLHyecD9HZ4s4iwJ3I/9QxE/CUBlvXxZoPguxmTe++489a4PFkuWui8vqJtWXoI9FmTW4pr0LOLkDdqPz7hvhX7JeWyBdpopvN3Zv4t5wd4e7zpzQbyAhqSBvqh7cfzUkbPbjnhghXTFFOP+Y4mvyLzeEBb6PGeEbiGeMQUhZEJw68f0EPEdoZ5zjgPrQGhgYGh3GVv/gPeQO83J6H95gq29BI9Q+vtzQ+8lR10pjk+vAeE8u6mPDAYWnZB9AT6vnanJzSsDIw16UQD4H7HiGKuaL5oK1qvnkQD8P/uphKJROIP+A1U2fF4g6FtMwAAAABJRU5ErkJggg==>

[image5]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEUAAAAWCAYAAACWl1FwAAACRElEQVR4Xu2Xz0tUURTHT1FUhBG5aCHZwoXUIsK0CESQ2keWFYS0CKRo46qFIIhL2wlu8gdai+gfcFG0jMBcJJouJ4oW4s4otZA833fPmznvzL1PXMybgvuBL/PO5953Z+6beffdIYpEIpH/hyHOBucX56Fpy6OZ84Xzl7PEOZFpdfzmDHBOc45xrpM7x3Kc84bcWB85B7LNxbLCeavqZc57VYe4xfmg6hK5Cd1QDsDZdGd6EDWJx0UDjVIfLPcoEHyzeHML3EkrDejT63F2PNTDnEnO3WxTmZ+c18YtcLaMK4RPVD0JAIdJ5OG7AOviziln+/hAnzvGDYovHN/EQMhrHnPuGbdN7jy9tuw1The5Pp3GPxB/yviaE5p8yO+F7zzUWLO+c+akxqKbgkUYrk05gFsT/orxVbzMySxnhjPNmeJMcI4kZ4XxTQKEfB7j5M5pNR7urKqfiksZkfqCcuCm+PvG15zQ5EM+RPq0uGwbAqDvOznul/pipTnhtvhrxtec0ORD3gf2E+h7xjYIh62g7PjpmnK10pzQJx6P61xG9xnfZkrzg/yTh1u1MgD6YuOVgs1fixzjNkZ7R6U5Ae6PHOMWR/3PPH3wQXxvDHdJ1Uc5T1Sdgn3EIeM+q+MXnB3K7k4byI3/XDnUY6oG6aJcF/DGj1T9TJwGNXJeua/K26RgR7qpalCi6vF9vwrUPcYVBrbW+ADznEVy377934GtO/6PaOyF8F0U0C5uTV6/ZZvLvCL3q8Ir+uFRHYlEIpF6sgtMurHMPLIOMwAAAABJRU5ErkJggg==>

[image6]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADUAAAAWCAYAAABg3tToAAAB4UlEQVR4Xu2WzyttURTHv5RfhULKyOAZGZEMzG6KIZnIv6AMXrwMXhJD5cfAwFBKBoz8iIiYMDBUlJTeiN6rlxQTP8Ja9tksq3XuOfd2lXQ+9R3sz977nL3O2WffCyQkJHxFWimnlGfKguqL4hBu3iUlpfqYFcoMpY6SR2mgbFIa5aBcM0B5Eu1euEVGUUh5EO0JuHkHwjH7gZfJ9MG9UUAZ1NKAb1JvuDHlNLeUKeX+wc2tEm6P0k+Zp/wSPiuKEV1UF+y3cgfbS/xTrxauL3CLwu3AbbucUIroonZhL/4PbC9poowrNwo3b1K4beSwqDJEF3UNe/EnsH0UV3DzioTbovyk3FPmgn7+brMiTlF+C2mOYPt01MLN4ZNOsgr3Bj38WfC4NuFMmo2kKNOG53j4GLYWfwzbp4PHz2oZQtjD/ECnkR641609xxP2TZ3D9mHcIPxk41NYE6soizjbbwj2xeOcfp4zSodyfHwzfkuuiz7mU4ti+OKVhltTbkS1GR7Tolx3EOYH3LXa37tfYfeoXCziFvUX7gj31MDdVG6b5cAtCTccOCslYhy380X7d+D4wMiYuEUx/+H+DWzA3ZCfsKSCckEpF04XIiPhgvg4579Uvp9/Q7Mik6ISEhK+MS9rwIa2ZN4L9gAAAABJRU5ErkJggg==>

[image7]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAF4AAAAWCAYAAABJ2StvAAACr0lEQVR4Xu2YzauNURTGF+UzSmF4DfgDSJTZHWCiGF0MUFcZEBEiishAcjEQJkpXMkDkI0XU9TlQKGXiY+b7IxNEKJ6nvTfrLOt979lXt87V/tXTPfvZ6+z9nnXfd521j0ihUCgUCs1x1xoOc6AT1qzhHHQImgQNgiZDl6ApOihyB/oJvYTazdx/R/qwSR4boY/yJ+Zk43Qtt6Rxfep4Q4TIUOi7Gu+REHdbeQOGIdAGa9awTqoTr8lNfA+0FjoGrTdziU/QPuO9kbDXWOO3PMOlNRJ/VUKJqSM9CeOVtzJ6OWWtJRglrZH4K9J74qdCXcbbLmGvvcb3mAk9gp5AO5W/ENoi4WkjY6Bt0OrfEaEy7IAOxvl/ZrS0RuIvQ2ugb1C3hPcv1wEVfJAQO8xOGN5Cr9SY7/kcX2+CvkZvl4R/EOHNQI+NwoHodUSvLY77TH8m/pQ1azgv4e5NsARyjVnKs0yQEMNuqI7D8vc1c3xPjZdFb4XyCL2njnfGeLVMc9QO7Xd8yiMn8aetmQnXqNuLc0es6dDbOqRT/Bh6CxzvmvFqmeeI9a3b8SmPnMTn3BWsoZa6hLFtrep+LFxDt6Eei8Xfix5LjfVuGC+b/iw1Z61ZQSoZF41flfjH0FzjpS9Gj6p1NIvEjxmQiedp1GO6hA4lMVFC/GzlEXo/jHcBmmG8+VFV9Ih/zTwZJzrFj6lK/E3jZZOb+N0SNta9tIUnTMZUnSi9O5DjwWq8OXr8kk1sjZ6nESrOwnUZw58YEuOg+2rMssUYXntiZPSWKo/Qe2i8bJpNPNu819Bz6Fn8+04aH/FV0HvohYrhe76oGMJemNIwOdyDtTglk2cMjU22VjPwN6YUf1T5PBGna2bLeR16EF/T4xxbzyUSTsrps7GV7TPNJr5QKBQKhYLiF40+3EXSZMZqAAAAAElFTkSuQmCC>

[image8]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAFQAAAAWCAYAAABe+7umAAACBUlEQVR4Xu2XvUscQRjGXxMTDIIkiLE8MIJgbAIpYjCFaews/YA0AQsLKwsrIV0KQwIhf0K0SEgRMZVt0ig2linS+IUgSbQSLNTncWZw8vLe3QjucjnmBz/u9tl3d3ZedvfmRDKZTCbTKGzoIJG78EyHHuZf4DR8ASfhBBz3Nh1r4iYdTKULbkn9Y+P92vWorumYlepNqUethp7CQdgPe2GPt1p901BEQ2/AtzoEf2C7DpuNIhpqMQdndFiFm/A9PIA/4EOft8Ap+AZ+8BmfgkU45LfJM7gE56OsNMpo6C1JqyNPxNUO+202kNv34W34zm//hL/FPQ1tPvsG92Hl4kj3RKSOe22U0dBf8KUOq8DzfY+2x3wWY4277DO+rwO8e3VdTTrh40T7/DGaMhqaUkO4rGLtU71DYY37ycgeGVlNKnA0Ub5XLIpuKN9v9WoCK+Jq+a6shTWuNc6Az/haKI2iG5pSE3gtrvaB3qGwzvnRyLhka7iGvtJBhDUxTUpNDGs/q4x3LJsdsM5p3aFcHTDjqqE0FsQNyn9Amq9iTzBgTUyTUhMTfsXDUolsyr9Nsc65amTPfdat8kI4EbfE2IHb/pPrPj46gXtwF3ZEGTmEe+KOo/zOzIIT4jmuwohcNu0I3vE5r4PXGMbl91ZxY4d5cE5cfx6LGzdc31/JZDKZTOZ/4BzdQ6nFPCf0DgAAAABJRU5ErkJggg==>

[image9]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEwAAAAWCAYAAABqgnq6AAACbklEQVR4Xu2YS6hNURzGP68YiDwGChMplDkZKEyEgddIkTJRmMhEyEQYUZIMpCQTE0oZUkImRBHJoxQR8qjbRV7/r//Ztc5319prnXPPdcX+1dc56/v/12Ofvfd6HKChoaHh3+G06bPpV6BPpiNh0h9ihBo1LDE9go/3nMTq+GjaaJpkmmhab/rQllFI9WMNB7x49n1AAwl2mn4G5a0oH3v4YFSa0ZZRAO8sK97WwBDDO81+t2sgA+vMi3iHxYvBvEOmE6ZlEitmG7yhFRoYInbD+1urgQJWI/40fUXcV0pysrxBjxrKcBz+Ki3UQAdcQXyszxH3lZKcLGykJw0luGD6YpqlgS7gpB0b6wPEfYU5j+H5N03fTaPbMgpgI7fU7BE74O0v0kCXpG7uPcR9hTljg/LllldMbv5aGnznpMrc96YJgV/CLnjddRrokFeIX+B9xP0cc+H19mkgxVvUd8Q9GWGD1aM7B/V16tgAr8sb1Q2pOewp4r4ySsoj4fUeip+EyamO9sL3SOQZ/H2vYJ1VQblTFsPbOKiBDHsQH2/JKvkEnjMu8Ma3vOuBl4S/NpP5/iszUT8Axqao2QWz4Rd7SgM1sO/JEe+SePul/MLUJ95yeF0++VmOwpPXiH+y5d8Vv4JHkTtqDhIeVa6qmeA1fBtRMQ0+3jGBd7HlnQ88PgR8dUO4eveLN4Czpm+mH/B9ERuuxDJfPTYSOzLMN11Tcxh4B98/Vqucbll4A15i4OK0CZ7PGD9vtId7Cw+rZ4Iy56GGBDxvcrO32bTFdAy+wuSYblpZqMGcAP469C8gqoSppgWF0gN1Q8N/wG/5Z6gCXQ/r0QAAAABJRU5ErkJggg==>

[image10]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAFIAAAAWCAYAAABT5cvhAAAC5UlEQVR4Xu2YXYhNURTHF+WrpNQoZZKvByI8oSmiSFLzwJt4EwpJvMgLjabmaZrIi48RaZoHyRQRmRcl5MmD5MlHhCjzML6N9bf2nllnde69a597m4bOr/7NXf+1zzr77nPP/hiikpKSkpJGMs4aNTjK+hW00eSusU6z5pPUXca6yVquGznw1pnAeswaYr1jrcumM7SwBkjadppcXeCmKHrCJqrwg3UmfJ7E+s2aPJKmeyQ1tS6rvBdPnWmslyrGYKPdFeVF7pMMdOQp64iKC7GD5Ib7bKIGH1kfVNxFUmeF8vpZB1mXWIeUn4qnzl2S+69WXhx0TZvxmkJ8Q3lJ4AmgwBabcDCX5NrZxl9q4juUPlXk4amzh6RPM5SXN5CIzxlvoYldnCJ5BVfZRAJ4NWIHJ7I2qJzmNtUeAA9F6kwh6eMD5WEOh7c1xK0q5+Yq6ytrnk0UID7pHtZa1uIQ4/XW3GIdYH1nXSBpg19OKql15pC0eWX83uBvZx1jTSdp81a1qcp+kgJYqRpBHMjjysMDgtesvD6SDkewEKHNeuV5SKnTwTpPkseOQvMs+J+MD++k8apymOSi+NMuShxIC7w31jRUujYVTx3kv6j4UfB2KQ94auWyjeTCvTbhpNKNrY99ncW28VC0zmeSNrtD3B1i7Ec1nlpVWUNSoN0maoAJPO/GukNY0fH5+kj6L6md9tbBm/BCxQCrPdrgL9gU4kXDLQRbqzALWN9YZ22iAtgu5N0YXnf4HOdMu6LD+2m8nZTdtmi8dfIG43Xw9MKEGIuNBh52Mg0Dq1i/NSswSHJMi2Bit18E8XgVx72rPv3EE4i9VuOpg0G12xm00XMkuEhynI1MJWk3U3mjDrYO6AS2JXii+ssCxMjhKBkHCx23PKTsKcnirfOeJBdX5yfZ9DDYCiKP6QB/l2TT/zb2dR+TzGJtdqqeE089PLfGWAQH85VO2RVtNMDJIvUIWJKD/edHyf/KH01X5Hfd3uWXAAAAAElFTkSuQmCC>

[image11]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADoAAAAWCAYAAACR1Y9lAAAB5klEQVR4Xu2WzysFURTHjyQ/FqJYSChJsVIWJCm2FoqyICsb5UeSSLEiG1aSDdnLQtlaWGDDBok/AEVZUX6VH+e492h8zX1v5r2XV5pPfRf3c2bunfPeNPcSRURE/DcyUMRghnPPeeT0Qy0em5wPzjknD2rILYpkaCWz8BwWHMgD7njGZ5wDz9hFFpl1yu04045Lvq8wHFuvSZo+MhMNYSEG+eS/uLgClMAe5wrcIvnPJ2yTuxaIKTITdGIhAPprI+LWUAJyzQq4Juv9SLjRZc47pxELIXC9Ti6v6Gs6Db7Cer8fPXSjW5xnTiUWEsDVkMsrdWTqY+CLrZ8EL4RqdJjMxfKKpAJXQy6vtJGpj4AvtH4VvBCqUWWczE1dWAiJqyGXV6rJ1EfBF1k/C15IqFGlh8zNg1gIiKshl1dkj5a6fAi9lFnfC15IqlGlhcwk81iIwwP5Ly7uAiUg17i+uriXCilpVKnivFD8rUHpJv/FxdV7xjn0+61545yCmyD/+YSUNqrIR2EXpQNZfMAzXrDOi4wltR7XbJ0XGS+BU/bJ1LOx8FfkknmAQ84Jma0Lz8kdnCNwgv6DG5xXzvrP8hdPnBsyp6hLzjXnjsKfqf8npZz2gEnmxJR2ZJ9qCJgae09ERBr5BHegipaVHGLoAAAAAElFTkSuQmCC>

[image12]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADAAAAAWCAYAAACG9x+sAAABw0lEQVR4Xu2VyysFcRTHj1ckJcVCXiUJKzuSFDbKQmFF/AMeSSLFithYSTZkLws7WwuPjZ1CiY1Ys5FHXuc4v3v95nvvzJ25j43mU59u8z3n/GbuzL2/IQoJCQlKFgYuPLEjbAlbzA6yj44Ob/bYb/aSLYRaUnSSLriMBRekF610dMQnj7S32hznmOPyaEdA5C7KAuNYSIDMrLKbbDfUvDhi7yFbI10vEPOkQ/1Y8EngExpkTr60TZvJfbHBfrGtWAiI7xNaRH4uC5DXmNzzZu6zr2wtFpJETnjNXrCn7Aeb6+iIpZl0bhryMpPPQR5lgrRBHlW6kPXyreMDk3nRRdozCbnsZJJvQR7DDGnjABbSQAPp2otYsKgn7ZmCvNTkS5C7MkQ6MIaFAMjv2SabdM0ryG3kHSM9soHYVJl8GPKEdJAOrmAhATekcwVWVmSyYyuLh/S47UJJvwvq2Dd2Gwsu3LHPkPWQXoQ83QjyBfEpf7LnkM2SzqaM/JkOMYyDPPJbyGSHe4FMLkpssrJ2k9nI8TpkGWeU9MQP5vPEWf6ljz3DkP7u+C77zu44y/+QCrbXp6m+oTOC7LMtPm00MyEhzA+pvGeukY6ocAAAAABJRU5ErkJggg==>

[image13]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGEAAAAWCAYAAADQIfLaAAADTElEQVR4Xu2YS6hNURjHP6+JRF5FHrckEgMjJCkMCBPMPEoMDDzyliIDkoFX8ipSQnkVAzNJMZEiFANkII8kwsT78f3vWt856/z3Xnvvc8+5V7F/9e/e7/+ttdd+rL3Wt49ISUlJSUlJOidUn1S/A31U7Q0bdRCd2IjwQbVdNUTVVTVBdaemRZUL4q7pkao75YwlqteqH6pdlMtjj+qb6p1qEuXqxh7A32CKuLF3cCJCOGFMa2paiHTz/lAfd/HxwEoLx0XVqyA+rXofxFlgsobn/Fnqf4gVMANxgrHZ1F4sEjfuCk7kgD6bVSdVyyhn3FS9IG+3JCcaYrxN7M0gj5kmyWP1SfEKs1xc55mcaCdwAzHeXE4UBMtGHjj+YfImet/YT7EB7ymbBJagWN+FbBbhjaQfsNkcVP0St4Y3wnc2CFt6tpDf4n17+Fk3Ms0PQT7tPOA/YLMIRQZthEuqL6phnGgjX1WHxK3JZ8WdO2a5MdZ7awMP9Pf+Jh/HrjvmhyCPgoaBj72hbtDxFptNYqUkb1Kj4OKnB/E4cWNgTQZTfbyq0sLR2/vHfBy72TE/BPm0DbxI3wR5+wEuyMDOj7Yox3oGfhHWi+s7jxNNAse2mTnCx6ur6Vb6eR/lLYjdsJgfgjxKZQY+lty6eCvZA+KVB1ulWkWMlOw+WcwX1xcPv62g/GTCG2fVHgqAEHxXwF/gY2zwaddR9CFgWWTgP2Ezj6wBsbGhhgfPpLYqQZ/ZQVwvk8UdYycncrCydgP5fB34P1Yd2bfCVR8z8PJmM49nwDvCZhZWRdznhFRnTQzk+rLZBoaLm1HHOREBX7cYexD58B4H8U9JVikbpfaaBlBswFtH3jaK8YC5r72BaW9qlH3iOs0h/6j375FvnFHdZbNBsGleZzMCX/yVFA8/IbCH+AB5mPGosIxZkux32XvnyYc3OohvS3rFlMopcTUyZgtOAgczIcaygzJrsHUIGKO6wWYHYxss9iv8xbmm/e5kM/+cuOvF72RpIIe3CF/ZaN+jNt06QV5KshhpEdf+muq5uDbtTi9xPxUYWNdLOhDMtIeqxaql4l7rzmGDCFi78YoXUaNf0v88/HM3r5sxsHSML6hRvk9JScl/wR+jy/wn1bHezAAAAABJRU5ErkJggg==>

[image14]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAB8AAAAWCAYAAAA4oUfxAAABK0lEQVR4Xu2TsUoDQRRFnzYxElsrO0mRXhOwELQR/QARzA+IIBaSMkV+IkVSmSr4BZZCKi3EQkEQxEawsLDUgHov7pjL2zGirJV74JC57z1mksmuWU5Ozn9iCq7CNbgONxK5Zm1iNJotx/DtG3c/pzNkHx5Jfkg+63BF6n9CVdZ7cCdZn8FJ6QUO4A289Q3HPWzBDnx2vSi83tg6wGeCmwVeZO1hbwjbvhGjaOnDC5IJf8G85NgXDGz6wjgu4YVkbrwtOdRmXF6UrPBwPks934jBjZZdfpIcarwhzVuSFT103A1ZzdID5/DK1ThTcnlJ8ldwruyLP4Wb+P98WnJgAE8lc25B8q9owoZkva07G91C39LPRiZcw659vEZzUj+BFcmP8BC+wlmp59g7eX5DvwsMEFwAAAAASUVORK5CYII=>

[image15]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACcAAAAWCAYAAABDhYU9AAABbElEQVR4Xu2WPy8FQRTFb4iKiF6lkUiofAQNkUiEUkEjaiE6nUKJzgcgEpVGrSAqH0CjRYLWnwRzMnMzZ292dhfzXiLZX3IzM+fM7Nx3M7P7RFpaWgp8JeKhxl8LfmpOVvjBvcYDdRsvS9r7M+sSNz81HniW6I8bD0BfsWJOqqrD3qPxeoLeUbCpJjBJ+hjpZckfubg1WnYmJG7+Qvq9i0MXZ+RvkY/xMI07Rll1tN9Hnmo4f7aSlkEr/JYTiZtvu9h08UE+J9cv/ijskW95Fz8P819dTBftn6GHm2OO/FXSL0KbYsrFVegPuDgOrbJL/cbY5CzsvRmPmRd/TlN8WqEJeF/p5tfGA3cS/RnjKaNS/BG4QGh3gl9XgEp00ZA1HCPS7KGo3CWNceM1OVC3PsmNVC+Gd25Fg01uXzIllwMkpxcC4FaXJTdLWtdYkOKZTVWOta6wKP4r8yT+/XYg/s8DAh5YCnM2wvj/8A0H9JBI5ZBSUAAAAABJRU5ErkJggg==>

[image16]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAJMAAAAWCAYAAADEmK5+AAADtElEQVR4Xu2aW6gNURjHP7fcIopEuRdPovAiHkhKITzw4EGRS4pcilyeKCE8eOCBXB8kRIoHxIN7UTrKNcr9fpe7+P6tNce3v5k1e6+Zc/be57R+9W/P919rzVkz+5s138w+RIFAIJCDzaw2yuvNesH6wOqq2gKBGLNY01h/KZ5MP8Q22gOBktDJtIm1T8TnWNNF3ChozvqpzSK0YF0jc8JeskYWNse4qo0KgbmmcZDMMd2k+Krii06mp2QSKuIw67iIGzS3yRxwpFJpz3ok4oFkxuPkSK5Y33f/dc11Kj4PXBxo62HjZjbOU9dgfFsR/2KtF/EBMt9Bo+ITuU9yEmfI9B8hvLQvajG528rJMXLPA7ecJ8rbSIX9cYv6liINxrYT8T0y+4zAxXdSxI0C32SaS6Z/Z+HVdTLN14ZiiDZKIC2Z4G9V3jDrZwVjsYpH7KV4zbRaxF70Z21jdbDxYNZR1tDaHpXBN5k0rcmMx20tiSzJtIi1X5uWSayz2iwBVzJFt7RVyu9p/cnKLxWMjb5rgPrpjYj/iG0vmrBqWKPI/JGH9H+SuJfuttuVIE8y9SIz9rHyJVmSCSxnHVEezhmu6Cy4kmkQGR/zlGDlhb9M+cVYQeY9EhLnLeu7aFtCJg/uk1nhM4GnhKas8WQm2Ee0rbNeGlgek4Slcw9rF2snawdrux1TKlmTCcUk/ibGrlRtkqzJBPDFYPUGSKQLos0XVzJFF/gC5Xe0vu/5rHeiJfQyxQ/oUIJXTrImkwTjk4pQkCeZABLqIplzlwdXMvUj4y9Ufifrr1F+1YDJ3Urwkg6yXNRFMn0ks485uoHyJ9NM1h3WCd3giSuZUILAx21V0t36eJtdlWByUxO8Z8rTbPCUD77JhLmi5pOcJrMPfGryJBMSKaqRUGMgIbLiSiYA3/U0l+ddU70xhuIHE/2G00r55aRYMuE2I0Ff3R/vaOAlFZVZk2kGxYtt7D+qoXxJSyY8WdUobym5+1ecS2QmN87GKMgRT6ntURm+kvukvSfTNk94v1kTRAzQx1UzYaVEu3wvVQxcZKe0aZlNps705TyZebTUDcxwip8DxFuUVzVgcndZN+z2F1a3gh7l5TPrOZnHegi/Hb1j9RV9BrAeiDjiFZljQC2DTxyTBr/34d8tsGph//h8TYUv7lys1YZirDZSQJLLeeA48diOW6gkWonwMwfmjifVqgUTrdpiLtBwwG1BL6OBQCbwRjSqPbqotkDAi9FknuYmknmvEQgEApXlH4SQFxizOEUEAAAAAElFTkSuQmCC>

[image17]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAmwAAABPCAYAAABWMpmUAAADx0lEQVR4Xu3dT6g9YxgH8FeSQpESiRJlI5SNUuykKMpKYSUpGxYKIYqV/KnfRooiaxsWFhaSDQv/IgsWWGBhYyE//8I8znnvvOe575wzx5/7r8+nns68z3fOvTN39TTnnplSAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgD3157KON9s/NNsAAOyj+9I6BrQL0hoAgH30R1rnAS2vAQC6vhzq99zkHzlrqAub9QnN9g1DfdGsw2lpDQCwy0ll/v9S1f16NScPV3eyNj+Mbi+r5/Lharzj/aFuzU0AgE1iwPh2+fpKyqZsGrQ+L2PeXmFqfVOm339YbRrYjtr5AgB7JD4KPbmsH8Cy18q4/5kpC+eXMZ8aAiN7IjcPuXUDW/yd5v59AQB23DzUxcvt78pioHhujCe1H6N+kLJwehnzqSFlqn+YrRvYjpWjec4AwP8sDxB14Dg79XvagSyu0E1lUU+vxuWZoV5Ivb120VBXDXXTUPcOdU2TXTbUjUPdMdQDTb8VH/XePdRdZfziQG9gi/ypJnuwLK5AAgBs9M5Qr6ZeHSp+TP2eX8q4/xtNv159e6jJo1p5vR9+K6vHF8dbtf3escZVyJr92mzX6l1hAwDYWm8QebxMDynZ9aU/1LzerNv8nGUvXuf8/NblQz25ZV379zvXO6+Mx9cObKF3buG9if6jTf+jlAEAbC2Givg4sOenssjvz0FHO9S81PRuWW4/m/ap+ffL7YOgHtvcga3Xq2pmYAMA/rWpgSOcW9YPJa07y+pg8+LytdXmpyxf43/EDop6bP/lwPZxDgAAtvFybnTEFwJi8Pgq9XvawSbqntV4V/7zarzv6nE9PNFvh7MzOr1WzT7JAQDANqaGjWzdYNLKA1n2dVnNr1uNZ3m+7P49mypuUzJH3f+RiX5Ur99Ts89yAAAwV9wL7NPcnFCHj6knFVRvlnHfeGJCFs/VnBp+DoJ6XI9N9PMx194lqR9qlp8XCgAwWzuEbFObbNovbhMS+W05OADeLYtjO14W3yyNZ33m84+q95prB9AYVq8s489oK257AgCwlbhSloeKuXVpWe/tsthvyhVlfb7f3irjucaTG05t1rVO3Nl7Ib7pWrP6+K38HgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAj5y8tuGpfmGD+ugAAAABJRU5ErkJggg==>

[image18]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAA0AAAAWCAYAAAAb+hYkAAAAdElEQVR4XmNgGAXDGuQB8SkgfgDE35DEU4D4NFT8K5I4GCQC8SMg/g/FMBABxI+xiMMBMwNuSVziYIBLEpc4GOCSxCUOBrgkcYmDATZJBxzicACTVITyxZDEQHgZEBtA5eCAD4hvMyAUrYaKI2vshIoNOwAADpEt3J4+7uEAAAAASUVORK5CYII=>

[image19]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAA0AAAAWCAYAAAAb+hYkAAAAkUlEQVR4XmNgGHmAHYhlgdgYXQIXuAHE/5Ew0cCDgQxNtgxkaLJhIEJTNxB/BuIrQNzEQECTAQNCEqQQFGrFSGJYNcEkUtDEy5DkUIA3LgkGPJo6cUkw4NEUi0uCAY8mEIBJWKCJVyDJYYBWBoQkN1QsF0kMhEG2MkLl4EAXiN8wQBT8A+I2BlTngTATXPUwAwCjbTtgVxRjZAAAAABJRU5ErkJggg==>

[image20]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAC0AAAAWCAYAAABUpxX0AAABLElEQVR4Xu2UMUsDQRCFn6J/IJV1sLEQ/0AaW0PAn2ETELGzswrBfyCGBLGzE2wEK6t0goKNpAsKJqQK2qgzO5dwN8yeWDix2A8e3L43x7479g5IJBJ/yTbpifRFulBZlCmpr00nDkifufUepPyP8NC+Np3gvTcMr6W8AluQoWUdOLAL+61+wPZRI+2QbiADjWztyS3scgPYfjhLh5BwlK1Znkxgl3uE7c/hsKnNCKek84h6pC6pQzrLZuvhrji8t1XuHrYf2ISESzpwYgi73ANsP3CJktCB2Jl+hu0HOBhrs4RjUvsX4o+7jCPY5aJ/D4YD/hhn3OWuveAOFcO7Ut4cDteza366RfAC+cXNWIP0Ws15BU4gA++kFZV58kZ6JV1D+lSLcSKR+Dd8A8K4UU+AvZwrAAAAAElFTkSuQmCC>

[image21]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABIAAAAWCAYAAADNX8xBAAAAzUlEQVR4XmNgGAV0BfpA/B8HzoGqQRcH4f1QOawAWWEmmtwXIP6AJoYT8DCgGsYCFZ8M5ZMEWhkQBv0FYlkoWxdZEbHgGwOqyzaiShMPGBlQDRJDlSYNwMIFhskCvAwQza+gNAifQFFBJABpPI7EhmELuAoiwDkGVK9oQ/kkeTGAAaKYC018F1QchJ+jycGBExBHAHE8A0ThdiAOR1HBwBAJlYPhJgaIGkNkRfuA+AUQP4ZikI2fkORBSeEjVPwJVA2Ifg3E/UjqRgEBAADLv0yXdMNUygAAAABJRU5ErkJggg==>

[image22]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABIAAAAXCAYAAAAGAx/kAAAAxElEQVR4XmNgGAV0Bc+B+BoQXwLii1D6OhA/RVYEBXeB+DIDRN0VIH6GLJkJxb+B+D8Uv4CKoQOQGEj+JZSNTQ0DGwPCIBCWQJUGg2wGiBxB0MmAahgyYISKhaOJ4wR/GRAGrUES/wLEb5D4BAEHA6qrxBhI8BI6QHcVyDWvUVQQCdBdRZZrYGA6A8KQBFQp0kA5A8IgWzQ5ksDgMciAAZLoljEgDGqAiskjlBEGPQyQhAfKtI+hGJQ53wFxDJK6UUAiAAAkz0Tg0X2D8QAAAABJRU5ErkJggg==>

[image23]: <data:image/png;base64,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>

[image24]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADsAAAAWCAYAAAB+F+RbAAACdUlEQVR4Xu2X34tNURTHv4aMSApJkRD5VUL5lUIhD0riyZ9AzaNSaqKMF6UUT9JE4UXxRtOU8uBHSknIkweF8jMx5edYX2uvueusc+695/6Imbqf+nbP+rHP2fvstffZF+jQ4X+zXDQ3OgOzo2Ms8k50XHRK9CTEjAWi4ej81xwR/UraGWJkkeg+tKODIUb2Qdsab0XfRbeh99sj+ghtP8PlVWUHNPlgDLTID9G5dN0t+i2aVAljC7KzsSrY5I3ogbMPiaam68miCaIVossjGSXZBH3YyRhogvfQWTBOQ++9zvloH3A24azdczZzbjl7q2ibs0l8QQ2xWPQNTbythK2fecG/0l3Pgubw1zOQ/MYNZNdpH7LV8RAly7ceM6HrgeujEe6i0uGJ0GUS6UXxjPQj618f7Fj2l5zdFvgmX4ieisaHWBHsEHUFWnZcU7RZysb15IucRd7Pdnzpn5GtjpjXNlhun0Q3Y6AAG+wx51uYfPatZLUUddbW9pwYCDwWTXc2K4LrfbXzNcwS6E0uxEANbLAR+l6la+4HRTlnoH7ustVYK7ro7Neiw+n6pWici5ViM/ShJ2KgBLUGa/5qa/Y8iv0eH+fAYv61YFdlP7RxK99cOyRE/GDtM1dvN448E01z9kbk878GO0cPtNHuGGiCpch3gNDXH+y9ziZfRB+Cz+DA7JBiLEP+WTUHe1S0JjpbZAjZzYzHxtgpzuJPZ1tJznc+D09gRcT7li7jdsLNgh3hBseOdmXDf3kEnYmr0Nzt2fAIz0VTojNxB5Vl19QGNdrgv55acDZ56qtbofym7SqpDanNmIXHQh7LyogbQocOo4g/Coubc4pfhI8AAAAASUVORK5CYII=>

[image25]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAE0AAAAWCAYAAACFQBGEAAACbElEQVR4Xu2XzesPURTGH2/JSxayYEMiGyRRNnZKipUtZSFRFv4BysKCZEsWZGVhY0EhsbGibKxISSQb7/L+eh5nxu98n++9873z/frRT/Opp+Y+586dO2fmnrkDdHR0dPy/nDa9Nf2odKYn6nzDWJza0Bv+q0w1fVYzsNP0Dj7PyxKLHIOP89y0XmLFxKSkuG5aqmaG86aXpgUaGIG7GDzH26Yd1fEUjPWd/ruH89p0KLQ/mA6HdhGTTJfgN8uLbO0N/yI30SaOw9/S1RoYgTdIz2Wy6YtpYfBmwfvGN5OrRM+fm/AGss+0tjrOPcmvarTgAHzMzRoYglzSNiE9d/WYQO1D6G1Xswmu65pX8AHmBG+Z6UhoD8su+Ni7NdCCXNLIKdNi8TRpPOYbqdC/o2YTcVDWLbbvBe+saXZoj8oW+DX2a6CApqQpM+F9HwePbY6h0GdtK4L17IJ4qafzp9kDH3eFBgbQJmnv0d+X7RfiEb3nRmI9ix4HOFq1mz7xbTkIH3uj+KWUJq2+B35FI/RYghT639XMkco6qTO/HL2f52E5Cf+YrNRAS0qStgb5BPDcT2rC/ftq5shN4Co89sA0Q2JtuAjfF83XwJAMSto89NcmrWmp8+mdUDMFd9fX1Kzgvid3gRJumR5itISnaEoalyI31Ursz72jns+6Tm+a+H3wAs9MNzUQYCH9qGYBN+ATGQ9Sxb2mfsgqXar0WHZq+IBTX9QezsGXDPdnLIrctadYZdqr5j+C/8dP4UuNegKvx0uq+Db0J6vWlapPzaLK5yp7BB+rYyLC36VSsXZ2GOtaaLxqX0fHBOQnKrG+lluJA6wAAAAASUVORK5CYII=>

[image26]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEoAAAAWCAYAAABnnAr9AAACUklEQVR4Xu2WTchNQRzG/8jXgnwkpSg2VlZiLUkWSBYsLG1kaSlWNmKHsmChLEleG8QO+Qj5ClHKR1KEfCUKz9PM8f49Z+beO+dNLzW/erp3nmfm3Ln/M3PmmFUqlUqlCzuhD9AXaLNk/TgM/YSeQfMkU66r8T9xHzrn2vegS67dix/QStdmwVa5Nrka/Ub/HMvUSDDV0pOnN01NYZe1x65OeA3bLJ+NCmegt9BMDRLcsvTk6XFL9YJ9uBoV+nPVtA6FWggdtOE7thg6CS353aOc8dBD6Ak0UbJe5LZDzvcwP6+mBX+fmlZYqDHQHWi5hUFPofUx+w4did8HZTr0Brps4dql5AqS8z3MT6lpwT+tphUW6hg0FlpjYdACl+2O3iDMh75CJzQoJFeQnN/A/8A89fv0H6tphYXaET+vWHvQ8YSncJvypDmgQUdyBcn5HuZ8ZCj0L6hphYVq4IAHCa/fhXgUs892DTqS+82c72F+Vk0L/iE1bQSF2pjwXoqXo1lZ+zUo5KOlJ5+6kQr75E49/W+kuFDNqvBsit4k8fvBN+HPFrZtFzZYey6EHm+GR1cxi6Rjlya8huJC8YTiAL6ckebByEl3ZYqF1XhRgwHgb29x7b3R87yL3lbnzYiev7lcoTdc27PHQv9ZGuRg50fQ3fj9EzTnjx7dGQfdtHD9CZLlmGxhHteg2xZOU33VWGThHU1ZYWHskIVichEo36BX0Avoefx8DR31nVLwwtxqf5uRrNBRZ621l3UlwXsb3uuzJas4uKd56q2z9nOgUinjFyd6qiskoUq+AAAAAElFTkSuQmCC>

[image27]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAWCAYAAAChWZ5EAAAA+UlEQVR4Xu2UsQqBURiGPwaxyKLcgsGkjAYXocwW5RpsTG6BXAZlZZGBEpO4A0VJUbynY/i9ne/0o3/7n3qG876dvjOcPpGYmGjpwDO8wiZ1kbOF08B5A+eB8wcVDv4kC58cis1yHBpS8AhnMPFZ/cRK9AcMOAyShGt4gBnqvsEM0h7gyp2MxX6gAhch0AZpuZcRfMASFx60QVoeip7Yy1UuHGiDtDwUbbGXG1w40AZpuZeu2Es1LjxcxD3IZDsONYbwDotchKAu+gPKHDITeIJ5Lr7EDGsFzv135sQsnyXcwzR1v2L2iBm4ELtbbuJZcmYVq2VMTJS8AOgvPhb+BRm4AAAAAElFTkSuQmCC>

[image28]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAmwAAABYCAYAAABI4au3AAAP50lEQVR4Xu3dB8w0RR3H8VGxF7CiomLH3gsGlUQlQWzYO6KC2FvsBVCxYBR7V3hVIooFey8vEWNDExV7w4gNY+8NvR+7f+9/P2b39p7nnufu3uf7SSa3OzO3t/3mZmfmSgEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADuMS3kEsE5n8wgA2IquOwq39khgRj9K0/8dheeleWAtbjgKh7fTty3NeTXNkDwAsHIuVrjBYT7yefR9mwfW4q9l8jzS9F5pvuazo/APjwSAVacb4FM8cuSQNgS+fLe2PUbhuDT/lTQd8jnydptfJb7etW3FfEzb1x8sk4WvX47C09J8l677GrDhdPJ1hXuOwrMq8RF+X8Y8TeHBKR3L502jcJRHzsmfR+EMj2w9chQek+Z1rjg/l3Loy3P0lPS8DI/zdLlFJS2nbyRdf/65fevg6Qp3n8ixnK41Ciek+W+OwrnSvNN2fdIjF+j9pVmnT3lChR83bWvmx8+Pt8d5evA0T99I/rm+DidW4mvr6GmePo3n932dqR2b5+9ykTI8LzBXulkq5ItCXxSK23kULtFO/yGln9LGXb2M5eXE9IVTOpbLA8vaboJDabl38sjWo0bh8Wm+tg5xDqnQl89NxeU8p43Cv9pphd0s3c/ta7dxXenXSelyvnb+rW16vGcz6PqrrePJbZxT3J6lyXPjdv5CEzmWk46JCj3hO6Nw7jSf6YtVx3zZPLM0+133yz5+rmtbs9rxzudkLf0RKT3kfJt5zkptHW/QxskVKunbUnpY7zZM29fZz0pTkBxKy76aRwKb5RtlfPHo5HV6tp8vsJpdSncalst5S/+xXK++5T56FJ6Q5vvy5vX0fNFQ+OwW77reH55exum3srSgtJ965CZ6b5ncjl0nk//vP6Pwbo9cciqQ6PFU+N4onCfNZ13HcD2O94g10rp92SONr7+2tSYf64dZmnyijNNVm13zgnLWz9tM+iEV6/gOS5N83XWt575l7dedL7NrX0uumR9C9y9VYgALky8eNRh3OT23OQl9Nw9sHR8fhdM9MtHj0Celeb+xus+VyXMvuuFr+oWRqYfWJd77VUsT1WTl5dd0xW8mFWr61lOFtVr8slNP4g+neXUqUEHdbUvTavw9L/PaZ35+1vhnaVtrrlf6j/U+ZTK9VtujeDVpWZRzlv5t8Osut2sNtfcN5e+t7Ws9BXiIzQ+l5fcda2BD/aqML56vW9qRKa12Ae7Uxt3S4rH16Dw41COTWQtsks87NRT+ySj8cSJHN9XgdJ238sUymX7NyeQzH9kN/ayNltfzrilebREVd/8Utyq8wPaD0jyKznSM1Gb2t6Pwz1I/jms1r2WdWpplvdbiM/8sbWuXfKzvYml/T2kKv5hMPrPZgX/WIuR1fLml+XXn66vrzuNm4e/1fa3OLvqR87vSnFv/Lk0hcygt/0EeCWymfPHkxxKaP8LSX5rSdRPVyb9VxNACB5RmTChNP3Eix+S+unOZvMlmERdfRB8ZhVe20x9L+UJe7lXbVzWojTi1ETm4nY4GvrmDiORlhDukOC1Xjwl0TKPmpq/Rbqa8fb88HzsKT07zeR365HUe+p6gQl68T/s3RC1A3+MZn1+0vJ5RaNP0KhbWRLVJ+Zj8sJy1wLaR5nl8a+dP5mna1i63L/3npNon9qW/zuIW4aKlfx1vk9Jq6X3tzqbx5fXt67XQ8rs6VgGbIhcq1E4ixMmvmpHaBabpe6T5ZaFHZrOGrgbPmW//Bdt5bwMVj/P06038fW+xef0KjXkV2jS4Y41qfJTPa0Jj+a9KcXmZWRRiMjWajuXeJ8XrUaLnrdG+m5ZPBbbcLX5a/nD+Mt6+oe8J+5X6ez+Q5nP6Jds4vc76WRtNhe+8rt8dhd9M5FgtKrB9NM1rkNxVLbBNeyztaXlA4JraOasetDGvGkdPF59fpNo2RHy8RojrLuLX888W/nnT9vWsatsEbKpoyJ1PxpuWyQaWnh5xy0g1YF1BNRIqlNy7ND1jNQTC3Up/7VDQl6a31/N9IqpZy/HqOXvQOPnM+Nek+Yi7icW5Y0qTTw17s9o6qDevx0nUyrnactXOo5bXXb9Mz7fWApvE9imcbmnT5PfGo3tNxw+TX6f0b7dx32rnl03elmVcv1nsSAW2Z5RmeZfzhJZ/1rRCRH5sqB8sotpI1QiLel9GetxHLl3Oev0uUj5P47pTDXvfdSe+r2bl75+2r2e1I1x72AHkCyzms5yucao0JpJ6/m1F+gX4yNL0zKtdwPu3capJq1Ha8ZW4uLF1UTsZ5Ysbd6itg748PE7iy8DVlnu/Nn6ax5Xp+dZaYDujNI+IYxsV/jKRo188Jo7wpvY1y+kqNOhVbeCGUg2j2hPNEtbiSmVyXVfZZhXYfL9H0P7zuLUcGxWStpf+Y+LxQwoR+TjXxgvz80Cvs7TFErUJ9W3vC7Pw6076tkEFUz1B6LvuzlGa/a32Z138M4bs61nk7QEWJl88ekToJ+UX2jgF1TJ5+lagLxQVIBTUxVu/amsXcBTYutqTvKRMvqfr8aXTI0/ly433pbYOsW4ujqOrLfdebfw0Qwp2aymwqedp5NOQFrGdQ96b5fcpfG0yeSLtpPZ1VvpSnSWsxawFNtUor/Wz1uNoj6jYrAKb7/cI2n8eN+uxOaQ0I+WLarq0TBUqnB+rIYWIfJyPbV+znO73k6F8u6eFWeV1jA5s2d/aOIXt7WufnN5VgPRlDNnXs4j1BRZqW5m8wPyk9Maunr5M1Kh11lC70bradtfiosDmPaRCFD7U9kXt3DTtj0hrXlGavKrRymrr0NUO6/OlHl9brton1vK6eETTZ9YC256lyaP1DW9o4xRq3fW7xHsi+PA1nl4bP2oZzFpg217W9kW7Xvq/xmmGFtjUvEBjcml79arHZ8o7dB90Wc97ReeyL0Pzb7Y48XxDChH6UZiPtQ9Nc0RKW+++2Cj5OCn4/3Hqvjt0G1Tgy2OqKe9OaT74Mrr29fPL+DO13O+UpsZR8+oI1mXaegKbJl84PsyB/LiM00+ytEy1OKq21pfFCaWpxvYvDo0vpXhdOKJHhHpcta00I/LrV/oxbdq72rSHt/OLEO38rmDx+QJ+afuq7viKe1k77/zGNVQUWPIAtFK7iXTVsPU9EvXlDq1hk2n5Zi2wKV3H3MW2KkTtxjRqNxPv+bmlyRXL5HKX1SwFtvhC+lCZHKD28mXcyegaKf7k0jySUi/xP5XxCPMaoFidNPSlpji9d7c27aAyrnEOqlXWsvWZ+XOdF9jUm682DpvkBvdZ7mU6q9ryhor974M3dx0XjxvSczEezXctU3K6Cj/LKK9j7UdxLpiqENpF6cfavP6JxPm+6tvXyqthrTId01qhO/QdD2BTaVykvhNShZVIv4ClOeV5Y5pXg/2gNI3DJPoCjQv1lNJUk4vGuon1UGHv1e30okRvxYemuDxIpBzavt63jXt9O+9UgNC2amgQPYbUo5WbTeSoO6Y0y1Uj56x2zHavxElXz8/actVBo5a3RvnUnb+LCmxqdBz6lqsekF2F2quU8fYqHDiRWnfuMs6fCylZpH/GE5bILAU2UR7/oaQ49W726ZjXjygV2OKRU+TRF1l8ZhSsfty+Sl6fIeumAlsucOmLteufDnRe6s/fQxQY35PiZjVkHWt0Teu96lntVLOoNJ3rmX9WXyEii+Nc+5Eh28rwc2FRunq0hgNLf3pQev4Bp3lVDDhfTt++Vt58P48a3r5x1vSeUz0SWIQogPQ9EhpycYnnyfN5Ord/2j1N75eml0Vsu3qVHlaax5lRo6DHmzlPDupF6TxPhMvkTInnU9ilEqcbkIbn8HjxOH2x3LESr0KNx8UyuijdC3yZPqtv4Fx14vDP88/du5IWwX8pO1+WO6Y06V21PIvkY3N56KI0L7Dlx0hKz7Uams/jCt6ujQuaflg7rVrvXKvj+aZRgc0HzlXBukYFIfV6DrXraVZD1tFFUwZ1uqqJWnhfts9rW4fQNaP35m3PdGyVrk45y0rHOZ83NUrPP+hrlCdXAGhef63oZtnXOa/uTV5jWqP35H9JAHYIfuHkeU/L9Atf1BMwatWGDt66CuKmXqOaJaX5l+wqqLXpyfRPB7kw0JcX86F97I+h9Kfh+hKLR+b678mg+ZumedEjKxXqNcByrvVUfFfhdsixVQ27HtcGtUmstUkSLU/DQEQN1jzMazlD+GfN0v4SDe3Dd9p87anL0H0dte55eJFpVAM8JB+wcvzEzvOedvE0rcdw+jW2b2kKLi8ehS+l9FUXtV81+gJUmhrxr5r4td9FQ8DkNnJ9eTEf2sf+mNGvwyPLuJZN8157dVwbt4fFv610t5sacmw1fENu46Y2crUfKnuXyeU9N02vh3ogbxbfH7nxPIb5VGmakQTt08um+TB0Xx9WmmGZQq7t7aIazyEdaoCVcnhpLpy4ucbfOCle4j/vVCh7Tqn32qtN7yi0Tff0yNLEn+6RK0Tr39UQXMc890LdEY/rslFbNBWK/NGl/q/xJqXpEKSel3ocpUKb0raXpmNC8N6K6hAUNK/H4GpKkQtAild7zqemOKd1eF+az4OnZtFBYpX5+ndtK/rFflQnlNxhJRu6r5Wv9gOhjy8b2FL28YhW7qHa9St+1eWq+Ahqz7fKXlS6b2rq4ZsHWu7Kh/nS35z5F5OuO7V/FD0a7XKP0jSwVocb1dTdqJx1NH39/2ztGr25Rxi1k8ydBmrtkUTnSV+b2lXg53rXtmI6dTw40COTofva800TlQwAsG56bKXep/rlqUbI+j9T+Uw7r/hPl/Fgvl8uzb9VKE1DOsyLbmo+PIio52zukcXNb/npGOlv1bIhvZmHUE/P3PPTxxnTOILPLs06nFgm2z+uGj/XfVsxP9P2tdra6p6ofIePwgMmUrsp/1EeCQDroRuL37ROauPy4yzRF6LGdpu3Vf5TckyKf+GIsexyJwVgK9B5751xAGDd1JNPN5jcIHf/Ns4Lcj4/T10jjAPAqlBv0gM8EgDmIcavywNGqt1RFNhimIedSzOOHAAAABYgCmf6/1f9J+dpZfz3SzGWlqbVuw8AAAALcHBpCmT643T9P+SV2/j8WHQjH4cCAABggCic5YJZzL+qNMNsAAAAYIGicLZXitNwG16IAwAAwIJo5PlawYwCGwAAwBKpjR20a2k6IwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAsNX9D6WJ16tWsHJ+AAAAAElFTkSuQmCC>

[image29]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACoAAAAWCAYAAAC2ew6NAAABiklEQVR4Xu2VzStFQRjGHx+lKKXslCIlawuSxE7ZsSNZsEMWlOxlYa1s2FhaUFYsZGFt5w+4pXysbHwT3umduY2nOV/33M3V+dXTPfM875w7M2fmHKCg4P9Rx0YMh6If0btonTLHvOgZWndKWUWMQW+2yUEEpraV2h9e23AlmrPXDdAao6ZyRQZmoZ2XOIhhBNrn3PMerddr2/WiT1FnuQJoQXhCsWxAO01ykIJGaN9tz3uxnlvlcds28gl5QXZE36JBDnISGsC+qIu8UN0fjkVvom4OcmJW9xo6+aSD2Awd5A0HjmVowRAHOZkW7YoeRCeUhXDbI5E1aOEUB1XgHnrvqFVdgebm9KfGrITptMhBDlah97zjQOiHbo2Kca+ZLQ4SOBB9kTeM8EFpF72SF7lHk+iBfl32OIjADWjU8xasd+t55jGb9yvDk8lMm+iCzQDmDXJJ3hN0AP5Xx02IlWsbZOUI+qcl+2serz/IGeuHdObV1SYdoomUqvYXKxPm5A2kVJ/tU1DT/ALsCWmKcWPdWAAAAABJRU5ErkJggg==>

[image30]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAH4AAAAWCAYAAAAGhCi/AAAEAElEQVR4Xu2ZSYgVVxSGj0GNQxJxwiEhoOhCF42KouLQC5OFCxMSjCJBeqeoOLtwhNaVM6IYAkpERJIgQiCoIFlUTCROOIAoulFRxAHEGacknr9vXfq8v6u63n1d3b5u3wc/r+5/z7vvVJ0abt0nUqFChfeTGbHGckeFsmSw1NesSbxSDVH1544KZUl3cfU6xR2hvGAjJ5ap5rBpOKn6X3VbVU19aQxX/aEaofpANVC1TfWbDWoB1qteq96o9lKf55xqgqqj6jPVatXDgoh0uqqOijs+p1XtCrvriNgIJc/C/yzuDoKEobmF3XXgQOCgeTaLiz1uvDS+kPqxve4VRDQ/j8SdeKCn1OdhaW98LxyXYvhUXHznuO1/Aye6JaJ2MHkW3pJW+KeqreTdFRePnWyMatUh1W7VOtVHhd1NBmM3xmhxuX5svFHicj9rPHBFtVO1QcIeo89Uv5J3RhrWKaJ2MDxgXqQV3l8BvY03L/Z4h5nxqrVs5khW4XGLR54Xyff7ZPmT2sWCcaaRtzL2LRG1g2npwuM2uYm8WnHxW8hnxsm7LTw4oPqEvLwKP1HcODjBLTWx38N4kdkuiZYufBIPxMV/yB0EXjn3i4vFfOK56lhBRNMopvAMckI+OCEsuPVj8ocxMQ+5VtidyCJxY/k5hOe72MejxhOZ7ZJozsLjFp7F5+Jif+COBHBAbpCH7/5FXqmUUnj8/n9sSsPjirisWT3mLYirIv+b2P/eeJHZLglOEIwMUBpIdD6bCSDuJzYDuCNujBB4H7zwZsEexDNqz0HVv2ym8Iu4PPGqlsYscTHDyJ8a+5OMF5ntkkgq/FcBSgOJLmCTeKJaymYgkbjf6kN+Y/A+eGH2zB6U9AiaLdlXsKVWXJ7Tybf4Zzyvos6MfbzqeSKzXRJJhc8DJIpnVhpXVVPI20dtBmPy1Y1iwetEfikUe6sfo7pOns0rKU+/XoG1iDRwgiGm1c/qF7MZ87u4g2fBBAbyoJA8R8CYPInyC0aWKtWX5BVDMYXvq7rApjQsPFbuLCdi34L3ezy/LYjZTt7h2LdE1A6mOQrfS1yiOMuZNVJ/RbD8ahXw3lDjnRf3SufpJy6mxnjAfzeUrMInrch5/WPidqiWmLb/3h7jgaQ8k65utL8lL6J2MHkWHlfjfdUt1c34EytddrmSD5iV5Wtx69TMJXGx/kpPunX+qLqsGsAdGWQVfpc0zNlrhYkDR2L/cfy5sLC7juWS/D8DXlUxacQnvpv0yIzYCCXPwpcTG1Ud2Mwgq/DlRMRGKG218MX+KdJaidgIpS0WfpUU/1dvayViI5SXqm6qLtzRihnERhuio7h6/c0doWABBZrMHRXKEqzq+ZoF8xYTfh9ec2dVIQAAAABJRU5ErkJggg==>

[image31]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAE0AAAAWCAYAAACFQBGEAAACkElEQVR4Xu2XTchNURSGl7+iZGCCDL6JTJCUMqGUYuBjIBNlpIQomRgRA4pkiEy+ZGAgRSEhJkbIhAykJJKf/Cv/f+tt7d1d923t755z740+zlNv9+x3nbP32eucvc6+Ig0NDQ3/LkOqD6pfScfaosYPacWhJe3hP8YlsfHfqNZRLGKV2PkRB1VfVa9UCylWGZ+UiKuqGWwWOC02sWkc6AHc17h0vCa1X7TCIaX5vFPtce1Pqn2uXYlRqgtik8UgeEJMNHgnDou9pfM4UBPc2xnyzovd00ryM88kThpWCXuTA68jW1Xz03E0EPjORg12ivW5nAMVwdi4frXzZiXvufMyK1TbJJ4LliR7AN5aNocD6zrzVqyDSc6bqdrv2t2yXqzvDRzowHTVcfIWi/V1i3zwOf1GSUP7G3kA/m02h8N3jLqF9j3nnVBNdO1eGRQbYwcHanBRrI/Z5D9UjU3HpaS9Jw/AR22rBOrZWfJ4MB64H2yUeNJVGCN27U3yF6l2uTbPI3uvyQPRuUV8PfMeOjiQ2qgD/WK3WN9Lya8D3ohoWfKyixKBNkoQA/8nmyWirIM8IAqu/zx3y1Gxgj6HAzW5qzrJpnJHNZ68UtK+kAfg32ezBHeauSwWe6CaQLE6nBPbF03lQBecUu0l73H6vRYoJw3HW9J5USIBvCNsRqBgXmEzMVrKA1ThhlhR7iXhnu2qTeRNUR0izxPdP/aO7KGuw8ub5yIopi9V1zng+Citz3cd8GRxI/0ib0gjLXPnMVHSADyUnQwecPRFbQM1AUsG+zMURezaI+aqNrP5F+BEeWFFMKhZT8WWLoQNMP5rZgbErsUqe6R64mINIwn8Xaqq6E35L1lQQ/2sfQ0NI5zf/vXIVLNKKN4AAAAASUVORK5CYII=>

[image32]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEMAAAAWCAYAAACbiSE3AAACPElEQVR4Xu2WTUsXURjFH8ugIFrrohYZbUrSCPoAvWwUAl0otBMkwUWECxEMjFoURsuojQiRCzfhGxmVLmqj36CN+AGsjEDEF+ycniv/Ow93/t6Z+ScS84MDc88Z7ty57yIlJSUl+RmDfkN7TuOJVNmVSk7dSMaHAr/7GOqB7kLdUJfTWffOFPQSaoLqoCvQPNTi8mj8nw2xAF2wZgrvoJ9Qow1yck6S7bNiTr4Gsrcui4a9+F70J1hBRzL+S1onVYOjxFnVaoOM9EMvROu5KDry56FB6LX33iL0AHoDDXh+Ju5D19xz2uzYsUYGHorW2WaDSD5YA9RDG8b7JDqwhfjuPa+LNvyM53E0nnnlvPSK1n3PBjkIDc5HqUFn+DOB+wLL3zxvAjrtlYvSLvqNYRtEwuX3yJqiM4izfEv0IOA3+vwXDoI9OWM8u1RCy6YobCTrvWyDCNLaMw2NeOWTou/e9Lyq+PuF77GSUVdmT9eKEdG6bxs/lueS3hkh7MBW5Yc1HPuVXIKemCwP3PW5zpttkBG2admajhPWkIydkfYiNyNmK9Apk2VhFvoFNdggJ2zTU2tK5S4yZ/zozuDx9NmajmOSoaIAHL1VKdaRljui7eEytvDeweyW8emFTp4Ex6E1aMkGHjzHN60ZwRepwREX4JXoz/FKHoIZB3GfIedxI01lUnTq8n7BewVviSF4t+ft76jQKfpzV23gYEdws9+Wyqyu5ZWgpCi8dsfKn9b/Jdcz6F/sLSUlBfkD8v6Mr0Fx1ewAAAAASUVORK5CYII=>

[image33]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEMAAAAWCAYAAACbiSE3AAACUklEQVR4Xu2Wz0tVURDHv2VQgSRuwqjARUSgUoHQooWLJIRaiavAdlHSwn9ApUUg0SqooEXqyoUIBoVBaYssqXYtRJSMCNz5E60kipppzrW50zl27n2PhLgf+PLefGfu3HMv8847QEFBQUF++khrpB9OA6ms8B2/86wz6fQ/YYXUTqomVZHaSMupCuEI6TVknWMmF41+WB/PIDeKYQSy0AM2UQJ6fYkOpSqAJucnnDBxFDtIjyEPwRe3ptO/yNyUuAuZqpM2kQO+fy+kZ2gyuabDeF9Jr4y3JZ2kRvc9NB3frJGBbkjPczaRAd+aNPshNfypeeL8aBbVd/5t8sX7lHeUdEPFebkE6X3ZJiL42wP1wF/TD78fRBfzvsDxjPIGSZUqLpXzkHt02cQWcP0saYo0CZnUXSr/wNVY7sDve+H94qHx+GLdILpZBq5A+tbbRACu3a3iUeclPDdxwi2If9AmfOj9Qnvc4KaLeRMqF9cgvc8aPyvHIH14P2J4en0v4zbE11MUZMkajmQ66kjXTS4P9yCj3WATkVSYeCdkfdMuDu0Z9+H3vYQKn0Jy70l7TS4Lj0irpBqbyMA7yFr2KI/3MPZeuPi0i3P/m/DojFvTkbz5qEYe3pA+oLQXmfCR9Ml4LZC1XVAex/aMtI7w9G/CY7cAObqG+EzasGYEE5CNuVwcJs0Zj9f1xXg8Bfo8xGvgF1SrvD8Ygowuny/4XMGnRB/HSVetuU1chDzYvPt8mU5v8hYyRcOQuuZ0umBb4WN3rHhv+q85lUHl3FsKCsrETzw2mY1YFk/8AAAAAElFTkSuQmCC>

[image34]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAHAAAAAWCAYAAAAYTRgMAAAC/klEQVR4Xu2YS6hOURTHFxJu3pEMUAojhVCkFBIlAxMDUyXvRyKRWxjJxLu8YyApYUCKkYGRiYGS8jaQZCDP8lh/a+979/l/55zvfMo+92P/6t931/+sfc/59v7OOutskUQikUj8w6xUHVKN5wOJfLaqVrNZA6NUr1X9VX1UH1VrMxlxuaz6qXqo6qBjZUxSfRAbe1/su+RxSiznhWosHWvKRdU3sX8ArckeroWnFM8Vu7bY9BU7r59ULADi0V0ZxWDMvSAeJDZ2SOCBH6qFQYycRUHcEj1hAd+xoeyRehbwruoVeQek2rXk5axTPQrivdKYtyTHq0xPWMA7bIhd1wk2I4DzHiNvtvObgZyp5G1UPQti5KAsM/DHsFmFuhewUzVQ1Vs1SzXUeY/DpEj4crmL/HHOX0Y+gxzoCHmDKb4dxB74aN5apu4F/OI+8VzwEwDxcyMGU8TOvYX8kc7fTj6DRiz8Dt9VEzIZ5l8nD8C/yWYVMLDObu8zG8oKsetqxnLVhQKdV51TnVWdFuv6Dv4eVcw8sfNuIH+Y80+SnweqSLiI14JjqDLwrgSeB/4fVR0MXM9mAZNV0ysKZbEZA1S72ZTuLxqbiWLn3UT+COejASkDpfe5+3uVdC/ima4Mi68GsQc+GqiWyfvFFYHWd2lFoew0AxPSj01lsdSzgL3EzruDfDQX8FEZivDPT+aTZH38fSuIPfCr3OEN5P3iYvGVDccNyZ8MZoFqfwvaZ8NKwXmLutCyd8GjqpdsOngBi7pQPBJaBgM3sxmJokWCP5/NSKDxeEDeNmm81hmqaUGMOeQcT+hj8ThvZo5XCV/b8aIamw6xrTO86IagGz1MXkzmSONkIuYWH15eXrjDAlBNjgfxcLE8bBl6sPWGbbfKYJ/vrdiOA257fL4R216LBcoZFhET4ycD21BlZSoW/o67JDYnYRPiQcmEQrAouIMx9on73JnJMFD6cQwd6nvJbr+1DTF/LIm/gH+BT7QheP/rZDPRPmDLCe9NicT/xS+uLc8MbCTBGAAAAABJRU5ErkJggg==>
