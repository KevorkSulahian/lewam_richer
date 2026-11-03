**Final handoff — 3 November 2026:** [Final paper and submission status](../../docs/submission_20261102/FINAL_HANDOFF.md). Proceed with the prepared negative study; new simulator-start corrections remain future work. No submission has occurred and no experiment is queued. Historical statuses below are preserved and superseded by this handoff.

---

# Better corrective controllers did not produce a better learned policy

**Research closeout, 2026-10-27. Evidence through 2026-10-26.**

The completed Square correction-learning study does not support the proposed
improvement over the original frozen LeWAM policy. Frozen completion was **82%**,
ordinary continuation **80%**, and progress-preserving corrections with policy
preservation **75%**. Keep the frozen checkpoint as the reference. The current
research cycle is closed for reporting, with no further paid execution authorized.

The result is useful but limited: a better privileged correction controller did
not automatically teach a better image-only policy under this matched training
recipe. We have not established why. The follow-up mechanism diagnostic is closed
**incomplete**, with its learnability gate **unmeasured**. The original broader
Tool Hang semantic-supervision plan is **incomplete and deferred**. Neither is
represented as a completed scientific experiment.

[Anonymous manuscript](../../docs/rss2027/paper.pdf) ·
[Manuscript source and rebuild](../../docs/rss2027/README.md) ·
[Independent closeout checks](evidence/research-closeout-20261027/validation.json) ·
[Full policy results](rss_publication/RSS_RESULTS_REPORT.md)

## The completed primary experiment

The study separates correction content from preservation of an existing policy.
Reset/reapproach and progress-preserving controllers receive the same TRAIN
takeover states. The learned policies use images at inference; the controllers
use privileged simulator information. All continuation arms share the same
pretrained source, original action normalization and ordinary data stream.

Of 240 planned source cases, 16 were already complete and 224 received paired
interventions. Progress preservation completed **190/224**, compared with
**131/224** for reset/reapproach. A blinded review by one person judged useful
progress preserved in **35/40** versus **23/40** clips. This establishes a measured
source-controller advantage on these cases, without establishing a policy benefit
or inter-rater reliability.

Primary learning deliberately used only the **131 jointly successful pairs over
93 TRAIN initializations**. The 59 progress-only successes were excluded to match
state coverage. The experiment therefore does not test whether adding those 59
cases would improve recovery coverage or learned performance.

Eight development fits each completed ten full ordinary-data passes, retaining
pass-2/5/10 endpoints. The common factorial selection used development performance
and chose five passes with preservation coefficient 5. Twelve additional fits
at continuation seeds 0 and 1 completed five passes; the selected seed-7 models
were reused. All **20 fits**, **1,500 development rollouts** and **1,900 locked
confirmation rollouts** finished. Confirmation did not select another checkpoint.

![Fresh confirmation and paired uncertainty](../../docs/rss2027/confirmation.png)

| Policy | Confirmation successes / rollouts | Completion | Difference from frozen |
|---|---:|---:|---:|
| Frozen source | 82/100 | **82.0%** | — |
| Ordinary continuation | 240/300 | 80.0% | −2.0 percentage points |
| Progress + preservation (D, primary) | 225/300 | 75.0% | −7.0 points |
| Reset + preservation (C) | 219/300 | 73.0% | −9.0 points |
| Progress corrections (B) | 207/300 | 69.0% | −13.0 points |
| Reset corrections (A) | 203/300 | 67.7% | −14.3 points |
| Balanced progress corrections | 199/300 | 66.3% | −15.7 points |

Each continued arm averages three continuation seeds and two action-noise seeds
on the **same 50 fresh initializations**. Frozen uses the same two noise seeds.
The 300 rollouts per arm are not 300 independent initializations. These policies
share one pretrained source; continuation seeds do not replicate pretraining.

The primary D-minus-frozen paired 95% case-bootstrap interval is **−15.7 to +1.3
percentage points**, conditional on the fitted policies. It includes zero, so
this sample does not establish a resolved D-versus-frozen decrease. It does not
demonstrate improvement. The prospective target—at least five points, positive
at every continuation seed, with an interval above zero—was not met.

Preservation improved the corrective arms descriptively: B→D added 6.0 points
and A→C added 5.3. These exploratory comparisons do not establish that continuation
beats frozen or identify forgetting as the cause. Ordinary's isolated 87% seed
does not replace its 80% all-seed result, and no checkpoint is promoted.

The closeout independently reconstructs all 1,900 binary confirmation records,
the arm rates, per-seed means and paired intervals. It checks their linkage to
the locked model/configuration hashes, common starting fields and saved artifact
verification records. This reuses existing outcomes; it performs no model
execution or native simulator replay. The earlier full recording/native-outcome
verification remains preserved in the original report and receipts.

## What the follow-up work established

| Investigation | Measured evidence | Conclusion within its scope |
|---|---|---|
| Basic native learning/routing checks | All eight gates passed; eight-example action loss fell 99.58% in discarded optimization | The basic visual/action path can optimize. This is memorization, not task improvement. |
| Saved development behavior | Primary D changed executed actions on all 60 matched seed-7 attempts; some failures were rescued and some successes lost | Training affected behavior. No causal task-stage attribution follows. |
| Tiny physical-state input smoke | Both variants fit their examples; adaptation-holdout loss rose, more with state | The state input path works, but this small recipe did not establish transfer. |
| Larger matched state/flexibility check | Four conditions completed ten passes; final held-out action losses were nearly equal and exploratory intervals included zero | Unfreezing the final block did not establish a held-out benefit. No task-success rollout was performed. |
| Corrective learnability / gradient conflict / physical-stage diagnosis | Repeated native preflight and submission failures; no completed scientific diagnostic outputs | **Unmeasured.** No claim of unlearnability, gradient conflict or a specific failure mechanism. |

The larger state/flexibility check used 80 fitting episodes and 20 adaptation-
holdout episodes from original TRAIN, all previously seen in source pretraining.
Each of 960 fitting windows was presented exactly ten times per condition, with
600 updates. Final held-out action-flow losses were **0.300978** (images, frozen
backbone), **0.300840** (images + state, frozen backbone), **0.301087** (images,
final block trainable) and **0.301133** (images + state, final block trainable).
This restricted one-seed offline comparison cannot establish universal state
irrelevance, insufficient architecture capacity or real-robot performance.

The mechanism work includes seven submitted attempts: two failed before
invocation, and five executed commands stopped before the full diagnostic
completed. The latest non-detached submission failed before model computation,
produced no remote artifacts, and has a saved exact-app shutdown receipt.
The saved-data divergence analysis is complete, but the readout gate, matched
gradient result and physical-stage analysis are absent. Local regression tests
and synthetic reconstruction do not supply those missing measurements.

Sources: [basic diagnostics](RSS_DIAGNOSTICS_REPORT.md),
[mechanism report and full failure ledger](RSS_MECHANISM_REPORT.md),
[tiny state smoke](STATE_LEARNING_REPORT.md), and
[completed flexibility comparison](STATE_FLEXIBILITY_RECOVERY_REPORT.md).

## How this fits the rest of the project

Earlier Tool Hang grounding, longer-duration training, recovery and preservation
studies did not establish a consistent improvement over their frozen reference.
Several repaired engineering or label-support problems; a repaired problem did
not itself produce an efficacy claim. Repeated validation and source-pretraining
exposure limit those studies. Their outcomes are retained separately.

The separate Square experiment trained two models from scratch for 120 full
passes each. Vanilla TEST outcomes were **43/50 and 39/50**, versus **36/50 and
36/50** with relative-location supervision. Later Square correction adaptation
scored frozen **48/60**, ordinary **43/60** and corrective **40/60** on repeated
validation. These are distinct experiments and evaluation populations; they are
not pooled with fresh RSS confirmation.

Original-plan labels A/B/C/D mean baseline/grounding/semantic/both on Tool Hang.
The RSS A/B/C/D labels mean reset/progress crossed with preservation on Square.
Completion of the RSS factorial does **not** complete the original twelve-fit
Tool Hang study.

| Workstream at closeout | Final disposition |
|---|---|
| Native infrastructure and original baseline | Completed for the recorded milestones; retain original checkpoints and runtime evidence. |
| Executed Tool Hang and Square pilots | Completed; preserve all positive, negative and failed-gate outcomes. |
| RSS source, development and confirmation study | Completed negative result; frozen remains the reference. |
| State/flexibility offline checks | Completed within their restricted protocols; no demonstrated task-success benefit. |
| RSS mechanism follow-up | Closed incomplete; learnability/gradient/stage questions remain unmeasured. No retry or pilot authorized. |
| Original human-gold Tool Hang supervision and semantic C/D branch | Incomplete, deferred; oracle and technical smokes do not close the quality gates. |
| Original twelve-fit final study and common-space future-state probes | Unexecuted/partial, deferred; no claim of original-plan completion. |
| Research manuscript | Revised and locally compiled for author review; unsubmitted. |

See [the original-plan audit](IMPLEMENTATION_STATUS.md),
[Tool Hang preservation replicas](PRESERVATION_EXPANSION_REPORT.md),
[Square from scratch](SQUARE_REPORT.md) and
[Square correction adaptation](SQUARE_CORRECTIONS_REPORT.md).

## Scientific claims and remaining uncertainty

**Supported:** the privileged progress controller completed more source cases;
the primary matched corrective-learning recipe did not improve average fresh
confirmation success over frozen; preservation mitigated the observed
degradation descriptively; several simple proposed fixes did not demonstrate a
benefit within their tested scope.

**Unsupported:** richer supervision cannot work; the model is fundamentally too
small; the teacher is unlearnable from images; gradient conflict or forgetting
caused the negative result; another duration, coefficient or training seed would
fix it; the results establish hardware or cross-task generalization.

The main study has one simulated task, one pretrained source, privileged
controllers, fixed takeover times, matched-success selection and one human
reviewer. The 50 fresh confirmation initializations avoid exact reuse of legacy
cases but do not replicate the pretraining population. Opened confirmation is
now historical evidence and must not become a tuning set for a claimed new
confirmation result. Tool Hang Q TEST remains sealed; the old Square TEST was
already inspected. None of those boundaries is changed by closeout.

## Decision before further spending

Finish this cycle as an evidence-backed negative-result report. The manuscript
is ready for author scientific review **with the stated caveats**; this is not
a guarantee of novelty, venue suitability, acceptance or external submission.
Authorship, venue choice and any upload remain author decisions. Venue rules and
dates must be checked against the official call when submission is considered.

No broad repeat fit, extra seed search, new rollout campaign or semantic branch
is justified merely to replace this negative outcome. If the project is reopened,
the first decision-changing question is whether corrective actions are learnable
from the actual visual histories and whether their gradients conflict with
ordinary learning. A future proposal must identify what either outcome would
change, demonstrate the complete native diagnostic path before dependent work,
freeze new source/contract/output versions, and obtain explicit scope and a spend
cap. This describes prerequisites, not an authorized next experiment or a promise
that the diagnostic can be completed at zero cost.

## Evidence, preservation and cost boundary

- The [locked results](rss_publication/results.json),
  [final lock](evidence/modal/rss-progress-20261024-v1/final_lock.json),
  [recording checks](rss_publication/artifact_checks.json) and
  [archive/readback/shutdown receipt](evidence/modal/rss-progress-20261024-v1/study_readback.json)
  retain the primary empirical evidence. The closeout does not rewrite them.
- Bulky source data, checkpoints, videos and traces remain on the dedicated
  `lewam-rich-supervision-storage` Volume. RSS results are under
  `/results/rich_supervision/modal/rss-progress-20261024-v1/`; continued checkpoints
  are under `/checkpoints/rss_rss-progress-20261024-v1/`. Local copies and paper
  tooling remain in workspace `artifacts/`, outside Git. Original source checkpoint
  SHA-256 is `9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`.
- Existing exact-app receipts record zero active owned containers at their check
  times. This closeout makes no fresh live-status or storage-availability claim.
  Nothing was deleted; persistent storage may still incur charges.
- Actual cloud spending and assistant-credit balance are **unknown**. Reservations,
  resource proxies and consumed single-use approvals are not invoices or proof of
  funds exhausted. The $40 unused extension reserve authorizes no work.
- This closeout uses local saved evidence only: **zero new paid cloud submissions,
  training updates, simulator actions or scored rollouts**. RLM assets/accounting
  are untouched. Paid compute remains on hold.

Reproduce the arithmetic/provenance check from the checkout:

```sh
.venv/bin/python scripts/rich/audit_research_closeout.py
```

The check uses NumPy and standard-library code without importing native training
or cloud entrypoints. It validates all saved confirmation outcomes and existing
verification receipts; it does not repeat the historical GPU/simulator audits,
decode videos, reconcile an invoice or establish the missing mechanism results.

Closeout validation: **222 local tests passed, 8 Torch-dependent modules skipped**.
Two HTTP tests initially hit sandbox socket restrictions and then passed with
localhost permission; the other 220 passed in the sandbox. The five-page PDF
passed technical checks, and all five rendered pages were visually inspected.
The [review record](evidence/research-closeout-20261027/review.json) records scope
and limitations. Existing locked result JSON and Modal evidence files are unchanged.
