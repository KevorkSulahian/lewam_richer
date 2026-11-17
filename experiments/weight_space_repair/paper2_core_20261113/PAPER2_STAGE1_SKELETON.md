# Stage 1 extended-abstract skeleton (RSS 2027)

Status: **skeleton, 2026-11-13. Not a submission and not approved for one.**
Format target (CFP checked 2026-11-13): 5 content pages + 1 reference page,
due 4 Dec 2026 AoE. Experiments may be preliminary; methods and hypotheses must
be developed. Before any submission: anonymize (no repository links, names or
logs with identifying metadata), re-check the CFP and dual-submission policy,
verify every citation, and check overlap with Paper 1.

Updated 2026-11-15: the P2 pilot is measured (`PILOT_RESULTS.md`) and panel-K stage 1 is measured
(`PANEL_RESULTS.md`: 12 endpoints × 100 independent starts, $0). Remaining **[PENDING]** items depend on later stages. No sentence may be upgraded from pending
to measured without a receipt.

---

## Working title

**Can Weight-Space Programming Repair Natural Failures in Visual Robot Policies?**
(Do not use "mechanistic" unless P5 interventions support it.)

## Abstract (≈150 words; draft)

Large language models have recently been reported to edit neural-network weights
directly to change behavior. Whether this works for natural motor failures of
visual robot policies is open. We study a flow-matching visuomotor policy
(LeWAM) on robomimic Square and ask two questions. (1) Can an LLM editor with a
numerical workspace and bounded closed-loop feedback write persistent weight
edits that repair natural failures without unacceptable regressions? (2) Do
causal diagnostic results improve such edits compared with the same editor
given only standard evidence? We pre-specify six arms: frozen source,
norm-matched random edits, bias calibration, gradient adaptation, and LLM edits
with and without causal diagnostics. They run on two related checkpoints with
paired starts and flow noise. Preliminary evidence: earlier sessions localized
an injected fault but produced no retained natural repair. Causal screens of
candidate mechanisms were null or mixed. In a four-session pilot, the editor submitted three edits and one
self-reverted endpoint. On 100 independent starts no edit improved success over the unedited policy
(0, −1 and −4 pp; all p ≥ 0.39) or over norm-matched random edits, and practice-set gains did not replicate.

## 1. Introduction (≈0.75 page)

- Motivation: debugging deployed visuomotor policies without new demonstrations.
- Weight-space programming (WSP) reports on LLMs and toy control. A recent robot
  study (arXiv 2611.09376) reports lexical repair on pi0.5, while motor-policy
  investigations mostly declined or failed. Our contribution is therefore a
  *controlled natural-failure study*, not "first robotic WSP".
- Contributions (only those already supported or pre-registered):
  1. A reproducible harness: full tensor access, bounded native feedback,
     outcome-complete feedback, hashed patches and paired replay. [built and tested]
  2. A pre-specified A–F comparison whose central E vs F contrast is an
     information ablation. [protocol frozen at P0; results pending]
  3. Preliminary evidence separating artificial-fault localization, natural-failure
     repair and preservation. [historical, measured]

## 2. Setting (≈0.5 page)

- LeWAM: ResNet-18 DP encoder, 4-block mixture-of-transformers with separate
  state/action streams, 8-step flow action head, chunks of 10 with 2 executed
  per replan, history 2. Direct `predict_actions` only; planning not evaluated.
- Sources: original (`9a4b1e29…`) and FIT-rich five-pass continuation
  (`8c489405…`). They share ancestry, so this is a within-lineage comparison.
- Task: Square, 400-action horizon, RGB-only deployment.
- Editable support: 36 action-stream/action-head tensors (1,778,119 entries,
  11.2% of floating state); ≤65,536 coordinates, |Δ|≤5, cumulative L2≤53
  (≈ the support norm). Encoder frozen.

## 3. Method: arms and information (≈1 page)

Arms A–F table (from `CORE_PROTOCOL.json`), the access matrix condensed to one
table (from `ACCESS_MATRIX.md`), and a resource table that reports API calls,
native episodes, gradient steps and demonstration access, which differ by arm.
Reference alignment in one paragraph: Exp. 8-style iterative WSP adapted, with
the differences listed (transport, support, budgets, kernel, precision).

Figure 1 (to draw): study workflow — evidence bundle → editor session (kernel,
forward service, ledger) → hashed candidate → paired native evaluation;
partitions H/C/D/V/T shown as disjoint seed ranges.

## 4. Preliminary results (≈1.5 pages; measured, historical, exposed data)

| Finding | Numbers | Source |
|---|---|---|
| Natural failures exist on exposed discovery starts | original 10/16, rich 11/16 (9 shared successes, 4 shared failures) | `DISCOVERY_RESULTS.md`, `NEW_RICH_RESULTS.md` |
| Earlier natural WSP sessions produced no retained repair | Retry180: both sessions tested edits (1,536 MLP weights; one gripper-flow bias), then reverted after native failure | `WSP_RETRY_180_RESULTS.md` |
| Injected-fault localization works in the easy case | 1 of 1 valid injected audit localized top-1; 2 unchanged audits reported no anomaly; 1 audit incomplete (forbidden `__doc__`); 27 API calls, $22.31 conservative | `three_stage_20261110/DIAGNOSIS_RESULTS.md` |
| A practice improvement did not replicate | calibration audit (injected-bias rich copy): fixed LLM edit vs injected copy on 8 fresh starts −12.5 pp, paired bootstrap 95% CI [−50, +25] pp; 1 repair, 2 regressions | `trajectory_audit_20261110/REPORT.md` |
| Candidate mechanisms: causal screens | event-local gripper offsets 0 repairs/0 regressions; XY attenuation original 10/15→9/15, rich 11/15→11/15, repairs also under Z control; placement oracle one original repair, rich regression | `three_stage_20261110/RESULTS.md`, `transport_causal_20261111/RESULTS.md`, `oracle_bottleneck_20261112/REPORT.md` |
| E/F pilot endpoints (practice states, editor-chosen, n=6–7) | original_E edited (1/7→1/7); original_F self-reverted after 2/7→0/7; rich_E edited (1/6→3/6, 2 repairs, 0 regressions); rich_F edited (2/6→3/6, 1 repair). 48 API calls, $19.51 (+$1.03 for the aborted v1). Two editors said they wanted to revert but the final turn cannot execute | `PILOT_RESULTS.md` |
| Independent panel, stage 1 (100 starts, 12 endpoints) | A 76/71; original_E 76 (+4/−4); rich_E 70 (+8/−9); rich_F 67 (+4/−8); B0 controls 76/71/71; C 71/73; D 73/76 (n=100 each, all p ≥ 0.125). 0 error rows | `PANEL_RESULTS.md` |
| Replication, 4 more rich sessions (n=3/cell) | 4/4 valid_edited, $17.47; practice gains 6/6; panel E 72, 73; F 69, 67; B0 74/68/65/68; all p ≥ 0.45 | `REPLICATION_RESULTS.md` |
| Independent panel, all 300 starts (20 endpoints) | 0/7 LLM edits improve (−2.3 to +3.0 pp, p ≥ 0.29); rich_E_r3 beats its random control +11.7 pp (Holm 0.003) because that control hurts (−8.7 pp); F−E 0, 0, −5.3 pp | `PANEL_300_RESULTS.md` |
| Independent panel, stages 2–3 (historical row) | Not run (user decision 2026-11-15, after stage 1; disclosed) | `STAGED_EVAL_PLAN.md` |

Figure 2: paired outcome grid for discovery starts (existing plots). Figure 3:
causal-screen outcomes with controls. Do not present a favorable seed or case.

Appendix/discussion only (separate from WSP): scripted helper assessment
46/64→47/64 (original; 2 repairs, 1 regression) and 50/64→50/64 (rich). It
replaces actions at runtime and does not edit weights.

## 5. Planned experiments and analysis (≈0.75 page)

- P3: E/F × 2 sources × 3 fresh sessions; C and D with 3 runs each; B with 3
  matched draws per endpoint. Abstentions stay unchanged and receive no random
  match.
- P4: independent panel K (300 shared starts, frozen in `PANEL_K.json`; ≈5 pp
  half-width at discordance 0.20). The evaluation contract is frozen with 26
  endpoints. Evaluation is paused and will resume as nested stages (100 starts ×
  11 endpoints first; extension decided by time, not by outcome; see
  `STAGED_EVAL_PLAN.md`). Paired exact tests, contrasts F−A, F−D, F−E per source,
  multiplicity correction and margins frozen before test.
- P5: necessity/sufficiency interventions (full vs reverted, component-only,
  norm-matched random) for any promising edit.
- Negative-result taxonomy: uninformative evidence / wrong hypothesis / action
  change without outcome change / no preserved gain / interface or resource failure.

## 6. Limitations (≈0.25 page)

One task, two related checkpoints, simulator only, small feedback budgets
relative to the reference, privileged simulator diagnostics in editor evidence,
and an exposed practice pool. Accounting is a conservative bound, not an invoice.

## Claim-to-evidence table (maintain until submission)

| Claim | Status | Evidence | Allowed wording |
|---|---|---|---|
| Harness gives full tensor access, bounded spend, complete feedback | Built; unit/mock/replay verified | `HARNESS_ACCEPTANCE.md` | "we implement and test" |
| Astra repairs natural failures | **Not supported** (0/7 edits improve on 300 starts) | `PANEL_300_RESULTS.md` | "no edit improved success" |
| Causal diagnostics help (F > E) | **Not supported** (n=3/cell, descriptive) | rich F−E on 300 starts 0, 0, −5.3 pp | "diagnostics did not help" |
| Editor's practice gains predict independent gains | **Not supported** (n=3/cell) | 6/6 rich sessions gained in practice; panel −2.3 to +3.0 pp, all p ≥ 0.29 | "practice gains did not replicate" |
| Edits beat norm-matched random edits | **Not supported in general** (1/7, via a harmful control) | `PANEL_300_RESULTS.md` | "one edit avoided damage a random edit of its size causes" |
| Rich training caused a regression (known-good reference exists) | **Supported**, pre-registered H0-check: original − rich +4.6 pp on 500 fresh starts (p=0.028); panel K +5.4 pp (p=0.044) | `paper2_regression_20261116/PANEL_L_RESULTS.md` | "the rich checkpoint is measurably worse" |
| Closed-form distillation of the original repairs the regression | **Not supported**: CF1 −3.0 pp (p=0.19) on panel L despite offline chunk error 0.38 of baseline | `PANEL_L_RESULTS.md` | "offline action matching did not transfer to closed loop" |
| Most failures share one mechanism | **Supported (descriptive)**: never-lifted is 63-74% of rich failures and 22 of the 23 extra rich failures on panel L | `FAILURE_MODES.md` | "most failures are missed grasps" |
| Injected faults can be localized | 1/1 valid injected audit (n=1) | diagnosis results | "in one audit" |
| Prior candidate mechanisms do not repair | screens null/mixed on exposed data | causal reports | "in bounded screens" |
| Generality beyond Square/LeWAM | **Not supported** | — | must not appear |

## References to verify before submission

Original WSP Exp. 8 logs/README; arXiv 2611.09376; arXiv 2610.05151 (recovery
supervision, related work only); WeightLoop arXiv 2611.07319; MEMIT arXiv
2210.07229; robomimic; flow-matching policy references; RSS 2027 CFP.
