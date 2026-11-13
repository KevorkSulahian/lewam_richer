> **Current planning authority (2026-11-13):** [Paper 2 completion plan](PAPER2_COMPLETION_PLAN_20261113.md). Astra-led A–F weight repair is the core study. Helper qualification gates only the optional recovery extension, not E/F. User requested planning before further runs; no new launches. The $50 ceiling is a pilot budget, not a full-paper budget. Historical plans below retain their evidence but not the superseded dependency ordering.

> **Unified three-stage plan:** [THREE_STAGE_WSP_PLAN_20261113.md](THREE_STAGE_WSP_PLAN_20261113.md) makes Astra WSP a core repair comparison (failure-only W0 vs recovery-informed W1), alongside matched fine-tuning and compatible deterministic compilers. Independent helper validation → disjoint recovery bank/repair → helper-free evaluation. Planning only; all execution disabled and API spend unauthorized. This supersedes the earlier optional-only framing of weight-space repair.

# Expanded Paper2 direction — 2026-11-13

The user added automatic intervention and recovery-data collection as a policy-repair route alongside the original diagnosis/weight-space program. See [AUTOMATIC_RECOVERY_TO_POLICY_REPAIR_20261113.md](AUTOMATIC_RECOVERY_TO_POLICY_REPAIR_20261113.md) for stages, data contracts, matched baselines, close related work and evidence limits.

**Expanded working title:** From Failure Diagnosis to Automatic Recovery and Policy Repair in Visual Robot Policies.

Proposed structure: (1) diagnose failures and preserve negative direct-edit evidence; (2) validate bounded interventions; (3) automatically collect disjoint recovery supervision; (4) compare ordinary/self-rollout/recovery adaptation and, if qualified, sparse edits; (5) evaluate the repaired policy without the helper on independent starts. Include assisted execution as a separate reference, not evidence of student learning.

Current measured result: original4/4 versus baseline2/4 on exposed development cases; rich1/2 with no intervention. Automated training-bank production and policy repair from that bank have not been demonstrated. The broad recovery-learning idea has close prior work; novelty and acceptance remain unestablished. Preserve earlier recovery-training negative results and the original WSP protocol deviations. The outline below is historical and does not override this status.

---

# Preliminary Paper 2 outline

**Working title:** Mechanistic Failure Localization and Sparse Weight-Space
Repair in Visual Robot Policies

This is a proposed structure, not a report of completed experiments or a claim
that LLM-guided editing works for LeWAM.

## Proposed argument

The paper should test whether interventions on a pretrained visual policy can
move a specified failure behavior while preserving previously successful
behavior, and whether causal diagnostics make such edits more reliable than
unstructured or conventional adaptation. A mechanism is not established by a
weight pattern, an LLM explanation, or an offline prediction change alone.

The completed Paper 1 result is motivation only: under its tested protocols,
corrective continuation did not demonstrate improvement over frozen LeWAM.
Gradient-scale and failure-coverage reports are exploratory leads, not causes.

## Section outline

1. **Introduction.** Define failure localization, targeted weight repair, and
   behavioral preservation. State the three separate evidence levels:
   association, prediction-level intervention, and closed-loop task effect.
2. **Related work.** Review robotic policy interpretability and causal
   interventions, activation patching/steering, model editing, sparse parameter
   interventions, policy adaptation and preservation, and LLM-guided weight
   editing. Compare access assumptions, intervention units, feedback budgets,
   evaluation splits, and regression measures. Cite only primary sources after
   a focused literature audit; the weight-space-programming blog and released
   logs are motivating artifacts, not peer-reviewed robotics evidence.
3. **LeWAM and edit interface.** Describe direct `predict_actions`, action-flow
   integration, action/state streams, normalization, eligible parameters, and
   the executable-free edit schema. Explain the `state_out` negative control
   specifically for direct policy execution.
4. **Failure corpus and protocol.** Define TRAIN-only mechanism discovery,
   development edit selection, independent confirmation, fresh native starts,
   shared action noise, source/checkpoint hashes, and blinded confirmation
   handling. Exclude the previously exposed 200-start panel from confirmation.
5. **Mechanistic localization.** Report failure-stage and activation
   associations separately from matched-input interventions and causal effects.
   Include component ablations, activation interventions, and negative controls.
6. **Repair methods.** Compare frozen policy, random sparse edits, deterministic
   action-bias calibration, matched-budget gradient adaptation, LLM-proposed
   edits without diagnostics, and diagnostic-informed LLM edits. Lock edit,
   inference, and selection budgets before comparing outcomes.
7. **Results.** First show prediction-level specificity; then paired closed-loop
   success, repairs among baseline failures, regressions among baseline
   successes, clustered uncertainty, edit sparsity/magnitude, latency, and cost.
   Preserve unsuccessful proposals and all losing controls.
8. **Discussion and limitations.** Separate mechanism evidence from edit
   effectiveness, quantify development selection, disclose one-checkpoint and
   simulator limits, and compare the actual LeWAM evidence to language-model
   weight-edit demonstrations without assuming transfer.
9. **Conclusion.** Make a positive repair claim only if the independent
   confirmation and replication gates pass; otherwise report the bounded
   negative or inconclusive result.

## Minimum evidence for a main claim

- Independent confirmation starts frozen before proposal selection and never
  passed to the LLM/editor.
- A causal localization effect on matched inputs, with fixed flow noise and
  appropriate random and architecture-specific negative controls.
- Closed-loop paired success improvement over both frozen LeWAM and a matched
  adaptation control, with uncertainty clustered by initialization and all
  regressions retained.
- At least one independent replication across training seeds; report
  unsuccessful edits, selection attempts, changed-parameter fraction, edit
  magnitude, total evaluation/LLM budget, and wall time.
- A venue-compliant, double-blind account of the relationship to Paper 1 and
  its shared checkpoints, data, and infrastructure. Confirm the conference's
  concurrent-submission rules before submitting either paper.

## Current state

Implemented and exercised: strict checkpoint inspection, bounded sparse edit
application, deterministic bias calibration, fixed-noise preflight, action-stream
activation ablations with random-replacement controls, and prediction-level
sparse-edit arms. On exposed Square data these found no failure-specific component
and no edit with prediction-level specificity (`OFFLINE_SPECIFICITY.md`). No
repair has been selected and no closed-loop Paper 2 repair result exists. The
LLM CLI backend is wired, but its aligned high-effort configuration has not had a
live end-to-end test. Native A-F checkpoint evaluation is implemented and A/B/C/D
engineering prefixes passed; see ENGINEERING_STATUS.md. The next stage is an unfrozen draft (`PROTOCOL_DRAFT.md`) pending task-specific evidence, resource decisions and design sign-off; basic GPU/EGL
and Square prefix replay are now verified. Paper 1 remains prepared but
unsubmitted.
