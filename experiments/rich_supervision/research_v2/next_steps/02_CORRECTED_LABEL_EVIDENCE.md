# Next item 2: corrected geometry/stage evidence

Status: **completed locally**; see the [measured report](../CORRECTED_LABEL_EVIDENCE_REPORT.md).
Corrected fit/development labels and probes now exist; audit was not rescored.
No paid execution occurred.

## Question

What geometry and physical-stage information is readable when labels are aligned
to the actual input timestep, and how does the answer differ between ordinary,
pre-takeover and actual corrective data?

The v1 cache assigned geometry/stage at t−1 and geometry persistence at t. Preserve
its arrays, scores and correction notices. Never overwrite or relabel those numbers
as valid current-state evidence.

## Inputs and fixed scope

Use the verified frozen checkpoint/cache identities, original source dataset,
saved traces, source-grouped split and `causal_target_labels` producer repair.
Reuse the existing representations: this is primarily a label repair, not another
encoder extraction. Correct and score **fit/development rows only**. Leave the
previously examined audit outcomes out of all adaptive work. A corrected-label
study on these familiar groups is not fresh confirmation.

## Execution steps

1. **Freeze a versioned label-only contract.** Bind the old array hashes, split,
   row identities and repaired code. Declare exactly which fit/development rows
   will be relabeled. Keep ordinary and corrective-trace sources distinct, and
   mark every corrective-trace row as prefix or post-takeover before fitting.
2. **Validate timing on a tiny native subset.** Include timestep zero, a stable
   scene and a physical-stage transition from fitting episodes. Independently
   verify input state/image at t, geometry and stage at t, and persistence geometry
   at max(0,t−1). Verify the known transition can distinguish current from previous
   labels. Stop on mismatch before expanding.
3. **Reconstruct labels from saved states.** Restore states locally without taking
   simulator actions. Use the same documented geometry definitions and exclusive
   ungrasped/grasped/raised/on-peg classification. Verify dataset/trace hashes and
   row joins. Do not infer adjacent-time stage transitions from widely spaced
   sampled windows.
4. **Preserve feature bytes and identities.** Write a new label artifact and manifest
   that references verified original features, or copies them byte-for-byte with
   exact equality checks. Explicitly identify target timestep and persistence
   timestep. Leave historical caches, manifests and reports untouched.
5. **Freeze the repaired analysis before scoring.** Retain the original declared
   representation set and readout schedules rather than adding a search. Use
   fit-only scaling and development-only model selection. Report ordinary, prefix
   and actual corrective subsets separately; do not call prefix actions expert
   corrections. Include the original pooled sampling protocol only as a clearly
   labeled descriptive comparison.
6. **Evaluate corrected targets.** For geometry, report common-scale per-coordinate
   and episode-mean errors against fit means and truly causal previous geometry.
   For stage, report accuracy, macro-F1, log loss and class support; select/calibrate
   using development only. Corrective-only fit variants, if needed, must be declared
   separately before outcomes and cannot be quietly substituted for pooled fits.
7. **Reconcile with historical findings.** Quantify changed labels and affected
   interpretations. Compare old and corrected timing only on fit/development
   identities; do not re-score the old audit for this comparison. State which
   earlier claims remain unsupported or change after repair.
8. **Publish and verify.** Produce a visual report with row counts, label timing,
   baselines and limitations. Test timing, joins, source partitions, terminal cases,
   cached-feature equality and audit exclusion. Check the frozen paper, commit
   and push code/small evidence/report, and verify the remote commit. Keep bulky
   arrays outside Git.

## Completion and interpretation

Done means a native-validated, versioned label set; reproducible corrected
fit/development measurements; unchanged original feature identities; and a report
that explicitly supersedes the misaligned interpretation without deleting history.

Passing a label check does not demonstrate task-success improvement. Small corrected
probe errors do not establish that a geometry auxiliary loss will improve control.
No new policy fit, rollout, audit selection or automatic next stage is included.

## Deliverables

- `CORRECTED_LABEL_EVIDENCE_REPORT.md` under `research_v2/`.
- Contract, native timing checks, reconciliation and figures under
  `research_v2/corrected_label_evidence/`.
- Corrected labels/predictions outside Git under a fresh
  `artifacts/research_v2/corrected_label_evidence_v1/` directory.

Next: component-wise ordinary/corrective/dynamics/auxiliary gradients on fixed
TRAIN minibatches with matched flow noise and unchanged policy weights. Combine
that evidence with [history robustness](01_ACTION_HISTORY_ROBUSTNESS.md) before
writing a bounded matched policy-pilot contract.
