# Next item 1: action-history robustness

Status: **completed locally**; see the [measured report](../ACTION_HISTORY_ROBUSTNESS_REPORT.md).
No paid execution occurred. Preserve the Step 1 paper and every existing result.

## Question

Does the visual-plus-history readout retain its advantage when the previous action
is imperfect, as it could be when supplied by a learner rather than a recorded
controller? This is an offline sensitivity test, not a closed-loop policy test.

## Inputs and fixed scope

Use the verified information cache, saved traces and the three saved readouts in
`artifacts/research_v2/action_transition_v2/readout_parameters.npz`. Use its saved
`predictions.npz`, labels and subgroup results as the clean reference. Verify their
hashes against the [validation manifest](../action_transition_evidence/validation.json).
Resolve actual artifact paths from that manifest.

Primary population: the same **167 post-takeover development windows from 24
source episodes**. Preserve the onset/continuation, sharp/smooth, shared-success/
progress-only and physical-transition cuts. Prefix rows may be reported separately,
never merged into the primary corrective score. Use fitting episodes only for
perturbation scales. No audit scoring, model search, readout refitting, policy
optimization, new feature extraction or simulator actions.

## Execution steps

1. **Freeze an executable contract.** Record input hashes, selected row identities,
   model parameter layouts, seeds, conditions and output directory. Require the
   post-takeover count to be 167. Reject audit rows before any calculation.
2. **Reload the saved readouts.** Reconstruct normalization, ridge intercepts and
   MLP parameter order without fitting. Reproduce clean saved predictions and
   episode scores within 1e-10 before applying perturbations. Stop on mismatch;
   retain the failure rather than silently refitting.
3. **Build causal history variants.** Keep visual features and target actions fixed:
   - Clean: recorded action at t−1.
   - Missing: zero previous action in raw action units; disclose this is a fixed
     fallback, not a trained missingness indicator.
   - Delayed: actions at t−2 and t−4 from the verified full trace, clamping negative
     indices to the same episode's initial zero-history convention.
   - Perturbed: additive noise at 0.10, 0.25 and 0.50 times the per-dimension standard
     deviation of previous actions on post-takeover fitting rows. Use ten fixed
     seeds (0 through 9), clip noise draws to ±2 standard-normal units, and clip
     resulting actions to the native range [−1,1]. Record clipping rates and scales.
4. **Apply identical inputs to every control.** Evaluate persistence, history-only
   ridge, history-only MLP and visual-plus-history ridge. A residual predictor must
   add back the supplied perturbed/delayed action, not the clean recorded action.
   Keep the original fit-derived absolute-action error normalization fixed.
5. **Summarize without new selection.** For noise conditions, average repeated draws
   within each row before episode aggregation; do not count draws as independent
   episodes. Report overall and fixed-subgroup MSE, degradation from clean input,
   and paired differences against all three controls. Bootstrap source episodes
   with shared draws across models; label intervals descriptive and exploratory.
6. **Produce a visual report.** Show error-versus-perturbation curves, missing/delayed
   condition comparisons, subgroup support and clipping. Retain every condition,
   including unfavorable ones. Save row predictions so later analysis needs no
   refit or repeat inference.
7. **Validate and publish the milestone.** Test causal indexing, residual add-back,
   identical perturbations across controls, episode grouping, immutable outputs and
   audit exclusion. Verify the paper freeze, commit the small receipts/report and
   code, push, and verify the remote commit. Keep arrays outside Git.

## Completion and interpretation

Done means every declared condition has validated predictions, a comparison against
all controls, a visual report and a reproducible receipt. Do not invent a success
threshold after seeing results. State whether gains are stable, fragile or uncertain
across the declared conditions; uncertainty is a valid outcome.

This test cannot simulate accumulated closed-loop errors: cached visual history
remains tied to the recorded trajectory. Even robust offline results do not authorize
or establish a policy gain. Any matched policy pilot needs a separate exact scope.

## Deliverables

- `ACTION_HISTORY_ROBUSTNESS_REPORT.md` under `research_v2/`.
- Versioned contract, validation receipt and figures under
  `research_v2/action_history_robustness_evidence/`.
- Predictions and detailed arrays under a fresh
  `artifacts/research_v2/action_history_robustness_v1/` directory.

Next: [corrected geometry/stage evidence](02_CORRECTED_LABEL_EVIDENCE.md), then
fixed-TRAIN component gradients before considering a matched policy pilot.
