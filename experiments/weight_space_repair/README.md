# Mechanistic Failure Localization and Weight-Space Repair

Start with the [reviewer handoff (9 November 2026)](REVIEWER_HANDOFF_20261109.md)
for the complete Paper 2 history, measured results, failed/incomplete attempts,
reference deviations, related work and proposed next steps. No successful repair
has been demonstrated; the latest completed sessions rejected both candidates.

This is Paper 2's isolated implementation area. It does not alter Paper 1's
manuscript, frozen results, experiment contracts, or checkpoints. The current
implementation is an engineering foundation, not evidence that any LeWAM
mechanism has been localized or any policy repaired. A non-empirical structure
and minimum-claim gate are in [`PAPER_OUTLINE.md`](PAPER_OUTLINE.md).

## What exists

- `weight_space_repair/checkpoints.py` hashes and strictly loads tensor-only
  checkpoints, validates the configuration against the native LeWAM model,
  reports per-parameter scale summaries, applies bounded sparse coordinate
  edits to a copy, and records an edit manifest.
- `weight_space_repair/proposals.py` validates a JSON-only proposal format.
  The interface has no code execution, only explicit `add` and `set` operations,
  eligible action-path parameters, distinct coordinates, finite values, and
  configurable changed-parameter, elementwise-delta, and total-delta budgets.
  `mean_residual_bias_proposal` provides a deterministic, development-only
  action-output bias-calibration baseline.
- `compare_action_predictions` compares native direct-policy action chunks under
  identical latent histories and explicit action-flow noise.
- `weight_space_repair/cli.py` exposes `inspect` and `apply` commands.
- `weight_space_repair/preflight.py` runs a deterministic synthetic-input
  preflight: independent strict reloads, exact shared-noise prediction parity,
  a state-output negative control, and one bounded copied-checkpoint edit.
- `weight_space_repair/activation_interventions.py` captures per-flow-call
  action-stream module outputs and independently zeroes each selected module
  under the same encoded history and initial flow noise.
- `weight_space_repair/saved_trajectory_diagnostic.py` runs that instrumentation
  on a deterministic, outcome-stratified sample of already exposed Square
  confirmation videos. It does not step the simulator or change the checkpoint.

The default editable set is limited to `action_out` and action-stream projections
and MLPs (`blocks.<i>.qkv_action`, `out_action`, `mlp_action`). `state_out` is a
separately enabled negative control. This follows the implementation: direct
`predict_actions` calls `forward_mot`, then returns its action output; the decoded
state output is not fed back into that action chunk. The action and state streams
are not otherwise assumed to be causally independent. The visual encoder remains
outside the edit allowlist.

## Reproduce the engineering checks

From `lewam/`, with PyTorch and pytest available:

```bash
PYTHONPATH=experiments/weight_space_repair \
  python -m pytest experiments/weight_space_repair/tests -q
```

Inspect an external checkpoint and config without copying either into Git:

```bash
PYTHONPATH=experiments/weight_space_repair python -m weight_space_repair.cli inspect \
  --checkpoint "$STABLEWM_HOME/checkpoints/<run>/lewam_best.pt" \
  --config "$STABLEWM_HOME/checkpoints/<run>/lewam_config.json" \
  --output /path/outside/repository/inspection.json
```

A proposal is a JSON object with `schema_version: 1`, a hypothesis, intended
effect, predicted tradeoffs, and an `edits` array. Each edit names one exact
parameter, `add` or `set`, explicit integer coordinate arrays, finite numeric
values, and a rationale. Use `--allow-negative-control` only for the explicit
`state_out` negative control. The apply command refuses existing output paths
and writes `<output>.manifest.json` beside the copied state dict.

The defaults are intentionally conservative and should be frozen per prospective
experiment, not loosened in response to a failed proposal. Native rollout capture, A-F checkpoint evaluation and explicit confirmation-lock
checks are implemented; see [PIPELINE.md](PIPELINE.md). Final research protocol
choices and independent confirmation remain pending. Earlier exploratory
LLM calls are documented in `LLM_PILOT.md`; the updated harness has not yet been
tested end-to-end with a live model.

## Research framing and provenance

Paper 1 is the completed bounded negative study described in
`docs/submission_20261102/FINAL_HANDOFF.md`. It found no tested corrective
continuation improvement over frozen LeWAM and does not identify the cause.
The component-gradient report measured 8–11x larger corrective action-gradient
norms in a selected diagnostic sample, with weakly positive median cosine; this
is a localization lead, not causal evidence. The final failure/coverage audit
found descriptive state coverage patterns but selected no new intervention.
Those reports and exposed starts may inform exploratory method development,
not independent confirmation.

This design borrows harness principles, not claims, from:

- Rikiya T., [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/),
  especially the one-shot control edit and iterative weight-edit harness. The
  reported car edit had 0/256 shown-search successes before editing, 1,024/1,024
  separate test successes afterward, and changed 6,073/171,664 actor weights.
- [Released experiment logs](https://github.com/RikiyaT/lm_understand-logs),
  which expose exact prompts, edits, failed weight-only attempts, tool budgets,
  and evaluation provenance. The sycophancy experiment failed with weights-only
  evidence before adding a narrowly scoped attention diagnostic; the Qwen math
  edit used a persistent sandbox and bounded forward-pass budgets. These are
  language-model results and do not establish that the approach transfers to
  visual robotics.

The contribution must be distinguished from causal ablation/intervention,
activation patching/steering, and learned model editing: first show matched
prediction effects with fixed inputs/noise; next establish that an intervention
changes a preregistered failure mechanism; only then test paired closed-loop
success and regressions on untouched initializations. A natural-language
hypothesis or parameter change alone is not mechanistic localization.

## Status and next gates

Completed here: repository/architecture audit, tensor checkpoint inspector,
bounded edit validator, copied-checkpoint writer, shared-noise action comparison
utility, deterministic bias-calibration proposal, and a synthetic-input
preflight validated on the preserved local checkpoint.

Native Square parity and A/B/C/D engineering prefix evaluation now pass; see
[ENGINEERING_STATUS.md](ENGINEERING_STATUS.md).

Not completed: task-data-selected repair evaluation, attention diagnostics,
closed-loop causal tests, an end-to-end test of the updated LLM harness, a prospective
development experiment, or fresh confirmation. The exploratory saved-video intervention is implemented as
a separate command below; its H.264 image inputs are lossy and do not support
closed-loop claims. The earlier 200-start panel is already exposed and cannot
serve as untouched confirmation.

Run the saved-trajectory exploratory diagnostic from the workspace root with
the preserved native runtime:

```bash
MUJOCO_GL=egl PYTHONPATH=lewam:lewam/experiments/weight_space_repair \
  artifacts/research_v2/native_runtime/bin/python \
  -m weight_space_repair.saved_trajectory_diagnostic \
  --checkpoint artifacts/research_v2/preflight_inputs/lewam_best.pt \
  --config artifacts/research_v2/preflight_inputs/lewam_config.json \
  --panel artifacts/research_v2/fresh_checkpoint_confirmation_v1 \
  --output artifacts/research_v2/weight_space_repair_activation_v1
```

The script requires the saved panel's completion and trace/video hashes, takes
the first three case indices in each already-known frozen/candidate outcome
group, and analyzes frames 0, 20, and 50. It captures the four-block action
QKV, attention-output, and MLP outputs, then zeros each branch independently
while holding the encoded frame history and action-flow noise fixed. These
outcome-conditioned development diagnostics are explicitly exploratory; do not
use them to claim success or choose a final method based on apparent effects.
The completed run and its limitations are documented in
[`ACTIVATION_DIAGNOSTIC.md`](ACTIVATION_DIAGNOSTIC.md); result files remain
outside Git.

Additional exploratory results (descriptive, exposed data, no closed-loop claim):
[`OFFLINE_SPECIFICITY.md`](OFFLINE_SPECIFICITY.md) (ablation random-controls and
sparse-edit arms; run with `python -m weight_space_repair.offline_specificity`)
and the unfrozen next-stage plan in [`PROTOCOL_DRAFT.md`](PROTOCOL_DRAFT.md).

`weight_space_repair/llm_harness.py` and `harness/` provide the tool-less LLM
proposer (prompt builder with plain/diagnostic arms, JSON-only validated parsing,
append-only attempt log). Offline pilot results are in [`LLM_PILOT.md`](LLM_PILOT.md) (`python -m weight_space_repair.llm_pilot`).
