# Original versus rich fine-tuned LeWAM

Direction recorded 2026-11-08 following the user's request to investigate whether
the LLM finds different mechanisms in original and rich fine-tuned policies.
This is a comparison design, not an executed experiment or a frozen run contract.

## Explicit model identities

| Label | Identity | Status |
|---|---|---|
| Original LeWAM | Original Square source; SHA-256 `9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae` | Used in the completed 16-start discovery collection |
| Rich fine-tuned LeWAM (proposed first checkpoint) | Paper 1 primary D, progress-preserving corrections plus policy preservation, continuation seed 7, preservation weight 5, pass 5; expected deployable SHA-256 `2fa4eefcc8cc668808ee0e0b9f3c2c5b170bd0e48a0442a7da8429a0c3f57f2e` | Identity found in saved fit receipts; checkpoint bytes must be acquired/located and verified before use |

The rich checkpoint comes from run `rss-progress-20261024-v1`, fit `D_s7_w5`.
Its source and configuration hashes match the original checkpoint and configuration.
Pass 5 and preservation weight 5 were selected by the original study using
development only. Seed 7 is proposed as a fixed first engineering/discovery
comparison, not selected because of its confirmation score; additional fitting
seeds are needed for a method-level conclusion. This selection is our choice,
unfrozen for the next run.

Provenance: `experiments/rich_supervision/evidence/modal/rss-progress-20261024-v1/`
contains `fits/D_s7_w5/summary.json` and `development_selection.json`.
The historical primary-D 75% result averages multiple fitting/noise seeds; it is
not this checkpoint's score on the new discovery panel. Its interval versus
original included zero: failure to establish improvement is not proof of a
statistically resolved degradation. The ordinary-continuation proxy in the old
Paper 2 LLM pilot is not this rich checkpoint.

“Frozen” describes whether updates occur during a run. Both original and rich
checkpoints are frozen while diagnosing them; always show their training origin,
fit variant, seed, endpoint and hash instead of calling both simply “frozen.”

## Matched comparison to prepare

1. Verify the rich checkpoint bytes, architecture, original action normalization
   and deployment path. Preserve all source artifacts and Paper 1 results.
2. Execute rich-only continuations on the same 16 locked discovery starts/noise,
   under a new bounded contract. Reuse completed original trajectories; do not
   repeat them or call these starts confirmation. Count original/rich shared
   successes, shared failures, rich-only successes and rich-only failures.
3. Compare both models on the same lossless RGB histories and initial action-flow
   noise. Encode the shared images separately through each model's own encoder:
   reusing original latents for both would conceal encoder changes. Distinguish
   these matched-input effects from differences on each policy's visited states.
4. Build evidence bundles with the same information and size budgets. Include
   exact model identity in provenance, while counterbalancing/blinding X/Y names
   in prompts so “fine-tuned and worse” does not suggest the desired explanation.
   Record every hypothesis, including shared mechanisms and no clear difference.
5. Test any different LLM explanation with matched activation interventions,
   norm-matched random controls and direct-policy state-output negative controls.
   Different wording or activation statistics alone do not establish different
   causal mechanisms or fine-tuning-induced damage.
6. Only then evaluate independently proposed sparse edits relative to each
   policy's own unedited baseline, and compare preservation of successful cases.
   Returning rich behavior toward original is not automatically improvement over
   original. Fresh development/confirmation separation and replication still apply.

Episode/call budgets, diagnostic sampling and LLM attempts for this comparison
are not frozen here. No new rollout, LLM invocation, fit or paid work was launched
by this design milestone. The completed discovery contract is not reused as
authorization for another experiment.
