# Offline LLM-arm pilot

> **Does not match the reference protocol (2026-11-04 audit).** This pilot used reasoning
> effort `low`, a short summary prompt, no `--strict-config`/`--json`, and no token-usage or
> tool-free audit. The RikiyaT reference (Experiment 4, policy repair) used effort `high`
> with one long message (task, rules, weights, measured result), "explain the failure, then
> fix only its cause", one shot and an audited tool-free turn. The harness now follows that
> structure (see `PROTOCOL_DRAFT.md`, "Spec and reference alignment"). Treat the numbers
> below as an archived engineering pilot, not as arm E/F results.

Status: completed, exploratory, prediction-level only on exposed data with a proxy
target. Not a repair result and not a test of closed-loop success.

## Setup

Codex CLI 0.166.0, model `gpt-6-astra`, reasoning effort low, on the user's
subscription (no API spend). Tool-less configuration in `harness/` (read-only sandbox,
no shell/web/agents/plugins, run from an empty working directory, `--ephemeral`,
a private `CODEX_HOME` outside Git that links to the existing login). The proposer
sees only a text prompt and returns one JSON object that the strict `parse_proposal`
and `apply_proposal` validators check. Budget: `small` (<=64 coordinates,
|delta|<=0.01, L2<=0.5). 25 attempts per arm.

- **plain**: failure description with development-partition mean action residuals
  versus the proxy target, parameter shapes and budget.
- **diagnostic**: the same prompt plus the development-partition ablation contrasts.

Scoring is identical to `OFFLINE_SPECIFICITY.md` (371 saved-frame observations, 80 cases,
development/evaluation split). Selection of each arm's best proposal used development only.

## Results

| | plain | diagnostic |
|---|---:|---:|
| Attempts parsed and applied | 20 / 25 | 23 / 25 |
| Evaluation specificity, mean over attempts | -0.0005 | -0.0003 |
| Evaluation specificity range | -0.0010 to -0.0002 | -0.0004 to +0.0006 |
| Attempts with 95% CI above zero | 0 | 0 |
| Failure-observation target gain, mean | 0.0065 | 0.0039 |
| Selected by development: eval specificity (CI) | -0.0002 (-0.002, 0.001) | +0.0006 (-0.000, 0.002) |

The 7 unparsed replies were malformed JSON from the model (strict parsing is intentional);
they are kept in the log. Proposals were almost all tiny shifts to a few
`action_out.1.bias` coordinates (1-2 changed coordinates, L2 about 0.006-0.012),
so they moved predictions by under 1% of the baseline gap and, like every other
arm, removed the gap about equally on failure and success observations. The
diagnostic text did not change this. The model itself said the ablation evidence was
too weak to justify internal edits.

## Interpretation and limits

No LLM arm showed specificity, so this does not support diagnostic-guided LLM
editing, and since the ablation evidence is null it could not be expected to. This
pilot validates the machinery (prompting, strict validation, logging, scoring) and
gives rough cost: about 12 s per call, 50 calls, about 12 minutes of subscription time. The proxy
target, exposed data, lossy frames and one budget level all limit it.
The confirmatory comparison still needs fresh rollouts.

Artifacts (outside Git): `artifacts/research_v2/weight_space_repair_llm_v1/`
(`attempts.jsonl` with all prompts and raw replies, `results.json` SHA-256
`b420172c3ef284d7fd23aaf74e7e3033f62358b5ef1b5cf805243f229b63c042`).
