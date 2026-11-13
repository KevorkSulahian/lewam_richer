> **Current planning authority (2026-11-13):** [Paper 2 completion plan](PAPER2_COMPLETION_PLAN_20261113.md). Astra-led A–F weight repair is the core study. Helper qualification gates only the optional recovery extension, not E/F. User requested planning before further runs; no new launches. The $50 ceiling is a pilot budget, not a full-paper budget. Historical plans below retain their evidence but not the superseded dependency ordering.

> **Unified three-stage plan:** [THREE_STAGE_WSP_PLAN_20261113.md](THREE_STAGE_WSP_PLAN_20261113.md) makes Astra WSP a core repair comparison (failure-only W0 vs recovery-informed W1), alongside matched fine-tuning and compatible deterministic compilers. Independent helper validation → disjoint recovery bank/repair → helper-free evaluation. Planning only; all execution disabled and API spend unauthorized. This supersedes the earlier optional-only framing of weight-space repair.

> **2026-11-13 extension:** [automatic recovery-to-policy-repair protocol](AUTOMATIC_RECOVERY_TO_POLICY_REPAIR_20261113.md). This adds a separate proposed collection/adaptation path; the historical WSP confirmation protocol below is retained, unexecuted and not retroactively amended. Separate assisted success from unassisted learning, and keep assessment/test corrections out of training.

# Draft confirmation protocol (user-approved as proposed 2026-11-04; not yet frozen)

Current status (10 November): see [completed-work and remaining-work roadmap](RESEARCH_ROADMAP_20261110.md)
and [offline trajectory audit](trajectory_audit_20261110/REPORT.md). Calibration
practice improvement failed to replicate on8 fresh starts. No run is active.
Historical plans/results below retain their original scope; this update does not
execute the full confirmation protocol or authorize new compute.


Status: DRAFT for sign-off. The confirmation study has not been executed. Freezing requires an
explicit decision on the open items below. It follows `PAPER_OUTLINE.md`
sections 4, 6 and 7 and its minimum-evidence gate.

Latest: [qualified180-second retry](WSP_RETRY_180_RESULTS.md) completed both
natural sessions without runtime stops. Both tested edits failed to repair their
selected failure, were reverted, and ended with validated unchanged submissions.
The180s timing gate passed both full400-step byte-exact baselines. No fresh endpoint
was opened, and this confirmation protocol remains unexecuted. Earlier runtime
and pilot paragraphs below describe previous segments.

Latest terminal handoff: [WSP current status](WSP_CURRENT_STATUS.md). The bounded
continuation has ended with four engineering timeouts; both natural sessions
stopped before proposing edits. No fresh endpoint was opened. This does not pass,
fail or execute the confirmation protocol below. The proposed larger deadline
still needs native qualification and fresh scope; no failed session is retried.

## Current WSP pilot — 2026-11-09

Native qualification is complete; read [results](WSP_QUALIFICATION_RESULTS.md).
The separately frozen `WSP_LIVE_PILOT_20261109_CONTRACT.json` now bounds six blind
audits and two natural repair attempts, using full tensors, persistent numerical
kernel, max-effort subscription reasoning and counted native forwards. Action-only
edit scope, FP32 patch limits and much smaller budgets are disclosed adaptations.
Bias changes qualified descriptively as damaging; suppressed heads did not.
The predeclared eight-start endpoint is exploratory and does not freeze or execute
this draft confirmation protocol. Numerical gates below remain our proposals,
not requirements from the specification/reference. Earlier strict-audit0/2 was
corrected by accepting the reference’s exact benign startup notice; no rerun.

## Latest bounded pilot — 2026-11-08

See [DIAGNOSIS_PILOT_RESULTS.md](DIAGNOSIS_PILOT_RESULTS.md). Original/new FIT-rich
training/replay/evidence preparation and two adapted diagnosis attempts are complete.
Both replies declined edits; strict harness0/2 valid due to pre-turn disabled-Code-Mode
errors. Exploratory recovery/control results remain separate: both case-bootstrap
intervals include zero, no repair demonstrated. These completed bounded runs do not
execute or freeze this confirmation protocol. No retry or further model job is queued.

## Earlier runtime/implementation update — 2026-11-08

Basic CUDA/EGL and native Square reset/prefix parity are now verified. A shared
A-F native evaluator, B/C/D checkpoint generator, paired evidence bundle and
confirmation-lock checks are implemented. Only engineering prefixes and synthetic
targets were exercised; no corpus, research comparison, live aligned LLM pilot or
confirmation was run. See ENGINEERING_STATUS.md and PIPELINE.md. Hardware blocker
statements below describe the older host state. All proposed numerical gates stay
our choices, unfrozen; this engineering update does not freeze the draft.

## Why this is needed

The exposed 200-start panel cannot be confirmation, and the exploratory results
(`ACTIVATION_DIAGNOSTIC.md`, `OFFLINE_SPECIFICITY.md`) found no failure-specific
component and no edit with prediction-level specificity. The next stage must
therefore generate TRAIN-only mechanism evidence first, and only proceed to edit
selection if that evidence is non-null.

## Stages and gates

1. **TRAIN failure corpus (needs rollouts).** Roll out the frozen checkpoint from
   new initializations (seed base disjoint from 301102000-301102199 and from the
   Paper 1 development/confirmation seeds), saving exact RGB observations and
   per-step flow noise instead of re-decoding video. Gate: at least 40 frozen
   failures and 40 successes.
2. **Mechanism gate.** Repeat the matched-input ablation/random-replacement
   analysis on exact observations. Proceed only if some component's
   failure-minus-success effect has a case-clustered 95% CI above zero after
   Holm correction across the 12 modules AND exceeds its norm-matched random
   control. Otherwise stop and report a bounded negative localization result.
3. **Development edit selection.** Fix arm budgets before looking at outcomes:
   frozen; random sparse; bias calibration; matched-budget gradient adaptation;
   LLM edits without diagnostics; LLM edits with diagnostics (see LLM harness).
   Use `EditBudget` (<=64 coordinates, |delta|<=0.01, L2<=0.5; one pre-declared
   wider level). Selection uses development starts only; record every attempt.
4. **Independent confirmation.** New starts frozen and sealed before proposal
   selection and never shown to the proposer. Paired closed-loop success versus
   frozen and versus the matched gradient control, McNemar/paired bootstrap
   clustered by initialization, all regressions retained. Repeat with at least one
   independent training seed.

## Metrics to freeze

Primary: paired success difference versus frozen and versus matched gradient
control. Secondary: repairs among baseline failures, regressions among baseline
successes, changed-parameter fraction, edit L2, evaluation/LLM budget, wall time.
Sample size is set by the discordance assumption at sign-off, not after seeing data.

## LLM harness (from the shared tool-less-CLI practice)

The cited post (https://x.com/neural_avb/status/2117955147120972270) recommends
not using an API (expensive) or an app with tool access (results unshareable), and
instead a CLI with a config that disables tools, as in
https://github.com/RikiyaT/lm_understand-logs/blob/main/harness/codex_config.toml
(read-only sandbox, no shell/web/agents/plugins, approvals never). This matches
our edit interface: the proposer receives a fixed text prompt and returns only JSON
that `parse_proposal` validates; it cannot run code or read files. Proposed use:
a tool-less CLI config for both LLM arms, identical prompts except for the
diagnostic summary, raw prompts/responses logged, model identifier and effort
recorded per call. Caveats: the post is an informal claim, not a peer-reviewed
source; the config's model name is theirs, not a recommendation; whether
subscription-based automated use is permitted and what it costs for our call count
must be checked, and any spend still needs explicit authorization and a cap.

## Blockers and open decisions

- **Rendering/compute.** This host has no GPU, no root, and no EGL/OSMesa
  libraries, so simulator rollouts (stages 1 and 4) cannot run here. They need a
  host with working EGL or a paid Modal job. Paid compute is on hold; a new run
  requires explicit authorization of scope and spend cap.
- **LLM choice and cap**: which model/CLI, call budget, and spend cap.
- **Conference rules**: confirm concurrent-submission and double-blind
  requirements for submitting both papers, and how to cite the shared checkpoint.
- **Sign-off** on seeds, sample sizes and budgets above; then freeze with hashes.

## Decisions recorded 2026-11-04

- **LLM arms:** Codex CLI with the tool-less config in `harness/`, reasoning effort
  `high` (corrected 2026-11-04: the user first said low, but the reference repo's Experiment 4 used `high`; user confirmed `high`), run on the user's subscription until its limit, for at most a couple of days.
  Model `gpt-6-astra` (set in `harness/codex_config.toml`); the `codex exec`
  invocation in `llm_harness.py` was tested on 2026-11-04 (`LLM_PILOT.md`, 25 attempts per arm). The pilot used 25 per arm; the confirmatory count must be fixed before its first call.
- **Rollout host:** the user's laptop with an RTX 4090 (16 GB) if it can render and
  run the simulator; not yet verified (needs Linux or WSL2, NVIDIA driver and EGL).
- **Protocol approval:** the user approved the draft as written, without independent
  review of the numbers. The numbers are the implementer's proposals derived from
  `PAPER_OUTLINE.md`, not values taken from the original specification. Freezing
  still requires recording seeds and hashes before any rollout.

## Spec and reference alignment (audit 2026-11-04)

Sources: the user's specification document (" Research Implementation: Mechanistic
Failure Localization and Weight-Space Repair for LeWAM.md", workspace root) and
https://github.com/RikiyaT/lm_understand-logs (Experiments 4 and 8).

**Taken from the specification:** arms A-F; the proposal fields (target module and
parameter, operation, indices, values, intended effect, predicted trade-offs, diagnostic
justification, maximum modification budget); strict validation; no arbitrary code; exact
prompts/responses/model id/token usage saved; no silent model fallback; separate
discovery, development and confirmation partitions; clustered paired statistics;
thresholds frozen before the development screen; GPT-6 Astra "if configured".

**Taken from the reference repo:** `codex exec` with the repo's tool-less config (copied
verbatim except model, effort and instructions path), one-line instructions
("Answer the user's request."), `--strict-config --json`, per-turn tool-free audit with
token usage, one-shot reply with no feedback, prompt structure "explain why it fails,
then keep what works and fix only the cause", effort `high` (Experiment 4).

**Deliberate adaptations (flag in the paper):** edits are a validated JSON proposal, not
the repo's edit-statement language or Python kernel; the repo says success outweighs
fewer weights, but the specification requires minimal budgeted edits and preservation,
so the budget stays enforced; the proposer gets summaries and ablation tables, not all
weights or a recorded episode (the checkpoint is far larger than a prompt).

**Not in either source (our choices, unfrozen):** 25 attempts per arm, the gate of 40
failures and 40 successes, the Holm-corrected mechanism gate, the budget values
(<=64 coordinates, |delta|<=0.01, L2<=0.5), the seed base, the sequence of stages, and
the case-order development/evaluation split.

**Not yet done relative to the specification:** closed-loop (rollout) evaluation of any
edit, the optional bounded iterative repair loop, arm D matched-budget gradient
adaptation, new-start confirmation, and literature review (spec section 2).
