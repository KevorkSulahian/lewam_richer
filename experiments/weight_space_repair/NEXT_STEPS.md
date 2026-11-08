# Paper 2 next steps (handoff for a new session)

Updated 2026-11-08. Read NEW_RICH_RESULTS.md first: new FIT-rich training and
16-start paired replay are complete (original10/16, newrich11/16, not confirmation).
Eight counterbalanced LLM prompt packs are prepared, with no live LLM call.
The historical rich checkpoint remains unavailable; the new checkpoint has its
own identity. Then read ENGINEERING_STATUS.md and PIPELINE.md. Native GPU,
EGL and Square prefix replay now pass. The A/B/C/D native evaluator ran only short
engineering prefixes with synthetic targets. No closed-loop repair is established.
Historical results remain exploratory, prediction-level, exposed-data/proxy-target work.

## Read first

1. `/home/hero/lewam_richer/ Research Implementation: Mechanistic Failure Localization and Weight-Space Repair for LeWAM.md`
   (the specification; note the leading space in the filename).
2. `lewam/AGENTS.md` (paid compute on hold; new spend needs explicit scope and cap).
3. `PROTOCOL_DRAFT.md`, especially "Spec and reference alignment".
4. Reference: https://github.com/RikiyaT/lm_understand-logs (Experiments 4 and 8) and
   https://rikiyat.github.io/blog/weight-space-programming/.
5. `PAPER_OUTLINE.md`, `ACTIVATION_DIAGNOSTIC.md`, `OFFLINE_SPECIFICITY.md`, `LLM_PILOT.md`.

## Working rules from the user

- Use only the specification and the reference paper/repo. Do not invent protocol; label
  anything not in either source as "our choice, unfrozen".
- Commit completed milestones and push them, as requested on 2026-11-08; verify the push.
- Codex CLI on the user's subscription, model `gpt-6-astra`, effort `high` (reference
  Experiment 4), at most a couple of days. Do not run the pilot again until the user says so.
- Do not modify Paper 1 files or claims.

## Current state

- Done: checkpoint tools, strict proposal validator, activation interventions, saved-video
  diagnostic, offline specificity study, and a tool-less Codex harness inspired by the
  reference. Its updated high-effort configuration has not been tested end-to-end with a
  live model. The archived low-effort pilot does not match the reference.
- Findings so far: no module's ablation is more failure-specific than a norm-matched random
  replacement; no edit arm shows specificity; the LLM proposals were tiny bias nudges.
- Test command (from `lewam/`):
  `PYTHONPATH=experiments/weight_space_repair ../artifacts/research_v2/native_runtime/bin/python -m pytest experiments/weight_space_repair/tests -q`
- Native runtime: `artifacts/research_v2/native_runtime/bin/python`. Use this native runtime rather than the checkout `.venv`.
- Codex: PATH needs `/home/hero/.nvm/versions/node/v24.21.0/bin`; private
  `CODEX_HOME=artifacts/research_v2/codex_harness_home` (config copied from `harness/`).

## Steps

### Original versus rich replay: prepared, checkpoint access unresolved
- User authorized rich replay and LLM preparation. RICH_RUN_STATUS.md and
  RICH_RUN_READINESS.json record the exact asset gap and executable commands.
  The selected primary D checkpoint is not locally present and its historical
  Modal Volume is not visible to current credentials. No rich run occurred.
  Rich runner and balanced LLM bundle tooling are implemented and tested.

### New direction: compare original and rich fine-tuned policies
- See ORIGINAL_VS_RICH.md. The user wants to test whether LLM-guided diagnosis
  identifies different mechanisms after rich fine-tuning. Keep original and rich
  identities explicit, use matched discovery evidence and counterbalanced prompts,
  and validate hypotheses causally. Proposed rich checkpoint: primary D_s7_w5,
  pass5; verify its bytes before use. No new experiment launched by this note.

### 1. Local runtime verified; full research qualification remains
- CUDA and EGL work on this host as of 2026-11-08. Native Square reset and
  copied-checkpoint replay passed exactly on two four-action prefixes (8 actions).
- Native/capture commands, states, RGB, histories, noise and chunks match exactly.
  See ENGINEERING_STATUS.md and its machine-readable receipt.
- A/B/C/D also completed 16 engineering actions using synthetic targets. This is
  not a success-rate or repair experiment. No long sweep or live LLM call ran.
- Dataset metadata says robosuite 1.5.0; runtime is 1.5.1. Prefix equality passed;
  full-horizon runtime qualification and per-episode timing remain pending.

### 2. Rebuild the LLM evidence bundle toward the specification
- Implemented a reviewable paired failure-evidence bundle, compact weights and
  activation/ablation evidence, plus both text prompts (case 21, exposed historical
  trajectories). No image attachments or exact historical RGB/noise are available.
- The spec (section 5C) wants a failure case/cluster plus checkpoint, architecture,
  activation and rollout evidence. The new prompts include rollout-derived stage,
  same-start pair and action evidence as text. They still need fresh exact-input
  evidence and an explicit decision on whether/how to transmit visual context.
- Run a one-attempt test of the aligned harness before any batch.
- Compare the prompt against the reference's Experiment 4 `prompt.txt` structure again
  after changes.
- Optional per spec: a bounded iterative repair loop with recorded feedback.

### 3. Fill the remaining spec arms
- B/C/D checkpoint generation and a shared A-F native evaluator now exist. D is
  a single sparse gradient-sign step; its data source and research budget matching
  remain open. Synthetic-target checks do not qualify it as a research baseline; Paper 1 showed corrective data
  degraded policy, so state the budget explicitly.
- Use PIPELINE.md for the native evaluator, per-arm budgets, hash/partition gates,
  initialization-clustered comparisons and confirmation lock requirements.
- Add established editing baselines "when feasible" (spec section 6).

### 4. Initial fresh discovery collection COMPLETE; mechanism analysis pending
- DISCOVERY_RESULTS.md: 16 locked new starts, 10 successes/6 failures, 4,091
  actions, exact evidence and native checks; no retries or automatic extension.
  Preserve this discovery partition; do not rerun it or treat it as confirmation.
  The 40/40 quota below remains an unfrozen proposal, not a failed collection gate.
- New seeds disjoint from 301102000-301102199 and Paper 1 seeds; save exact RGB and
  per-step flow noise; native reset and renderer consistency checks.
- Gate (our choice, unfrozen): at least 40 failures and 40 successes.

### 5. Mechanism gate on exact observations
- Repeat matched-input ablation vs random replacement; compare removing an effect and
  introducing a corrective one; keep unsuccessful hypotheses (spec section 5D).
- Our unfrozen proposal: proceed only if a component clears Holm-corrected, case-clustered
  95% CI and beats its random control; otherwise report a bounded negative result.

### 6. Freeze the protocol
- Before opening any confirmation outcome: promotion thresholds, proposals per arm,
  budgets, seeds, hashes, partitions (discovery / development / confirmation). The spec
  requires thresholds frozen before the development screen.
- Generate new frozen-baseline outcomes for Paper 2; never reuse Paper 1 percentages.

### 7. Development screen, then sealed confirmation
- Development starts only for selection; confirmation starts never shown to the proposer.
- Metrics per spec section 8: paired improvement and CI, repaired vs regressed counts,
  conditional preservation, changed-parameter count and fraction, edit magnitude, action
  divergence, specificity, latency, compute and LLM cost. Cluster by initialization.
- Replicate with an independent seed before any strong claim.

### 8. Literature review (spec section 2, not started)
- Robotic mechanistic interpretability, model editing, activation steering, sparse weight
  interventions, policy repair; state what the work must show to be distinct.

### 9. Reporting and venue
- Automatically verified tables and figures; status report separating completed, failed,
  blocked and proposed work (spec section 12).
- Open: RSS 2027 concurrent-submission and double-blind rules, overlap with Paper 1, how to
  cite the shared checkpoint. Ask the user to confirm the venue rules.

## Open questions for the user

- Confirm subscription use for automated Codex runs is acceptable and the quota plan.
- Proposals per arm for confirmation (not in spec or reference).
- Ready to re-run the aligned LLM pilot? (Not run yet; user said no re-run for now.)
