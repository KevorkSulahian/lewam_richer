# Paper 2 next steps (handoff for a new session)

Written 2026-11-04. Everything below is a plan, not a result. All results so far are
exploratory, prediction-level, on already-exposed data with a proxy target.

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
- Native runtime: `artifacts/research_v2/native_runtime/bin/python`. The checkout `.venv` is broken.
- Codex: PATH needs `/home/hero/.nvm/versions/node/v24.21.0/bin`; private
  `CODEX_HOME=artifacts/research_v2/codex_harness_home` (config copied from `harness/`).

## Steps

### 1. Unblock rollouts (GPU and rendering on WSL2)
- This host: no root, `torch.cuda.is_available()` is False, EGL/OpenGL libraries missing,
  `/usr/lib/wsl/lib` missing, `/dev/dxg` present, Windows libs at
  `/mnt/c/Windows/System32/lxss/lib`.
- On 2026-11-08, pointing `LD_LIBRARY_PATH` at that folder did not restore CUDA:
  `nvidia-smi` could not initialize NVML, `cuInit` returned 100, and PyTorch reported
  zero devices. EGL import also failed. Diagnose the current WSL/Windows driver and
  graphics-library setup; the cause is not yet established.
- Then check EGL/OSMesa for MuJoCo (`MUJOCO_GL=egl`) and `scripts/check_envs.py`.
- If it cannot work without root, report it and ask the user (options: install the missing
  libs themselves, or a Modal job, which needs explicit authorization and a spend cap).
- Resource estimate: unknown until a smoke test runs; measure one episode first.

### 2. Rebuild the LLM evidence bundle toward the specification
- The spec (section 5C) wants a failure case/cluster plus checkpoint, architecture,
  activation and rollout evidence. The current prompt has only text summaries. Add
  rollout-derived evidence (failure stage, matched success/failure pair) once step 1 or saved
  trajectories allow it.
- Run a one-attempt test of the aligned harness before any batch.
- Compare the prompt against the reference's Experiment 4 `prompt.txt` structure again
  after changes.
- Optional per spec: a bounded iterative repair loop with recorded feedback.

### 3. Fill the remaining spec arms
- Arm D: gradient-based adaptation with controlled parameter and data budgets (matched to
  the LLM edit budget). Needs a decision on data source; Paper 1 showed corrective data
  degraded policy, so state the budget explicitly.
- Arm B (random sparse) and arm C (bias calibration) exist at prediction level; extend to
  rollouts.
- Add established editing baselines "when feasible" (spec section 6).

### 4. Fresh TRAIN failure corpus (needs rollouts)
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
