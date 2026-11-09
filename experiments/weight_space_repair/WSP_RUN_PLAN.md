# Four-part WSP setup and staged run plan

Current terminal result: [Retry180 report and plots](WSP_RETRY_180_RESULTS.md).
Both new natural sessions completed correctly; original tested an MLP edit and
FIT-rich tested a gripper-flow bias. Neither repaired the selected failure; both
reverted and validated unchanged weights. Timing180s passed full native replay
before launch. No paid jobs/training or fresh endpoint outcomes. The negative
edits are retained; all later runs need fresh scope. Notes below record history.

Latest terminal status: [current evidence](WSP_CURRENT_STATUS.md). Native
qualification passed, but the bounded live segments did not demonstrate repair.
Three audit finals were unchanged; quota interrupted one audit and the90s episode
cap stopped four continuation sessions, including both natural attempts. Keep
all negatives and partials. A configurable future cap and indexed evidence are
prepared; no retry or new run is authorized by the disabled next-run template.

Execution update, 2026-11-09: [native qualification](WSP_QUALIFICATION_RESULTS.md)
and grounded activation/geometry feedback qualification passed. The subsequent
user “do it” starts the separately frozen `WSP_LIVE_PILOT_20261109_CONTRACT.json`
under local compute and subscription CLI, no paid services or training. Its actual
limits replace the draft limits only for that bounded pilot. The plan below
records the original preparation milestone. Full A–F and reference-scale budgets
are not executed by this pilot. Check `AGENTS.md` and current receipts first.

2026-11-09. **Preparation only. Research execution is disabled.** The user's
instruction authorizes making the setups available before any runs. No LLM call,
LeWAM forward pass, simulator action, training update or real checkpoint edit is
part of this milestone. CPU synthetic tests and sandbox isolation checks validate
implementation, not robot behavior.

## Research question and contribution

Can a general-purpose LLM inspect a visual policy, explain a localized failure,
and directly repair its weights while preserving successful behavior? Does rich
fine-tuning alter the relevant mechanism? Original and newly trained FIT-rich
s7/pass5 remain distinct. The unavailable historical D checkpoint is not replaced
in Paper1, and no Paper1 source/results are changed.

The four setups share checkpoint provenance, counted inference and outcome records:

```mermaid
flowchart LR
  A[Full tensor access] --> B[Blind controlled audit]
  B --> C[Matched attention and activation evidence]
  C --> D[Directional edits and dose controls]
  D --> E[Locked native evaluation and preservation]
```

An attention difference or successful planted-fault repair is not sufficient to
claim natural-failure repair. Keep the resulting claims separate.

## Setup1: full-weight kernel and direct edits

Available modules: `wsp_store.py`, `wsp_kernel.py`, `wsp_session.py`, `wsp_run.py`.
The CPU kernel reads every checkpoint tensor; explicit initial edit access covers
action QKV/output/MLP and action-head tensors. Encoder, conditioning, state-output
and other state stay fixed. A wider scope would be a separately declared variant.
The proposer sees architecture source and full tensor inventory, not just selected
weight entries. Copies returned by load cannot mutate the base.

The persistent kernel exposes load/load_original/save_edit/drop_edit/edited and
read_result. Bubblewrap provides separate filesystem/network/PID namespaces,
read-only selected weights, cleared environment, no GPU devices and a dedicated
work directory. The local runtime/interpreter libraries are mounted read-only.
Code imports are restricted to torch/numpy/math; gradients are disabled. AST/API
checks implement protocol restrictions but cannot mathematically prove that arbitrary
numerical code is not an implicit fitting algorithm. Retain and audit every cell.
There is no unsandboxed fallback.

All saves are checked cumulatively against source-dtype coordinate/fraction/absolute/L2
limits, shape, finiteness and explicit allowlist. Whole-tensor scalar rescaling is
rejected. Parent-side revalidation checks exported patches. Exact source and edited
tensor hashes, actual changed counts and evaluated FP32 magnitudes are recorded.
Source-dtype round-trips and no-ops are tested. Kernel failure rolls back cell edits;
Python variables may persist, and the failure remains in the journal.

Codex transport pins gpt-6-astra/max, disables built-in tools and resumes the exact
recorded UUID. The exact known pre-turn Code-Mode-disabled notice is accepted;
genuine errors, tool use, malformed turns and changed UUIDs stop the session.
Missing/uncertain turns are not automatically retried. Interrupted sessions are
not automatically resumed by the fresh-run launcher.

Contribution: credible full-weight access and reproducible direct editing at LeWAM
scale. The infrastructure itself is not a novel repair result.

## Setup2: directional edits, strengths and controls

Available modules: `wsp_directions.py`, `wsp_candidates.py`, `wsp_store.py`.
PyTorch matrices are [output,input]. Output-space interventions modify selected
input columns; input-space interventions modify selected output rows. Strength0
is exact identity;1 removes a normalized direction;2 reverses its projection.
The proposed grid0/.5/1/2/6 is **our draft**, informed by the reference, not a required
gate or an authorized sweep.

Grid generation produces targeted and norm-matched random-direction patches from
the same source, with a fixed random seed. It reports actual support, count, norm
and maximum change separately: Frobenius matching alone does not match every
budget. Rejected patches remain recorded; no automatic strength reduction or
winner selection. Candidate creation does not run inference.

Later comparison: source/no-op, random matched edits, bias baseline, matched
gradient baseline, mechanical activation-derived direction, plain LLM and
diagnostic LLM where feasible under the specification's A–F design. Direction
estimation and model selection use practice/selection only. Frozen evaluation
never supplies directions or correction targets.

Contribution: measured targeted repair, evidence for a causal explanation through
the predicted response across strengths, and preservation. Prediction drift alone
is not success. A different direction or dose must not be selected using final outcomes.

## Setup3: original/rich attention and intervention comparison

Available modules: `wsp_attention.py`, `wsp_native.py`, `wsp_service.py`.
The saved paired discovery data supplies96 shared snapshots across both source
trajectories. Encode identical exact RGB separately with each checkpoint and reuse
the same actual flow noise. This own-encoder comparison does not isolate encoder
changes from transformer changes; attention differences alone cannot identify
which caused a behavioral difference. Snapshot IDs are neutral; source paths and identity
keys remain outside the editor kernel.

Capture executed Q/K and the effective mask per block/head/flow step. Reconstruct
attention probabilities without replacing native SDPA outputs. This is explicitly
reconstructed attention, not a claim to inspect a fused kernel's internal tensor.
Padding/masking and zero-attention cases are tested. Aggregation keeps history,
state, clean-action and noisy-action token roles and flow index explicit.

Attention capture is observational. New capture of saved inputs is a later scoped
measurement, not repetition of an already completed attention study. Existing
zero-ablation and baseline evidence should be reused where possible. Test nominated
heads using reversible suppression or corresponding weight-column edits, matched
random heads/directions and state-output negative controls. Two nominated heads per
model is a draft limit, not a paper-derived gate.

Contribution: evidence for how fine-tuning changes computation. Plots alone cannot
establish a cause, and different LLM nominations do not establish different mechanisms.

## Setup4: blind unchanged/injected-change calibration

Available module: `wsp_controls.py`; six neutral audit prompts and separate private
identity/injection keys are prepared. Per source model, the draft first batch is an
unchanged copy, a normalized action-bias change, and one action-head suppression.
The proposed magnitudes and head are engineering choices. No real copies have
been materialized. `materialize_blind_copies` rejects execution by default.

The future qualification stage compares each changed copy against its own source
on locked practice starts. An injected change is not automatically a behavioral
fault. Preserve unqualified injections without strengthening them after seeing scores.
Only qualified faults support recovery claims. Oracle restoration of injected
coordinates is an engineering reference; an alternative repair can still be valid.

Fresh blinded sessions must not see the private key, fault family, source identity,
true unchanged weights or oracle patch. Expose only that audited copy through its
kernel. Record verdict, localization, abstention, actual edited coordinates, task
recovery and regressions. Coordinate overlap is available independently of behavior.

Call the control **unchanged reference**, not healthy: natural LeWAM failures
remain. Editing an unchanged copy is measurable; it is not automatically a false
alarm about every natural defect. A single six-copy batch supports engineering
calibration, not a precise population-level reliability estimate. Independent
replicated blind sets would be needed for that paper claim.

Contribution: controls against invented explanations and a check that the editing
setup can recover a known change. Keep this distinct from discovering natural faults.

## Counted inference and final evaluation

The practice service accepts catalog IDs, never arbitrary files or sealed inputs.
One model x one chunk prediction is one snapshot unit. One model x one episode
is one rollout unit. Paired original/edited requests cost two per input. Admission,
cost and payload are recorded before dispatch; failed dispatches retain their units,
and identical completed request IDs return cached results. Uncertain requests do
not repeat. A file lock serializes admission. This conservative failed-request
accounting differs from the reference and is disclosed.

The native adapter supplies saved RGB/history, latent/noise/chunk arrays and optional
attention, or native episodic outcomes and lossless trajectories. It is implemented
but deliberately **not exercised with real LeWAM inputs in this preparation**.
Synthetic checks do not qualify GPU, rendering, native attention parity or recovery.
Earlier GPU/EGL/native replay qualification remains in its own receipts.

Final submission needs a valid patch plus a frozen minimum of edited-policy native
validation episodes for that exact canonical candidate identity. Validation of an
earlier patch cannot qualify a later one. It is only a submission receipt, not successful repair.
Use the existing locked comparison/evaluation pipeline for fresh final starts and
full A–F comparisons; initial edit scope is compatible with its allowlist. Research
budgets, native adapter qualification, disjoint starts and final selection locks
must be frozen in their actual run contracts. The current16 discovery starts are
exposed practice, and the old200-start panel is not fresh confirmation.

## Readiness and remaining run decisions

| Item | Preparation status | Before claiming research validity |
|---|---|---|
| Full tensor kernel and patch validation | Implemented, synthetic OS-isolation/state/round-trip tests | Native resource sizing and complete protocol audit |
| Direction and dose/random candidates | Implemented, axis/no-op/norm tests | Freeze directions, strengths and cumulative limits before selection |
| Attention capture and head interventions | Implemented, tiny MoT parity/mask/hook tests | Native parity with actual checkpoints in a separately scoped qualification |
| Blind controls and audit prompts | Plans/prompts generated; synthetic injection/localization tests | Materialize copies, qualify behavior, retain all failures |
| Session, budgets and launch guard | Mock three-turn loop and disabled launch tested | Frozen resource/episode budget, minimum validation, no-tool audit |
| Final paper evaluation | Existing pipeline available; no new final panel | Disjoint frozen catalog, selection lock and full baseline qualification |

Prepared budgets are proposals only:300 code cells,900s/cell,8GiB kernel,200 LLM
turns,256 snapshot predictions and64 practice policy episodes per repair session. Calibration needs its own total
cap across copies. These
are ceilings to review, not permission to consume them. Patch limits, minimum native
validation, final evaluation size and number of flow draws are intentionally unset.
No historical64-coordinate/.01 gate is silently reinstated. Paid cap remains0.

Before the first research run, create a separately named frozen contract binding
the exact setup receipt, prompts, source/checkpoint hashes, all limits, case
partitions, baseline scope, outputs and authorized compute. Do not edit a prepared
or completed receipt to pretend it was an execution authorization.

## Commands and artifacts

From `lewam/`, prefix Python commands with
`MUJOCO_GL=egl PYTHONPATH=.:experiments/weight_space_repair` and use
`../artifacts/research_v2/native_runtime/bin/python`.

```bash
python -m weight_space_repair.wsp_suite prepare --workspace /home/hero/lewam_richer --output NEW_OUTPUT
python -m weight_space_repair.wsp_suite check --output EXISTING_SETUP
python -m pytest experiments/weight_space_repair/tests -q
python -m weight_space_repair.wsp_run --contract EXECUTION_CONTRACT --output NEW_RUN_DIRECTORY
```

The last command rejects SETUP_CONTRACT.json and EXECUTION_TEMPLATE.json before
creating a run, constructing a model/kernel or reading credentials. Nothing starts
automatically after preparation or tests. Check [WSP_SETUP_STATUS.json](WSP_SETUP_STATUS.json)
for the final prepared path, prompt/receipt hashes and validation count.

## Reference fidelity

See [WSP_PROMPT_ALIGNMENT.md](WSP_PROMPT_ALIGNMENT.md). This is an explicit LeWAM
adaptation of large-model Experiment8, not a claim of exact tool-free Experiment4
replication. The original Experiment8 harness was not released; ours implements
its public contract with documented differences. No OpenWSP package was installed.
The source prompt/logs are CC BY4.0, attributed to Rikiya Takehi, Jayden Teoh,
Alex Zhang and Omar Khattab, Sparks of Weight-Space Programming2026.
