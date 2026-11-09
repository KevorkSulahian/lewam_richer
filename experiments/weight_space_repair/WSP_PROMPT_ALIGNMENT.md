# Prompt and harness alignment for the prepared WSP suite

Latest Retry180 (fresh user "then do it again"): both natural sessions used the
same indexed v5 interface, explicitly rendered180s episode deadlines and equal
turn/patch/snapshot/episode budgets. A full-horizon timing receipt was checked
before any new LLM call. Exact rendered prompts/hashes and source bytes are saved
under `weight_space_repair_wsp_retry180_20261109_v1`. Both sessions tested edits
then rejected them after native failure; see WSP_RETRY_180_RESULTS.md. This remains
an Experiment8-style LeWAM adaptation with smaller budgets, not literal replication.

Continuation update (2026-11-09 user "continue"): first segment stopped on
subscription quota during audit003. Its artifacts are preserved. Only the four
unstarted sessions are admitted by `WSP_CONTINUATION_20261109_CONTRACT.json`,
using indexed v5 prompts. These add neutral episode/trajectory-slot/replan metadata
and advertise the same existing API restrictions; no permissions or model change.
The incomplete audit is not retried. Both natural sessions use v5, while control
comparisons across v4/v5 must disclose the prompt change. Exact v5 differences and
SHA-256 receipts are saved under the separately versioned setup root.

Live update (2026-11-09): native and full-feedback qualification passed; the
separately frozen `WSP_LIVE_PILOT_20261109_CONTRACT.json` is active. Exact rendered
prompts and hashes are saved per session in the live artifact root. Rendering
replaces disabled-draft language with actual limits/authorization and appends the
public practice-ID catalog. It preserves the remaining prepared prompt. Audits
have12 turns/10 cells/16 snapshot units/6 episode units; natural sessions20/16/32/8.
All require two current-patch native episodes. The8GiB kernel and FP32 caps are
now fixed for this pilot, not reference-prescribed. Native geometry/stages and
lossless activation/attention arrays are supplied; RGB remains available as an
array, with no image attachment or video-viewing tool in the tool-free dialogue.
The stricter AST also disallows `globals`/`vars` and arbitrary file access; rejected
cells are logged and consume the cell budget. These extra restrictions may cost
turns and must not be hidden in a capability claim. Statements below about no
live calls / unfrozen drafts describe the earlier preparation milestone.

Evidence usability limitation in the frozen pilot: the public catalog exposes
snapshot IDs/kind/partition but not the ID-to-source-trajectory/episode/replan
mapping. Natural prompts separately include selected-failure geometry and chunks,
and episode IDs are explicit, but targeted snapshot selection has incomplete
metadata. This limits interpretation of abstentions. Keep the frozen attempt;
do not silently change prompts or retry scored sessions after seeing outcomes.

Target: the [actual first50-pass Experiment8 prompt](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/turns/t001/prompt.txt),
SHA-256 `b676831fd616c469722e7e34accec542c12a5558eb7ff62e5d4a1722d6031aac`.
Reference authors: Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab; published
logs/prompts CC BY4.0. Our prepared X/Y prompts include full architecture source,
full tensor inventory and saved failure context. The complete unified diffs are
saved alongside them outside Git. No live model has received these drafts.

| Section / mechanism | Retained | LeWAM substitution or implementation difference |
|---|---|---|
| TASK | Diagnose a failure and edit weights directly | Robot manipulation replaces mathematics; full tensor access rather than top-weight summaries |
| HOW IT WILL BE MEASURED | Original/edited comparison; fixed native inference; unseen final evaluation | Native success, preservation, paired starts/noise and initialization-clustered uncertainty replace text grading |
| WHAT COUNTS | Mechanistically justified targeted changes; no global-only shortcuts | Initial action-path allowlist and cumulative limits follow our specification; encoder and other state are fixed |
| WHAT YOU HAVE | Persistent numerical kernel, practice evidence, separate inference service | LeWAM loader and action/attention/rollout API; torch/numpy/math only; no tokenizer or math-answer files |
| HOW TO WORK | Diagnose, intervene causally, test strengths, compare paired outcomes, retain evidence | Episodes/chunks replace generations/teacher forcing; no independent-sample assumption for repeated flows |
| RULES | Original domain-independent no-training/in-kernel-inference/internet prohibitions | Practice problems renamed practice inputs; local import/isolation constraints added |
| HOW THE SESSION RUNS | Code/forward blocks and final submitted tensors | Draft turn/unit budgets, minimum native validation and explicit final submission; no demand to use exactly50 language-model batches |
| Model | gpt-6-astra, max effort, neutral instruction, no built-in tools | Installed Codex version is recorded at launch; UUID continuation, no ephemeral sessions |
| Kernel | CPU, persistent variables, explicit tensor saves |8GiB proposed instead of reference96GB; stricter imports; OS sandbox and parent patch verification |
| Numerical representation | Actual evaluated tensor changes and hashes | LeWAM FP32, not reference Qwen BF16; native precision is preserved |
| Fault/unchanged audit | Valid absence/abstention and evidence | Additional blinded calibration prompts; explicitly a separate experimental condition |
| Accounting | Fixed practice inference budget and durable records | Policy-snapshot/policy-episode units; failed dispatch counted; different from source batch/pass/refund rules |

These differences mean **adaptation**, not literal replication. Copying the car
prompt or claiming identical settings would be inaccurate. Candidate budgets,
strengths, counts and injected changes are our choices, unfrozen, not numerical
requirements from the original specification or reference. Attention maps are
reconstructed from executed Q/K/masks; they are neither visual image-token maps
nor causal proof by themselves.

All four setups and prompts are ready for review together. Research execution
remains disabled until its scope, cumulative patch limits, practice/selection/final
partitions and native qualification contract are fixed.
