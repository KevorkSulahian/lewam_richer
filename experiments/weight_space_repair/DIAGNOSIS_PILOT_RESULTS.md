# Original versus FIT-rich LLM diagnosis pilot

**Reference-audit correction (2026-11-08):** The reference explicitly accepts the
same disabled-Code-Mode startup notice; its published Experiment4 event stream
contains the identical message. Both our calls completed without tool use and
match that reference condition. The historical **0/2 strict-valid** below describes
our extra reject-all-error-items rule, not failed model calls or a reference
violation. Original receipts and the historical figure are retained unchanged.
See [verified reference audit](diagnosis_results/reference_audit.json) and the
[reference Experiment4 README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp4_fix_car/README.md).
The actual scientific differences are diagnosis-only instructions, incomplete
weight access, and prediction-sensitivity evaluation instead of an applied repair
with native task evaluation. Thus this remains an exploratory diagnosis pilot.

Both blinded replies declined to justify a sparse weight edit and nominated different action-stream components. The new random controls leave both excess-sensitivity estimates unresolved. No causal mechanism or repair is established.

![Measured sensitivity contrasts and descriptive uncertainty](diagnosis_results/control_contrasts.png)

| Model | Nominated component | Zero − random contrast | Descriptive 95% case-bootstrap interval | LLM direction |
|---|---|---:|---:|---|
| original | `blocks.0.out_action` | +0.00847 | [-0.00227, +0.02422] | positive |
| rich | `blocks.1.out_action` | -0.00164 | [-0.03128, +0.03495] | uncertain |

The original reply predicts positive failure-enriched sensitivity in block 0’s action-output projection. The FIT-rich reply nominates block 1’s output projection but declares the contrast direction uncertain. Its prose mentions a possible positive excess; the recorded structured prediction remains uncertain. Different nominations in one attempt per network do not demonstrate different learned failure mechanisms.

## Harness outcome

Two subscription CLI calls requested `gpt-6-astra` with high effort, one each, tool-free and without retries. Both exited successfully with a completed turn and no tool events. Both also emitted a pre-turn error: `Code Mode is unavailable because code-mode host is disabled`. The strict harness therefore records **0/2 valid calls**. Those receipts remain unchanged. A separate post-hoc artifact checks the exact fail-closed warning, its pre-turn position, completed usage, no tool use, schema and observation citations before retaining the replies for exploratory controls. This recovery does not promote the calls to protocol-valid results.

| Blinded label | Input tokens | Output tokens | Reasoning output tokens |
|---|---:|---:|---:|
| X | 189449 | 608 | 135 |
| Y | 189455 | 542 | 134 |

Only order 1 was invoked: X=original, Y=new FIT-rich s7/pass5. Prepared swapped prompts were not invoked. The diagnosis prompt intentionally permits abstention and requires no edit; this is an adaptation, not an exact reference repair protocol. The earlier low-effort pilot remains exploratory and separate.

## Measured controls and limits

Each network uses its own 48 saved observations across all 16 discovery trajectories, independently encoded from exact RGB. All 96 baseline chunks reproduce exactly with saved flow noise. Zero effects and exact state-output negative controls are reused from completed evidence; no zero-ablation sweep is repeated. One nominated component per model receives three Gaussian replacements per observation, matching the module output norm per sample at each flow call: **288 new predictions**. The failure-minus-success differences use equal case weighting; 4,000 bootstrap draws resample cases within outcome groups, seed 20261108. Independent arithmetic recomputation matches retained raw rows.

The intervals are descriptive: hypotheses were selected using these same exposed zero effects. Failure and success groups visit different states and stages, and norm-matched random activations can be off manifold. Random controls test sensitivity, not beneficial correction. The FIT-rich checkpoint is newly trained SHA8c489405, not lost historical D SHA2fa4eefc. Source checkpoints remain immutable. There were no new simulator actions, optimizer updates, weight edits or paid API/Modal jobs.

The next engineering step is to resolve the CLI’s disabled-Code-Mode startup error without enabling tools. Any new model attempt needs a separately recorded scope; no retry is queued. Research next needs corrective or rescue interventions and matched native outcomes before a weight-space repair claim. The full A–F and independent confirmation studies remain pending. Numerical sampling/budget/interval choices here are our pilot choices, not gates from the original specification or paper.

## Reproducible evidence

Full prompts, raw replies, usage and control observations: `/home/hero/lewam_richer/artifacts/research_v2/weight_space_repair_diagnosis_20261108_v1`.

Small tracked evidence: [summary and hashes](diagnosis_results/summary.json), [schema-checked replies and strict-failure provenance](diagnosis_results/llm_replies.json), [frozen pilot contract](DIAGNOSIS_PILOT_20261108_CONTRACT.json).
