# Paper 2 engineering status — 2026-11-08

Verified engineering progress; **no closed-loop repair result**.

| Check | Measured outcome |
|---|---|
| Native Square GPU/rendering | NVIDIA GeForce RTX 4090 Laptop GPU; EGL RGB and restoration exercised |
| Instrumented versus native policy | Exact commands over three replans |
| Source versus copied checkpoint | Exact states, actions, RGB, histories, noise and chunks |
| Smoke workload | 8 actions; 11.20 seconds including setup |
| A/B/C/D evaluator | 16 engineering actions; shared starts/noise and bounded edits verified |
| Failure evidence bundle | Exposed case 21; paired stages/actions, compact weights, activation/ablation evidence |
| Live LLM calls / paid spend | 0 / $0 |

The A/B/C/D preflight used synthetic source-action chunks shifted by +0.02, four-coordinate
budgets and four-action prefixes. These are implementation checks, not expert corrections,
task-success measurements, mechanism discovery or a fair research method comparison.
E/F checkpoints can use the same evaluator but no aligned live proposal was generated.
The first control preflight hit a dtype-rounding bound; its files remain in `controls/`.
The first comparison stopped on a boolean attention-mask subtraction before any rollout;
its failure receipt remains in `comparison/`. Corrected engineering runs use new paths.

The evidence bundle uses previously exposed Paper 1 trajectories and lossy historical video;
the same-start successful counterpart is an ordinary-continuation policy, not an expert.
Native stage labels are descriptive. No failure-specific causal mechanism is established.
New captures save lossless RGB and actual flow noise for future diagnostics. The simulator
warned that dataset metadata says robosuite 1.5.0 while the pinned runtime is 1.5.1;
the tested reset/prefix equality passed, but this is not full-horizon qualification.

Still required: fresh discovery/development data, task-relevant target provenance for D,
an aligned live LLM preflight, research budget matching and protocol locking, six-arm
closed-loop comparisons, independent confirmation and replication, focused literature
review and venue compliance. All proposed numeric gates remain our choices, unfrozen.
No corpus, development sweep, confirmation or paid work was launched.

External artifacts:

- Smoke: `/home/hero/lewam_richer/artifacts/research_v2/weight_space_repair_native_smoke_20261108_v1`
- Evidence and both reviewable prompts: `/home/hero/lewam_richer/artifacts/research_v2/weight_space_repair_evidence_20261108_v1`
- Control/evaluator preflight: `/home/hero/lewam_richer/artifacts/research_v2/weight_space_repair_control_preflight_20261108_v1/comparison_v2`

Reproduction and contract fields: [PIPELINE.md](PIPELINE.md). Historical LLM pilot:
[LLM_PILOT.md](LLM_PILOT.md); it remains exploratory and does not match the reference.

Validation: **35 tests passed**, including failure retention, strict edit budgets,
confirmation exclusion, clustered counts and evidence hash checks. One warning
concerns the optional ALE backend; it does not affect Square. Implementation hashes
in the receipt were captured at closeout, not frozen before these engineering runs.
