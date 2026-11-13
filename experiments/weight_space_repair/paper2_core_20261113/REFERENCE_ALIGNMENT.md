# Reference alignment: Weight-Space Programming Experiments 4 and 8 → LeWAM E/F

Status: P0 review draft, 2026-11-13. **This is an adaptation, not a replication.**
Do not describe it as "exactly the same protocol".

## Pinned references

| Reference | URL | SHA-256 (local copy verified 2026-11-13) |
|---|---|---|
| Experiment 8 initial prompt (`p50c` turn 1) | https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/turns/t001/prompt.txt | `b676831fd616c469722e7e34accec542c12a5558eb7ff62e5d4a1722d6031aac` |
| Experiment 4 one-shot repair prompt | https://github.com/RikiyaT/lm_understand-logs/blob/main/exp4_fix_car/runs/oneshot_repair/reply/prompt.txt | `2ed66051f4fa554d43d0163eb48e4256dc80aef78d875a218826beefeb7d0559` |
| Experiment 8 README | https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md | `473e386ade21ff52240103003b6b125e4362d9fa11010916c1b770ddb0edcbbd` |

Local copies: `artifacts/research_v2/weight_space_repair_large_model_review_20261108_v1/`.
Reference logs and prompts are CC BY 4.0 (Takehi, Teoh, Zhang, Khattab).

## What is retained from the references

- **Objective (Exp. 4 and 8):** diagnose why the trained network fails, keep what
  works, and change weights directly so the task succeeds more often without
  giving up existing successes.
- **Numerical workspace (Exp. 8):** a persistent CPU kernel with full tensor read
  access and explicit saved edits; practice inference only through a separately
  counted forward service; original/edited/both paired comparisons on the same
  inputs and noise.
- **Prohibitions (Exp. 8):** no gradient descent, backward passes, optimizers or
  iterative loss fitting; no running the network inside the kernel; no internet.
- **Model setting:** `gpt-6-astra` at max reasoning effort with a neutral
  instruction and no built-in tools (Exp. 8; Exp. 4 used high effort and no tools).

## What differs, and must be disclosed

| Aspect | Reference | LeWAM core study |
|---|---|---|
| Domain | Exp. 8: mathematical reasoning in an LLM; Exp. 4: 2-D car PPO policy | Visual robot manipulation (robomimic Square), flow-matching action head |
| Transport | Exp. 8 operator harness | Direct OpenAI Responses API, `store=false`, full history resent, no subscription |
| Edit scope | Whole network | Action stream + action head only (36 tensors, 11.2% of floating entries); encoder/state stream frozen; ≤65,536 coordinates, \|Δ\|≤5, cumulative L2≤53 |
| Feedback budget | Exp. 8: 50 forward passes (≤512 generations each), session continues until all are used | ≤12 API calls, 16 snapshot-policy units, 16 native episode-policy units (4 reserved), ending at submission or budget |
| Measurement | Exp. 8: accuracy on held-out problems; Exp. 4: 1,024 episodes | Paired native rollout success on independent starts with fixed flow seeds |
| Visuals/activations | Text and token activations | RGB as numerical arrays only (no image attachment); action-stream activations and reconstructed attention arrays |
| Kernel | ~96 GB, broad scientific stack | 8 GiB CPU, torch/numpy/math only, stricter AST (no `globals`/`vars`/dunder/file access); refusals count against cells |
| Precision | BF16 Qwen | FP32 LeWAM, native precision preserved |
| Exp. 4 one-shot, tool-free format | Single response, no feedback | **Not used.** The core study follows Exp. 8's iterative format |
| Added condition | — | F: pre-existing causal diagnostic tables (including null results); E/F is our information ablation, not a reference arm |

## Consequences for claims

- Results speak to "Exp. 8-style WSP adapted to a visual flow policy with much
  smaller feedback budgets and a restricted edit support", not to WSP as
  published.
- A null result may come from budget, support restriction or interface
  differences as well as from the method; the negative-result taxonomy in the
  plan (§P5) must separate these.
- The 2611.09376 robot-weight-editing preprint already reports motor-policy
  investigations that mostly declined or failed; novelty is the controlled
  natural-failure comparison (A–F, E vs F), not "first robotic WSP".
