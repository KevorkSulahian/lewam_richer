# Weight-space repair engineering preflight

**Status: passed for checkpoint loading and synthetic direct-policy inference only.**
This is not a failure-localization result, a task evaluation, or evidence that a
weight edit improves robot behavior.

## Frozen input and execution

- Checkpoint: the preserved Square source checkpoint used by the 2026-10-27
  local native preflight, loaded read-only from
  `artifacts/research_v2/preflight_inputs/lewam_best.pt`.
- Checkpoint SHA-256:
  `9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`.
- Configuration SHA-256:
  `44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b`.
- LeWAM parameter count: 15,890,215.
- Runtime: preserved local Python 3.11 / PyTorch native environment.
- Inputs: synthetic latent histories and explicit action-flow noise, seed
  `20261104`; no dataset observations were loaded.
- No simulator actions, optimizer updates, scored rollouts, or LLM calls.
  Edited checkpoint and manifest were written only inside a temporary directory.

Reproduce from the workspace root:

```bash
PYTHONPATH=lewam:lewam/experiments/weight_space_repair \
  artifacts/research_v2/native_runtime/bin/python \
  -m weight_space_repair.preflight \
  --checkpoint artifacts/research_v2/preflight_inputs/lewam_best.pt \
  --config artifacts/research_v2/preflight_inputs/lewam_config.json
```

## Results

| Check | Result |
|---|---:|
| Strict model construction and checkpoint load | Passed |
| Independent identical-copy action output with shared noise | Exact; max absolute difference 0 |
| `state_out.1.bias` edit and direct `predict_actions` output | Exact; max absolute difference 0 |
| One-coordinate `action_out.1.bias` edit (`+0.005`) | Changed output; max absolute difference 0.0042188, RMSE 0.0014222 |
| Changed coordinates | 1 |
| Source checkpoint preserved | Yes; hash unchanged |

This agrees with the inspected LeWAM path: `predict_actions` uses the action
output of `forward_mot`; its state-output prediction is computed but not fed
back into direct action generation. The negative control is specific to direct
policy inference and does not generalize to latent-dynamics planning.

## Interpretation and limits

The edit demonstrates that the strict loader, proposal validator, copy-only
writer, manifest and fixed-noise comparison are connected end to end. Synthetic
latents do not represent images or task states. The bias edit was not selected
from failures or targets, and its prediction effect is not a closed-loop causal
effect. No actual checkpoint was altered. The 200-start panel and all Paper 1
results remain unchanged.

Next, develop a separate Square-only development protocol using eligible
training data and development initializations; capture action-stream
intermediates and compare randomized, output-bias and structured sparse edits
under matched edit/evaluation budgets. Keep final confirmation starts sealed
until the method, budgets, outcome definitions and statistical analysis are
locked. Any nontrivial simulation or LLM expenditure requires a separate
concrete scope and explicit authorization.
