# Frozen-policy discovery — 2026-11-08

Authorized by the user's “do it and visualize the results” following the proposed
new-start discovery collection. This is discovery only, not confirmation or repair.

The locked `DISCOVERY_20261108_CONTRACT.json` specifies 16 fixed factory starts,
one distinct flow seed per start, at most 400 actions per episode, 20 minutes total,
90 seconds per episode, no retries/replacements and $0 paid spend. There is no
success/failure quota, automatic extension, fitting, live LLM call or mechanism
promotion gate. These bounds are our choices for this run, not values prescribed
by the reference. Native stage rules are inherited descriptive labels.

Source/config/dataset/exclusion and implementation hashes are in the contract;
all starts are locked before inference. The source is the original frozen LeWAM.
Its prior exposure to Square demonstrations remains disclosed. New starts are
designated discovery and cannot later be called untouched confirmation.

Artifacts: `artifacts/research_v2/weight_space_repair_discovery_20261108_v1/`
outside Git, with exact RGB, action chunks, flow noise, histories, executed actions,
states, native stage trajectories, per-case receipts and immutable source copies.
The first/middle/last saved predictions are replayed with actual saved noise;
native successes are independently recomputed from saved post-action states.
Failed or partial cases stop the run and remain visible; no automatic retry.

From `lewam/`:

```bash
MUJOCO_GL=egl PYTHONPATH=.:experiments/weight_space_repair \
  ../artifacts/research_v2/native_runtime/bin/python \
  -m weight_space_repair.discovery --execute-local \
  --contract experiments/weight_space_repair/DISCOVERY_20261108_CONTRACT.json
```

Do not repeat this command after the output exists. The visual report will retain
all cases, counts and denominators, stage timelines and videos. A single frozen
policy run cannot establish repair, improvement or a causal failure mechanism.
