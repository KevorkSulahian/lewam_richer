# Native WSP qualification results

Both checkpoint pipelines passed the exact native checks. Fault changes and engineering directions were measured separately; no LLM repair is established.

224 predictions; 4 short prefix rollouts; 32 fault episodes; 8267 simulator actions. Elapsed 1193.2s. No LLM calls, training or paid jobs.

Full checkpoints loaded inside the isolated CPU kernel. Attention-captured predictions reproduce all96 saved chunks per model exactly; sampled non-capture/no-op chunks and short native states/RGB/actions/noise also match exactly. Source hashes remain unchanged.

![Injected-change outcomes](wsp_qualification_results/faults.png)

| Source | Change | Source successes | Changed successes | Lost / gained |
|---|---|---:|---:|---:|
| original | bias_shift | 5/8 | 2/8 | 4 / 1 |
| original | head_suppression | 5/8 | 6/8 | 1 / 2 |
| rich | bias_shift | 6/8 | 2/8 | 4 / 0 |
| rich | head_suppression | 6/8 | 7/8 | 0 / 1 |

An injected change is descriptively qualified for the next audit only when lost source successes exceed gains. This is our pilot choice on eight exposed starts, not a significance gate or paper requirement. Keep unqualified changes without increasing their severity after seeing outcomes.

![Prediction response to engineering directions](wsp_qualification_results/directions.png)

The direction is a fixed normalized all-ones engineering probe, not an LLM hypothesis. Strength0 is exact identity. Random controls match patch Frobenius norm; coordinate support and maximum change remain separately recorded. These measurements do not assess beneficial control.

![Attention on identical observations](wsp_qualification_results/attention.png)

Each policy encodes the same RGB independently. Attention is reconstructed from executed Q/K and masks; its capture does not alter action predictions. Averaging over both source trajectories and flow calls is descriptive. Own-encoder differences do not isolate visual-representation changes from transformer changes, and attention patterns alone are not causal evidence.

Full artifacts: `/home/hero/lewam_richer/artifacts/research_v2/weight_space_repair_wsp_qualification_20261109_v1`. [Summary](wsp_qualification_results/summary.json).
Original and new FIT-rich identities remain separate; the lost historical D checkpoint and Paper1 results are unchanged.
