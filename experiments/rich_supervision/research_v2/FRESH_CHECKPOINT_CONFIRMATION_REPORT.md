# Fresh paired checkpoint confirmation

**Complete. No statistically supported improvement under the predeclared criterion.** This is a new matched comparison, not a comparison with the historical82% or93.75%.

![Measured task-success comparison](fresh_checkpoint_confirmation_results/overview.png)

| Fixed checkpoint | Successes /200 | Rate |
|---|---:|---:|
| Original frozen LeWAM | 148 | 74.0% |
| Pooled ordinary continuation | 142 | 71.0% |

Paired difference: **-3.0 percentage points**;95% paired bootstrap interval [-10.0,+4.0]pp. Gains 21, losses 27; two-sided exact McNemar p=0.470879.100,000 bootstrap replicates;seed20261103. The fixed criterion requires positive difference, positive interval lower bound and p<.05.

## Scope and integrity

The pooled checkpoint was fixed before all fresh outcomes; the two ordinary controls had tied45/48 on reused development.200 independent native-factory initializations were exported/restored and locked before inference. One fixed independent flow seed per initialization was shared between arms; execution order alternated.400 maximum native actions per rollout,5-frame history stride,2executed actions per inference chunk, original normalization/crop/clipping. Both models preserve the same source encoder. No training, paid jobs, scored retries, outcome-driven exclusions or sequential sample expansion. All400 traces/videos and initial states are saved outside Git at artifacts/research_v2/fresh_checkpoint_confirmation_v1. Saved trace/video hashes and outcome accounting passed verification.

These are new native-factory draws, not the curated demonstration distribution used for45/48, and settings are the prospectively matched current protocol rather than an attempt to compare with historical82%. Only one candidate training seed is tested. The comparison does not establish a general training-method improvement, rich-supervision benefit, cross-task transfer or hardware performance.200pairs target roughly80%power for a10pp difference with25%discordance; small gains may remain unresolved.

[Contract](FRESH_CHECKPOINT_CONFIRMATION_CONTRACT.json) · [Summary](fresh_checkpoint_confirmation_results/summary.json) · [All paired outcomes](fresh_checkpoint_confirmation_results/outcomes.json).
