# Frozen-policy discovery results — 2026-11-08

**Completed: 10 successes and 6 failures on 16 new Square starts.** This is a
small discovery sample, not confirmation, policy improvement or a repair result.
Observed completion: 62.5%; 95% Wilson interval 38.6–81.5%.

![Outcome counts and native stage trajectories](discovery_results/overview.png)

| Observed outcome | Episodes |
|---|---:|
| Lost hold and returned low, away from peg | 3 |
| No sustained grasp or 4 cm raise | 1 |
| Raised and approached peg; unfinished | 2 |
| Completed | 10 |

[Open all 16 recordings and filters locally](http://127.0.0.1:4195/).
The viewer includes a four-frame contact sheet for every case and downloadable
figures. Videos are compressed display derivatives; the original RGB is lossless.

All starts were locked before policy inference. Source/config/dataset and 27
implementation files were hash-pinned before execution; immutable copies are
retained. All 16 native success labels reproduced from saved states; first/middle/
last sampled predictions replayed exactly using their actual saved flow noise.
Source weights and buffers remained exact. Collection executed 4,091 actions in
477.66 seconds; no retries, optimizer updates, edits, live LLM calls or paid jobs.

The six failures comprise three losses of hold followed by a return low, two
raised/peg-approach timeouts and one case without sustained grasp or a 4 cm raise.
These are inherited descriptive stage rules, not identified causal mechanisms.
The 16-start size/seeds/caps were choices locked for this run. No 40/40 quota,
automatic extension, multiplicity gate or repair promotion threshold was applied.

The source checkpoint was pretrained on Square demonstrations. New factory starts
belong only to discovery, and cannot later be reused as untouched confirmation.
Dataset metadata says robosuite 1.5.0 while the pinned runtime is 1.5.1; exact
reset checks passed. Sampling uncertainty here does not imply cross-task robustness.
No comparisons with historical Paper 1 percentages are made.

Next: controlled activation interventions on exact captured observations, with
norm-matched random and architecture-specific negative controls. These counts
alone justify no weight edit, mechanism claim or repair promotion.

## Evidence and reproduction

- Contract and commands: [DISCOVERY_RUN.md](DISCOVERY_RUN.md).
- Counts, per-video hashes: [summary](discovery_results/summary.json).
- Validation/provenance: [receipt](DISCOVERY_RESULTS.receipt.json).
- Raw evidence: `artifacts/research_v2/weight_space_repair_discovery_20261108_v1/`
  outside Git (about 226 MB including the viewer).
- Rebuild visualization from saved data using
  `python -m weight_space_repair.discovery_viewer --run RUN --output NEW_DIRECTORY`
  with the documented native interpreter/PYTHONPATH. Do not rerun collection.

Validation: **38 tests passed**. All 16 video frame counts and browser evidence
bindings were checked; filters, playback, seeking, desktop/mobile and dark mode
passed. Original Paper 1 files and outcomes are unchanged. No experiment remains
active; the local read-only viewer server stays available on port 4195.
