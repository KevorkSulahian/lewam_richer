# D practice baselines (P2 prerequisite), 2026-11-13

Authorized by the user ("yes run both local robot runs at no cost"). Local native run,
$0, no API, no retries: one frozen-source rollout per D start (seeds 813113192–223) and
source, 64 episodes in 1,864 s. Runner: `run_d_baselines.py`. Artifacts:
`artifacts/research_v2/paper2_d_baselines_20261113_v1/` (receipt `D_BASELINES_completion.json`).

| Source | Successes |
|---|---:|
| Original (`9a4b1e29…`) | 23/32 |
| Rich (`8c489405…`) | 20/32 |

The frozen subset rule (two lowest-index failures, two lowest-index successes) selected:
original failures D008 and D009, successes D000 and D001; rich failures D001 and D005,
successes D000 and D002. These are E/F practice starts only. They are one episode per
start, not a success-rate estimate for either source.

Native smoke of the full pilot path, with scripted replies and no API: one kernel edit,
one paired rollout on D000, complete feedback delivered, and a `valid_edited` submission
bound to the candidate hash (`artifacts/research_v2/paper2_pilot_smoke_20261113_v2/`). The
first smoke attempt (`…_v1`) stopped before any work because the smoke ledger cap
differed from the contract. It is retained.
