# Recovery pilot — stopped at the failed expert gate

The user resumed the pilot with "continue" after the earlier explicit pause.
The bounded diagnosis and expert feasibility checks are complete. No recovery-data
collection, new model training or new learned-policy evaluation started. No more
ML work is queued; do not relaunch completed checks as unfinished work.

## Measured outcome

- Native-cache audit: 60/60 exact initial images and 60/60 terminal flags on thirty
  familiar starts, reused at two noise seeds. Failures: frame insertion 9, hanging
  6, tool grasp 1. No historical score was changed.
- All 64 expert attempts are retained on eight training demonstrations. Raw action
  control/disturbed: 1/8 and 0/8. Hand tracking: 3/8 and 2/8, with two eligible
  paired recoveries. Object v1: 0/8 and 1/8, with zero eligible pairs. Object v2
  after release repair: 2/8 and 4/8, but only one eligible paired recovery.
- The predeclared gate needs four distinct training demonstrations with successful
  matching controls, >=5mm actual disturbance, bounded finite actions, no success
  during intervention, and three consecutive live task-success flags. No version
  passed; no threshold was lowered or cross-version successes pooled.
- Latest canonical expert tests: eight passed without skips. Local suite: 96 passed,
  six optional dependency modules skipped (Torch/SciPy unavailable locally).
- Exact initial failure evidence, float-sensitive stored replay, contact-cache proof,
  release-order repair, rejected CLI argument and browser-harness repair remain
  preserved. None is a scored learned-model retry.

## Resume guidance

A new verified source of corrective actions is required before conditional fitting.
This may be a stronger recovery controller or expert/human corrections; no such
capability is assumed available. These negative generator checks do not establish
that learning from good recovery examples would fail. The original P source already
saw the demonstration pool, and these are disturbed demonstration continuations,
not actual learner-visited failures or an unseen-generalization result.

Read `RECOVERY_REPORT.md`, `RECOVERY_RUN.md` and the actual `comparison.json` before
proposing further work. The original frozen checkpoint and all earlier results are
unchanged. The sealed test and final four-arm study remain untouched.

## Durable evidence

Git: `evidence/modal/recovery-20261021-v1/`, including executed source snapshots.
Raw traces/videos: Modal Volume `lewam-rich-supervision-storage`,
`/results/rich_supervision/modal/recovery-20261021-v1/recovery/`.
Final report/viewer archive and shutdown are recorded in
`recovery/artifact_verification.json` and `recovery/shutdown.json` when verified.
The old `shutdown_pause.json` refers only to the earlier pause. RLM resources and
budget ledgers remain unchanged.
