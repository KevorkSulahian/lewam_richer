# Recovery pilot — resumed

The user explicitly resumed with "continue" after the recorded pause.
The failure audit now passes all sixty starting-image and terminal-success
checks. Nine of sixteen failed recordings never insert the frame; six fail to
hang the tool and one never grasps it. Frame insertion is the fixed recovery target.
The same thirty familiar starts are reused at two flow seeds. No new policy
training/evaluation has started; expert feasibility is the next gated stage.

## Saved work

- Scope and gates: `RECOVERY_RUN.md`.
- Executable failure-audit code and three passing local contract tests committed
  and pushed as `9941102f52f56d933a1a70fd8fcb89f521c63eee`.
- Modal app `ap-d46hSMeaAt3ltxzs2TXLcT`, call
  `fc-01M5DRWSK5S051MBV5YDF4JPV0`; its audit finished with a failed guard.
  The three canonical tests passed. The audit reconstructed the first thirty
  existing frozen recordings, then stopped at the combined initial-image /
  terminal-success agreement assertion. Which part failed is not yet isolated.
- Original command, log, source snapshot and failure receipt are preserved in
  `evidence/modal/recovery-20261021-v1/`. The simulator child took 20.02 seconds.
  These were offline reconstructions, not new scored policy rollouts.
- Persistent files: Modal Volume `lewam-rich-supervision-storage`,
  `/results/rich_supervision/modal/recovery-20261021-v1/recovery/`.
- Study-only shutdown check: `evidence/modal/recovery-20261021-v1/shutdown_pause.json`.

## Current result and next stage

The first full stored-action replay reproduced all 469 states exactly. A normal
forward refresh changed terminal success without changing packed coordinates.
The second stored stream diverged by 1.11e-16 at step zero and is retained as a
failed diagnostic, not a new score. A separate proof recovered the original native
Euler contact cache with maximum geometry error 4.44e-16, identical contact pairs,
exactly unchanged packed state and both original terminal flags. `audit_v3` then
reconstructed every active state and passed **60/60 exact initial images and
60/60 terminal-success flags**. No threshold or historical evaluator was changed.
See `recovery/cache_proof/summary.json` and `recovery/audit_v3/summary.json`.

Expert feasibility now uses eight fixed training demonstrations, four cases each:
raw control, disturbed raw, tracking control, disturbed tracking. It requires at
least four distinct corrected demonstrations with successful matched controls,
at least 5mm executed disturbance and three consecutive native successes. Its
math/coordinate-frame tests must pass on the canonical runtime before execution.
The expert is privileged and training-only. These are local disturbances of
training demonstrations, not actual learner failures. No fitting or recovery-set
collection may start before this gate passes. Preserve all attempts and controls.

Latest execution metadata and study-only shutdown receipts live under this run's
evidence directory. The old pause shutdown receipt refers only to the earlier
stopped app, not subsequently resumed work. RLM resources remain unchanged.
