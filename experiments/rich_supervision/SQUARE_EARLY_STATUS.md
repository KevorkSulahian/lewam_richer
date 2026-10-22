# Square early-endpoint validation

Status: RUNNING in detached Modal app `ap-mjTNgQ6BPkdji6eqMwLvrv`.

The checkpoint/source audit passed: both retained pass30 models strictly reload and reproduce all4,390 original native validation decision points (vanilla action loss0.752653, location0.742844). The first native validation evaluation has actual completed-episode receipts.

Fixed scope:120 new validation-only pass30 rollouts on the same30 starts/two flow seeds, versus120 reused pass120 references. No new training or TEST rerun. No success improvement is claimed before all outcomes are verified. [Fixed protocol](SQUARE_EARLY_RUN.md).

`scripts/rich/finish_square_early.py` is the bounded local completion worker. Inspect external `artifacts/square_early/automation_status.json` / `automation_started.json` for state/PID. It submits no ML; verifies numeric/video/source/noise matches, builds charts and the matched viewer on4189, browser-checks, archives/readbacks, stops only the new app and commits/pushes. It stops on errors or concurrent guarded edits. User stop requests supersede background work; do not duplicate any single-use stage.
