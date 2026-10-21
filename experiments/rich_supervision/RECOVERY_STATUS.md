# Recovery pilot — resumed

The user explicitly resumed with "continue" after the recorded pause.
No new training or recovery expert rollout has started. The completed
coverage-duration experiment is unchanged. Offline attempt `audit_v2` adds
per-record image-error and terminal-success diagnostics while retaining the
original exact verification gate and all original failed receipts.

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

## Resume point

Inspect `recovery/failure_audit_command.json` and the saved source. The assertion
currently occurs before per-record diagnostic details are written. Preserve that
failure, add individual image-error and terminal-flag diagnostics before the guard,
then investigate the mismatch without rerunning any historical policy evaluation
or silently lowering the gate. A new output directory / attempt marker must retain
the original failed offline audit. No repair has been implemented yet.

After a valid audit, implement and validate a training-only recovery expert under
the declared bound. Actual successful executed corrections in at least four
training demonstrations are required before data collection or fitting. The
expert implementation and conditional training/evaluation are still pending.
RLM resources have not been changed.
