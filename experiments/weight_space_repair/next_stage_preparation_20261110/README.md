# Next-stage preparation completed

This milestone implements saved-data preparation following the trajectory audit.
No simulator/model/API execution occurred. Qualification is not yet executed.

- attempt_inventory.json indexes admitted top-level repair/calibration runs with
  hashes and terminal receipt pointers. Nested sessions remain in those receipts;
  this is not an exhaustive project-wide compute ledger. Missing terminal files
  are flagged for manual reconciliation, never automatically resubmitted.
- exposure_inventory.json consolidates saved Square physical-state hashes and
  exposure provenance, including the now-exposed8-start panel. Old frozen contracts
  and registries remain unchanged. No sealed labels were read.
- command_event_packs.json derives chronological gripper-command band transitions
  for all32 independent traces. Native terminal outcomes are scoped to generating
  policy. Contact/grasp/lift/release annotations remain explicitly unavailable.
- QUALIFICATION_PROTOCOL.md states the fixed questions, fault/healthy controls,
  selection boundaries, event definitions, unresolved design choices and stop rules.
  It is disabled until sizes, families, magnitudes and compute caps are frozen.

Reproduce with the existing native Python and build.py. It reads saved manifests
and NPZ arrays only. verification.json records counts and zero new inference.

Billing remains unreconciled: local upper-bound accounting is not an invoice.
Provider billing records are not supplied in the workspace, and the interrupted
request's final provider charge cannot be inferred from its local reservation.
Do not claim the budget ledger is a completed financial reconciliation.

Next: choose fault families/attempt limits and power/precision assumptions, then
freeze a concrete bounded local qualification contract. Fresh editor calls come
only after fault qualification; future API runs require explicit spend caps.
