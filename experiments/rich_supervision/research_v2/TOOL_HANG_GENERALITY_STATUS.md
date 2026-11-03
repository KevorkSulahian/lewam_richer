# Tool Hang generality status

## 2026-11-03 — preflight failed before collection

Preparation commit: `0f74bcc`. Local assets were fetched read-only and matched the expected dataset, split, phase-label, checkpoint, and config hashes. The lightweight suite passed 302 tests with 25 skips.

The native local-GPU preflight constructed Tool Hang successfully and confirmed exact packed-state restoration. It then stopped on `ValueError: Native RGB restoration differs`: the RGB render after `env.set_state(state)` was not byte-identical to the initial constructor render. No policy forward, simulator action, correction attempt, optimizer update, fit, or scored evaluation occurred. No qualification outcome exists.

The cause is not established. In particular, this check does not distinguish renderer canonicalization from a physical/rendering restoration defect. The frozen contract permits no retry, so collection remains stopped. A corrected canonicalization/preflight protocol requires a separately versioned authorization before execution; it must preserve this failure and may not weaken paired-source or terminal-success gates.
