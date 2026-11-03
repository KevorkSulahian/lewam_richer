# Tool Hang generality status

## 2026-11-03 — v2 source qualification complete; gate failed

V2 canonical preflight passed and all eight new TRAIN-only initializations, 16 frozen prefixes, and 32 paired source attempts completed on the local RTX 4090 in about 20 minutes. All 16 prefixes were unfinished. Reset and progress each completed 0/16 source attempts; joint successes covered 0/8 initializations versus the required four. Dependent fitting and scored evaluation did not run.

All 32 traces/videos passed independent hash, alignment, action-bound, terminal-outcome, gripper-open, and separation verification. None of the 16 takeover states had an assembled frame, so reset and progress followed identical behavior; all 16 paired traces are byte-identical. This is a failed shared source controller, not a measured preservation effect or a second-task learned-policy result. Read TOOL_HANG_GENERALITY_REPORT.md. Recommendation: return to the Square coverage mechanism rather than train on unqualified Tool Hang data.

## 2026-11-03 — preflight failed before collection

Preparation commit: `0f74bcc`. Local assets were fetched read-only and matched the expected dataset, split, phase-label, checkpoint, and config hashes. The lightweight suite passed 302 tests with 25 skips.

The native local-GPU preflight constructed Tool Hang successfully and confirmed exact packed-state restoration. It then stopped on `ValueError: Native RGB restoration differs`: the RGB render after `env.set_state(state)` was not byte-identical to the initial constructor render. No policy forward, simulator action, correction attempt, optimizer update, fit, or scored evaluation occurred. No qualification outcome exists.

The cause is not established. In particular, this check does not distinguish renderer canonicalization from a physical/rendering restoration defect. The frozen contract permits no retry, so collection remains stopped. A corrected canonicalization/preflight protocol requires a separately versioned authorization before execution; it must preserve this failure and may not weaken paired-source or terminal-success gates.
