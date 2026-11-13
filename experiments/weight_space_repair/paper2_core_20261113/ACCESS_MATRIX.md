# Access matrix for arms A–F (P0 review draft)

Status: review draft, 2026-11-13. Nothing here authorizes a run. Companion to
[`CORE_PROTOCOL.json`](CORE_PROTOCOL.json). E and F differ **only** in the rows
marked ★. P1 will deliver a machine-readable copy for every session
(`access_audit.json`), generated from the rendered bundle rather than hand-written.

Legend: ✓ available · — not available · (n) bounded quantity per session.

## Information

| Item | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| Source architecture/config, action semantics, normalization, chunk/replan timing | — | — | ✓ | ✓ | ✓ | ✓ |
| Full read access to every tensor (persistent CPU kernel) | — | — | ✓ (bias only used) | ✓ | ✓ | ✓ |
| Write access, action-stream support only (36 tensors, 1,778,119 entries) | — | generated | `action_out.1.bias` | ✓ (support-matched primary) | ✓ | ✓ |
| Ordinary TRAIN demonstration windows (Square `demo_v15.hdf5`) | — | — | ✓ | ✓ | — | — |
| Gradients / optimizer / loss fitting | — | — | — | ✓ | — | — |
| Historical discovery practice (16 exposed starts, both sources): outcomes, stage timelines, predicted & executed actions, RGB/history arrays, flow noise | — | — | — | — | ✓ | ✓ |
| Descriptive failure taxonomy from saved trajectories (grasp loss, unfinished near peg, no raised grasp) | — | — | — | — | ✓ | ✓ |
| Privileged simulator diagnostics in evidence (object/gripper geometry, stage flags) | — | — | — | — | ✓ disclosed | ✓ disclosed |
| D practice subset (4 cases/source by the frozen index rule) | — | — | — | — | ✓ | ✓ |
| Live practice snapshots (16 snapshot-policy units) | — | — | — | — | ✓ | ✓ |
| Live paired practice rollouts (16 episode-policy units, 4 reserved for final validation) | — | — | — | — | ✓ | ✓ |
| Complete per-case outcome feedback (`complete_outcomes_v1`, never truncated) | — | — | — | — | ✓ | ✓ |
| ★ Activation-ablation table: all 4×3 action-stream modules zeroed at fixed inputs (12 exposed cases × 3 frames) | — | — | — | — | — | ✓ |
| ★ Event-local gripper/coordinate causal screen (16 episodes; null: 0 repairs / 0 regressions) | — | — | — | — | — | ✓ |
| ★ Transport XY attenuation screen with Z control (120 episodes; not supported) | — | — | — | — | — | ✓ |
| ★ Placement oracle/observability screen (128 episodes; one original lead, rich regression) | — | — | — | — | — | ✓ |
| ★ Fixed-edit action-effect audit (consistent first-x effect, mixed task outcome) | — | — | — | — | — | ✓ |
| ★ Matched random/negative controls attached to each table above | — | — | — | — | — | ✓ |
| H helper assessment episodes | — | — | — | — | — | — |
| C, V, T outcomes; old final-test material | — | — | — | — | — | — |
| Astra outputs from earlier sessions (diagnosis answers, prior edits) | — | — | — | — | — | — |

F's tables are **pre-existing, independently produced** diagnostics. They are
provided in full, including the null and negative ones; F is not cancelled or
re-scoped because they are uninformative. F's tables were computed on exposed
historical cases that E also sees as practice. Their extra bytes count toward
F's prompt, so F's per-call token bound is larger; the session dollar cap and
call cap are identical.

## Resources

| Resource | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| API calls (pilot) | 0 | 0 | 0 | 0 | ≤12 | ≤12 |
| Dollar cap (pilot, conservative) | 0 | 0 | 0 | 0 | $10 | $10 |
| Output tokens per call | — | — | — | — | 16,000 | 16,000 |
| Native practice episode-policy units | 0 | 0 | 0 | 0 (no rollout selection) | 16 | 16 |
| GPU optimizer steps | 0 | 0 | 0 | 3 × 500 per LR candidate | 0 | 0 |
| Kernel cells / seconds / memory | — | — | — | — | 10 / 300 s / 8 GiB | same |

Resources are **not** equalized across families; they are reported. D sees
demonstrations and gradients that E/F do not; E/F see live native feedback that
D does not.

## What nobody may do

- Read V or T outcomes to revise or select a candidate.
- Use H, C, V or T starts as practice or training.
- Run the network outside the forward service, train inside the kernel, or use
  the internet (E/F); see the kernel AST and sandbox restrictions in `wsp_kernel.py`.
- Change the support, limits, prompts or budgets after the first pilot call
  without a new versioned contract.
