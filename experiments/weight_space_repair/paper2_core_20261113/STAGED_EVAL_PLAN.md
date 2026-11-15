# Panel-K staged evaluation plan (2026-11-14; stage 1 FROZEN, COMPLETE 2026-11-15 — see `PANEL_RESULTS.md`)

Status: **stage 1 frozen** as `PANEL_K_EVAL_CONTRACT_stage1.json` (built by `build_stage_contract.py`,
committed before resuming). Stages 2 and 3 are defined in the same builder but have not been run.
Correction: the earlier draft said "11 endpoints" for stage 1, but its own list has 12 (5 main + 3 B0 + 2 C + 2 D).
The frozen contract uses those 12. The user paused the full 26-endpoint evaluation and asked to
"continue later on a smaller set with the option of going larger". Stage 1 was frozen and committed before the
resume, and finished 2026-11-15 00:44 (+04) with 0 error rows. $0 (local GPU only).

## Where things stand

- Full contract `PANEL_K_EVAL_CONTRACT.json`: 26 endpoints × 300 starts (commit 7da2d8c; its message says 24 in error).
- Run `artifacts/research_v2/paper2_panel_K_eval_20261114_v1`, paused 2026-11-14 02:25 (+04):
  - 163 rows, all `A_original`, indices 0–162. These rows are reused.
  - Index 163 was in flight when the run was stopped. It is counted as missing and never rerun
    (`_operator/stop_receipt.json`).
  - **No edited, random, calibration or fine-tune endpoint has any panel outcome.**
- Measured pace: about 25 s per episode.

## Stages (nested; each stage extends the previous one, never replaces it)

| Stage | Endpoints | Starts | New episodes | Time | Paired 95% half-width* |
|---|---|---|---|---|---|
| 1 (minimum) | 12: A_original, A_rich, original_E, rich_E, rich_F, `<edit>_B0` ×3, C_original_r0, C_rich_r0, D_original_s0, D_rich_s0 | indices 0–99 | 1,100 | ≈7.6 h | ≈9 pp |
| 2 (optional) | the same 12 | indices 100–299 | ≈2,264 | ≈16 h | ≈5 pp |
| 3 (optional) | remaining B1–B2, C r1–r2, D s1–s2 (14 endpoints) | 0–299 | 4,200 | ≈29 h | replicate spread |

*Planning approximation at discordance q = 0.2, as in `PANEL_K.json`. This is not a power analysis.

Stage 1 needs no new A_original episodes, because indices 0–99 already exist. Index 163 is missing only for
stage 2 and later.

## Rules to freeze with the amendment

1. **Order.** Within a stage, endpoints run in the listed order. Each episode runs once, and the restart
   behaviour stays the same.
2. **When to extend.** The decision to run stage 2 or 3 is based on time and the deadline (RSS Stage 1 is due
   4 Dec 2026). It is not based on the results. The note recording the decision is committed before the stage
   starts, and the paper discloses which stages ran and why.
3. **Primary analysis.** The primary analysis is the largest completed stage, using the pre-fixed
   `analyze_panel.py`: Wilson intervals, paired repairs and regressions vs A, and the exact McNemar test.
   Stage-1 numbers are also reported if stage 2 runs. Stages are never pooled selectively.
4. **Which replica is evaluated first.** B0, C r0 and D s0 are the replicas chosen for stage 1. They were
   picked by index, not by outcome.
5. **Disclose the original plan.** Report the 26-endpoint plan, the pause and the reduction.

## Resume procedure (next session)

1. Write the stage-1 contract (`PANEL_K_EVAL_CONTRACT_stage1.json`): the same hashes, with an endpoint subset
   and an `indices` field. Add index filtering to `eval_panel.py`, with a test.
2. Commit and push the contract before running it.
3. Resume into the **same** output directory, so the existing A_original rows are reused:
   `eval_panel.py run PANEL_K_EVAL_CONTRACT_stage1.json artifacts/research_v2/paper2_panel_K_eval_20261114_v1`
4. When the stage finishes, run `analyze_panel.py`, write `PANEL_RESULTS.md`, and update the skeleton's
   claim table.

## Decision on stages 2 and 3 (recorded 2026-11-15, before any further launch)

**Not run.** The user chose to skip stages 2 and 3 and move to drafting the RSS Stage 1 paper ("yeah i would skip
and move to draft"), with the 4 Dec 2026 deadline as the constraint. Stage 1 is therefore the primary and only
panel analysis (rule 3). The paper discloses the 26-endpoint plan, the pause, the staged reduction, and that the
user's choice was made after stage-1 results were known. That last point is a deviation from rule 2's intent
(decide by time, not results) and is reported as such.

## Update 2026-11-15: stage 2 resumed

After the replication panel, the agent recommended running stage 2 as planned (local, $0) and the user agreed ("yea").
This reverses the earlier skip. Both decisions were made after stage-1 results (and, for this one, replication
results) were known; the paper discloses this. Stage 2 is run exactly as pre-specified: `PANEL_K_EVAL_CONTRACT_stage2.json`
(unchanged `build_stage_contract.py`, the 12 stage-1 endpoints on starts 100-299). The eight replication endpoints are
extended to the same starts by `PANEL_K_EVAL_CONTRACT_replication_stage2.json`. Both contracts were committed before
any episode of the new range was run. Same output directory: the 63 unedited-original episodes on starts 100-162 from
the paused run are reused, never rerun. The primary panel result becomes all 300 starts; stage-1 (0-99) numbers stay
reported. Stage 3 (remaining replicas on 300 starts) is not planned.
