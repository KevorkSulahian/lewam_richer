# Paper 2 replication: two more rich E and two more rich F sessions (2026-11-15)

Scope and spend: `REPLICATION_AUTHORIZATION.json`. The recipe is byte-identical to the pilot (same SETUP.json, prompts,
catalogs, budgets and limits, and the same final-turn flaw: the editor cannot revert on its last turn). Run
`artifacts/research_v2/paper2_replication_20261115_v1`: 4/4 sessions `valid_edited`, 12 calls each, 0 retries,
0 warnings, **$17.47** (conservative upper bound, not an invoice). Cumulative direct-API spend **$38.02 of $50**.

The panel contract (`PANEL_K_EVAL_CONTRACT_replication.json`: 4 edits + 4 norm-matched B0 controls, seeds
20261115000–3, starts 0–99, A_rich rows reused) was committed (5e4376f) before any panel outcome. Evaluation: 800 new
episodes, 0 error rows, local, $0. Analysis: the pre-fixed `analyze_panel.py` → `panel_replication_results.json`.
Practice read-back: `report_replication.py` → `replication_sessions.json` (it reproduces the pilot's 1/6→3/6 and 2/6→3/6).

## Per session (100 independent starts; A_rich = 71/100)

| Session | Practice (editor-chosen states) | Edit | Panel | vs A: fixed / broke, McNemar p | B0 control |
|---|---|---|---|---|---|
| rich_E (pilot) | 1/6 → 3/6, 0 regressions | 9,216 entries | 70 | 8 / 9, 1 | 71 |
| rich_E_r2 | 2/7 → 4/7, 0 regressions | 6,144 entries | 72 | 8 / 7, 1 | 74 |
| rich_E_r3 | 2/6 → 3/6, 0 regressions | 192 entries | 73 | 12 / 10, 0.83 | 65 |
| rich_F (pilot) | 2/6 → 3/6, 0 regressions | 384 entries | 67 | 4 / 8, 0.39 | 71 |
| rich_F_r2 | 2/6 → 3/6, 0 regressions | 9,216 entries | 69 | 6 / 8, 0.79 | 68 |
| rich_F_r3 | 2/6 → 3/6, 0 regressions | 3,072 entries | 67 | 6 / 10, 0.45 | 68 |

## Pooled over three sessions per cell (descriptive: the same 100 starts are reused, so rows are not independent)

- E: 215/300 (71.7%), fixed 28 / broke 26. Differences vs A: −1, +1, +2 pp.
- F: 203/300 (67.7%), fixed 16 / broke 26. Differences vs A: −4, −2, −4 pp.
- All six edits: mean 69.7; their six B0 controls: mean 69.5.
- F was below E in all three replicate pairs (−3, −3, −6 pp); a sign pattern of 3/3 has two-sided p = 0.25.

## What this changes

- **All six rich sessions reported a practice gain with zero practice regressions; none improved on 100 independent
  starts** (all p ≥ 0.39). The pilot's "practice gains did not replicate" now holds at n = 3 sessions per cell.
- **E edits are indistinguishable from the unedited policy and from random edits of equal size.**
- **F (causal diagnostics) did not help.** It was descriptively lower than E in 3/3 pairs; this is not significant and
  is not a claim that diagnostics hurt.
- Original-source cells stay at n = 1 (budget).

## Claim status after replication

| Claim | Status |
|---|---|
| Astra repairs natural failures | **Not supported**: 0/7 edits improve (original_E + 3 rich_E + 3 rich_F) |
| Editor's practice gains predict independent gains | **Not supported** at n = 3 sessions/cell: 6/6 practice gains, 0/6 panel gains |
| Causal diagnostics help (F > E) | **Not supported** (n = 3/cell): F − E = −3, −3, −6 pp; descriptive, untested for harm |
| Edits are worse than random edits of equal norm | Not supported; edits 69.7 vs B0 69.5 mean |


> **Update 2026-11-16:** the primary result is now all 300 starts; see `PANEL_300_RESULTS.md`, whose claim table supersedes this one.
