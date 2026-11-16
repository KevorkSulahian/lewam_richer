# Panel-K stage 1 results (2026-11-15; local, $0)

Contract: `PANEL_K_EVAL_CONTRACT_stage1.json` (commit b3afe84), 12 endpoints × independent panel starts 0–99.
Run: `artifacts/research_v2/paper2_panel_K_eval_20261114_v1`, completion marker
`completion_paper2_panel_K_stage1.json` (status complete). 1,200 stage rows, **0 error rows**, no retries.
Analysis: the pre-fixed `analyze_panel.py`, unchanged, output [`panel_stage1_results.json`](panel_stage1_results.json).
A_original rows 0–99 come from the first (paused) run and are reused as frozen in the stage plan.

Stage 1 is the primary analysis until a larger stage completes (`STAGED_EVAL_PLAN.md` rule 3).
Stages 2 and 3 have not been run; no decision about them has been recorded.

## Success rates (n = 100 each, Wilson 95% CI) and paired comparison with A of the same source

| Endpoint | Arm | Success | Wilson 95% | Repairs vs A | Regressions vs A | Diff | Exact McNemar p |
|---|---|---|---|---|---|---|---|
| A_original | A (unedited) | 76/100 | 66.8–83.3 | — | — | — | — |
| original_E | E (LLM edit) | 76/100 | 66.8–83.3 | 4 | 4 | 0 pp | 1.00 |
| original_E_B0 | B (random, norm-matched) | 76/100 | 66.8–83.3 | 3 | 3 | 0 pp | 1.00 |
| C_original_r0 | C (bias calibration) | 71/100 | 61.5–79.0 | 1 | 6 | −5 pp | 0.125 |
| D_original_s0 | D (gradient adaptation) | 73/100 | 63.6–80.7 | 3 | 6 | −3 pp | 0.51 |
| A_rich | A (unedited) | 71/100 | 61.5–79.0 | — | — | — | — |
| rich_E | E (LLM edit) | 70/100 | 60.4–78.1 | 8 | 9 | −1 pp | 1.00 |
| rich_F | F (LLM edit + causal diagnostics) | 67/100 | 57.3–75.4 | 4 | 8 | −4 pp | 0.39 |
| rich_E_B0 | B | 71/100 | 61.5–79.0 | 4 | 4 | 0 pp | 1.00 |
| rich_F_B0 | B | 71/100 | 61.5–79.0 | 6 | 6 | 0 pp | 1.00 |
| C_rich_r0 | C | 73/100 | 63.6–80.7 | 9 | 7 | +2 pp | 0.80 |
| D_rich_s0 | D | 76/100 | 66.8–83.3 | 10 | 5 | +5 pp | 0.30 |

original_F self-reverted to unchanged weights (its endpoint equals A_original) and is not a separate stage-1 endpoint.

## What this shows

- **No submitted LLM edit improved independent success.** original_E: 0 pp; rich_E: −1 pp; rich_F: −4 pp.
  None differs from its unedited source (all p ≥ 0.39), and none is better than its own norm-matched random control.
- **The practice gains did not transfer.** On editor-chosen practice states rich_E went 1/6→3/6 and rich_F 2/6→3/6;
  on 100 independent starts they are −1 and −4 pp. original_E was 1/7→1/7 in practice and 0 pp here.
- **The edits change behaviour without net gain.** The edits flip 8–17 paired outcomes in both directions
  (rich_E: 8 repairs, 9 regressions). Their random controls flip 6–12. This is outcome churn, not repair.
- **No comparison arm differs from A either.** The best point estimate is D_rich_s0 (+5 pp, p = 0.30); one replica only.
- Stage 1 resolves a paired difference of roughly ±9 pp (planning approximation). It cannot exclude small effects
  of either sign. The F−E contrast (rich: −3 pp, one session per cell) is not a test of whether diagnostics help.

## Claim status after stage 1

| Claim | Status |
|---|---|
| Astra repairs natural failures | **Not supported**: 0/3 edits improve; point estimates 0, −1, −4 pp |
| Editor's practice gains predict independent gains | **Not supported** at n = 1 session/cell: the two practice gains (+2/6, +1/6) became −1 and −4 pp |
| Causal diagnostics help (F > E) | **Untested** (one session per cell; rich F−E = −3 pp, uninformative) |
| Edits are worse than random edits of equal norm | Not supported either; all within noise |

Honest wording for the paper: *in a four-session pilot evaluated on 100 independent starts, no LLM weight edit improved
closed-loop success over the unedited policy or over norm-matched random edits; practice-set gains did not replicate.*


> **Update 2026-11-15:** four more rich sessions were evaluated under a separate frozen contract. See
> `REPLICATION_RESULTS.md`; its claim table supersedes the one above.


> **Update 2026-11-16:** the primary result is now all 300 starts; see `PANEL_300_RESULTS.md`, whose claim table supersedes this one.
