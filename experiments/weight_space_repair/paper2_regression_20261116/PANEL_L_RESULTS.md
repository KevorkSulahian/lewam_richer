# Regression repair, panel L results (2026-11-17)

Contract `PANEL_L_CONTRACT.json` (committed b539294 before any panel-L episode). 500 fresh starts, 4 endpoints,
1,999 rows, 0 errors, local, $0. One A_original episode was interrupted by the user-requested pause for a laptop
restart (2026-11-16 22:30) and is never rerun; A_original comparisons use 499 starts. Analysis: unchanged
`analyze_panel.py` -> `panel_L_results.json`; paired tests below (exact two-sided McNemar).

| Endpoint | Success | vs A_rich fixed / broke | Diff | p |
|---|---|---|---|---|
| A_rich | 359/500 (71.8%) | | | |
| A_original | 382/499 (76.6%) | 62 / 39 | +4.6 pp | 0.028 |
| CF1 (closed-form head distillation) | 344/500 (68.8%) | 50 / 65 | −3.0 pp | 0.19 |
| CF1_B0 (norm-matched random) | 0/500 (0%) | 0 / 359 | −71.8 pp | 2e-108 |

## Pre-registered tests
- **H1 (CF1 vs A_rich): not supported.** −3.0 pp (50 fixed, 65 broken), p = 0.19, Holm 0.19.
  Fraction of the gap recovered: (68.8 − 71.8) / (76.6 − 71.8) = −0.63 (the edit moved away from the original).
  Consistent with the dev check (−11 pp on 64 starts).
- **H2 (CF1 vs CF1_B0): formally supported but uninformative.** +68.8 pp, Holm p ~ 1e-103. CF1 changes the head by more
  than the head's own norm (weight delta 2.13 vs weight norm 1.76; bias delta 0.72 vs bias norm 0.12). A random edit
  of that size scrambles the actions (mean gripper command −0.63 vs −0.04; every episode times out). It shows CF1 is
  highly structured, not that it helps.
- **H0-check (A_original vs A_rich): regression replicates on fresh starts.** +4.6 pp, 62 vs 39, p = 0.028
  (panel K: +5.4 pp, p = 0.044). Rich training measurably lowered closed-loop success.

## Interpretation
Closed-form distillation of the original's action velocity, on states the rich policy visits, matched the original's
action chunks offline (held-out chunk error 0.38 of baseline) but did not recover the regression in closed loop. The
known-good reference is real (H0-check), so the failure is in the transfer from offline action matching to closed-loop
success, not in the absence of a target.
