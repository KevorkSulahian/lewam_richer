# Paper 2 panel on all 300 starts (primary result; 2026-11-16)

Contracts (all committed before their episodes): stage 1 and stage 2 (the 12 pre-planned endpoints; stage 2 = starts
100-299, unchanged `build_stage_contract.py`), replication and replication stage 2 (4 more rich edits + 4 B0 controls).
20 endpoints x 300 starts, 5,999 rows, 0 error rows, local, $0 (stage 2 + replication stage 2: 3,936 new episodes,
~23 s each, Nov 15 12:50 to Nov 16 14:10). One gap: A_original start 163 was interrupted by the Nov 14 pause and is
never rerun (rule), so original-source comparisons use 299 shared starts.

Analysis: unchanged `analyze_panel.py` via `analyze_panel_300.py` (union contract `PANEL_K_ANALYSIS_all300.json`)
-> `panel_all300_results.json`; starts 100-299 alone -> `panel_stage2_results.json`,
`panel_replication_stage2_results.json`. Secondary paired tests -> `compare_edits_300.py`, `compare_edits_300.json`.
Post-hoc practice null on 300 starts -> `practice_null_all300_results.json`.

## Every endpoint (n = 300; vs A on shared starts, exact McNemar)

| Endpoint | Success % | Fixed / broke vs A | Diff (pp) | p |
|---|---|---|---|---|
| A_original | 74.6 (n=299) | | | |
| original_E | 72.7 | 14 / 19 | −1.7 | 0.49 |
| original_E_B0 | 74.3 | 9 / 9 | 0.0 | 1 |
| C_original_r0 | 74.0 | 12 / 13 | −0.3 | 1 |
| D_original_s0 | 74.7 | 16 / 15 | +0.3 | 1 |
| A_rich | 69.0 | | | |
| rich_E (#1) | 68.0 | 21 / 24 | −1.0 | 0.77 |
| rich_E_r2 | 69.7 | 21 / 19 | +0.7 | 0.88 |
| rich_E_r3 | 72.0 | 33 / 24 | +3.0 | 0.29 |
| rich_F (#1) | 68.0 | 11 / 14 | −1.0 | 0.69 |
| rich_F_r2 | 69.7 | 18 / 16 | +0.7 | 0.86 |
| rich_F_r3 | 66.7 | 16 / 23 | −2.3 | 0.34 |
| rich_E_B0 | 71.3 | 15 / 8 | +2.3 | 0.21 |
| rich_E_r2_B0 | 70.7 | 21 / 16 | +1.7 | 0.51 |
| rich_E_r3_B0 | 60.3 | 30 / 56 | −8.7 | 0.0067 |
| rich_F_B0 | 68.3 | 10 / 12 | −0.7 | 0.83 |
| rich_F_r2_B0 | 68.7 | 24 / 25 | −0.3 | 1 |
| rich_F_r3_B0 | 69.0 | 12 / 12 | 0.0 | 1 |
| C_rich_r0 | 71.7 | 20 / 12 | +2.7 | 0.22 |
| D_rich_s0 | 72.0 | 23 / 14 | +3.0 | 0.19 |

Starts 100-299 alone agree with starts 0-99: no LLM edit has p < 0.3 against A in either half.

## Edit vs its own random control (pre-specified secondary; Holm over 7)

| Edit | Edit-only / control-only successes | Diff (pp) | p | Holm p |
|---|---|---|---|---|
| original_E | 12 / 17 | −1.7 | 0.46 | 1 |
| rich_E | 14 / 24 | −3.3 | 0.14 | 0.86 |
| rich_E_r2 | 24 / 27 | −1.0 | 0.78 | 1 |
| **rich_E_r3** | 65 / 30 | **+11.7** | 0.0004 | **0.003** |
| rich_F | 16 / 17 | −0.3 | 1 | 1 |
| rich_F_r2 | 27 / 24 | +1.0 | 0.78 | 1 |
| rich_F_r3 | 16 / 23 | −2.3 | 0.34 | 1 |

rich_E_r3 edits the action output head (`action_out.1.weight`, 192 entries). Its random control, with the same support
and norm, lowers success by 8.7 pp; the editor's edit does not (+3.0 pp, p = 0.29). So the one significant contrast
says the editor's edit avoided damage that a random edit of that size does on this tensor, **not** that it improved
the policy.

## F vs E (descriptive; n = 3 replicate pairs)

F − E per pair: 0.0, 0.0, −5.3 pp (p = 1, 1, 0.052). Pooled F 612/900 (68.0%), E 629/900 (69.9%). At 100 starts F
was below E in all three pairs; at 300 starts two pairs are tied. Diagnostics did not help.

## Practice null on 300 starts (post hoc)

On failure-enriched practice sets, each of the seven random controls shows rich_E's net >= +2 pattern (5 failures + 1
success) with probability 0.08-0.43 and rich_F's +1-no-regression pattern (4 failures + 2 successes) with 0.33-0.55.
rich_E_r3_B0, which lowers success by 8.7 pp, still shows them 0.43 and 0.42 of the time.

## Claim status (supersedes PANEL_RESULTS.md and REPLICATION_RESULTS.md tables)

| Claim | Status |
|---|---|
| Astra repairs natural failures | **Not supported**: 0/7 edits improve on 300 starts (−2.3 to +3.0 pp, all p >= 0.29) |
| Editor's practice gains predict independent gains | **Not supported**: 6/6 practice gains; panel −2.3 to +3.0 pp |
| Causal diagnostics help (F > E) | **Not supported** (n = 3 pairs): F − E = 0, 0, −5.3 pp |
| Edits are better than random edits of equal norm | **Not supported in general**: 1/7 significant (rich_E_r3, +11.7 pp, Holm 0.003), because its random control hurts; 6/7 within noise. Rich edits average 69.0% vs controls 68.1% |
| Non-LLM arms C/D improve | Not supported (−0.3 to +3.0 pp, all p >= 0.19; one replica each) |

## Repair and regression rates (added 2026-11-17 after a reader comment on the blog post)
Repair rate = repairs / A failures; regression rate = regressions / A successes (A_original: 76 failures, 223 successes
on 299 shared starts; A_rich: 93 / 207). Computed from the same rows; no new runs.

| Endpoint | Repair rate | Regression rate | Net |
|---|---|---|---|
| original_E | 14/76 = 18.4% | 19/223 = 8.5% | −1.7 pp |
| rich_E | 21/93 = 22.6% | 24/207 = 11.6% | −1.0 pp |
| rich_E_r2 | 21/93 = 22.6% | 19/207 = 9.2% | +0.7 pp |
| rich_E_r3 | 33/93 = 35.5% | 24/207 = 11.6% | +3.0 pp |
| rich_F | 11/93 = 11.8% | 14/207 = 6.8% | −1.0 pp |
| rich_F_r2 | 18/93 = 19.4% | 16/207 = 7.7% | +0.7 pp |
| rich_F_r3 | 16/93 = 17.2% | 23/207 = 11.1% | −2.3 pp |
| B0 controls (rich, mean of 6) | 20.1% | 10.4% | |
| rich_E_r3_B0 | 30/93 = 32.3% | 56/207 = 27.1% | −8.7 pp |
| C_rich_r0 / D_rich_s0 | 21.5% / 24.7% | 5.8% / 6.8% | +2.7 / +3.0 pp |

Every edit, random ones included, repairs 11-36% of failures and regresses 4-27% of successes (episodes replay
byte-identically, so flips are caused by the edit). Failures are fragile, which is why failure-heavy practice checks
look like progress. rich_E_r3 repairs at its random control's rate (35.5% vs 32.3%); its advantage is entirely fewer
regressions (11.6% vs 27.1%).
