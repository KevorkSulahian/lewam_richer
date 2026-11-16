# Selection rule for the frozen closed-form edit (written 2026-11-16 before any closed-loop dev outcome of an edit)

Offline fit (`fit_distill.py`, dev starts 0-47, held-out offline dev 48-63; `fit_v1/fit_results.json`): head candidates
reduce the held-out rich-to-original chunk discrepancy to 0.381 (lambda 1e-3), 0.386 (1e-2), 0.425 (1e-1) of the
unedited value, each 1,351 entries, L2 0.92-2.25. All down-projection candidates exceed the 65,536-entry editor limit's
companion max |delta| <= 5 limit and are dropped (recorded in fit_results.json).

1. CF1 = head lambda 1e-3 (best offline score).
2. Refresh (plan step 3, DAgger style): roll out CF1 on dev 0-63 (`cf1_onpolicy`), refit from the unedited rich weights on
   the union of `rich_fit` and `cf1_onpolicy` starts 0-47 with the same head/lambda grid; CF2 = best offline score on the
   same held-out dev starts 48-63 (rich_fit replans).
3. Closed-loop dev check on dev starts 64-127 (never used for fitting): rich, CF1, CF2, each once per start.
4. Frozen edit = CF1 or CF2, whichever has more dev successes; a tie keeps CF1 (simpler). If neither exceeds rich's
   dev success count, the better one is still frozen and evaluated (the panel decides; a null is reported).
5. No other candidate, tensor, lambda or iteration is tried. Panel L is not touched until its contract is committed.

## Outcome (2026-11-16 17:38, dev starts 64-127, 0 errors)
rich 50/64; CF1 43/64 (fixed 7, broke 14); CF2 43/64 (fixed 6, broke 13). Tie -> **CF1 frozen** (rule 4). Neither beats
rich on dev; per rule 4 CF1 is still evaluated on panel L. Offline chunk error fell to 0.38 of baseline while dev
closed-loop success fell 11 pp: matching the original's action chunks on rich-visited states did not transfer to
closed loop on dev.
