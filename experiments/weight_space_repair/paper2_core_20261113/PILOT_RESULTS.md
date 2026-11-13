# Paper 2 P2 pilot results (2026-11-14)

Feasibility pilot only: practice-state outcomes chosen and seen by the editor. **No repair claim.** Every
submitted edit still has to pass the frozen independent panel (`PANEL_K.json`, 300 starts) against arms A–D.

Run: `artifacts/research_v2/paper2_pilot_20261113_v2/` (completion sha256 `adb455b7…`, ledger sha256 `d1a5c432…`).
Readback: `pilot_results.json` (from `report_pilot.py`). Model gpt-6-astra, reasoning max, direct OpenAI API.

## Endpoints

| Session | Endpoint | Calls | USD (published rates) | Edit | Editor's paired practice check (orig → edited) |
|---|---|---|---|---|---|
| original_E | valid_edited | 12 | 4.56 | `blocks.3.mlp_action.3.weight`, 1,536 entries, L2 0.555 | 7 states: 1/7 → 1/7; 0 repairs, 0 regressions |
| original_F | valid_unchanged | 12 | 4.98 | tested 385-entry edit, then reverted (equality verified) | 7 states: 2/7 → 0/7; 2 regressions (D000, D001) |
| rich_E | valid_edited | 12 | 4.41 | `blocks.3.out_action.weight` rank-one, 9,216 entries, L2 0.648 | 6 states: 1/6 → 3/6; repairs disc011, disc012; 0 regressions |
| rich_F | valid_edited | 12 | 5.56 | `blocks.3.mlp_action.3.weight`, 384 entries, L2 0.853 | 6 states: 2/6 → 3/6; repair disc003; 0 regressions |

Patches (off Git): `<run>/<session>/kernel/work/submission_000N/` as named in each `session/completion.json`.
Manifest sha256: original_E `edc51d32…`, rich_E `16187b7f…`, rich_F `a734a086…`.

## Spend

- v2: $19.51 (12 calls × 4 sessions); no session reached the $10 warning; no API failure, no retry.
- v1 (stopped at turn 1, disclosed in `PILOT_AUTHORIZATION.json`): $1.03 conservative.
- Total against the $50 hard cap: **$20.54**; remaining $29.46.

## Observations to disclose

1. **Final turn cannot execute.** Two editors (original_E, rich_F) said their own retention criterion called for
   reverting, but the 12th turn permits no execution, so the saved candidate was submitted. Endpoints are taken
   as recorded (no post-hoc rollback by us). For any replication, the protocol should tell the editor that the
   last executable turn is 11, or allow a "revert" control on the final turn; this is a protocol change and
   must be frozen before new sessions.
2. Practice checks are tiny (6–7 states) and overlap states the editor used while building the edit (rich_E
   reports 1/5 → 3/5 on states it did not use). These numbers are not evidence of repair.
3. rich_E had 2 kernel refusals and one cell returning `ok=false`; the session continued normally.
4. All editors produced mechanistic narratives (single neurons / one attention direction in block 3). Whether
   those correspond to task-level improvement is exactly what the panel tests.

## Next (updated 2026-11-14)

- Arms B, C and D are done.
- The panel evaluation started and was paused by the user after 163 A_original episodes. No edit endpoint has
  been evaluated yet.
- Resume on a smaller staged set: see `STAGED_EVAL_PLAN.md`.
