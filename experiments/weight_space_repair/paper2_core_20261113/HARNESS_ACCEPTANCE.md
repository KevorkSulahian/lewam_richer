# Harness acceptance for the E/F pilot (P1)

Status, 2026-11-13: **local acceptance partly complete; pilot not launchable.**
No API call, native rollout or training was made for this report. "Verified"
means checked by a test or a saved-receipt replay that is named below. Mock
tests check plumbing, not live model behavior.

## Required local checks (plan §P1)

| Check | Status | Evidence |
|---|---|---|
| Full feedback keeps every requested case (never truncated) | Verified (mock) | `tests/test_wsp_session_v3.py::test_complete_feedback_then_valid_edited_submission`; `tests/test_feedback_delivery.py`; offline replay `three_stage_20261110/feedback_replay.json` (4/4 cases in 2,210 characters). Feedback over the 12 KB cap stops the session rather than truncating |
| Saved edits reload byte-exactly | Verified (historical native + unit) | `tests/test_checkpoints.py::test_bounded_edit_is_copied_and_reloadable`; patch manifests bind tensor SHA-256 (`wsp_store.patch_identity`); `WSP_QUALIFICATION_RESULTS.md` |
| Rollback restores source | Verified (historical native) | `WSP_QUALIFICATION_RESULTS.md` (source hashes unchanged, no-op exact); `drop_edit` path in the kernel |
| No-op actions/rollouts match | Verified (historical native) | Qualification: 96/96 saved chunks per model exact; causal screens: all no-op full replays and prefixes exact (`three_stage_20261110/RESULTS.md`, `transport_causal_20261111/RESULTS.md`) |
| Action/flow units correct | Verified (historical native) | Execution block in rendered prompts (z-scored commands, unnormalize, clip, first 2 executed); `tests/test_calibration_service.py::test_saved_events_have_matching_replan_and_integrity` |
| Sandbox refusals explicit | Verified (unit) | `tests/test_diagnosis_continuation.py::test_refused_cell_is_counted_without_execution`; v3 forward refusals: `test_invalid_forward_and_reserve_violation_are_refused_not_fatal` |
| Final candidate validation has reserved resources | Verified (mock) | v3 contract field `reserved_final_practice_units`; single-model rollouts that would consume the reserve are refused; submission needs ≥4 paired episodes on the exact candidate hash |
| Incomplete/ambiguous API charges stay debited | Verified (unit) | `tests/test_wsp_api_bounded.py::test_ambiguous_failure_retains_reservation_locks_only_that_session`, `test_invalid_response_keeps_reservation`, `test_bound_violation_debits_actual_and_stops` |
| No hidden fallback or retry | Verified (unit) | Bounded transport has no retry path; failures lock the session; `custom API endpoints are not allowed`; v3 has no subscription transport |
| Per-request input bound is sound on real traffic | Verified (replay) | `bound_validation.json`: 27/27 saved real requests within bound, ratio 2.9–3.7× |
| Shared aggregate and session caps hold under concurrency | Verified (unit) | `test_concurrent_sessions_never_exceed_aggregate` |
| Final-only turn when budget or turns run out | Verified (mock) | `test_tight_cap_switches_to_final_only_before_overspending`, `test_last_turn_is_declared_final_and_actions_there_are_not_executed` |
| Endpoint classes recorded on every exit | Verified (mock) | `endpoint.json` with valid_edited / valid_unchanged / rejected / infrastructure_stopped / budget_stopped |
| Exact access difference E vs F | Verified (manifest) | `EVIDENCE_MANIFEST.json` access audit: E ⊂ F, F-only = 4 causal tables (2 null/negative) |

## Still pending before P2 can launch

1. **Rendered E/F prompts** for both sources, built from `EVIDENCE_MANIFEST.json`.
   Each needs a byte count under the 80 KB initial cap, a SHA-256 and a
   per-session `access_audit.json`.
2. **D practice subset:** 64 frozen-source baseline rollouts (D32 × 2 sources),
   then the frozen index rule. These are local native runs, not paid, but they
   are new inference, so they need explicit authorization.
3. **Native end-to-end smoke of v3** with a stubbed (non-API) transport on one
   exposed case: one rollout through the real `FeedbackBackend`, then a
   submission. Local native work; needs the same authorization as item 2.
4. **Execution contract and authorization file** binding prompt hashes, the
   ledger declaration (4 × $10, $10 unallocated) and the $50 ceiling. This
   needs fresh explicit user approval of the pilot scope.
5. A launcher that runs all four declared sessions regardless of earlier
   outcomes, plus a readback report listing all endpoint classes. Its tests
   must show that a failed session never triggers a retry or reallocation.

Historical injected-fault artifacts are offline acceptance material only; they
are not new evidence of Astra's ability.
