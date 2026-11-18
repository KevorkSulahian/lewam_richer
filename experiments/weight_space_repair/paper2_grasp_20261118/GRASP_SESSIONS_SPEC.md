# Grasp sessions G1-G3 (frozen before launch, 2026-11-18)

User: "ok do 1" (option 1: LLM sessions redesigned around what the failure analysis found), under the new $50 cap
(GRASP_AUTHORIZATION.json). Panel M for the head screen was skipped by the same decision.

## What changes from the pilot rich_E sessions, and why
| Change | Pilot | G | Why |
|---|---|---|---|
| Feedback | success, steps, descriptive geometry | + lifted, close_distance_cm, min_handle_distance_cm per model and case, in the mandatory part | a continuous grasp measure instead of one bit per episode (FAILURE_MODES.md) |
| Known facts | none | measured failure split on panel L (74% never lift; 2.5 vs 1.3 cm; 90.7% success once lifted) | the editor can target the stage that carries the failures |
| Held-out check | none | 2 checks x 8 harness-chosen starts (dev 104-127, fixed order), paired; outcomes + grasp measures only | practice checks pass null edits 33-55% of the time |
| Acceptance | paired practice validation on >= 4 states | same AND >= 1 held-out check of the exact edit | |
| Final turn | cannot act | a line "REVERT" submits the unedited weights | two pilot editors wanted to revert |
| Budget | 12 turns, 10 code runs, 16 episode / 16 snapshot units | 24 turns, 20 code runs, 40 / 24 units | reviewers' main objection: too small a budget |
Everything else in the prompt is the pilot rich_E prompt byte for byte (prepare_grasp.py lists the substitutions).
Source: rich checkpoint, practice catalog unchanged. Model gpt-6-astra, maximum reasoning effort, direct API.

## Spend
New $50 hard cap; $18 per-session warning (never stops a session); $14 kept for each unstarted session; 24 calls per
session; no retries; a first-call infrastructure failure stops the run.

## Smoke test (stub transport, no API)
`artifacts/research_v2/paper2_grasp_smoke_20261118_v1`: edit -> paired practice rollout -> held-out check -> final,
valid_edited; grasp measures present. It consumed held-out block 1 (H104-H111) with a 1-entry stub edit; those
outcomes were seen by the operator, never by an editor. tests/test_wsp_session_v4.py: 6 tests; suite 212 passed.

## Evaluation (contract committed before any of its episodes)
Panel M: 300 fresh starts, env 816170000+i, flow 916170000+i, checked disjoint. Endpoints: A_rich, each valid edit,
and one norm-matched random control per edit (seed 20261118000+k). Tests: each edit vs A_rich and vs its control
(exact McNemar, Holm over edits); reported: two-stage scores (lift, success given lift), repair/regression rates,
close distance. Unchanged or reverted sessions are aliased to A_rich and not re-run.
