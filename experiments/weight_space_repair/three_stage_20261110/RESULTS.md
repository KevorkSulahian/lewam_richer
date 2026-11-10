# Three-stage follow-up: localization measured, natural repair unestablished

**2026-11-11 update:** [Diagnosis audits are terminal](DIAGNOSIS_RESULTS.md): two unchanged sources report no localized anomaly; the original injected coordinate is correctly localized; the rich-injected audit remains incomplete.27API calls,24native episodes,$22.30815 conservative accounting,0retained edits. No new run queued.

The new local causal screen completed all16 episodes in464.91seconds
(4,153 simulator actions). Neither positive nor negative gripper-head offsets,
nor the fixed other-coordinate control, repaired either selected failed trajectory.
All selected successful trajectories remained successful. Paid spend and API calls for that local screen:0. The separate diagnosis scope is accounted above.

![All event-local outcomes](outcomes.png)

## Status of the three questions

| Question | Work completed | Remaining dependency |
|---|---|---|
| Is a localized anomaly identifiable? | Four audits attempted: three valid diagnoses, one stopped; original injected coordinate localized, both unchanged sources report no localized anomaly | No valid rich-injected final; no retry or reliable accuracy claim |
| Is the proposed mechanism useful? |16 native event-local episodes;4 exact full no-op replays and12 exact-prefix nonzero interventions; all outcomes retained | No rescue in this narrow screen; broader natural mechanism remains unresolved |
| Can a useful intervention become a reliable weight edit? | Restricted affine-row compiler, preservation penalty, actual saved-dtype support/norm caps, checkpoint reload, FIT/provenance admission; synthetic tests pass | No qualifying corrective target from this screen; no real fitting, deployed candidate or independent repair evaluation |

This is partial completion of the three-stage research program, not three
successful research results. The bounded local experiment is terminal; there is
no automatic retry, wider strength search or new paid run.

## What we measured

Two frozen checkpoints: original LeWAM (`9a4b1e29…`) and NEW FIT-rich s7/pass5
(`8c489405…`). The latter is not the unavailable historical Paper1 D checkpoint.
One already-exposed shared successful initialization001 and one shared failed
initialization002, with their saved flow draws, are used for each checkpoint.
There are only TWO distinct physical starts, not four independent starts.

The intervention starts just before the source trajectory's first grasp-proxy
loss after a lift, and lasts20actions. It offsets the selected output coordinate
at every flow step: gripper+1, gripper−1, or coordinate4+1. These normalized flow
units are not physical velocities. The event trigger is retrospective; it uses
an exposed reference trajectory and is not a deployable online detector.
The fixed coordinate control is not a random-direction distribution.

| Source | Case | No-op | Gripper +1 | Gripper −1 | Coordinate4 +1 |
|---|---:|---|---|---|---|
| Original |001|Success,124actions|Success,126|Success,123|Success,120|
| Original |002|Failure,400actions|Failure,400|Failure,400|Failure,400|
| New FIT-rich |001|Success,115actions|Success,114|Success,115|Success,116|
| New FIT-rich |002|Failure,400actions|Failure,400|Failure,400|Failure,400|

No-op rollouts qualify replay; they do not create new independent baseline
observations. This selected two-start screen is too small for a population-level
success-rate or training-method claim. Zero observed differences are not proof
of equivalence. Different event choices, strengths or mechanisms remain untested.

## Opening follows the observed loss in these failed cases

![Source command and grasp-proxy timing](event_timing.png)

For failed case002, original loses the grasp proxy after action98 while commanding
+1.0 on the gripper. The next strong opening command (<−0.5) is at157,59actions
later. Rich loses the proxy after106, also commanding+1.0; the next strong opening
is149,43actions later. Native stage rows describe POST-action states.

This temporal ordering weakens a claim that the later strong opening caused the
initial loss. It does not identify the actual cause: hand/object alignment,
translation, contact geometry, prior command history, and proxy fidelity remain
possibilities. The intervention is on the flow output, not measured physical
closing force. Clipping and closed-loop feedback can limit or redistribute its
effect. Success cases also lose the grasp proxy; loss alone is not a failure label.

The narrow conclusion is that these specific temporary interventions did not
rescue these particular trajectories. We have not established that all gripper
mechanisms are irrelevant or that LeWAM cannot be repaired.

## Identifiability and compilation

[Diagnosis contract](DIAGNOSIS_CONTRACT.json) prepares a new, separately named
condition: diagnosis can finish without changing weights or satisfying a repair
finalization gate. The editor may perform bounded diagnostic interventions, but
its final output is a structured assessment with at most5ranked coordinates,
confidence, evidence and limitations. No final patch is promoted or independently
evaluated by this condition. This measures localization separately from repair.

Ground truth is the injected parameter change. Rich+1 was descriptively harmful
in the earlier qualification but did not pass its frozen adjusted gate; that
negative qualification remains unchanged. An alarm on an unchanged source is a
false alarm relative to the injected-change task, not proof that the source has
no natural defects. Four single sessions cannot establish reliable accuracy or
compare supervision methods. Use the same cases/tools/budgets across all copies.

The approved API ceiling was$100 total; direct GPT-6 Astra/max only; at most48calls,
32practice episode-policy units,64snapshot-policy units,9,600seconds. No retries
or subscription fallback. This scope was explicitly approved and is now closed.
Actual combined usage:27calls,24episode-policy units,30snapshot-policy units;
$22.30815 conservative accounting, not an invoice. No ambiguous reservations.

The compiler solves a regularized affine-row target fit with preservation rows.
It is analytically fitted, not strict no-fitting WSP. It checks the actual FP32
edit after rounding and preserves all other checkpoint entries. Synthetic tests
establish numerical behavior only. Real compilation requires a qualified causal
intervention on eligible FIT data, an observable detector/target bank, frozen
support/regularization and provenance. Discovery/validation/test corrections
cannot silently become its fitting data. This screen supplies no such target.

## Next work and stop decision

1. Diagnosis-only execution is closed: retain all four attempted audits, including
   the incomplete one. Before another experiment, integrate the tested compact
   outcome formatter under a new frozen condition; do not repeat completed audits.
2. Use the event evidence to revise the natural-failure hypothesis. A next local
   mechanism should test alignment/transport/contact timing, rather than assume
   the later opening caused the earlier loss. Specify it before any new outcomes.
3. Admit real compilation only after a useful causal intervention and eligible
   FIT targets exist. Then compare a fixed compiled edit with simple calibration,
   direct LLM editing and matched controls before independent evaluation.

No result here supports predictive-world-model repair, VLA grounding repair,
reliable natural-failure repair, or a paper-ready positive result. A complete
negative study still needs a declared tested envelope and adequate replication.

## Verification and reproduction

Source/input hashes remained unchanged. All16trace hashes were verified;4full
no-op traces matched across every saved array, and every branch prefix matched
states, images, actions, histories, padding, noise and chunks. Prefix replay
reconstructs controller/policy state rather than assuming flattened simulator
state is sufficient.68source files are archived with hashes beside the raw run.
The two exported figures were visually inspected for readable labels and values.

The complete scoped suite passed:136tests, with one optional ALE warning.
The8new tests cover event-time
alignment, history/noise/RGB drift rejection, hook cleanup, target preservation,
FIT admission, checkpoint support/reload, diagnosis schema, authorization refusal
and a mocked complete diagnosis session. Mocked API tests use no real requests.

- [Frozen local contract](LOCAL_CONTRACT.json)
- [Machine-readable results](results.json) and [independent readback](readback.json)
- [Research plan and literature links](PLAN.md)
- Raw traces: workspace `artifacts/research_v2/three_stage_causal_20261110_v1/`
- Rebuild figures/results from saved data with native Python and `report.py`.
- `run_local.py` is single-use; the completed contract must not be relaunched.
