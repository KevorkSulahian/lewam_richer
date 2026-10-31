# Release-aware takeover and state-based handback qualification

Four separate fixed FIT episodes, one attempt each, zero paid jobs or training updates. Earlier qualification outcomes are preserved and excluded.

| Episode | Actions | Teacher pairs | Handbacks | Student actions after handback | Native success |
|---|---:|---:|---:|---:|---|
| demo_107 | 228 | 85 | 1 | 73 | True |
| demo_108 | 400 | 98 | 1 | 236 | False |
| demo_109 | 159 | 36 | 1 | 9 | True |
| demo_111 | 248 | 112 | 1 | 65 | True |

Declared operational gate: **PASSED**. Independently verified 331 pairs, all intent/execution joins, state transitions, handback conditions and subsequent student-action counts.

The new takeover rule suppresses grasp-loss/stagnation alarms after a recent opening command following grasp. Handback requires three stable grasp observations, a nut lift of at least4cm, at least5 teacher actions, and either acquisition from an ungrasped takeover or2cm nut-to-peg improvement from an already grasped takeover. Command agreement is no longer required. At most one takeover is allowed per episode.

This is an engineering qualification, not a randomized comparison with v1: episodes and rules both differ. Teacher-assisted native success is not learned-policy performance, handback does not prove continued recovery, and an unexecuted proposal remains counterfactual. The release rule uses command history as a proxy for intended release; it is not proof that every suppressed trigger was unnecessary.

A passed gate establishes a functioning targeted recording path on these cases only. Full collection, three-arm policy training and fresh confirmation remain unexecuted and need their own fixed data/exposure/runtime contract. A failed gate stops those stages. No extra cases were selected based on outcomes.

[Contract](PAIRED_COLLECTION_V2_CONTRACT.json) · [Audited evidence](paired_collection_v2_results/summary.json) · [Previous failed qualification](PAIRED_COLLECTION_QUALIFICATION_REPORT.md). Raw logs stay in workspace artifacts/research_v2/paired_collection_qualification_v2.
