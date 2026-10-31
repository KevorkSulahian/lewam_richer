# Full paired collection — operational gate failed

The fixed 64-episode FIT collection completed across a stopped V1 and a no-repeat V2 continuation. All recorded outcomes are retained; no episodes were selected or removed based on success.

- Executed actions: **15,050**
- Independently verified teacher/student pairs: **5,208 across 45 episodes**
- Handbacks: **34**
- Teacher-assisted native successes: **49/64**
- Sample-size gate: **PASSED**
- Operational handback gate: **FAILED**

The following intervened episodes did not hand control back to the student: demo_145, demo_156, demo_157, demo_175, demo_185, demo_19, demo_23, demo_3, demo_40, demo_42, demo_43.

All intent/acknowledgment joins, exact applied actions, image/state hashes, post-state transitions, handback conditions and subsequent student-action counts passed independent artifact checks.

These are teacher-assisted collection outcomes, not learned-policy performance. The failed operational gate blocks the matched three-arm fits and evaluations. No training or paid compute was used.

[V1 stopped-run report](PAIRED_COLLECTION_FULL_V1_REPORT.md) · [V2 contract](PAIRED_COLLECTION_FULL_V2_CONTRACT.json) · [Audit receipt](paired_collection_full_results/summary.json). Raw evidence remains in `artifacts/research_v2/paired_collection_full_v1` and `paired_collection_full_v2`.
