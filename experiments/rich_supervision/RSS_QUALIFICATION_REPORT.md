# Both controllers finish; only one preserves the existing grasp

**Measured:** both controllers completed all16 fixed TRAIN cases, while the reset
controller discarded an existing grasp in all16 and the progress controller did
so in none. Mean continuation length was124.6 versus48.9 actions. Qualification
passed its unchanged thresholds. This is source-controller performance, before
training any new visual policy.

![Paired controller qualification](figures/rss_qualification.png)

The16 cases comprise two stages from each of eight TRAIN demonstrations, using
recorded human-action prefixes. They are not16 independent demonstrations or
held-out evaluation cases. For both continuations, replay restored the full prefix:
maximum physics-state difference0 and maximum takeover RGB difference0.
Strict completion requires three final native successes, no grasp, at least12 open
actions and hand distance over8cm. The success criterion alone did not distinguish
the two sources' teaching content.

Proceed to240 predeclared prefix attempts across120 TRAIN starts. Actual learned
policy prefixes may differ from these human-derived qualification states. Require
at least30 matched successful correction pairs across20 starts, report all source
failures, and complete the blinded human audit before fitting. No improvement in
learned-policy task success is established yet.

[Exact records](evidence/modal/rss-progress-20261024-v1/qualification-v1/records.json) ·
[Fixed qualification contract](RSS_QUALIFICATION_RUN.md) ·
[Collection contract](RSS_COLLECTION_RUN.md).
Raw traces/videos persist outside Git in Modal Volume `lewam-rich-supervision-storage`.
The exact qualification app is stopped; no TEST or policy fitting occurred.
