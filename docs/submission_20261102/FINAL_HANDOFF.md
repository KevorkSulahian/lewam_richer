# Final paper handoff — 3 November 2026 (updated 18 November 2026)

**Update 2026-11-18.** One sentence added to Interpretation and limitations: a later study (Paper 2) evaluated a
separately configured five-pass rich-correction continuation of the same frozen source (SHA-256 9a4b1e29...) on 799
new paired initializations: frozen 74.6% / 76.6% vs 69.0% / 71.8% on two disjoint panels (exact McNemar p = 0.044,
0.028), mostly never-lifted grasps. Stated as corroboration with a different recipe, not a replication. Two spacing
typos fixed. Rebuilt with build_submission_candidate.py (all checks pass); new PDF hash in build_receipt.json. Because
Paper 2 reports the same comparison, both submissions should cite each other anonymously and disclose the overlap.

## File to submit

**[Final six-page anonymous submission PDF](paper.pdf).** Five content pages plus one reference page. SHA-256: `e9517477beddfe0f4f414d6a744d058faa00b197805f44c96c8c6a2891e1d439`.

The paper is prepared and reviewed within the documented scope, **but has not been submitted**. Use [saved author/form fields](SUBMISSION_FIELDS.md) for the portal. Record the real submission ID and uploaded-file hash only after an actual upload.

## Research decision

Submit the current bounded negative study without additional correction collection from new simulator starts. That is an untested future direction, not a missing completed experiment.

Supported claim: the tested corrective-supervision methods did not demonstrate improvement over frozen LeWAM under the reported protocols. The evidence does not establish that all corrective supervision fails, that every architecture has been exhausted, or that better-matched correction data cannot help.

- Original confirmation: frozen 82%, ordinary continuation 80%, primary corrective method 75%.
- Separate fresh checkpoint comparison: frozen 148/200 (74%), selected ordinary checkpoint 142/200 (71%); paired difference −3 percentage points, 95% interval [−10,+4]. These use a new matched protocol; do not compare their percentages directly with historical scores.
- Final saved-state audit: 110 failed rollouts and 48 successful counterparts examined; all 7,791 FIT correction starts audited. Imperfect geometric coverage remains a descriptive hypothesis, not an identified causal fix.
- No further training or collection is queued. The 200 fresh starts have now also been used diagnostically and cannot confirm a newly designed method without selection bias.

## Evidence and supporting documents

- [Submission review](SUBMISSION_REVIEW.md)
- [Extended research record — 13 pages](../research_update_20261101/paper.pdf): archival detail, **not the Stage 1 upload**.
- [Fresh paired results](../../experiments/rich_supervision/research_v2/FRESH_CHECKPOINT_CONFIRMATION_REPORT.md)
- [Final failure/coverage audit and visuals](../../experiments/rich_supervision/research_v2/FRESH_FAILURE_COVERAGE_REPORT.md)
- [Conditional-experiment decision and future work](../../experiments/rich_supervision/research_v2/next_steps/16_FINAL_FAILURE_COVERAGE_DECISION.md)

The original frozen paper and historical failures remain preserved. Final checks include PDF layout/anonymity/source hashes, visual review, 293 passing tests with 25 skips, and the recorded native snapshot checks. No additional paid compute was used for the final audits.
