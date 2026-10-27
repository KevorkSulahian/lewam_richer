# Submission-readiness plan

Created 2026-10-27. Starting manuscript: research-closeout commit
`f2c0e3f1a8eb8eb7d77f40fe42bfbf3abf963818`.

**Objective:** prepare a defensible RSS 2027 Stage 1 submission about the gap
between corrective-controller quality and learned-policy performance. Complete
the scientific writing, evidence checks and author decisions before any upload.
This plan uses existing evidence and local tools; paid compute remains on hold.

**Current state, updated 2026-10-27:** steps 1–5 are complete; see the
[submission review](SUBMISSION_REVIEW.md), [final candidate](paper.pdf) and
[prepared submission fields](SUBMISSION_FIELDS.md). The revised paper has five
content pages and one reference page. All 1,900 saved confirmation outcomes
reproduce the results. Sole-author identity, affiliation, profile and agreement
are supplied. Step 6 remains incomplete because this session has no authenticated
OpenReview connection; the paper is **not submitted**. No paid compute was used.

The [official RSS 2027 call](https://roboticsconference.org/information/cfp/),
checked 2026-10-27, sets the Stage 1 deadline at **December 4, 2026, 11:59 p.m.
AoE**, with up to five content pages and one reference page. It permits preliminary
empirical work and values informative negative results. The initial paper must
stand alone: external websites and appendices are not reviewed. Recheck the call
before upload. An invitation to Stage 2 may require further work; this plan does
not authorize its cost or commit to an unknown extension charter.

## 1. Make the contribution and hypotheses precise

- [x] Rewrite the abstract and opening around a narrow contribution: a matched
  comparison of correction content at shared takeover states, crossed with
  frozen-policy preservation, with prospectively selected settings and fresh
  confirmation.
- [x] Explain what this design adds beyond DAgger, intervention-weighted learning,
  Sirius and output preservation. Verify directly relevant citations against the
  original papers; add only references needed to establish this distinction.
  The existing [related-work note](../../experiments/rich_supervision/RSS_RELATED_WORK.md)
  is a starting point, not an exhaustive novelty review.
- [x] Map each hypothesis to its actual comparison: source-controller completion;
  B−A and D−C for correction source; C−A and D−B for preservation; and the locked
  primary D−frozen improvement target. Preserve the original primary/secondary
  roles and identify secondary analyses as exploratory.
- [x] Explain that the 190-versus-131 source advantage is measured over all paired
  interventions, whereas policy fitting uses the 131 joint successes. Do not
  imply that the full controller coverage advantage was supplied to the learner.

**Done when:** a reader can identify the new experimental question, the closest
prior work, what was tested, and what the negative result teaches within its
scope. If the contribution still reduces to “one recipe failed,” revise the
claim or reconsider the venue rather than promising a performance gain.

## 2. Make both correction controllers reproducible

- [x] Trace the executed source snapshots and receipts for the reset controller,
  progress-aware initialization and reference extraction. Use their recorded
  versions, not an assumption that the latest working-tree code was executed.
- [x] Add compact pseudocode or a state-transition table for takeover, grasp
  stability, lift, carry/alignment, seating, release and retreat. Include branch
  order, physical thresholds, control targets, action limits and termination
  rules that distinguish the two controllers.
- [x] State exactly which simulator information the controllers receive, how
  references are selected from TRAIN, how takeover state/history are shared,
  and which information the image-only learner receives at inference.
- [x] Describe source success versus native task success, joint-success selection,
  ordinary/corrective sampling, loss weighting, preservation and endpoint
  selection sufficiently to reconstruct the comparison.

Starting code: [base controller](../../lewam/rich_supervision/square_corrections.py),
[progress initialization](../../lewam/rich_supervision/rss_corrections.py),
[reference extraction](../../lewam/rich_supervision/rss_reference.py), and
[collection](../../scripts/rich/collect_rss_corrections.py). Resolve these against
the immutable execution records before writing exact method claims.

**Done when:** the paper itself explains how the two sources differ and how they
were used. A reader should not need a private repository or video viewer to
understand the central method.

## 3. Present the strongest supported evidence

- [x] Retain the source-controller and all-arm confirmation figures, denominators,
  per-seed results and primary paired uncertainty interval.
- [x] State the units clearly: 50 independent confirmation initializations,
  two noise repetitions, three continuation seeds and one pretrained source.
- [x] Explain the practical result: frozen 82%, ordinary 80%, primary D 75%;
  D−frozen interval −15.7 to +1.3 percentage points. The improvement target was
  not met, and the interval does not establish a definite decrease or equivalence.
- [x] Include a compact paired illustration from existing recordings only if it
  helps explain preserved versus discarded progress. Document how examples were
  chosen, label them illustrative, and do not infer frequency from selected clips.
- [x] Keep the unresolved mechanism explicit. Saved action divergence establishes
  changed behavior; it does not establish corrective unlearnability, gradient
  conflict, forgetting or a particular physical failure stage.
- [x] Keep earlier Tool Hang, Square and state-input results in their own scopes.
  Include them only if they materially support the paper's question; do not pool
  their scores or portray them as independent confirmation.

**Done when:** every central claim is supported by a visible result, and every
material limitation appears next to the claim it limits. The paper's contribution
must be understandable without the operational failure ledger.

## 4. Perform a skeptical scientific review

- [x] Review the revised manuscript against four objections: limited novelty,
  underspecified controllers, matched-success selection, and narrow generality.
  Record each objection and the exact passage/evidence addressing it.
- [x] Check whether claims about correction quality accidentally conflate source
  completion, progress preservation, action distribution and trajectory length.
  Describe these remaining confounds explicitly.
- [x] Confirm that the primary comparison remains fixed, no favorable seed is
  promoted, opened confirmation does not drive new selection, and missing
  mechanism measurements are not presented as negative findings.
- [x] Check all numerical statements and figure labels against saved evidence.
  Read every cited source supporting a substantive claim; verify title, authors,
  year and the attributed result.

**Done when:** no central factual or methodological error remains. Unresolved
generality and mechanism limitations may remain if the contribution is honestly
bounded. If stronger claims require new experiments, remove those claims or defer
the submission decision; do not silently add experiments to this plan.

## 5. Freeze and verify the submission candidate

- [x] Build the final PDF and regenerate its source/build hashes. For prose-only
  changes, use the verified-asset path below. If bibliography or assets change,
  use the full local build with its dependencies and regenerate provenance;
  do not bypass the asset-reuse hash checks.
- [x] Run the PDF checker and the saved-evidence audit. Preserve the prior
  closeout receipts when producing a separately dated submission review record.
  Interpret those checks within their recorded scope; a pass is not peer review.
- [x] Inspect every rendered page for readable figures, tables, captions,
  equations, citations and references. Confirm the current venue page limit,
  unmodified template, font requirements, anonymous metadata and absence of
  identifying external links or page numbers.
- [x] Commit and push the final candidate. Record its exact Git commit and PDF
  SHA-256 in the submission review record.

```sh
.venv/bin/python scripts/rich/build_rss_paper.py --confirmed --reuse-assets --offline
python scripts/rich/check_rss_paper.py  # local environment with PyMuPDF
.venv/bin/python scripts/rich/audit_research_closeout.py --output experiments/rich_supervision/evidence/submission-20261027/evidence_validation.json
```

**Done when:** the final candidate has passed the relevant content, numerical,
technical and visual checks, and its exact bytes are recoverable. No training or
simulator rerun is needed for these checks. Rerun software tests only for relevant
code changes; document-only edits do not require repeating the full test suite.

## 6. Obtain author sign-off and complete the submission

- [ ] Final-PDF reading is not attested. Author agreement and RSS submission
  authorization are confirmed; review the exact candidate and its bounded contribution,
  limitations and submission risk. Choose RSS Stage 1 or another suitable venue;
  a technical pass does not make this decision automatically.
- [ ] Author/order/affiliation/profile are confirmed (Kevork Sulahian, Independent).
  Profile conflicts and portal-specific declarations remain to be checked at upload.
  Prepare OpenReview profiles early; the official call notes moderation can take
  up to two weeks for new profiles without institutional email.
- [x] Recheck the current official rules and deadline. Prepare title and abstract
  against the manuscript and resolve any
  applicable publication/dual-submission questions.
- [ ] Upload authorization is given by “do them all.” Submit the candidate PDF, verify the
  portal's stored file/version, and retain the submission ID, timestamp and receipt.
  The blocker is authenticated portal access, not missing permission.

**Done when:** the authors have approved the exact manuscript and a verified
submission receipt exists. Until then, use “submission candidate,” not “submitted.”

## What does not block an honest Stage 1 submission

A positive performance gain, a second task, independent pretraining replicas,
hardware results and a completed causal diagnosis are not prerequisites for the
narrow claim proposed here. Their absence still affects scientific strength and
must remain visible. More compute should be considered only for a specific,
decision-changing experiment or an accepted extension requirement, with a new
scope and spend cap. No unused reservation or this checklist authorizes it.

**Finish line:** steps 1–5 yield a defensible submission candidate; step 6 yields
an actual submission. Acceptance remains a reviewer decision.
