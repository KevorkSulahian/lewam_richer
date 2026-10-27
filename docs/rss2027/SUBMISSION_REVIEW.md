# Submission candidate review — 2026-10-27

**Decision:** the revised manuscript is a defensible, higher-risk RSS 2027
Stage 1 candidate for the narrow matched experiment. It is not evidence of a
better policy or a general explanation of corrective-learning failure. Preparation
is complete; **the paper has not been submitted**. No authenticated OpenReview
connection is available in this session. The author's supplied profile could not
be independently inspected through the unauthenticated API.

[Candidate PDF](paper.pdf) · [Submission fields](SUBMISSION_FIELDS.md) ·
[Technical validation](validation.json) · [Build provenance](build_receipt.json)

## Scientific review

This is an evidence-backed self-review, not an independent peer review or an
acceptance prediction. No new training, inference, simulator work or paid cloud
job was performed.

| Reviewer objection | Revision and evidence | Remaining limitation |
|---|---|---|
| Limited novelty | Abstract and Sections I–II identify the matched correction-source × preservation experiment; eight directly relevant sources are distinguished. No new algorithm is claimed. | A reviewer may consider a single negative recipe insufficiently informative. |
| Underspecified correction controllers | Section III-B and Table I give ordered initialization branches, reference transforms, pose/action scaling, phase thresholds, reset conditions and strict completion. Nine executed-source checks pass against recorded Git versions. | Exact datasets and native environment configuration are retained externally; the PDF explains the central method but is not a packaged simulator distribution. |
| Successful-pair selection hides stronger-controller coverage | Abstract, III-C, Figure 1, V-A and VI explicitly exclude the 59 progress-only successes from learning. Both arms use 131 joint successes from 93 TRAIN starts. | Conclusions concern this selected population. Different suffix lengths, states and action distributions remain coupled to source choice. |
| Narrow generality | IV-C, V-B, Figure 2 and VI distinguish 50 independent starts, two noise repetitions, three continuation seeds and one pretrained source. | One simulated task, privileged controllers and one human reviewer do not establish hardware, cross-task or pretraining-population generality. |
| A failed significance test is treated as equivalence | V-B states that the D interval crosses zero; the paper reports the failed positive target without claiming equivalence or a statistically resolved D decrease. | The primary effect is conditional on the fitted policies and task distribution. |
| A causal story is asserted without measurements | VI labels adaptation drift as a hypothesis and states that mechanism preflight did not complete. | Corrective learnability, gradient conflict and physical failure-stage explanations remain unmeasured. |

The primary D-minus-frozen contrast and selection lock are unchanged. All six
continuation arms and all three fit-seed points remain visible. Ordinary seed 1's
87% is retained, but is not promoted over its 80% three-seed mean. Source success
and learned native task success use explicitly different criteria. The human
35/40 versus 23/40 judgments remain separate from source completion and the
unvalidated 25/50 automatic proxy.

Earlier Tool Hang, other Square studies and state-input fits are not pooled into
this paper. The source-to-policy comparison is understandable from the phase
table and measured figures; no selectively chosen clip illustration is needed.

## Citation check

Checked 2026-10-27 against the primary publications/preprints. Author lists,
titles, years and attributed claims were verified. This is focused coverage of
the central question, not an exhaustive literature review or a priority claim.

| Citation | Primary source and supported use | Boundary |
|---|---|---|
| Ross, Gordon and Bagnell (2011) | [Original DAgger paper](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf): supervision at learner-induced states. | No claim that fixed-time successful-pair collection reproduces DAgger. The PDF byline supports J. Andrew Bagnell; the proceedings webpage uses Drew Bagnell. |
| Mandlekar et al. (2020) | [IWR manuscript](https://arxiv.org/html/2012.06733v1): intervention weighting with retained non-intervention experience. | Our equal group mass in action/world losses uses ordinary demonstrations, not their on-policy experience. |
| Liu et al. (2023) | [Sirius paper](https://www.roboticsproceedings.org/rss19/p005.pdf): human-trust weighting and deployment memory management. | Not a matched correction-source experiment or an evaluated baseline here. |
| Li and Hoiem (2016) | [Learning without Forgetting](https://arxiv.org/html/1606.09282v1): retaining prior outputs during new-task learning without old-task data. | Here the task is unchanged and ordinary data remain available. |
| Fu et al. (2026) | [LeWAM](https://arxiv.org/html/2610.12818v1): joint latent prediction and action modeling. | Native objectives and direct policy are retained; no new architecture claim. |
| Agarwal et al. (2021) | [Statistical Precipice](https://papers.nips.cc/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf): uncertainty in few-run evaluations. | Motivation, not a citation claiming our particular conditional bootstrap proves population robustness. |
| Welte et al. (2026) | [FlowCorrect v3](https://arxiv.org/html/2602.22056v3): sparse relative corrections and local adaptation with a frozen backbone. | Our full-policy continuation and matched sources differ; its reported benefits are not contradicted by our result. |
| Qin et al. (2026) | [ReTVL v2](https://arxiv.org/html/2606.24633v2): retry annotations supervise values used to weight action chunks. | We do not learn a progress value or assume retries are inherently bad. |

The fresh targeted search found FlowCorrect and ReTVL; both were added to the
paper after reading their methods. Rewind-IL and CCIL were also screened as
related recovery directions, but are not central to this source/preservation
comparison and are not used to support manuscript claims.

## Evidence and technical checks

- The dated [saved-evidence audit](../../experiments/rich_supervision/evidence/submission-20261027/evidence_validation.json)
  independently recomputes all 1,900 confirmation outcomes, all arm means and
  primary intervals. Frozen: 82/100; ordinary: 240/300; D: 225/300; primary
  difference: −7 points; 95% interval: −15.7 to +1.3 points. All original outcome
  and final-lock bytes are preserved.
- [Executed-source provenance](../../experiments/rich_supervision/evidence/submission-20261027/methods_sources.json)
  resolves original collection and versioned recovery. The original collector
  differs from today's collector, as expected; both recorded versions were
  checked, rather than substituting the latest file for historical execution.
- Full local asset generation and cached TeX compilation succeeded after the
  bibliography revision. An initial offline attempt lacked three Type-1 font
  files; fetching TeX resources resolved that, followed by successful offline
  compilation. No scientific runtime or simulator dependency was installed.
- The checker now separately enforces at most five content pages and one final
  reference-only page. The PDF has six pages, anonymous metadata, only Type-1
  fonts, no external PDF links, no page numbers, no overfull boxes and no missing
  references/citations. All six rendered pages were inspected for readable
  figures, captions, equations, tables and reference text. Underfull-line
  warnings are harmless visible spacing, not clipped text.
- The audit gained `--output` to preserve the prior closeout receipt. Its new
  path and the strengthened PDF checks were exercised on the actual candidate.
  Training code is unchanged; the full simulator/test suite was not rerun.
- The exact candidate Git revision and PDF SHA-256 are recorded in
  [candidate freeze](../../experiments/rich_supervision/evidence/submission-20261027/candidate.json).
  Prior manuscript/build/check receipts are archived beside it.

## Submission status

The author supplied **Kevork Sulahian**, affiliation **Independent**, and
[OpenReview profile ~Kevork_Sulahian1](https://openreview.net/profile?id=%7EKevork_Sulahian1).
The author confirmed no other submission/publication and agreement to submit.
The instruction “do them all” authorizes completion of the submission plan;
another permission request is not needed. No assertion is made that the author
has already read these final PDF bytes. Profile conflicts and portal-specific
declarations must be completed accurately in the authenticated portal; no
unknown conflicts or certifications have been answered on the author's behalf.

The [official call](https://roboticsconference.org/information/cfp/) was rechecked
on 2026-10-27: Stage 1 is due December 4, 2026, 23:59 AoE, with five content pages
and one reference page, anonymous PDF and no supplementary upload. Submission
edits are permitted until the deadline. Venue rules were checked for preparation;
recheck any changed portal requirements at upload.

The [public portal check](../../experiments/rich_supervision/evidence/submission-20261027/portal_check.json)
found the venue, but returned no usable unauthenticated submission invitation
and denied the profile read. This does **not** prove that the portal is closed.
There is no authenticated submission connector available here. No upload was
attempted, and no submission ID, timestamp or receipt exists. Finish by uploading
the exact candidate and matching fields in the author's authenticated
[RSS OpenReview portal](https://openreview.net/group?id=roboticsfoundation.org/RSS/2027/Conference),
then download/verify its stored PDF and retain the real submission receipt.

Any Stage 2 extension requiring new paid experiments needs a separate concrete
scope and spend cap. This submission package does not authorize further compute.
