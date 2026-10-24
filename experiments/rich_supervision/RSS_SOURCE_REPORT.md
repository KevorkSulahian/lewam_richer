# Paired corrective data is ready for human review

**Measured:** 240 planned TRAIN cases yielded224 unfinished paired
interventions and131 matched successful pairs across
93 distinct TRAIN initializations.
The source gate and independent state/image/video audit passed. Learned-policy
training and confirmation are still pending.

![Verified source comparison](figures/rss_source.png)

| Source controller | Strict completions / unfinished paired cases | Existing grasps lost within20 actions |
|---|---:|---:|
| Reset/reapproach | 131/224 | 150/150 |
| Preserve progress | 190/224 | 47/150 |

Fixed takeovers occur at actions80/120 with distinct prospective flow seeds.
They are unfinished policy-visited states, not necessarily diagnosed failures.
Two cases share each TRAIN initialization; these counts do not represent
independent new environments. All failures, unavailable sources and already
completed prefixes remain in the raw records. Policy fitting uses paired
successful corrections; report this selection restriction with any later benefit.

The CPU audit reproduced113,122 native success/grasp
flags across448 traces and decoded every video. Its
1344 restored image checks had median/max MAE
0.825/1.012 out255. Prepared expert
start counts: `{'progress': 10792, 'reset': 17447}`. These are overlapping windows, not distinct
demonstrations. Learner-prefix actions are excluded from targets; original
normalization is preserved. No TEST or new policy score is reported.

## Human review is the next dependency

[Open40 blinded clip pairs](http://127.0.0.1:4193/). The sample comes uniformly from
all unfinished paired outcomes, independently of completion or automated progress
labels. Judge each clip as preserved/discarded/ambiguous progress. An ambiguous
judgment is appropriate when no useful progress is visible at takeover. Saves
persist locally outside Git and are bound to the exact manifest. No annotations
have been supplied by the agent; browser QA uses an isolated copy.

After all40 judgments and native data parity pass, fit the locked factorial and
ordinary/intervention-weighting controls. Human audit is a single-reviewer check;
it does not establish inter-rater reliability or a learned-policy advantage.

[Exact source records](evidence/modal/rss-progress-20261024-v1/collection-v1/records.json) ·
[Independent audit](evidence/modal/rss-progress-20261024-v1/preparation-v1/manifest.json) ·
[Study protocol](RSS_STUDY_RUN.md).
Raw traces/checkpoints and prepared data stay on Modal Volume
`lewam-rich-supervision-storage`, under `/results/rich_supervision/modal/rss-progress-20261024-v1/`.
