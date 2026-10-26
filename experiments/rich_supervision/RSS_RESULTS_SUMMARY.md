# Completed RSS study: frozen remains strongest on average

[Final research closeout, 2026-10-27](RESEARCH_CLOSEOUT.md) reconciles this completed
study with the later offline checks and the incomplete mechanism diagnosis.

**The experiment is complete and verified. The proposed improvement was not achieved.**
Frozen LeWAM completed82% of the fresh evaluations. Our primary combination of
progress-preserving corrections and policy preservation reached75%; ordinary
continued training reached80%. Every continued-policy mean was below frozen.

![Completion and paired uncertainty](../../docs/rss2027/confirmation.png)

| Policy | What changes | Completion | Difference from frozen |
|---|---|---:|---:|
| Frozen | Original checkpoint, no updates | **82.0%** | — |
| Ordinary | Continue on original demonstrations | 80.0% | −2.0 points |
| D | Progress-preserving corrections + frozen-policy preservation | 75.0% | −7.0 points |
| C | Reset corrections + frozen-policy preservation | 73.0% | −9.0 points |
| B | Progress-preserving corrections | 69.0% | −13.0 points |
| A | Reset/reapproach corrections | 67.7% | −14.3 points |
| Balanced | Progress corrections with equal ordinary/corrective loss mass | 66.3% | −15.7 points |

Each continued-policy score averages three fitting seeds and two action-noise
settings over the same50 fresh starting situations. Frozen has100 rollouts;
each continued arm has300. There are50 independent initializations, not300
independent environments. All fitting seeds share one pretrained source.

The primary D-minus-frozen paired95% interval is **−15.7 to+1.3 points**,
conditional on these policies. It includes zero, so this sample does not resolve
a definite D-versus-frozen decrease. It does not demonstrate improvement.
The preregistered five-point improvement target was not met.

| Continuation seed | Ordinary | Primary D | Frozen reference |
|---|---:|---:|---:|
| 0 | 76% | 76% | 82% |
| 1 | 87% | 72% | 82% |
| 7 | 77% | 77% | 82% |

The isolated87% ordinary seed does not replace the all-seed comparison; no model
is automatically promoted from confirmation results.

## What this means

The progress-preserving teacher was better than reset/reapproach on unfinished
TRAIN cases:190/224 versus131/224 completed. The human review also rated preserved
progress more often:35/40 versus23/40. Those source/controller measurements did
not translate into an improvement over the frozen visual policy under this recipe.
Primary fitting deliberately matched the131 jointly successful cases and excluded
59 progress-only successes, so it does not test the benefit of that extra coverage.

Policy preservation reduced degradation descriptively: B→D adds6.0 points and
A→C adds5.3. These are exploratory secondary comparisons, not evidence that
fine-tuning beats frozen. Original-data continuation staying near frozen suggests
that corrective adaptation deserves diagnosis; this study does not identify a
single proven cause or establish that the model cannot learn the task.

## What finished

- Eight development fits: ten complete data passes each, endpoints2/5/10 retained.
- All1,500 development rollouts; common selection: five passes, preservation weight5.
- Twelve additional fits at seeds0/1; selected seed7 endpoints reused.
- All1,900 locked confirmation rollouts, with every recording decoded/hashed and
  every final outcome independently restored through the native simulator.
- Desktop/mobile comparison-player QA, persistent archive readback and exact-app
  shutdown, with zero active owned containers. No fitting or inference was repeated
  to recover the final report timeout.

[Compare the recorded behavior](http://127.0.0.1:4195/): select **Frozen source** on
one side and a continued policy on the other, using the same starting situation
and noise setting. These are actual recordings. The server is local and must be
running for the link to work.

[Verified cloud report and full intervals](rss_publication/RSS_RESULTS_REPORT.md) ·
[Machine-readable results](rss_publication/results.json) ·
[Anonymous manuscript](../../docs/rss2027/paper.pdf) ·
[Archive and shutdown evidence](evidence/modal/rss-progress-20261024-v1/study_readback.json)

This explanatory summary derives from the verified cloud results. The original
report, artifact hashes, failed attempts and sealed-lock receipts remain unchanged.
The manuscript is ready for author review; it has not been submitted. No extra
experiment, task, checkpoint search or promotion was launched.
