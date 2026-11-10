# Fixed fault-qualification results

All96 local episodes completed in2936.58 seconds (48.94 minutes). Eight shared
physical starts, two flow draws, three conditions, two frozen checkpoint sources.
Contract, source, input and result hashes verified.0API/0subscription/$0paid.
No tuning, replacement starts or retries. The new qualification starts are now
exposed development data; old sealed8 paper-pilot seeds remain unopened.

| Source | Clean | Bias+0.25 | Bias+1.0 |
|---|---:|---:|---:|
| Original | 14/16 | 9/16 | 0/16 |
| New FIT-rich | 9/16 | 8/16 | 0/16 |

| Source / bias | Paired difference | Cluster bootstrap95% interval | Holm sign-flip p | Qualified |
|---|---:|---:|---:|---|
| Original +0.25 | −31.25pp | [−56.25,−6.25]pp | .125 | No |
| Original +1.0 | −87.5pp | [−100,−62.5]pp | .03125 | Yes |
| Rich +0.25 | −6.25pp | [−31.25,+31.25]pp | .5 | No |
| Rich +1.0 | −56.25pp | [−87.5,−25]pp | .09375 | No |

Qualification required a predeclared meaningful loss, negative upper simultaneous
bootstrap bound, AND Holm-adjusted cluster sign-flip p≤.05. Thus rich+1.0 has a
large observed damaging effect but does not pass the complete rule. Do not relax
the rule after seeing these results. Its clean successes span too few independent
clusters for the corrected small-sample test to pass. Two flow draws per start
are correlated observations, not16 independent initializations. The single-source
qualification does not establish reliability across both checkpoints.

Only original+1.0 passed this fixed development screen. It is a candidate for a
separately frozen blinded healthy/fault calibration and independent evaluation;
it is not an editor recovery result or a natural checkpoint repair. The stronger
bias may be easier to spot than natural defects and therefore supports a narrower
calibration claim. Rich+0.25 remains unreliable, consistent with previous panels.

Next choices: run a bounded original-source blind calibration under new explicit
API scope/cap; or preregister a larger matched qualification replication if a
common original/rich fault condition is necessary. Do not append favorable starts
to this completed grid. Native physical-event annotation and mechanism tests remain
pending. Full A–F paper study and independent paper confirmation are unexecuted.
No new run is queued or automatically authorized by this result.

See README.md for frozen rule assumptions, including sign-flip exchangeability,
approximate bootstrap coverage, and practical-threshold provenance. Full exact
values are in results.json. Raw artifacts remain off Git at the readback path.
