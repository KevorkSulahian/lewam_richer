# RSS progress study

Measured source collection, independent audit, native loss/gradient checks and
80 fresh initialization restoration checks are COMPLETE. Human review remains
**0/40 saved pairs at the last check**. No RSS policy fitting or fresh policy
rollout has started. The earlier Square corrective results remain unchanged.

| Requested stage | Implemented / measured status | Remaining dependency |
|---|---|---|
| Source recovery | 214 preserved + 26 added; all 240 cases audited | Complete |
| Source/human audit | 448 traces independently verified; blinded review UI ready | Actual user's 40 judgments |
| Matched continuation and confirmation | Native trainer, six arms + frozen, selection/locks/controllers/readback implemented; no-update GPU parity passed | Human gate, then execution and real-result QA |
| Visual report and RSS package | Source figures, anonymous four-page PDF and inference player implemented | Real policy results, manuscript revision, author submission |

[Source evidence and figures](RSS_SOURCE_REPORT.md) ·
[Exact training/evaluation protocol](RSS_FITTING_RUN.md) ·
[Preliminary paper](../../docs/rss2027/paper.pdf) ·
[Paper build and limitations](../../docs/rss2027/README.md)

Open [the blinded review](http://127.0.0.1:4193/). Judge useful progress separately
from eventual task success, and save each pair. Once all 40 are saved, the
local continuation watcher may import the completed review and start the already
authorized bounded study. The watcher creates no labels. It stops if pinned code
changes, provenance fails, or a prior submission is ambiguous; scored partial
attempts and failed fits never auto-repeat. A local process restart can stop the
watcher; Modal study controllers are durable once launched.

Native preflight found maximum gradient drift 5.22e-8, unchanged BN buffers, no
teacher gradients, and a 31.98-minute ten-pass runtime estimate including margin.
That is a timing estimate, not a training-completion receipt. All three engineering
apps are verified stopped with zero own containers. No GPU is held while waiting
for human review. Total authorized ceiling remains $300; the $40 extension
reserve remains protected. Resource reservations are not an invoice.

After launch, `finish_rss_study.py --wait --commit` follows only the recorded owned
controllers, verifies all 1,900 confirmation recordings and archive hashes, checks
the real browser player, stops only the study app, and commits/pushes final results.
Media/checkpoints remain outside Git on the dedicated LeWAM Volume. The final
manuscript must then be revised from actual locked outcomes, including regressions.
This is not a claim that all experiments or the submission are complete.
