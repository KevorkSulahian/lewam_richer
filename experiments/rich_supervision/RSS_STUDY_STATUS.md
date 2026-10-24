# RSS progress study

Measured source collection, independent audit, native loss/gradient checks and
80 fresh initialization restoration checks are COMPLETE. Human review is **COMPLETE: 40/40 validated judgments**, privately archived and
read back. The authorized study launched on Modal; initialization audit passed
and the first arm A_s7_w0 recorded pass 1, 61 optimizer updates at
2026-10-24 15:11:57 UTC. These are startup evidence, not completed training or
policy success results. The earlier Square corrective results remain unchanged.

| Requested stage | Implemented / measured status | Remaining dependency |
|---|---|---|
| Source recovery | 214 preserved + 26 added; all 240 cases audited | Complete |
| Source/human audit | 448 traces independently verified; blinded review UI ready | Complete: actual user's 40 judgments |
| Matched continuation and confirmation | Native trainer, six arms + frozen, selection/locks/controllers/readback implemented; no-update GPU parity passed | Training started; development, confirmation and real-result QA pending |
| Visual report and RSS package | Source figures, anonymous four-page PDF and inference player implemented | Real policy results, manuscript revision, author submission |

[Live Modal study](https://modal.com/apps/kevork-ysulahian/main/ap-5zDdQyIcTcOyiFwGzAUzna) ·
[Source evidence and figures](RSS_SOURCE_REPORT.md) ·
[Exact training/evaluation protocol](RSS_FITTING_RUN.md) ·
[Preliminary paper](../../docs/rss2027/paper.pdf) ·
[Paper build and limitations](../../docs/rss2027/README.md)

The [blinded review](http://127.0.0.1:4193/) contains all 40 saved judgments.
The Windows Downloads export correction-judgments.json exactly matches the
persisted annotations. The local continuation watcher imported the completed
review and started the authorized bounded study. The watcher creates no labels. It stops if pinned code
changes, provenance fails, or a prior submission is ambiguous; scored partial
attempts and failed fits never auto-repeat. A local process restart can stop the
watcher; Modal study controllers are durable once launched.

Native preflight found maximum gradient drift 5.22e-8, unchanged BN buffers, no
teacher gradients, and a 31.98-minute ten-pass runtime estimate including margin.
That is a timing estimate, not a training-completion receipt. All three engineering
apps are verified stopped with zero own containers. No GPU was held while waiting
for human review; the study now owns its bounded training worker. Total authorized ceiling remains $300; the $40 extension
reserve remains protected. Resource reservations are not an invoice.

After launch, `finish_rss_study.py --wait --commit` follows only the recorded owned
controllers, verifies all 1,900 confirmation recordings and archive hashes, checks
the real browser player, stops only the study app, and commits/pushes final results.
Media/checkpoints remain outside Git on the dedicated LeWAM Volume. The final
manuscript must then be revised from actual locked outcomes, including regressions.
This is not a claim that all experiments or the submission are complete.
