# RSS 2027 manuscript with completed confirmation

**Research closeout, 2026-10-27:** [final handoff](../../experiments/rich_supervision/RESEARCH_CLOSEOUT.md).
The manuscript now states the missing mechanism evidence and an explicit
conclusion. The completed negative result is ready for author review with the
reported limitations. No new experiment or paid cloud work was performed.

[Anonymous manuscript](paper.pdf) · [Source figure](source.png) ·
[Confirmation figure](confirmation.png) · [PDF checks](validation.json) ·
[Build/source hashes](build_receipt.json)

The locked empirical study and its recording audit are complete. The primary
improvement hypothesis was **not supported**: frozen completion is82%, the
progress-plus-preservation arm75%, and ordinary continuation80%. The primary
paired95% case interval is−15.7 to+1.3 percentage points relative to frozen.
The manuscript reports every arm and makes no positive improvement claim.

The source-controller advantage (190/224 versus131/224) and blinded human review
(35/40 versus23/40 preserved judgments) do not establish a learned-policy benefit.
Preservation mitigates degradation descriptively, while all continued-policy
means remain below frozen. Three fitting seeds share one pretrained source;
uncertainty conditions on these fitted policies and50 independent initializations.

This is an empirically completed, compiled **author-review manuscript**, not an
uploaded submission or a guarantee of publication. Scientific novelty,
comparison strength, authorship and the intended submission decision need author
review. No model was automatically promoted and no further experiment launched.

The [official RSS2027 call](https://roboticsconference.org/information/cfp/) was
recorded as checked October24,2026 in the original run contract. That historical
record is not a fresh venue/deadline verification. Check the current official
requirements when choosing whether and where to submit. The official IEEEtran
class is used without changes to font sizes,
margins, line spacing or page dimensions. The PDF contains anonymous author
metadata, Type-1 fonts, no page numbers and no external identifying links.
Authorship, conflicts, declarations, submission ID and upload remain author tasks.
Repository links and local reports must not be added to a blinded PDF.

## Rebuild

```sh
.venv/bin/python scripts/rich/build_rss_paper.py --confirmed --reuse-assets --offline
python scripts/rich/check_rss_paper.py  # use a local environment with PyMuPDF
.venv/bin/python scripts/rich/audit_research_closeout.py
```

For a prose-only revision, `--reuse-assets` verifies every previously recorded
input hash except the deliberately edited manuscript source, and reuses the
measured figures and generated tables. `--offline` restricts TeX to cached local
resources. This path needs no Matplotlib or cloud access; the full asset-generation
path still requires NumPy/Matplotlib. The PDF checker requires PyMuPDF separately.
The independent closeout audit verifies arithmetic from all saved confirmation
outcomes, the lock/artifact receipts and the current manuscript input/PDF hashes.

The original full builder verifies the source audit, completed human review, final lock and
1,900-recording/1,900-native-outcome audit before generating confirmation numbers,
paired intervals and figures. The build receipt binds the inputs, TeX, figures,
compiler, official class and PDF. Downloaded class/compiler/cache, page previews
and logs stay outside Git in `../artifacts/rss_progress/paper_tools/` and
`paper_build/`. The earlier source-only manuscript remains in Git history.

## Evidence and storage

[All policy results](../../experiments/rich_supervision/rss_publication/RSS_RESULTS_REPORT.md)
include losing arms and uncertainty. Exact outcome receipts, locks, completed fit
histories and archive/shutdown evidence are in
`experiments/rich_supervision/evidence/modal/rss-progress-20261024-v1/`.

Dataset/checkpoint/video files stay outside Git on the dedicated Modal Volume
`lewam-rich-supervision-storage`. This study's results are under
`/results/rich_supervision/modal/rss-progress-20261024-v1/` and continued checkpoints
under `/checkpoints/rss_rss-progress-20261024-v1/`. The hash-verified local player
is [available here](http://127.0.0.1:4195/) while its local server is running.
Original failed source, renderer and report attempts are preserved; report
recovery performed no training or policy actions.

Primary sources used by the directly relevant bibliography:

- [LeWAM](https://arxiv.org/abs/2610.12818)
- [DAgger](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)
- [Human-in-the-loop / IWR](https://arxiv.org/abs/2012.06733)
- [Sirius](https://www.roboticsproceedings.org/rss19/p005.pdf)
- [Learning without Forgetting](https://arxiv.org/abs/1606.09282)
- [Statistical Precipice](https://papers.nips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)
