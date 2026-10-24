# RSS 2027 preliminary manuscript

[Read the anonymous PDF](paper.pdf) · [Measured source figure](source.png) ·
[Technical PDF checks](validation.json) · [Build/source hashes](build_receipt.json)

This is a compiled preliminary manuscript, **not a submitted or empirically
complete paper**. It reports the verified paired source-controller experiment.
All human-review, student development and confirmation results are marked pending.
A successful corrective controller does not establish a better learned policy.

The proposed contribution is a matched mechanistic study of corrective source
behavior and policy preservation, not a new general imitation algorithm. Novelty,
comparison strength and final conclusions need author review against the actual
locked policy results. No positive result or acceptance is promised.

The [official RSS 2027 call](https://roboticsconference.org/information/cfp/),
checked October 24, 2026, allows a preliminary first-stage extended abstract with
up to five content pages plus one reference page, due December 4, 2026. Final
submission is April 16, 2027 if invited. This PDF uses the official IEEEtran class
without altering its font sizes, margins, line spacing or page dimensions. It
contains no author names, identifying links, page numbers, or additional Draft
markings. Authorship, conflicts, paper ID, declarations and upload remain author
submission tasks. The repository and reports outside the blinded PDF identify
the project and must not be included as anonymous supplementary links.

## Rebuild

The small manuscript and generated figure are in Git; the downloaded official
class, compiler, TeX cache, page previews and logs stay outside Git:
`../artifacts/rss_progress/paper_tools/` and `paper_build/`.

```sh
/home/hero/RLM_test/.venv/bin/python scripts/rich/build_rss_paper.py
uv run --no-project --with pymupdf python scripts/rich/check_rss_paper.py
```

The builder regenerates measured macros and figures from the preserved 240-case
source records and independent audit. It refuses changed source counts rather
than silently adapting prose. `build_receipt.json` binds these inputs, manuscript,
compiler, official class and resulting PDF. Compiler warnings about two underfull
paragraphs are present; no overfull boxes or unresolved references remain.

Do not replace pending policy values with source-controller rates. When the study
finishes, read `experiments/rich_supervision/rss_publication/results.json`, its
final lock, readback and per-arm intervals; update the abstract, evidence table,
results, limitations and conclusion together. Report every locked arm and any
primary failure. The current builder/validator deliberately target the preliminary
source-only version and must be revised when real policy results are incorporated.

## Evidence and related work

Source records/audit: `experiments/rich_supervision/evidence/modal/`
`rss-progress-20261024-v1/`. Raw traces, prepared data, checkpoint files, and
recorded policy clips stay on the dedicated Modal Volume
`lewam-rich-supervision-storage:/results/rich_supervision/modal/`
`rss-progress-20261024-v1/`; model checkpoints are under
`/checkpoints/rss_rss-progress-20261024-v1/`.

Primary sources checked for the directly relevant references:

- [LeWAM](https://arxiv.org/abs/2610.12818)
- [DAgger](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)
- [Human-in-the-loop / IWR](https://arxiv.org/abs/2012.06733)
- [Sirius](https://www.roboticsproceedings.org/rss19/p005.pdf)
- [Learning without Forgetting](https://arxiv.org/abs/1606.09282)
- [Statistical Precipice](https://papers.nips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)
