# Paper 2 — RSS 2027 Stage 1 draft (anonymous)

**Status 2026-11-15: first full draft, not submitted.** Four pages including references (limit: five content
pages + one reference page). Every number comes from committed results:
[`PILOT_RESULTS.md`](../../experiments/weight_space_repair/paper2_core_20261113/PILOT_RESULTS.md),
[`PANEL_RESULTS.md`](../../experiments/weight_space_repair/paper2_core_20261113/PANEL_RESULTS.md),
`arms_cd_results.json`, and the claim table in `PAPER2_STAGE1_SKELETON.md`. No new runs; $0.

Files: `paper.tex`, `references.bib`, `panel.pdf` (Fig. 1, from `make_paper_figures.py`), `paper.pdf`.

## Rebuild (from `lewam/`, offline)

```sh
<python with matplotlib> docs/rss2027_paper2/make_paper_figures.py
cd docs/rss2027_paper2
T=../../../artifacts/rss_progress/paper_tools
TEXINPUTS=$T: $T/tectonic --only-cached --keep-logs --outdir ../../../artifacts/paper2_paper_build paper.tex
cp ../../../artifacts/paper2_paper_build/paper.pdf .
```

Uses the same unmodified IEEEtran class and tectonic binary as Paper 1. Courier is not in the offline cache,
so tensor names are set in italics (`\code`).

## Before submission

- Citations checked 2026-11-15: arXiv 2611.09376 (Zhang, Wang, Lin) and the Sparks post (Takehi, Teoh, Zhang,
  Khattab, MIT CSAIL, 2 Nov 2026). Recheck the others, and whether Sparks or Barry have a citable paper version.
- Check overlap and dual-submission rules with Paper 1 (`docs/rss2027/`), and the RSS CFP anonymity rules.
- Possible additions with the remaining page: the access matrix as a table, a workflow figure, the edit
  footprints. Do not add claims beyond the skeleton's claim table.
- Anonymity: no names, repository links or identifying logs; PDF metadata author is "Anonymous".
