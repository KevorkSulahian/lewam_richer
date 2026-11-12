> Follow-up: [saved-trace audit](trace_audit/REPORT.md) explains phase behavior and proposes a new diagnostic design; no new runs.

> **Terminal:** see [REPORT.md](REPORT.md) for verified results, figures, restart attrition and next steps. Neither source qualifies for fitting. No work is queued. The launch description below is historical.

> Restart amendment active: v1 stopped after34verified baselines and one ambiguous intent. See [CONTINUATION.md](CONTINUATION.md). V2 runs only93untouched baselines; original034 remains unscored and unretried. Exact PID/terminal receipts are in `artifacts/research_v2/enriched_oracle_20261112_v2_preparation/`. Original source/output files remain read-only.

# Failure-enriched FIT screen

Read [PLAN.md](PLAN.md) for the frozen scope and `LOCAL_CONTRACT.json` for asset/source hashes. This scope was launched once after the user's 2026-11-12 “do it.” Do not duplicate it or resume an ambiguous call as a new run.

Native output: `artifacts/research_v2/enriched_oracle_20261112_v1/`; frozen source archive and log: sibling `enriched_oracle_20261112_v1_preparation/` (outside Git).

The pipeline freezes64starts, completes128baseline episodes, writes a deterministic failure/control selection lock, then performs exact replay and the two unchanged intervention arms only for selected cases. Maximum224episodes,89600actions,8hours,180seconds each;0paid/API/subscription calls. First32starts are diagnostic FIT fitting, last32 diagnostic FIT assessment. No final TEST panel is used.

The source oracle and rollout implementations are reused unchanged. The new matching function is synthetic-tested for split boundaries, deterministic ordering, control reuse prevention, caps, missing controls and duplicate IDs. Completed native evidence is verified by `analyze.py`, which also recomputes the selection from baseline data and verifies that it matches the pre-intervention lock. All screened outcomes remain in its inventory, including omitted/ineligible cases.

Real fitting is conditional on replicated benefit, preservation and adequate target/observability coverage; it is not performed automatically by this screening launcher. A new correction-specific probe must use paired benefit labels, not replace them with trigger eligibility.
