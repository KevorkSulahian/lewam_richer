# How often does a null edit look like a practice gain? (post hoc, exploratory; 2026-11-15, $0)

Script: `practice_null.py` on the stage-1 panel rows (starts 0–99). Output: `practice_null_results.json`.
**Not pre-registered**; added after the stage-1 results to quantify the "practice gains mislead" observation.

Arm-B controls are null edits by construction (random, support- and per-tensor-norm-matched). For each endpoint we
enumerate exactly, from its 100 paired panel outcomes against A, the probability that a practice-sized paired check
shows the pilot's patterns:

- rich/E pattern: net ≥ +2 on 6 states drawn as 5 A-failures + 1 A-success (rich/E practice was 1/6 → 3/6);
- rich/F pattern: net ≥ +1 with no regression on 4 A-failures + 2 A-successes (rich/F practice was 2/6 → 3/6).

| Endpoint | Panel +/− | P(rich/E pattern) | P(rich/F pattern) | Uniform 6 starts: net ≥ 2 / net ≥ 1 no reg |
|---|---|---|---|---|
| original_E_B0 (null) | +3/−3 | 0.095 | 0.403 | 0.008 / 0.146 |
| rich_E_B0 (null) | +4/−4 | 0.120 | 0.416 | 0.015 / 0.180 |
| rich_F_B0 (null) | +6/−6 | 0.250 | 0.525 | 0.032 / 0.228 |
| original_E | +4/−4 | 0.171 | 0.488 | 0.015 / 0.180 |
| rich_E | +8/−9 | 0.386 | 0.569 | 0.049 / 0.243 |
| rich_F | +4/−8 | 0.113 | 0.367 | 0.012 / 0.144 |

Reading: on failure-enriched practice sets like the editors used, a random edit of matched norm reproduces rich/F's
"repair without regression" 40–53% of the time and rich/E's "+2" 10–25% of the time. Because a failure-heavy set can
only show repairs, not regressions, the composition alone makes null edits look helpful. Caveats: panel starts stand in
for the exposed practice starts; editors chose practice states, partly ones used to build the edit, which can only
inflate apparent gains further.
