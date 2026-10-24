# Improve data coverage and evaluation before increasing model complexity

The largest opportunity is to test successful progress corrections from states
where the reset controller fails. The next statistical priority is making fresh
confirmation large enough to resolve the intended gain. The running collection,
controller thresholds and primary matched-pair experiment are unchanged.

![Measured source snapshot and modeled evaluation sensitivity](figures/rss_design_review.png)

## Measured partial evidence

At snapshot capture2026-10-24T01:14:27.471528+00:00, the first63/240
planned TRAIN cases contained61 unfinished paired interventions. Reset
completed36/61; progress completed57/61.
21 cases succeeded only with the progress controller; none
succeeded only with reset. 48/61 had a
stable grasp, and48/61 started
in different controller phases. Shared phase does not prove identical actions.

The matched training set currently includes36
successful pairs from26 TRAIN
initializations. Its partial count exceeds the minimum source-count gate, but the
fixed240-case collection continues. Later independent native/RGB/video checks and
human review remain required. Source completion is not learned-policy improvement;
these lexicographically early TRAIN cases are not a random sample of the final set.

## Prioritized improvements

| Priority | Improvement | Purpose and boundary |
|---|---|---|
| 1 | Add a separately named coverage comparison: paired-success progress data versus all independently verified progress successes. | Recover valuable examples from progress-only successes. Same ordinary data, preservation, examples/update and update budget; report different source coverage. Keep original paired factorial and all negative results. Proposed, not launched. |
| 2 | Track real teaching contrast, whole-demo coverage and per-window exposure. | Most current takeovers contain a grasp, so the intended contrast is present. Shorter progress traces still receive more repeats under equal update counts. Actual per-row and per-demo exposure must be measured by the future sampler. No source filtering change now. |
| 3 | Profile and lock a larger primary confirmation set before opening any confirmation outcomes. | Consider hundreds of unique native initializations for D-versus-frozen while retaining the common factorial set. Choose size from measured runtime, development-only discordance and the existing$110 confirmation allocation. Current50-case protocol remains the default until a prospective amendment; no new paid evaluation launched. |
| 4 | Select preservation strength and duration jointly exactly as the protocol says. | Implemented in `rss_design.select_development`; requires both strengths/all durations/all four arms, identical reused A/B results, and fixed tie-breaking. The old duration-only helper is insufficient for G2. No model selected or trained. |
| 5 | Prioritize an independent pretrained baseline replication over another new architectural branch. | Current0/1/7 seeds are three fine-tunes of one source checkpoint. A second pretrained source tests a stronger kind of robustness. Profile and scope separately; reserve$40 for April remains protected. Proposed, not launched. |

Under a hypothetical ten-pass fit on THIS PARTIAL source pool, mean expected
per-window presentations would be13.0
for reset and22.6
for progress, with some short progress traces reaching expected exposure
79.6.
These are modeled expectations, not measured training or projections for the
completed240-case dataset. Preserve trajectory-uniform sampling and inspect
coverage before deciding whether a separately controlled sampling ablation is needed.

## What the power scenario does and does not establish

The right-hand chart models an exact two-sided paired binary test with a true5pp
gain and10%/20% discordance. With50 independent cases its detection probability
is approximately6% in these two scenarios; with400 it is87%/57%. This is an
illustration of a design risk, not estimated power for our actual multi-seed,
two-noise experiment. Neither gain nor discordance is currently known. Repeated
noise trials share starting situations and cannot simply count as fresh cases.
Few-run uncertainty is a recognized evaluation issue; the appropriate intervals
must respect the actual pairing and dependence. [Agarwal et al.2021](https://arxiv.org/abs/2108.13264)

The shared source checkpoint also saw every original TRAIN demonstration used by
the earlier linear probes. Their visual readout advantage establishes decodable
information, not that vision has no missing information or that privileged state
cannot help. Revisit an observability experiment only if the revised policy still
fails in a consistent, diagnosable way.

Correction learning and reweighting already have strong prior art, including
[Sirius](https://ut-austin-rpl.github.io/sirius/). Novelty should come from a controlled
finding about teaching content, coverage and retained behavior, supported by
closed-loop performance. The16/16 teacher qualification alone is not that finding.

[Exact snapshot/model assumptions](evidence/modal/rss-progress-20261024-v1/design_review_snapshot.json).
No current source/qualification threshold, sealed data, paid run, or original
primary comparison was changed by this review.
