# Action-history robustness — actual corrective development windows

**The visual-plus-history readout is relatively resilient to the declared noise,
but it is not uniformly best and its absolute accuracy degrades sharply when
history is missing or delayed.** On the same 167 post-takeover development
windows from 24 source episodes, its normalized MSE rises from **0.0829** with
clean history to **0.1313** at 0.25 noise and **0.2746** at 0.50 noise. It remains
below all three controls at both noise levels and under missing history. At a
four-step delay, however, the history-only MLP is better (**0.7325 versus 0.7457**).
These are offline sensitivity results, not closed-loop robustness or task success.

![Robustness conditions, fixed subgroups and clipping](action_history_robustness_evidence/action_history_robustness_v5/robustness_results.png)

## Primary measurements

Lower episode-mean normalized action MSE is better. Noise scores average ten
fixed draws within each row before equally weighting source episodes. All models
receive exactly the same supplied action history; residual models add that
supplied action back, never the clean action.

| Supplied previous action | Persistence | History-only MLP | History-only residual ridge | Visual + history residual ridge |
|---|---:|---:|---:|---:|
| Clean t−1 | 0.0936 | 0.1225 | 0.0901 | **0.0829** |
| Missing (zero) | 1.2534 | 1.8619 | 1.2509 | **1.1693** |
| Delayed t−2 | 0.3292 | 0.2958 | 0.2947 | **0.2765** |
| Delayed t−4 | 0.8908 | **0.7325** | 0.8037 | 0.7457 |
| Gaussian noise 0.10 × fit SD | 0.1030 | 0.1341 | 0.0991 | **0.0908** |
| Gaussian noise 0.25 × fit SD | 0.1559 | 0.1980 | 0.1456 | **0.1313** |
| Gaussian noise 0.50 × fit SD | 0.3462 | 0.4152 | 0.3101 | **0.2746** |

Paired source-episode bootstrap intervals below are descriptive 95% intervals for
**control minus visual** MSE; positive values favor visual. They do not correct
for development selection or multiple conditions.

| Condition | Persistence − visual | History MLP − visual | Matched ridge − visual |
|---|---:|---:|---:|
| Clean | 0.0108 [−0.0036, 0.0295] | 0.0397 [0.0152, 0.0694] | 0.0072 [−0.0012, 0.0170] |
| Missing | 0.0841 [0.0533, 0.1202] | 0.6926 [0.5810, 0.8048] | 0.0816 [0.0467, 0.1228] |
| Delayed t−2 | 0.0528 [0.0285, 0.0838] | 0.0194 [−0.0071, 0.0475] | 0.0182 [0.0042, 0.0328] |
| Delayed t−4 | 0.1451 [0.1006, 0.1956] | −0.0132 [−0.0576, 0.0263] | 0.0580 [0.0343, 0.0826] |
| Noise 0.10 | 0.0123 [−0.0023, 0.0311] | 0.0434 [0.0205, 0.0715] | 0.0083 [−0.0003, 0.0183] |
| Noise 0.25 | 0.0246 [0.0098, 0.0436] | 0.0667 [0.0467, 0.0913] | 0.0142 [0.0054, 0.0245] |
| Noise 0.50 | 0.0716 [0.0559, 0.0910] | 0.1406 [0.1228, 0.1605] | 0.0355 [0.0259, 0.0464] |

Thus the small clean advantage over matched residual ridge remains uncertain at
0.10 noise, becomes descriptive-positive at 0.25/0.50 noise, and is positive at
both delays. The comparison with the nonlinear history control is mixed at both
delays. No condition establishes a policy improvement.

## Fixed subgroups

The previous subgroup pattern is not uniformly repaired by corrupting history:

- At clean input, visual features help on the sparse sharp-change stratum
  (0.4425 versus persistence 0.5498 and matched ridge 0.4919; 16 rows/12 episodes),
  but smooth changes favor persistence (0.0181 versus visual 0.0242).
- At 0.50 noise, visual has the lowest mean in every displayed fixed subgroup,
  including smooth (0.2228 versus persistence 0.2811), shared-success
  (0.2594 versus 0.3139), progress-only (0.2811 versus 0.3830), and physical
  transitions (0.2879 versus 0.3648). These overlapping development subgroups
  remain exploratory; sharp changes still have only 16 rows.
- Missing history inflates every model's error by more than an order of magnitude
  overall. Delays also produce large absolute losses even where visual ranks
  first. Relative robustness must not be mistaken for accurate corrective actions.

Every condition/control/subgroup and all per-episode values are retained in
`artifacts/research_v2/action_history_robustness_v5/results.json`; the tracked
[results summary](action_history_robustness_evidence/action_history_robustness_v5/results.json)
contains primary comparisons and clipping. Clean prefix results are kept separately
in the external detailed artifact and are not merged into the corrective score.

## Protocol, perturbations and validation

The [frozen contract](action_history_robustness_evidence/action_history_robustness_v5/contract.json)
binds the verified saved predictions/readout hashes, row identities, seven
conditions, ten seeds, model layouts and fit-only action scales. Reloaded clean
predictions match saved values within **1.56e−15**, and all historical subgroup
episode means reproduce within **1e−10**, before any perturbation. No readout was
refit and no new representation was extracted.

Noise uses seeds 0–9, standard-normal draws clipped to ±2 before multiplication
by the post-takeover fitting-only per-dimension previous-action SD, followed by
native action clipping to [−1,1]. Action clipping affects **7.71%**, **7.94%** and
**8.28%** of values on average at multipliers 0.10, 0.25 and 0.50. Standard-normal
clipping is recorded per seed. Delays use the full verified trace with zero raw
history when t−2 or t−4 is negative. Missing is only a fixed zero fallback, not
a trained missingness indicator.

Four preserved failed attempts preceded the completed v5 output: a historical
onset-key mismatch, an immutable-contract collision, a sampled-step/full-trace
shape guard, and a comparison-list repair. They did not produce replacement
measurements. Successful outputs are immutable under
`artifacts/research_v2/action_history_robustness_v5/`; row-level predictions for
all conditions and noise draws are saved in `predictions.npz`. The originally
requested v1 path was not reused after failure, preserving the failed contracts.

**Zero audit scores, feature extractions, simulator actions, policy updates or
cloud jobs.** Cached visual history remains tied to the recorded trajectory;
this analysis cannot simulate accumulated closed-loop errors. There is no fresh
confirmation, matched ordinary-training comparison, frozen-reference rollout or
reproducible task-success improvement.

Next: [corrected geometry/stage evidence](CORRECTED_LABEL_EVIDENCE_REPORT.md).
