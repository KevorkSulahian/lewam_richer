# Transport causal screen results

XY attenuation is not supported as a safe corrective mechanism: original 10/15 → 9/15 (2 repairs, 3 regressions); rich 11/15 → 11/15 (1 repair, 1 regression). Every attenuation repair also occurs under the Z control. Real compilation and independent evaluation were not run because the causal prerequisite was not met.

Completed the frozen 120-episode local experiment. No API, subscription or paid compute. This is an action intervention, not a retained weight repair.

![Every outcome](outcomes.png)

![Fixed start 000 trajectories](case000_trajectories.png)

The second figure uses the same fixed start 000 in both sources, not the best-performing example. Commands are dimensionless; nut geometry is measured in centimeters.

| Source | Arm | Success / 15 | Repairs | Regressions |
|---|---|---:|---|---|
| original | noop | 10 | [] | [] |
| original | attenuation | 9 | [0, 15] | [10, 12, 14] |
| original | converse | 11 | [15] | [] |
| original | axis_control | 12 | [0, 13, 15] | [14] |
| rich | noop | 11 | [] | [] |
| rich | attenuation | 11 | [15] | [0] |
| rich | converse | 11 | [15] | [13] |
| rich | axis_control | 10 | [15] | [8, 13] |

All 30 full unchanged replays and 120 pre-intervention prefixes matched exactly. Verified 360 trace/command/stage hashes and all contract input/source hashes. Executed 27711 simulator actions in 2904.3 seconds.

The denominator is 15 eligible starts per source, not the original 16-start discovery score. Both case 011 entries remain explicitly excluded. Per-case loss, placement, timeout and clipping outcomes and descriptive paired bootstrap intervals are in `results.json`. These intervals do not make discovery data independent confirmation.

The fixed transport trigger uses past/current privileged simulator geometry. All preclip command transformations and executed clipped actions were independently checked. Control strength is fixed; the Z arm is not norm-matched. No amplitudes, case subsets or horizons were changed after outcomes.

See `STEP4_STATUS.md` for the downstream qualification decision and `LP_REVIEW.md` for the external method review.
