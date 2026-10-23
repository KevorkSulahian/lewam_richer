# Nine of the12 Square failures never reached the lift stage

9/12 original-policy failures never raised the nut4cm: 6 lacked sustained grasp contact and 3 had contact without a lift. 3 lifted and approached the peg but did not finish. These are measured behavior differences, not a proven training diagnosis.

![Original-policy failure stages](figures/square_failure_baseline.png)

The original ordinary pass120/execute5 policy still completes24/30 at both noise seeds. Its12 failed recordings cover10 distinct initial states; this is not12 independent tasks. 9/12 original failures have a successful alternative under the same start and noise seed. No saved setting succeeded on: demo_36. That does not establish physical impossibility.

| Starting state | Noise seed | Observed category | Successful same-seed alternatives | Video |
|---|---:|---|---:|---|
| demo_110 | 70007 | No sustained grasp or 4 cm raise | 9 | [Watch](http://127.0.0.1:4191/?case=0) |
| demo_174 | 70007 | No sustained grasp or 4 cm raise | 2 | [Watch](http://127.0.0.1:4191/?case=1) |
| demo_193 | 70007 | Finger contact; no 4 cm raise | 1 | [Watch](http://127.0.0.1:4191/?case=2) |
| demo_34 | 70007 | Raised and approached peg; unfinished | 5 | [Watch](http://127.0.0.1:4191/?case=3) |
| demo_36 | 70007 | Finger contact; no 4 cm raise | 0 | [Watch](http://127.0.0.1:4191/?case=4) |
| demo_71 | 70007 | Raised and approached peg; unfinished | 9 | [Watch](http://127.0.0.1:4191/?case=5) |
| demo_138 | 170007 | No sustained grasp or 4 cm raise | 5 | [Watch](http://127.0.0.1:4191/?case=6) |
| demo_193 | 170007 | Raised and approached peg; unfinished | 1 | [Watch](http://127.0.0.1:4191/?case=7) |
| demo_196 | 170007 | Finger contact; no 4 cm raise | 3 | [Watch](http://127.0.0.1:4191/?case=8) |
| demo_31 | 170007 | No sustained grasp or 4 cm raise | 1 | [Watch](http://127.0.0.1:4191/?case=9) |
| demo_36 | 170007 | No sustained grasp or 4 cm raise | 0 | [Watch](http://127.0.0.1:4191/?case=10) |
| demo_59 | 170007 | No sustained grasp or 4 cm raise | 0 | [Watch](http://127.0.0.1:4191/?case=11) |

![All saved settings](figures/square_failure_all_settings.png)

A variant can recover an original failure while losing other starts. The categories of those paired losses and gains remain inspectable in `analysis.json`; neither a recovered example nor the aggregate stage counts prove a causal mechanism. The peer player favors successful same-seed alternatives in a fixed order, then the other seed; that outcome-based illustration choice is explicit. All600 recordings remain available.

## The three later failures approached the peg without completing placement

None of the12 original failures ever satisfied the native peg-region predicate. The three raised/near-peg cases stayed above the native height limit whenever the nut was within the XY window. A release/retreat-only explanation is therefore unsupported for this set. Exact orientation or collision causes remain unresolved.

| Starting state | Noise seed | Minimum height above native limit while XY-near |
|---|---:|---:|
| demo_34 | 70007 | 8.4cm |
| demo_71 | 70007 | 4.9cm |
| demo_193 | 170007 | 24.1cm |

![Command changes](figures/square_failure_commands.png)

| Model | Actions before next look | Translation-command change | Rotation-command change | Translation change increased |
|---|---:|---:|---:|---:|
| vanilla | 2 | +8.7% | +24.4% | 51/60 |
| vanilla | 1 | +27.6% | +60.4% | 60/60 |
| location | 2 | +7.1% | +22.7% | 48/60 |
| location | 1 | +27.1% | +58.5% | 60/60 |

These are changes between consecutive dimensionless executed commands over identical first-up-to100-action prefixes within each pair. They are not physical jerk. Larger command changes support the plan-switching hypothesis, but do not establish that this caused the success reduction; fresh observations, resampling and changed decision times all change behavior together.

![Every failed recording, first seed](figures/square_failure_frames_70007.png)

![Every failed recording, second seed](figures/square_failure_frames_170007.png)

![Saved peer comparisons, first seed](figures/square_failure_pairs_70007.png)

![Saved peer comparisons, second seed](figures/square_failure_pairs_170007.png)

All12 failures are shown at fixed events: initial, first finger contact (or middle if absent), highest post-action nut position, closest XY approach and final frame. Negative height changes mean the nut settled below its saved initial position. These sampled frames are not a full-video human annotation. The simulator-derived categories do not require interpreting an occluded contact from a picture.

The native peg-region predicate checks each XY offset against3cm and nut height against table+5cm. Native success additionally requires the hand to be roughly4.24cm from the nut. These broad predicates do not certify precise insertion or finger opening. [Native task definitions](https://github.com/ARISE-Initiative/robosuite/blob/v1.5.1/robosuite/environments/manipulation/nut_assembly.py#L335). “Raised” is4cm above the recorded initial nut-root height; sustained contact is3 consecutive20Hz observations; lost-hold/low requires10 final observations low and without grasp. Threshold sensitivity:

| Raise threshold | Original failure categories |
|---:|---|
| 2cm | Finger contact; no 2 cm raise: 3; No sustained grasp or 2 cm raise: 6; Raised and approached peg; unfinished: 3 |
| 4cm | Finger contact; no 4 cm raise: 3; No sustained grasp or 4 cm raise: 6; Raised and approached peg; unfinished: 3 |
| 6cm | Finger contact; no 6 cm raise: 3; No sustained grasp or 6 cm raise: 6; Raised and approached peg; unfinished: 3 |

All145,955 saved post-action native-success flags matched exactly. Matching XML/state/trace/video/checkpoint hashes and software-render snapshot checks precede phase conclusions. No recorded actions were replayed, no policy was loaded, and no fresh scored rollout or fit ran. Details: [audit protocol](SQUARE_FAILURE_AUDIT_RUN.md), `evidence/modal/square-failure-audit-20261023-v1/`.

## What this changes about the next experiment

The first bounded correction-source pilot should target varied TRAIN grasp-and-lift attempts, the stage containing9/12 observed failures. Keep successful ordinary behavior as an anchor and measure both recovered and newly lost cases. The three later failures motivate a separate placement/height-and-orientation diagnostic. Larger command changes make plan consistency worth testing, but the current evidence does not justify treating it as the established cause.

Validation failures are diagnostic only. Any subsequent corrective examples must come from verified TRAIN-only learner states and a reliable independent correction source; these validation traces must not become training examples. Square demonstration replay is not yet a demonstrated adaptive expert. A phase-specific data or control experiment still needs a frozen comparison, quality gate and matched training before claiming an improvement. No collection or fit is launched by this report.

[Open the recorded failure-review report](http://127.0.0.1:4191/). Bulky feature streams and recordings remain outside Git on dedicated LeWAM storage; no RLM resources changed.
