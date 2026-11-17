# Failure mechanisms of the unedited policies (2026-11-17; saved traces only, $0)

`failure_modes.py` restores every saved pre-action state (no policy, no new rollouts) and classifies each failure with
thresholds fixed in the script before any counts were read (lift 2 cm, tilt 30 deg, hold 6 cm, align 2 cm) ->
`failure_modes.json`. `grasp_detail.py` adds gripper-to-handle distances -> `grasp_detail_L_rich.json`.

## Failure classes
| Endpoint | n | Success | Never lifted | Dropped | Tipped | Over peg | Held, misaligned |
|---|---|---|---|---|---|---|---|
| panel K rich | 300 | 207 | **59** (63% of failures) | 14 | 10 | 5 | 5 |
| panel K original | 299 | 223 | **48** (63%) | 12 | 12 | 3 | 1 |
| panel L rich | 500 | 359 | **104** (74%) | 19 | 12 | 2 | 4 |
| panel L original | 499 | 382 | **82** (70%) | 17 | 14 | 3 | 1 |
| panel L CF1 | 500 | 344 | **108** (69%) | 18 | 21 | 5 | 4 |

Never-lifted is the dominant failure in every endpoint, and it accounts for 22 of the 23 extra rich failures on
panel L (104 vs 82). The regression is a grasp regression.

## How never-lifted episodes fail (panel L rich, end-effector site to SquareNut_handle_site)
| Class | n | Distance at first close, median [IQR] | Closest approach, median [IQR] | Never closed |
|---|---|---|---|---|
| success | 359 | 1.3 cm [0.9, 1.8] | 0.8 cm [0.5, 1.2] | 0 |
| never lifted | 104 | 2.5 cm [1.5, 4.3] | 2.0 cm [1.1, 3.2] | 4 |
| dropped | 19 | 2.1 cm | 1.2 cm | 0 |
| tipped | 12 | 2.3 cm | 1.8 cm | 0 |

The gripper reaches the handle region and closes, but about twice as far from the handle as in successful episodes:
a grasp-precision failure with a continuous, per-episode measure (distance at first close). This is the kind of
single measurable mechanism behind the successful head-scaling edit of Mirani (Nov 2026). Because panels K and L were
inspected here, any edit derived from this measure must be confirmed on a new panel.
