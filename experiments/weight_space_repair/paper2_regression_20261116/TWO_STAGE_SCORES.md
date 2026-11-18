# Two-stage scores: lifting the nut, then success once lifted (2026-11-18; saved traces only, $0)

Suggested by the user: split success = P(lift) x P(success | lift) to see where each policy and edit gains or loses.
Source: `failure_modes.json` (panels K and L, unedited + CF1) and `failure_modes_K_edits_part{1,2,3}.json` (all 18
edited panel-K endpoints), summarised by `funnel.py` -> `funnel_results.json`. Lift = nut more than 2 cm above its
start at any point. Post-lift failure classes as in FAILURE_MODES.md.

## Unedited checkpoints
| | Success | Lift | Success given lift | Never lifted |
|---|---|---|---|---|
| panel L original (499) | 76.6% | 83.6% | 91.6% | 82 |
| panel L rich (500) | 71.8% | 79.2% | 90.7% | 104 |
| panel K original (299) | 74.6% | 83.9% | 88.8% | 48 |
| panel K rich (300) | 69.0% | 80.3% | 85.9% | 59 |

Panel L: the regression is almost entirely in lifting (−4.4 pp lift, −0.9 pp once lifted). Panel K: about two thirds in
lifting (−3.6 pp) and one third after (−2.9 pp). Once lifted, only 8-14% of episodes fail, so a perfect post-lift fix
would gain at most about 7-11 pp; the larger target is the ~20% of episodes that never lift.

## Every edit (panel K rich source, 300 starts; unedited rich: lift 80.3%, success given lift 85.9%)
| Endpoint | Success | Lift | Success given lift |
|---|---|---|---|
| rich E #1 / #2 / #3 | 68.0 / 69.7 / 72.0 | 78.3 / 80.3 / 81.0 | 86.8 / 86.7 / 88.9 |
| rich F #1 / #2 / #3 | 68.0 / 69.7 / 66.7 | 77.0 / 79.3 / 78.3 | 88.3 / 87.8 / 85.1 |
| LLM edits, mean of 6 | 69.0 | 79.0 | 87.3 |
| their random controls, mean of 6 | 68.1 | 78.5 | 86.7 |
| rich_E_r3 random control | 60.3 | 73.0 | 82.6 |
| C bias calibration / D gradient | 71.7 / 72.0 | 79.0 / 80.0 | 90.7 / 90.0 |
| panel L CF1 (vs rich 79.2 / 90.7) | 68.8 | 78.4 | 87.8 (tipped 21 vs 12) |
| original E #1 (original: 83.9 / 88.8) | 72.7 | 79.7 | 91.2 |

## Reading
- **No intervention raised the lift rate** (all 73-81% vs 80.3%): not the LLM edits, not random edits, not bias
  calibration, gradient adaptation or closed-form distillation. The stage that carries the regression was untouched.
- What small movement exists is after the lift: LLM edits +1.4 pp and C/D about +4 pp in success given lift, offset by
  equal or larger losses in lifting.
- CF1 left lifting unchanged and worsened post-lift handling (tipping 21 vs 12).
- The harmful random control (rich_E_r3_B0) loses in both stages (−7.3 pp lift, −3.3 pp after).
- For training: the rich checkpoint's deficit is grasp acquisition. Fine-tuning or editing aimed at the approach and
  closing (gripper-to-handle distance at first close: 2.5 cm in never-lifted episodes vs 1.3 cm in successes) is where
  the headroom is; the head screen against that distance found no head with a large effect.
