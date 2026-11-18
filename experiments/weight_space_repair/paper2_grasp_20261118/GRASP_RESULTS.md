# Grasp sessions G1-G3: results (2026-11-18)

Run `artifacts/research_v2/paper2_grasp_20261118_v1`, launched after commit f7b79a6. 3/3 sessions completed, 0 retries,
0 warnings. Spend **$24.17** of the new $50 cap (G1 $8.01 / 20 calls, G2 $6.33 / 18, G3 $9.83 / 24; conservative upper
bound, not an invoice). Program total $62.19 ($38.02 under the first cap + $24.17).

## Endpoints: all three editors chose REVERT
| Session | Turns | Endpoint | Final candidate before REVERT |
|---|---|---|---|
| G1 | 20 | valid_unchanged (REVERT) | blocks.3 head 2 query rows x 0.25 (9,264 entries, L2 3.17) |
| G2 | 18 | valid_unchanged (REVERT) | the byte-identical edit (payload 771c03194bc4) |
| G3 | 24 | valid_unchanged (REVERT) | the same edit, after a 576-entry block-3 MLP edit (neurons 247, 468, 591) also failed |

**Convergence.** Three independent sessions found the same mechanism (block-3 head-2 attention routing: almost
entirely visual with the gripper open, action-based after grasping) and saved the byte-identical candidate
(identity 69b473fec799); G2 and G3 also tried 0.5 strength.

## What the checks showed for that candidate
| Evidence | Original | Edited |
|---|---|---|
| Development practice states (editor-chosen, 4) | 1 success, 2 lifted | 3 successes, 3 lifted |
| Held-out check 1 (H104-H111) | 6 successes, 6 lifted | 7 successes, 7 lifted (1 repair) |
| Held-out check 2 (H112-H119) | 8 successes, 8 lifted | 7 successes, 8 lifted (1 regression) |
| Unused practice states (G1: 12, G2: 14) | 8 / 10 | 8 / 10 |
Median close distance on held-out starts rose (1.56 -> 2.10 cm; 1.44 -> 1.83 cm): the edit did not tighten the grasp.
Editors' own conclusion (G2): one repair and one regression over 30 independent states, zero net gain; the
development improvement did not generalize.

## Reading
- With a held-out check and a revert option, **3/3 editors rejected their own development gains** (2 repairs, 0
  regressions on chosen states). In the pilot, without these, 6/6 practice gains were submitted and none replicated.
- The diagnosis is reproducible (identical edit three times), but the mechanism did not move task success or the
  grasp measure.
- No edit was submitted, so there is nothing to evaluate under the spec (reverted sessions alias A_rich).
