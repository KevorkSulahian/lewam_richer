# Step 2: attention-head screen against grasp distance (pre-registered 2026-11-17, before any screen episode)

Motivation: FAILURE_MODES.md (most failures: gripper closes ~2x farther from the handle than in successes) and
Mirani (Nov 2026), who screened every head against one physical measure. Local, $0. User approved ("do 1 and 2").

## Edit family
Scale one action-stream attention head h of block b: multiply columns [48h, 48h+48) of `blocks.b.out_action.weight`
by s (the head's contribution to the action residual; bias untouched). 4 blocks x 4 heads = 16 heads. 9,216 entries
per head, inside the editors' limits.

## Screen (dev starts 0-23 only; env 814160000+i, flow 914160000+i)
33 policies: unedited rich, and each head at s = 0 (removed) and s = 2 (doubled). Each policy runs every screen start
once. Per episode: success; lifted (nut > 2 cm above its start); distance from the end-effector site to
SquareNut_handle_site at the first gripper-close command (action[6] > 0; episodes that never close score their
minimum distance); minimum distance.

Primary measure: paired difference in distance at first close (variant - unedited) over the 24 starts.
A variant is a **candidate** if its median paired difference is < 0, its lifted count is at least the unedited count
minus 1, and its success count is at least the unedited count minus 2. Candidates are ranked by mean paired difference.
If there is no candidate, step 2 stops here and the null is reported (no new panel).

## Combination and scale (dev starts 64-103 only)
From the ranked candidates take distinct heads (a head's better direction only). Combos: top-1, top-2, top-4 heads;
removed heads stay at s = 0; doubled heads use s in {2, 3}. At most 6 combos, each plus the unedited policy, run once
on the 40 starts. Frozen edit (HS) = most successes; ties -> fewer heads, then smaller scale. HS is evaluated on the new
panel whether or not it beats the unedited policy on these 40 starts.

## Confirmation: new panel M (contract committed before any panel-M episode)
500 fresh starts, env 816170000+i, flow 916170000+i (checked disjoint from every registry, panel and saved case).
Endpoints: A_rich, HS, HS_B0 = the same number of heads with the same scales at random (block, head) positions drawn
with seed 20261117000, excluding HS's heads. Tests (exact two-sided McNemar, Holm over two): H1 HS vs A_rich;
H2 HS vs HS_B0. Reported: repair and regression rates, never-lifted counts, distance at first close.

## Screen outcome (2026-11-17 ~22:30; 792 episodes, 0 errors; `head_screen_results.json`)
Unedited: 15/24 success, 18 lifted, median distance at first close 1.71 cm. Largest mean paired shift: b2h1x0 −0.30 cm
(median −0.10). All shifts are small relative to the 1.2 cm failure/success gap; success counts 12-19/24 are within
noise. 14 variants meet the (lenient) candidate rule. Ranked distinct heads, top 4: b2h1 removed, b2h2 doubled,
b3h0 removed, b2h0 doubled. Combos per the rule: C1 = b2h1x0; C2s = b2h1x0+b2h2xs; C4s = C2s+b3h0x0+b2h0xs, s in {2,3}.

## Combo outcome (2026-11-18 02:13; dev starts 64-103, 40 each, 0 error rows after recovery)
The first combo run lost the GPU at ~22:40 on 2026-11-17 (WSL; 35 CUDA error rows, preserved in head_combos/).
After a WSL restart, only (spec, start) pairs without a valid outcome ran in head_combos_v2/ (155 episodes; 85 valid
v1 outcomes reused, listed in RECOVERY.json; rollouts are deterministic).
Successes / lifted / fixed-broke vs unedited: base 29/34; b2h1x0 28/35 (4/5); +b2h2x2 28/34 (6/7);
**+b2h2x3 29/33 (6/6)**; 4-head x2 23/28 (5/11); 4-head x3 22/26 (5/12).
**Frozen HS = b2h1x0+b2h2x3** (most successes among combos). It ties the unedited policy on dev; per the rule it
would still be evaluated on panel M, which is held pending the user's go-ahead (~10 h, $0).
