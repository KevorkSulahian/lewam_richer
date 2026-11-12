# Saved-trace audit: why rescue and regressions diverged

The current oracle is not executing its intended alignment–release sequence on the original checkpoint's selected cases. All four spend60 actions in alignment without entering release. The single rescue happens67 actions after the ordinary policy resumes. The strongest next hypothesis is therefore **a trigger that interrupts genuine descent, combined with an alignment controller that can lose grasp without stopping**. This is a behavioral/controller hypothesis, not a localized neural mechanism or a validated replacement intervention.

This retrospective audit covers all six selected cases and all three distinct arms from the completed enriched screen. No new model inference, simulator action, fitting or paid/API/subscription call was made. All90 underlying artifact hashes were verified. Earlier exact replay/prefix verification remains in the parent report. The interrupted original034 remains unknown and is outside this selected-case audit.

![Aligned saved trajectories](trajectories.png)

Each curve ends at recorded success or the400-action horizon. Time0 is intervention onset; the dotted line at60 marks its maximum duration. Distance is horizontal nut-to-peg distance; height is relative to each episode's initial nut height, not distance above insertion target. Grasp is the simulator's contact-based indicator, not the gripper command. The plot displays the final25 pre-trigger actions and the full post-trigger interval, with common scales. It does not extrapolate successful trajectories.

## What actually happened

Times below are **completed action counts**, except trigger, which is the zero-based index of the next action. Thus trigger200 is immediately after200 completed actions. “First grasp false” can be transient; it does not imply permanent loss.

| Case | Baseline outcome | Full-oracle phases | First post-trigger grasp false | Oracle outcome |
|---|---|---|---:|---|
| Original051 | Fails400; remains grasped | 60alignment; policy resumes at260 | 210 | Succeeds327, after policy resumes |
| Original055 | Succeeds170 | 60alignment; policy resumes at176 | 151 | Fails400 |
| Original059 | Fails400; remains grasped | 60alignment; policy resumes at181 | 270 | Fails400 |
| Original063 | Succeeds161 | 60alignment; policy resumes at172 | 128 | Fails400 |
| Rich007 | Fails400 | Only2alignment actions before horizon | Never observed | Fails400; opportunity truncated |
| Rich030 | Succeeds256 | 11alignment +7release; no policy resumption | 226 | Succeeds228; preserves success |

**Original051 rescue:** baseline remains grasped and never reaches `on_peg`. The oracle's grasp indicator first becomes false10 actions after intervention begins, despite its closed-gripper command. It never executes programmed release. After the60-action teacher interval, the policy resumes, and the on-peg indicator first becomes true at327. Release-only fails. The complete intervention branch causes a different successful outcome, but the record does not isolate alignment, contact disruption, subsequent policy recovery or their interaction as the essential ingredient. It does not demonstrate a successful standalone teacher insertion.

**Original055 and063 regressions:** both baselines would complete within the60-action teacher interval:54 and49 actions after triggering. Under the oracle, grasp becomes false after35 and16 teacher actions; neither enters release or reaches on-peg. Original055 ends34.8mm from the peg and063 ends63.2mm away. Release-only also breaks055, but063 eventually succeeds under release-only at285. Thus the damage is case-dependent; premature opening alone cannot explain both full-oracle regressions. Grasp loss is shared with the rescued case, so it is not itself a separator of benefit.

**Original059 persistent failure:** grasp remains true throughout all60 teacher actions, and the controller never enters release. After ordinary policy resumes, grasp first becomes false at270; the final XY error is9.0mm but the nut is not on-peg. Better horizontal proximity alone is insufficient evidence of insertion. The traces do not establish whether orientation, vertical geometry, contact or another condition blocked release.

**Rich030 successful preservation:** the teacher does reach release after11alignment actions, and success follows after7release actions. Release-only fails. This is evidence that alignment before opening can matter in this specific already-successful start. It is not a repair of a baseline failure or evidence of population improvement.

**Rich007:** two teacher actions cannot evaluate the intended60-action sequence. This remains a measured failure under the fixed horizon, with inadequate intervention opportunity; no retrospective extension was made.

## The trigger's “stall” assumption is too weak

The implementation tests the absolute difference between the first and last horizontal distances in a20-sample window. It does not test vertical progress, total motion, or whether horizontal distance stays nearly constant throughout the window. All20 samples must be grasped/off-peg and within30mm horizontally; final height must exceed40mm above initial height.

| Case | Height change over trigger window (mm) | XY endpoint change (mm) | XY range within window (mm) |
|---|---:|---:|---:|
| Original051 rescue | +1.94 | −4.96 | 8.92 |
| Original055 regression | −33.18 | −1.79 | 15.15 |
| Original059 persistent failure | −31.80 | −2.64 | 20.95 |
| Original063 regression | −28.90 | −4.77 | 4.77 |
| Rich007 truncated failure | −16.25 | −3.00 | 18.88 |
| Rich030 preservation | −27.49 | −3.55 | 9.95 |

The rescued case was approximately level over this window. Both harmed successes were descending by roughly29–33mm, yet were classified as eligible for intervention. This gives a concrete hypothesis: avoid interrupting ongoing descent and require persistent lack of task progress before intervention. However, the persistent failure059 was also descending, and this comparison was discovered after seeing outcomes. **No threshold was fitted, no revised detector was validated, and no sensitivity/specificity or improvement is claimed.** A useful rule may need to wait for descent to stop rather than permanently excluding descending failures.

## Teacher implementation explains what needs instrumentation

In `placement_oracle.py`, the transition to release requires horizontal error<12mm AND angular error<0.15rad AND (pose distance<12mm OR at least28alignment ticks). The28-tick clause is not an unconditional timeout. The teacher continues alignment until60 actions if the other requirements never hold. During alignment it commands a closed gripper, recomputes its target from the current nut/end-effector transform, and has no explicit grasp-loss abort/recovery transition. It also chooses the target quarter-turn orientation at entry and retains it.

The four original cases' phase logs establish that release was never executed. They do not identify which geometric condition remained unmet. The existing stages omit angular/pose errors and individual transition booleans, so claiming a specific orientation bug would exceed the evidence. Contact loss is recorded, but contact force and the exact mechanical failure are not established by the sampled images.

## Concrete next experiment design — proposed, not launched

1. **Instrument the unchanged teacher first.** Log pre-action horizontal error, pose distance, angular error, each release-condition boolean, grasp state, phase transitions, and commanded versus observed motion. Verify indexing and units in local synthetic tests. Preserve current outputs and all historical results.
2. **Separate the hypotheses.** A future frozen comparison should distinguish a progress-aware trigger with the old teacher from teacher safeguards under the old trigger, and their combination, each with matched unchanged-policy and release controls. This avoids attributing an improvement to whichever component changed simultaneously. Candidate safeguards include relinquishing control on lost grasp and an explicit nonconvergence exit; these are proposals, not established fixes.
3. **Freeze opportunity and sampling before outcomes.** Define a minimum remaining action budget for the intended intervention and report late triggers as a separate stratum without extending horizons. Choose new development/assessment starts prospectively; all six audited cases are now exposed diagnostics. Do not present a rule tuned on them as independent validation. Keep preservation and paired-benefit coverage requirements.
4. **Only then revisit weight-space compilation.** A stateful privileged controller that needs contact, pose and phases is not automatically representable as the current static XY head edit. First establish a safe correction, then whether the policy's own inputs/features identify benefit, then a compatible target and independent edited-policy evaluation.

For Paper2, this adds a concrete failure analysis: apparent horizontal stagnation can coexist with productive descent; a nominal insertion teacher can remain in alignment and lose grasp; a delayed rescue can depend on policy continuation. These are supported behavioral findings. They do not yet establish a neural circuit, a successful LLM edit, or a positive natural weight-space repair result.

## Evidence and reproduction

Run `../artifacts/research_v2/native_runtime/bin/python experiments/weight_space_repair/enriched_oracle_20261112/trace_audit/analyze.py` from the repository. The script reads saved files only. [Machine-readable metrics and hashes](results.json) preserve every case/arm, phase, event and sampled state. [Validation receipt](validation.json) records independent arithmetic checks and figure review.

Six contact sheets are stored outside Git in `/home/hero/lewam_richer/artifacts/research_v2/enriched_oracle_trace_audit_20261112/`. All were inspected. Images at trigger,+15,+30,+60 are capped at each episode's end and labeled with actual completed actions; repeated final frames are not further execution. The final column compares outcomes at different times, not matched elapsed time. See [rescue051](/home/hero/lewam_richer/artifacts/research_v2/enriched_oracle_trace_audit_20261112/original_051_frames.png), [regression055](/home/hero/lewam_richer/artifacts/research_v2/enriched_oracle_trace_audit_20261112/original_055_frames.png), [regression063](/home/hero/lewam_richer/artifacts/research_v2/enriched_oracle_trace_audit_20261112/original_063_frames.png), [persistent059](/home/hero/lewam_richer/artifacts/research_v2/enriched_oracle_trace_audit_20261112/original_059_frames.png), [late rich007](/home/hero/lewam_richer/artifacts/research_v2/enriched_oracle_trace_audit_20261112/rich_007_frames.png), and [preserved rich030](/home/hero/lewam_richer/artifacts/research_v2/enriched_oracle_trace_audit_20261112/rich_030_frames.png). These are local workspace links, not remotely hosted images.
