# Next bounded preparation: reduce corrective-loss weight

Status: proposed, not launched. The [completed buffer diagnostic](../PROJECTOR_BUFFER_RECOVERY_REPORT.md) found no rescue from restoring inference statistics. All four point estimates declined; the original-rich restoration interval included zero. Do not repeat the completed buffer diagnostic.

## Question and one changed factor

Does reducing the corrective microbatch's contribution preserve ordinary behavior while allowing corrections to help? The earlier fixed-TRAIN gradient diagnostic found corrective-action gradient norms about 7.6–10.8 times ordinary norms. That motivates one prospective coefficient, **0.1**, rather than a development-selected sweep. This coefficient is a hypothesis, not an established optimum; the earlier action-gradient ratio does not calibrate the full native objective exactly.

Use the existing training recipe with `ordinary_native_objective + 0.1 × corrective_native_objective` whenever a corrective microbatch is scheduled. Apply 0.1 to the entire corrective native objective, not just its action term. Keep projector statistics adapting normally during training and use the resulting statistics at evaluation. Do not simultaneously freeze normalization, change encoders, add pretraining, enlarge the model, or change data exposure.

## Preparation before execution

1. Add the coefficient to a new versioned runner without editing the frozen pilot sources. Require exact output/loss/gradient parity at coefficient1 on fixed native synthetic batches, and unchanged ordinary-only behavior. Verify corrective coefficients affect only the intended loss contribution and preserve ordinary RNG, data order, masks, history acknowledgments and normalization.
2. Freeze two new arms: original-rich-weight0.1 and history-rich-weight0.1, each initialized from the same source checkpoint with adaptation seed7. Reuse the same fit-only72 ordinary episodes and113 correction traces, 10 complete passes,26,600 optimizer updates,106,400 ordinary examples and77,910 corrective examples. Keep optimizer, clipping, crop, history path and pass10 endpoint fixed. Record all hashes and examples; never touch audit labels.
3. Preserve the completed ordinary controls (34/48 original,35/48 history), unit-weight rich controls (16/48 and11/48), and frozen reference43/48. Do not rerun these controls. A recipe/implementation mismatch discovered in preparation invalidates reuse and stops this proposed scope rather than silently adding fits.
4. Freeze one machine-readable execution contract after native preflights and resource measurements. Prospective maximum: two local fits and two48-case evaluations (96 rollouts), zero paid spend, no retries or extra coefficients,2h per fit and1h per evaluation plus10min shutdown grace per call,50GiB free-space minimum. Use the tested supervisor and preserve failed/partial work. This proposal alone launches nothing.

## Interpretation and stop rules

Report weight0.1 versus unit-weight rich, matched ordinary and unchanged frozen reference for both architectures, with paired episode-grouped intervals and all outcomes visible. The same24 development starts/two flow seeds have now been reused repeatedly; disclose this and do not call the result independent confirmation.

A useful development screen should clear both the existing rich-minus-ordinary +5 percentage-point target and a proposed source-retention guardrail of no more than5 percentage points below frozen (at least41/48 on this panel). These are prospective criteria for this new control, not retroactive criteria for old experiments. Passing would justify independent adaptation seeds and fresh locked confirmation, not a success claim. Failure should stop this coefficient/recipe line rather than trigger an unbounded sweep.

Ordinary continuation itself remains below the source reference. Even an improvement over the losing rich baseline may therefore be insufficient. A separate retention intervention may still be needed; it must not be bundled with this coefficient change. Spatial encoder, embedding and larger-capacity experiments remain open, separately controlled factors after a stable adaptation control is available.
