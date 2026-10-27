# Corrective transitions and source populations — development audit

**The pooled visual gain survives descriptively after takeover, but is smaller
and uncertain against the strongest relevant controls.** Of 444 development
windows in the prior action probes, **277 are frozen-policy prefix rows** and
only **167 are actual corrective rows**. They must not be treated as 444 expert
corrections. No earlier action score was changed.

On the 167 post-takeover rows, visual-plus-history normalized MSE is **0.0829**,
versus **0.0901** for matched history-only residual ridge and **0.0936** for
persistence: reductions of **8.0%** and **11.5%**. Episode-paired descriptive
intervals for both reductions include zero. Against the pooled-development-selected
history-only MLP (0.1225 here), the reduction is 32.4%; choosing only that comparator
would overstate the evidence relative to the stronger controls in this subgroup.

![Fixed probes before/after takeover and by source/transition](action_transition_evidence/transition_results.png)

## Measured breakdown

All numbers are equally weighted source-episode means within each subgroup, on
the same fitting-derived action scale. Rows and episodes overlap across subgroup
families; the subgroup means are not additive. Lower MSE is better.

| Development subset | Rows / episodes | Persistence | History ridge | History MLP | Visual + history ridge |
|---|---:|---:|---:|---:|---:|
| All previously reported rows | 444 / 24 | 0.1605 | 0.1473 | 0.1236 | 0.0895 |
| Frozen-policy prefix | 277 / 24 | 0.2125 | 0.1903 | 0.1202 | 0.0932 |
| First 11 steps from takeover | 33 / 24 | 0.1299 | 0.1170 | 0.1934 | 0.1092 |
| Later corrective continuation | 134 / 24 | 0.0926 | 0.0936 | 0.1123 | 0.0859 |
| All actual corrective rows | 167 / 24 | 0.0936 | 0.0901 | 0.1225 | 0.0829 |
| Post-takeover, shared-success sources | 131 / 17 | **0.0591** | 0.0639 | 0.1189 | 0.0643 |
| Post-takeover, progress-only sources | 36 / 10 | 0.1318 | 0.1144 | 0.0981 | **0.0941** |
| Post-takeover, physical-stage transition | 31 / 19 | 0.0934 | 0.0886 | 0.0857 | **0.0808** |
| Post-takeover, physically stable | 136 / 24 | 0.0780 | 0.0752 | 0.1212 | **0.0697** |
| Post-takeover, sharp action change | 16 / 12 | 0.5498 | 0.4919 | 0.6190 | **0.4425** |
| Post-takeover, smooth action change | 151 / 24 | **0.0181** | 0.0245 | 0.0482 | 0.0242 |

The shared-success row contains **26 development cases**, not the entire historical
131-case population; its 131-window count is coincidental. Progress-only contains
11 development cases, not all 59 historical progress-only cases. Ten source
episodes support its 36 post-takeover windows.

The most promising descriptive signal is at **sharp action changes**: visual
features beat matched ridge by 10.0% and persistence by 19.5%, but this rests on
just 16 windows. Smooth corrective actions favor persistence. Physical-stage
transitions show only a small gain versus the history-only MLP: 0.0049 MSE,
interval [−0.0030, 0.0158]. Thus the evidence does not establish broadly better
handling of difficult physical transitions.

Progress-only cases improve over matched ridge and persistence, but barely over
the MLP (4.1%, interval includes zero). Shared-success cases do not beat persistence.
These differences are descriptive, not a causal comparison of the two source
populations or proof that adding the 59 cases will help policy training.

## Integrity finding: geometry/stage label timing

The v1 cache producer iterated current then previous scenes but assigned the second
entry as the current target. Its geometry/stage targets therefore came from **t−1**,
and its geometry persistence baseline came from **t**. A direct native-state
check on these 444 development rows confirms **444/444 cached stage labels match
t−1**; 13 differ from the actual stage at t. Geometry reversal follows from the
same assignment in the producer.

Consequently the earlier geometry/stage report is retained as historical evidence
with a correction notice. It cannot support claims about correctly aligned
current-state information or causal geometry persistence. This error does **not**
affect the action targets, previous-action values, visual representations or the
reproduced incremental-action scores.

The producer now explicitly reads previous then current scenes through
`causal_target_labels`, with a regression test that distinguishes their values.
Future contracts are versioned `lewam-information-cache-v2`, with a new run ID.
No full corrected cache or new geometry/stage readout was produced here. Old
artifacts remain untouched, and the frozen Step 1 manuscript is unchanged.

## Protocol and validation

Definitions were saved before subgroup scoring: prefix is strictly before takeover;
onset includes takeover through takeover+10; continuation follows. Physical
transition means any change in the exclusive ungrasped/grasped/raised/on-peg stage
over saved states t−2 through t+2, clamped at trace boundaries. These retrospective
labels are diagnostic only and never enter probe inputs. Sharp action changes
exceed the **fit-only 75th percentile** of the action-change norm in standardized
coordinates; all remaining changes are called smooth.

Only the previously selected three readouts were reconstructed, because their
weights were not saved in the prior run: visual residual ridge alpha=100, matched
history residual ridge alpha=100 and history absolute-action MLP64. All per-episode
scores reproduce within **1e−10**; no hyperparameter or representation search.
Their parameters and row predictions are now saved outside Git for reuse.
Fitting still uses the original mixed prefix/corrective fitting population; this
is a subgroup evaluation, not post-takeover-only retraining.

The first local reconstruction stopped at this parity guard because it subtracted
float32 targets before converting to float64. Its failure and source snapshot are
preserved. A versioned second attempt matches the original float64 calculation;
only that attempt proceeded to native labels and subgroup scoring. No cloud retry
or policy training occurred.

All 37 development trace hashes and the source dataset hash were checked before
restoring saved simulator states. **Zero simulator actions, scored rollouts,
policy optimizer updates, audit scores or cloud jobs.** The physical-label pass
does construct a local simulator and restore/render states; that is distinct from
executing actions. Tests: **251 passed, 10 documented skips**; frozen-paper audit
passed. The full corrected cache pipeline remains pending native execution.

Intervals are episode-paired bootstrap descriptions conditional on development-
selected readouts. They do not adjust for selection or multiple subgroups and are
not fresh confirmation. Repeated source episodes and pretrained-source exposure
remain limitations.

## Next steps

1. **Stress action-history robustness on actual corrective rows.** Reuse the saved
   readouts and predictions. Test missing, delayed and fit-scaled perturbed previous
   actions, with the sharp/smooth and source cuts fixed. Retain persistence and
   both learned controls. Do not select new models from these subgroup outcomes.
2. **Repair label evidence before more geometry/stage conclusions.** Produce a
   separately versioned, correctly timed label set and an explicitly post-takeover
   sampler. Reuse verified feature arrays where possible; do not overwrite old
   caches or use the old audit outcomes for adaptive selection.
3. **Complete fixed-TRAIN component gradients.** Check corrective/ordinary action,
   dynamics and auxiliary gradients with identical flow draws and unchanged policy
   weights. Record the prefix/correction boundary in every batch.
4. **Only then define a matched policy pilot.** Action-history conditioning or
   residual prediction remains a candidate, not an established remedy. Require
   identical architecture/inputs/exposure for ordinary versus richer supervision,
   a frozen reference, and later fresh multi-seed confirmation. No larger model
   or paid run is justified automatically by these exploratory results.

[Frozen subgroup contract](action_transition_evidence/contract.json) ·
[All subgroup results](action_transition_evidence/results.json) ·
[Native timing audit](action_transition_evidence/stage_timing_audit.json) ·
[Evidence and validation](action_transition_evidence/validation.json).
Large readout parameters and predictions remain under
`artifacts/research_v2/action_transition_v2/`; the failed attempt is retained under
`action_transition_v1/`. Do not repeat the completed subgroup analysis as pending.
