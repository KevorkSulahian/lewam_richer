# Saved Square failure diagnosis

Authorized by the user's “ok let's do that” after proposing an inspection of
grasping, alignment, placement and release failures. No training, model inference,
new scored rollout, checkpoint selection, TEST inspection or correction-data fit.

Population: all600 existing validation recordings:480 from
`square-score-20261023-v1` plus120 original pass120/execute5 references.
There are30 distinct validation starts, two action-noise seeds and one original
training initialization per arm. Primary focus: the ordinary pass120/execute5
policy's12 failed recordings across10 distinct starts. Keep every outcome.

Run `square-failure-audit-20261023-v1` restores only saved states, using the
matching per-episode source XML, native robosuite1.5.1/MuJoCo3.8.1 and the existing
inverse-Euler cached-geometry restoration used in Square's earlier diagnosis.
Square's lite_physics=False still uses Euler integration; do not apply the older
Tool Hang helper's lite_physics=True guard. No recorded actions are executed.
Reproduce every saved native success flag before interpreting phase features.
Preserve source/checkpoint/trace/video/XML/split hashes and restoration failures.

Native observations: two-finger grasp contact, `on_peg`, hand-to-nut distance and
native success. `on_peg` is a broad3cm per-axis XY/height region, not a precise
physical insertion annotation. Native success additionally requires hand retreat
(`1-tanh(10*distance)<.6`, roughly4.24cm). A hand-near category does not prove a
failure to open the fingers. Pose and action descriptors are diagnostics only.

Exclusive stage labels, success first: peg region with hand remaining near;
peg region reached then lost; nut raised and near peg but unfinished; lost hold
and returned low away from peg; raised but never near peg; sustained finger
contact without raise; no sustained grasp or raise. “Raised” means4cm above the
saved initial nut-root height, “sustained” means3 consecutive20Hz observations;
return-low means final10 observations at most1cm above initial with no grasp.
Report2/4/6cm sensitivity. These are descriptive post-study thresholds, not native
task stages or causal labels; leave alignment/insertion ambiguity visible.

Check restored rendered snapshots against compressed recorded frames for fixed
first-four validation starts and all primary failures, at first/middle/final
post-action states. Declare software-render differences explicitly; gate at
median RGB MAE<5/255 and at least90% below8/255, with native success exact for all
saved steps. A failed restoration gate stops dependent phase conclusions.

Compare new plan-boundary versus within-plan translation-command changes and
paired first100-action prefixes, shortened equally within each pair if either
recording ends earlier. Commands are dimensionless, not physical jerk. Larger
changes or phase shifts do not prove why replanning changed success. The same
noise index occurs at different physical times under different cadences.

CPU-only Modal audit: at most8CPU/16GiB for3600s (resource proxy<$0.75 excluding
startup/build/storage/egress, not invoice), GPU request absent, retries0. Resume
completed CPU feature extraction after infrastructure interruption without
repeating any policy work. Report/inspection can run locally from saved evidence.
Archive/read back, stop only this exact new audit app, commit/push milestones.
Final visuals: reconciled phase counts, paired behavior comparisons, all12
primary failure frame reviews and a filterable recorded-inference viewer.
Inspect representative saved frames; distinguish simulator labels, assistant
frame review and unresolved causal hypotheses. Validation traces/labels must
never be inserted into training or sold as independent expert corrections.
