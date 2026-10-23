# Paired progress-controller qualification v1

Prospective lock, after successful G0 diagnostics and before any bulk collection.
This is TRAIN controller engineering, not evaluation of a learned policy.

Eight lexicographically first Square TRAIN demonstrations. Replay recorded human
actions from each original initialization and retain first states with three
successive native grasps and nut height at least4cm /10cm above settled height.
Settled height is median source nut height in frames10:min(30,close_index).
At most300 prefix actions; no substitute episodes if a source condition is absent.
These sixteen cases test existing partial progress. No-grasp behavior inherits
the unchanged qualified v5 controller and is covered by routing unit tests.

For each state, replay the same action prefix separately before both continuations.
Require full-state error<=1e-10 and pixel-exact takeover RGB. This restores physics
and OSC/controller history through execution, rather than assuming flattened
MuJoCo state encodes all controller memory. No learned policy used in qualification.

Reset arm uses original Corrector. Progress arm keeps a stable grasp, starts
secure_lift below10cm or carry above10cm, and finishes release when centered,
upright and seated. A native-success state may retreat. Otherwise it uses the
original approach. Controller trajectories and native action bounds unchanged.
No new state input enters LeWAM. Every continuation, failure and video retained.

Each continuation has total400 actions INCLUDING prefix. Strict completion is
three consecutive native successes with no grasp, >=12 open actions and hand
distance>8cm. Qualification requires all16 source cases, >=12 progress completions
and >=14 progress continuations retaining grasp during the first20 post-takeover
actions until native success. Reset performance is a descriptive paired reference,
not a selection threshold. No thresholds change after results. This gate precedes
the distinct30-pairs/20-TRAIN-start bulk-data gate and human review.

Bound: oneL40S/8CPU/16GiB, function1920s+startup600s, subprocess1860s, no retries.
Reserve$1.72 requested-resource upper estimate in the diagnostics allocation;
overhead remains separately reserved. Serialize after diagnostic worker and shut
down the exact new app. No bulk collection or training auto-submitted by this job.
