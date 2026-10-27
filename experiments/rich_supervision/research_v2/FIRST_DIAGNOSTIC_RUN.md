# Information bottleneck diagnostic v2 — prepared, not authorized for paid execution

Run identity: `lewam-information-diagnostic-20261027-v1`. This is a new scope,
not another retry of any `rss-mechanism-*` run. The previous gate stays unmeasured.
No policy fit or rollout is claimed by this document. The local feature-cache and geometry/stage/corrective-action readouts are now complete; see `INFORMATION_PROBES_REPORT.md`. Component-wise gradients and policy utility remain unmeasured.

2026-10-27 update: a separately bounded **local** native preflight passed;
see `LOCAL_PREFLIGHT_REPORT.md` and `local_preflight_contract.json`. It used four
TRAIN windows and exactly one recorded simulator action, with no policy update,
probe fit or cloud job. This does not complete the full information diagnostic
below or establish full RSS worker / paid-worker / cloud-readback parity. No
paid run is requested merely to repeat the completed local checks.

## Inputs and scope

Use the original Square TRAIN inventory and source model, not confirmation data.
The source checkpoint SHA-256 is
`9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`;
its configuration SHA-256 is
`44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b`.
Read existing artifacts from the dedicated `lewam-rich-supervision-storage`
Volume only. Fetch paths/hashes from the preserved RSS records and preparation
manifest; never guess paths from fresh initialization identifiers.

The local audit saves a deterministic split of the 120 original TRAIN episodes
into 72 fitting, 24 development and 24 audit episodes, keeping exact duplicate
source groups together. All may have been seen during source pretraining.
Corrective subsets inherit these groups; no takeover/window can cross them.
Use at most 12 evenly spaced eligible starts per source case. Ordinary and
corrective windows remain separately identified, with the same normalization.

## Preflight first

The native stage must verify source/config/dataset hashes; deterministic device,
normalization and flow-noise settings; actual loader tuple structure; causal
history/actions and terminal masks; source checkpoint reload; feature hook cleanup;
nonzero expected gradients; zero disabled-auxiliary gradient differences; and
persistent artifact readback. A tiny simulator round trip is a distinct preflight
item, not part of the later zero-action offline measurement. Its exact action count
and cost must be declared in the final approved execution contract.

No full cache extraction begins until this miniature path succeeds. No policy
optimization is performed. The only fit during the diagnostic is a small readout
trained on cached TRAIN representations; it never produces a deployable policy.
The synthetic CPU checks already in this implementation do not substitute for
this real-data native preflight.

## Measurements after preflight

Capture source trunk feature maps, 32-keypoint/64-coordinate bottleneck,
pre-projector features, projected latents and transformer states with fixed
preprocessing. Retain spatial summaries and their exact definition in cache
metadata; never silently average different feature stages into the same input.
Run the model once per explicitly declared window/noise condition; ensure feature
hooks do not change forward values, gradients or RNG. Cache hashes bind encoder,
checkpoint, preprocessing, camera, history, normalization, split and code revision.

Read out geometry, orientation, grasp/task stage and corrective action targets with
linear and small nonlinear probes. Use TRAIN-only scaling and development-only
selection, score audit once, and report per-episode/per-coordinate errors and
support. Classification labels use separate calibrated classification metrics;
the implemented generic continuous-target probe must not label regression MSE as
phase accuracy or macro-F1. Add mean/persistence and privileged state diagnostics.

Measure component-wise ordinary/corrective action gradients at identical flow
noise/time, then dynamics/regularizer contributions separately. Raw cosine and
norms do not establish optimizer displacement or task causation. No policy update,
new correction collection or confirmation outcome is allowed in measurement.

## Cost and stop conditions

`first_stage_scope.json` separates preflight, cache preparation and reporting;
policy fits and scored evaluations are zero. `profile_template.json` has unknown
rates/timings. Fill measured seconds per unit, measurement source, current hourly
rates, price date and startup/storage/egress before estimating. The estimator adds
25% contingency; unknown fields leave the total unknown, not zero.

Before any paid call, replace this preparation with an immutable exact work/count/
timeout contract and a fresh explicit spend cap. There is no current approval or
launcher. Stop after one failed native preflight; preserve it and diagnose locally.
A successful diagnostic ends in a report and a costed recommended next pair,
not an automatic fit. Any incomplete measurement remains unmeasured.
