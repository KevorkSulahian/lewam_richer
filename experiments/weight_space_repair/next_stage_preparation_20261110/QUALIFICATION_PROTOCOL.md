# Next calibration: qualification before editor calls

Status: prepared, execution disabled. No new model/native run is authorized by
this file. The current +0.25 x-bias family is not qualified as reliably harmful.
This design must be frozen with exact sources, populations, candidate counts and
resource caps before execution. All numerical choices below are our proposals.

## Fixed questions

1. Is a declared perturbation reliably harmful on development starts?
2. Does assigning the retained original value restore the checkpoint exactly?
3. Can a blinded editor recover behavior while avoiding unnecessary healthy edits?

Keep these three claims separate. Exact inverse replay establishes implementation
correctness, not robust behavioral fault severity or editor ability.

## Development qualification design

Use both original and new FIT-rich checkpoint sources, with their existing hashes.
Exclude all states in exposure_inventory.json from an independent evaluation panel.
Previously exposed starts may be used only for explicitly labeled development.
Choose fixed development seeds and multiple matched flow draws before running.
Choose sample sizes using paired-discordance/precision calculations; do not choose
a count after observing success. Include source-pretraining exposure disclosures.

Candidate families, each requiring a separate fixed manifest: bias offsets in a
specified action coordinate; a specified permutation; selected-head suppression.
Freeze direction, magnitude, support, dtype and inverse before outcomes. Do not
search magnitudes indefinitely. Existing unqualified head suppression cannot be
promoted as a known fault. A family incompatible with edit constraints must either
be excluded or tested as an explicitly changed condition.

For each candidate, compare clean, perturbed and exact-restored copies on matched
starts/noise. Verify byte-exact restored tensors first and native no-op parity.
Measure paired harm, repairs/regressions, preservation and stage effects. Bootstrap
whole initializations when flow draws repeat. Record missing episodes separately.

Proposed acceptance rule to freeze prospectively: a harmfulness interval entirely
below zero and a practically meaningful predeclared loss, with multiplicity handling
across tested families/magnitudes. The meaningful loss and sample size are unresolved;
therefore this is NOT a launchable protocol. Report heterogeneity even if the mean
passes. If no candidate qualifies within the fixed attempt budget, close calibration
or redesign in a new condition rather than selecting a favorable small panel.

Fault selection uses development only. Healthy/fault editor audits and their fixed
patches then receive independently drawn evaluation starts. All copies use neutral
labels and identical evidence/tools. Freeze editor session count, model/effort,
transport, output-token limits and final validation before API calls. Use direct
API for future editor runs; no subscription fallback. No editor sees the private
fault key or clean reference unless that easier condition is explicitly declared.

## Event evidence specification

Implemented now: exact command-band transition indices and native terminal outcome
from saved traces, with generating-policy identity and trace hashes. The ±0.5 band
is a descriptive threshold, not an estimate of grasp or physical aperture.

Still to implement/qualify before mechanistic inference:

- Contact: identified object/finger geom pairs and simulator contact semantics.
- Grasp: explicit proxy combining qualified contacts/relative configuration;
  disclose proxy errors and distinguish a command from actual contact.
- Lift/loss: object pose relative to table/hand with units, threshold/hysteresis,
  time alignment and independently checked examples.
- Placement/insertion: object-to-peg geometry and native task predicate; visual
  proximity alone cannot establish placement.
- Release/retreat: actual contact/aperture/hand pose events, not gripper sign alone.

Store pre-action observation/state and post-action event separately. Saved flattened
states require a verified model/state mapping before geometry extraction; do not
reinterpret indices by guess. Passive event reconstruction may require a separately
bounded native state-replay scope. It must not advance the simulator or select edits.
A future causal branch additionally needs policy history, action-buffer contents and
flow RNG state, followed by exact no-op replay qualification.

## Stop and resource rules

New contract must bind seeds, excluded state hashes, all checkpoint/config/data/code
hashes, candidate count, native episode/call limits, per-episode/total time, immutable
outputs, stop rules and missing-data policy. No silent retry or replacement start.
No existing budget reservation authorizes a new API call. Paid work needs scope
and spend authorization; current preparation is $0 and performs no inference.
