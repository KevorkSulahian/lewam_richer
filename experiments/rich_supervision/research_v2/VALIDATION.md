# Research v2 implementation validation

Initial implementation completed 2026-10-27. The results below describe that
earlier software milestone; the subsequent real-data local CUDA/simulator
preflight is recorded separately in `LOCAL_PREFLIGHT_REPORT.md`.
This was a local software/preparation milestone, not a
completed research study. No paid cloud job, native simulator action, real-data
model inference, deployable policy fit or new task-success evaluation was run.

| Check | Result | Limit |
|---|---|---|
| Full lightweight suite, explicit `tests/rich_supervision` scope | 234 passed, 9 skipped | Torch-dependent modules are unavailable in the existing audit environment. |
| New contract/probe + Torch model tests in isolated CPU environment | 21 passed | Synthetic images, targets and random model weights; not simulator/GPU validation. These include the same 12 contract/probe tests from the lightweight suite, not 21 additional independent tests. |
| Original native LeWAM objective versus disabled research wrapper | Exact action/world objective equality under controlled RNG | Checked on synthetic CPU inputs, eval mode; full native data/optimizer replay remains a preflight requirement. |
| Auxiliary disabled path | Exact repeated native gradients despite changed/invalid unused targets | Enabled head/backbone gradients verified separately. |
| Spatial readout / logical views | Keypoint, channel and grid shapes; grid order, history-mask expansion, gradients and strict checkpoint reload passed | Real scene/camera restoration and preprocessing parity remain pending. |
| Sensor fusion | Exact zero-initialized baseline, padded-frame masking, causal per-timestep behavior and nonzero adaptation gradients passed | Proposed 16D robot channel availability/alignment is unvalidated. |
| Frozen encoder | Backbone weights nontrainable and buffers unchanged; projector trainable | No claim of held-out efficacy. |
| Cache/readout safeguards | Stale configuration/hash, duplicate rows, target leakage declarations, changed audit labels and invalid data checks passed | Correct declarations still require producer-side causal alignment verification. |
| Saved source inventory | 131 joint successes, 190 progress successes, 59 extra successes; exact paired state/RGB identities and saved restoration flags checked | Reuses saved collection evidence; no new native restoration. |
| Step 1 freeze | All submission-candidate source/PDF/receipt hashes match | The paper remains unsubmitted. |
| Cost/selection | Unknown cost remains null; no launch authorization; confirmation selection and receipt replacement rejected | Cost estimates are not invoices; no new spend cap exists. |

CPU tests used real Torch, torchvision, stable-pretraining and native LeWAM
modules, without replacing those modules with test stubs. Dependencies were
installed into `/tmp/lewam-research-tests`; the lightweight `.venv`, simulator
pins and native source files were not changed. The isolated environment initially
lacked transitive import dependencies; those were installed before the final
passing run. This was a test-environment setup issue, not a cloud retry or a
scientific preflight outcome. Exact CPU test packages are recorded in
`requirements-cpu-tests.lock`; that file is not a supported CUDA/simulator lock.

## Feature-probe milestone

The TRAIN-only feature producer and information probes are now complete; see
`INFORMATION_PROBES_REPORT.md`. The standard lightweight suite passed 247 tests
with 10 Torch-dependent skips, and 26 targeted cache/program/model tests passed
in the native environment. A broader optional native-suite run passed 276 tests
with one skip and one failure because its miniature environment lacks
`stable_worldmodel`; that missing optional package is not a cache/probe failure.
The real 72-window producer smoke and full 3,720-window cache passed schema,
hash, causal alignment and unchanged-weight checks. No policy efficacy was tested.
A paid execution path would still require an exact scope and fresh concrete spend cap.

Keep the completed negative paper, all old source attempts, failed mechanism
receipts and consumed authorizations unchanged. No automatic retry, sweep,
checkpoint promotion or next-stage submission is implemented.
