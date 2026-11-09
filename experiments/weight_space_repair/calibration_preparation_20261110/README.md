# Calibration preparation — 10 November 2026

Completed preparation only. No editor calls, simulator actions, training or paid jobs.

- `exposure_registry.json`: imported the 16 exposed discovery starts from the saved v5 private catalog, retaining initialization/noise seeds and state/XML hashes. Confirmation outcomes were not read. This is an initial registry, not a claim to inventory all Paper 1 exposure.
- `CALIBRATION_CONTRACT_DRAFT.json`: explicitly disabled, with unresolved choices listed. It cannot authorize or launch an experiment. Timing ranges are planning estimates from prior runs, not a fresh benchmark or spend reservation.
- `../weight_space_repair/calibration_preparation.py`: initialization-level partition exclusion, practice-access rejection for confirmation, temporal-event schema with observation/hypothesis distinction and generating-policy provenance, evaluator-private bias injection/restoration, and disabled-contract validation.
- `../tests/test_calibration_preparation.py`: nine tests covering leakage across noise draws, confirmation exposure/access, evidence ownership, copy isolation, FP32 inverse roundoff, invalid/ineffective injections and execution-disabled status.

Validation: all 93 scoped tests passed in the native environment. The optional missing ALE backend warning is unrelated to Square. Oracle tests use synthetic tensors and establish exact restoration, not native behavioral recovery.

The oracle retains the clean scalar privately and assigns it back; subtraction of the requested bias can lose original FP32 bits. A blinded editor must never receive that private scalar or the clean checkpoint through the public API. The current module has no public export or inference launcher.

These are preparation primitives, not an enabled replacement for the existing ForwardService. Existing scored services/prompts remain unchanged. Before any new run, integrate the registry guard at the fresh service boundary, audit public/private exports, populate temporal packs from verified saved traces, freeze the concrete contract and qualify native restoration/timing. The temporal schema itself does not supply images to the editor or establish causal stage labels.

Next review decisions: fresh audit cases, fault qualification, permitted reference evidence, repetition and query budgets, total runtime, and prospective recovery/preservation criteria. These remain explicit choices rather than inherited numerical requirements.

## Service integration and populated evidence

The new `calibration_service.CalibrationService` now wraps durable `ForwardService` dispatch with registry eligibility and seed-binding checks. Confirmation is rejected before backend execution; paired accounting, idempotence and exhausted budgets are exercised by integration tests. Historical services and sessions remain unchanged.

`calibration_packs.py` generated eight evaluator-private packs containing 270 temporal observations from the completed retry's source traces. It verifies each NPZ hash and attaches executed seven-channel commands, the preceding normalized predicted chunk, frame index/hash and saved geometry samples. Full files are outside Git at `artifacts/research_v2/calibration_temporal_20261110_v1/`; the receipt is tracked here. Contact/lift-specific windows remain unavailable without additional verified stage reconstruction. Frame references are not image attachments. Private packs disclose source identity and paths and must not be copied directly into a blinded prompt.

`CALIBRATION_BOUNDED_SCOPE.json` fixes a proposed four-audit scope: original/rich × bias/unchanged; 48 CLI launches, 64 snapshot units, 32 editor episode units plus four oracle episodes; 180-second episode caps, three-hour total cap, zero paid spend and no training. This is a new interface condition on exposed starts, not independent replication of fault qualification. One audit per condition cannot establish reliable editor recovery. The earlier draft is retained for provenance.

The scope remains disabled pending explicit execution authorization, frozen prompts/source/output identities, public/private export audit and native oracle qualification. Numerical caps are local design choices. Passing the oracle does not automatically launch a natural repair campaign.

Validation after integration: **97 scoped tests passed**. No new inference, simulator steps, training or editor calls. Saved-trace preparation initially rejected a wrong `chunks` field name before writing output; corrected to the actual `chunk` schema and verified with a saved-trace fixture and the eight real hash-checked traces.
