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
