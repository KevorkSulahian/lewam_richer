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

## Blinded prompts and native oracle qualification complete

Four prompts were prepared under `artifacts/research_v2/calibration_prompts_20261110_v1/`. They contain identical instructions, architecture, tensor inventory and practice catalog except for neutral audit labels. The identity key remains in a separate evaluator-private directory. Public text passed explicit source-hash/private-path/session-identity checks. This is a bounded export audit, not proof against all statistical identification. Clean-source temporal packs were deliberately withheld: otherwise they would provide undeclared clean reference outputs during the blind fault audit. No image/video attachments were supplied.

The prompt makes `load_original` refer to the audited pre-edit copy, permits abstention, uses the frozen 12-turn/16-snapshot/8-episode limits, and correctly states that this calibration has no sealed confirmation endpoint. Prompt and source digests are in `prompt_bundle_receipt.json`. Existing historical prompts remain unchanged.

The user's next-step instruction was applied to the four local oracle episodes already specified in the bounded scope. A separate frozen evaluator-only contract, hash-pinned before launch, capped execution at 1,200 seconds and 180 seconds per episode with zero LLM calls/paid spend. It injected the known bias into independent source copies and restored the original scalar exactly before native evaluation. No damaged-policy requalification or editor search was run.

**Measured result:** all four full trajectories matched their saved references in shape, dtype and bytes across all nine checked arrays. Original cases000/002 each ran400 actions; rich case000 succeeded in139 actions and rich case002 ran400. Total1,339 actions in174.66 seconds. Source checkpoints and pinned code hashes passed independent readback. The existing robosuite1.5.0/1.5.1 warning remains; parity establishes this local pipeline's consistency.

Tracked evidence: `oracle_contract_receipt.json`, `oracle_completion.json`, `qualification_readback.json`. Large restored copies and native traces remain under `artifacts/research_v2/calibration_oracle_20261110_v1/`. All99 scoped tests passed. No owned oracle process remains running; no LLM audit is queued.

This qualifies the known inverse and native execution. It does not establish editor localization, editor recovery, generalization or a natural repair. Next is binding the neutral public bundle and private copies to the guarded service in a separately recorded editor execution intent, preserving the four-audit budget and requiring this completion digest. The prepared draft remains disabled; no automatic natural-repair promotion follows.
