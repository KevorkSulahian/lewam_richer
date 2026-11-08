# Native comparison pipeline

This is engineering infrastructure. The numerical settings exercised on 2026-11-08
are **our choices, unfrozen**, not research promotion gates. Do not rerun completed
artifact paths. Use fresh output paths for a separately justified engineering check.
No command below invokes an LLM or cloud service.

## Runtime and inputs

From `lewam/`, use `../artifacts/research_v2/native_runtime/bin/python` and set
`PYTHONPATH=.:experiments/weight_space_repair MUJOCO_GL=egl`.
The preserved runtime uses Torch 2.8.0+cu128 and MuJoCo 3.8.1. Its lightweight
replacement is insufficient for simulator checks. Source asset identities:

- `../artifacts/research_v2/preflight_inputs/lewam_best.pt`:
  `9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`.
- The adjacent `lewam_config.json`:
  `44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b`.
- `../artifacts/square/source/demo_v15.hdf5`:
  `3d9d6cadfa9395c5b368c029582dd73f1d4f699c1d82f78f0875e9bded61e596`.

These external files are required; a clean checkout alone is not a runnable asset bundle.
Keep model/dataset files and generated RGB outside Git.

## Commands

Use `python -m weight_space_repair.<module> --help` with the interpreter above.

- `native --checkpoint PATH --config PATH --dataset PATH --output NEW_DIRECTORY`:
  fixed engineering smoke, at most eight simulator actions. Factory seed 511108000,
  flow seed 611108000; exact native/captured commands and copied-checkpoint parity.
- `evidence --checkpoint PATH --config PATH --panel DIRECTORY --audit DIRECTORY
  --activation RESULTS_JSON --case-index INDEX --max-coordinates N
  --max-abs-delta D --max-l2 L --output NEW_DIRECTORY`:
  hash-check an exposed same-start frozen-failure/continuation-success pair,
  assemble native descriptive stages, actions, weight coordinates and saved
  activation evidence, and save both text prompts. No LLM invocation. Historical
  panel/audit/activation roots are `fresh_checkpoint_confirmation_v1`,
  `fresh_failure_coverage_v1`, and `weight_space_repair_activation_v1` under the
  artifact root. Case 21 was used for the engineering bundle. Video is lossy;
  text prompts reference recordings but do not transmit images to the LLM.
- `baselines --checkpoint PATH --config PATH --bank BANK_NPZ
  --bank-manifest MANIFEST_JSON --seed SEED --max-coordinates N
  --max-abs-delta D --max-l2 L --output NEW_DIRECTORY`:
  generate B random, C bias-calibration and D one-step sparse-gradient checkpoints,
  all through the strict edit validator. The NPZ contains `z`, `pad`, `noise`,
  `target` (normalized full action chunks). Its JSON manifest must declare
  `partition: development`, `bank_sha256`, `checkpoint_sha256`, `config_sha256`
  and an explicit `target_description`. There is no automatic expert target.
  Frozen source weights/buffers remain unchanged. Two source-dtype ULPs of
  headroom prevent rounding a requested delta beyond the hard bound.
- `comparison --execute-local --contract CONTRACT_JSON --output NEW_DIRECTORY`:
  lock all new native starts before inference, compare declared A-F checkpoints,
  retain lossless RGB, latent histories, padding, actual flow noise, full normalized
  chunks, executed clipped actions and simulator states. Abort rather than replace
  duplicate/exposed starts. The source encoder, attention masks and all state
  outside the edit allowlist must remain exact. Partial attempts block reuse.
- `report --smoke DIRECTORY --evidence DIRECTORY --comparison DIRECTORY
  --output NEW_MARKDOWN_FILE`: verify saved artifact/trace hashes and generate an
  engineering report plus a small provenance receipt. This template intentionally
  rejects research-stage comparisons.

The first engineering control/evaluation contract and target bank are saved under
`../artifacts/research_v2/weight_space_repair_control_preflight_20261108_v1/`.
`bank_manifest.json` labels its target **synthetic**: smoke action chunks +0.02.
The successful control path is `controls_v2/`; the successful evaluator path is
`comparison_v2/`. Both first failed attempts remain visible. Do not treat this
synthetic target as useful correction data or repeat these completed cases.

## Comparison contract

All paths resolve from the invocation directory; use absolute paths when launching
outside the checkout. Required fields:

| Field | Meaning |
|---|---|
| `stage` | `engineering`, `development`, or `confirmation` |
| `paid_cap_usd` | Must be zero; this runner has no paid backend |
| `config`, `dataset` | Checkpoint configuration and simulator metadata HDF5 |
| `arms` | Map A-F to tensor-only checkpoint paths; A is frozen source |
| `source_checkpoint_sha256` | Identity of original frozen A |
| `hashes` | SHA-256 of config, dataset, every arm and exclusion manifest |
| `arm_budgets` | Per non-A arm: all four `EditBudget` fields |
| `environment_seeds`, `flow_seeds` | Explicit unique seeds; no outcome-dependent selection |
| `excluded_initializations` | Prior manifests with `records` containing state/RGB hashes |
| `horizon` | Positive integer, at most native 400-action horizon |
| `maximum_seconds`, `maximum_case_seconds` | Total and per-case wall-time caps |
| `bootstrap_replicates`, `bootstrap_seed` | Analysis choices declared before outcomes |

Repeated flows stay together in initialization-clustered paired bootstraps.
Report repaired and regressed counts and conditional preservation separately;
compare against A and D. One-initialization checks cannot estimate uncertainty.
The runner does not select a winning checkpoint, infer a promotion threshold or
provide a training-seed replication automatically.

For confirmation, all six arms are required and `selection_lock` must point to
a pre-existing JSON with `status: frozen`, this exact `contract_sha256`, and
`confirmation_outcomes_opened: false`. This is a required documented research
decision, not a cryptographic guarantee of historical secrecy. Before executing,
independently audit seed/partition disjointness, source-pretraining exposure,
proposal-selection history, budget fairness and the completeness of the exclusion
manifests. The code checks the manifests supplied; it cannot discover omitted
historical starts. Do not pass confirmation evidence into the prompt builder.

## Limits before a research run

E/F use validated checkpoints produced by the existing harness; the updated live
high-effort harness remains untested. No live pilot rerun has been authorized here.
D is a reusable one-step gradient comparator, not an exhaustive adaptation study.
A task-relevant development target source and fair data/evaluation/LLM budgets
still need to be chosen explicitly. The original 40/40, multiplicity and edit-budget
numbers remain unfrozen proposals. A long sweep, substantial training, paid calls
or independent confirmation needs its concrete contract and resource decision
under the original specification. Paper 1 remains unchanged.
