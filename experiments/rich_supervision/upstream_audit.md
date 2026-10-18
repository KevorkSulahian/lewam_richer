# Pinned upstream audit

**Update after full terminal access:** upstream was fetched directly and checked
out at its exact SHA on branch `rich-supervision-native`. The original imported
snapshot branch/tag and provenance receipts are retained. The checkout now also
contains the previously omitted robot tree and teaser asset. The acquisition
discussion below describes the earlier restricted-session snapshot.

Upstream revision: `f57659fb26858082975794d37a8f3d380ddc1fa7` (2026-10-16).
Repository: https://github.com/MinghaoFu/lewam.
License: MIT, preserved in the root `LICENSE` with its attribution notices.

Terminal Git acquisition failed because `github.com` could not be resolved. The
GitHub connector supplied a commit-pinned subset. All 54 imported files were
verified against their Git blob IDs and lengths, and recorded with SHA-256.
The `robot/` tree and `assets/lewam_teaser.gif` were deliberately omitted.
This is a verified simulator source snapshot, not a complete upstream clone.
No upstream tests, model, trainer, config, installer, or package metadata were
changed by Part 1. The source verifier checks this property on each audit run.

The local repository starts at import commit
`56a73264badceb956d9fc9f462f6d8d9a0c4c34e`, tagged
`source-snapshot-f57659f`, on branch `rich-supervision`. That import commit is
distinct from the upstream SHA; no upstream history is fabricated.

## Integration findings

| Area | Evidence in pinned source | Implementation consequence |
|---|---|---|
| Visual encoding | `lewam/models/encoders.py`: crop, keypoint features, and final projection are separate operations. | Q needs explicit transform records; final-latent supervision must shape the policy interface. |
| Loss assembly | `scripts/train_lewam.py`: `run_batch`, weighted action/state terms and optional regularizers. | Add auxiliary losses behind an optional path; leave P callable as released. |
| Optimizer groups | `scripts/train_lewam.py`: `build_param_groups`; model `param_group_of`. | New heads need explicit optimizer coverage and no duplicate parameters. |
| Sampling | `scripts/train_lewam.py`: randomized sample-start split. | Q requires an episode manifest rather than another sample-level random split. |
| Action statistics | `lewam/train/datasets.py`: `read_actions`. | Fit Q statistics on training rows; do not change P behavior. |
| Frame loading | `lewam/train/datasets.py`: HDF5/decompressed loaders. | Validate hashes in addition to shape; preserve padding/action alignment. |
| Resume/selection | `scripts/train_lewam.py`: full checkpoint and validation action metric. | Q needs RNG/sampler metadata and a shared checkpoint selection rule. |
| Causality | `lewam/models/lewam.py`: attention permissions for action/state token groups. | Test forbidden-input invariance before adding auxiliary branches. |
| Rollout populations | `lewam/eval/episodes.py`: dataset episode sampling. | Q must enforce a fixed held-out initialization allowlist. |
| TC success/horizon | `scripts/eval_lewam.py`: task-only callables and per-episode truncation. | Record effective budgets and preserve native task success. |
| Environment restoration | `lewam/envs/robomimic_gc_env.py`: state restore and controller synchronization. | Verify rendered state and physical-state mapping on the real environment. |
| Packaging | Root `pyproject.toml` lists packages explicitly. | Rich utilities run directly in Part 1; include their package in distribution metadata when model integration is implemented. |

These are source-inspection findings. Model import, training, rendering, and
rollout execution have not passed in the canonical runtime.

## Dependency constraints

Preserve the pinned `pyproject.toml` constraints, especially
`stable-worldmodel==0.1.1`, `stable-pretraining==0.1.7`, `mujoco==3.8.1`,
`dm_control==1.0.41`, and `robosuite==1.5.1`. The installer uses a separate
robomimic revision and a DexMimicGen checkout; those need full revision records
when installing the training environment. Do not loosen simulator pins merely
to satisfy another project's environment.

The local `.venv` is a small Python 3.12 audit/test environment only. It was
installed offline from cached distributions after checking their RECORD hashes;
the cache origin and repacked-wheel SHA-256 values are recorded in
`evidence/phase0/audit_dependency_sources.json`. It is not a training dependency
lock or a claim of compatibility with the full release.

## Dataset/model access

Connected Hub metadata describes `LeWAM/lewam-toolhang` as 200 episodes,
95,962 frames, seven action dimensions, and one `pixels` camera, with a
5,030,456,346-byte HDF5. These are remote metadata, not local inspection results.
The connected response did not establish an immutable dataset revision or
dataset license. Those remain open; do not infer dataset terms from the code
or GR checkpoint license.

The GR checkpoint metadata declares MIT and teacher metadata declares Apache
2.0. A local teacher cache ref identifies revision
`914f7f89142e33e77833254d9c9b90c3cef7303b`; cached configuration availability is
recorded separately. Teacher weights and image inference are not validated.

Terminal access to Hub metadata failed DNS resolution. Connector-read metadata
does not demonstrate that the training machine can download the benchmark.
See `evidence/phase0/connected_hub_metadata.json` and `run_manifest.json`.
