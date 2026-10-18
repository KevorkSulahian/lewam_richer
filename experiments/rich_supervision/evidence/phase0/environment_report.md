# Environment and Phase 0 audit

Generated: 2026-10-18T18:26:55.937734+00:00

G0: **incomplete**.

Upstream revision: `f57659fb26858082975794d37a8f3d380ddc1fa7`.
Acquisition: All simulator code/config/docs/tests; robot/ and teaser GIF intentionally omitted. Verified source snapshot, not a git clone.

Free disk: 442.5 GiB.

Machine-readable commands, errors, package versions, and dataset checks are in `run_manifest.json`.

| Check | Passed |
|---|---|
| pinned_source | True |
| runtime_dependencies | False |
| upstream_imports | False |
| cuda_allocation | False |
| benchmark_data | False |
| hub_revisions_and_licenses | False |
| toolhang_simulator | False |

## Outstanding prerequisites

- runtime_dependencies: Missing packages: ['torch', 'torchvision', 'hdf5plugin', 'hydra', 'stable_worldmodel', 'stable_pretraining', 'mujoco', 'dm_control', 'robosuite', 'robomimic']; version mismatches: []
- upstream_imports: Upstream imports have not passed
- cuda_allocation: Canonical runtime cannot allocate CUDA tensors
- benchmark_data: Real benchmark HDF5 needs a pinned release/hash and passing schema/decode/provenance checks
- hub_revisions_and_licenses: Hub revisions/access/license metadata is incomplete; no source terms inferred
- toolhang_simulator: Tool Hang simulator reset/render/step check has not passed

No training or benchmark success result is implied by this audit.
