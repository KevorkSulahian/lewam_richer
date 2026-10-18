# Tool Hang / Modal bootstrap report

Run `bootstrap-20261018-v2` completed successfully on 2026-10-18. Real benchmark
acquisition, CUDA, simulator rendering, TC training, checkpoint reload, and TC
rollouts all worked. This completes runtime/data setup; it does not complete
baseline reproduction or demonstrate a rich-supervision improvement.

## Progress at a glance

```mermaid
flowchart LR
    A["Pinned source<br/>VERIFIED"] --> B["Tool Hang dataset<br/>200 episodes · 95,962 frames"]
    B --> C["L4 + simulator<br/>PASSED"]
    C --> D["TC smoke<br/>16 updates · 2 rollouts"]
    D --> E["Throughput profile<br/>NEXT"]
    E --> F["120-epoch baseline<br/>PENDING"]
    F --> G["Rich-supervision pilots<br/>PENDING"]
    classDef done fill:#dcfce7,stroke:#15803d,color:#14532d;
    classDef next fill:#fef3c7,stroke:#b45309,color:#78350f;
    classDef pending fill:#f1f5f9,stroke:#64748b,color:#334155;
    class A,B,C,D done;
    class E next;
    class F,G pending;
```

Green nodes are completed engineering checks. Policy learning quality and the
full baseline remain unvalidated.

## Sources and runtime

- LeWAM: `f57659fb26858082975794d37a8f3d380ddc1fa7`; original model,
  trainer, configs, and dependency specification unchanged.
- robomimic: `9ce065180dbcc38ddf8fa4218daa2e75b5fdc28a`.
- DexMimicGen: `940e8a1b3ad70eb1925ada6b364b197de6bb2af9`.
- Python 3.11.12, Torch 2.8.0+cu128, torchvision 0.23.0+cu128,
  MuJoCo 3.8.1, robosuite 1.5.1, robomimic 0.3.1; complete package freeze
  in [environment_freeze.log](evidence/modal/bootstrap-20261018-v2/prepare/environment_freeze.log).
- One NVIDIA L4 with 23,689,363,456 bytes VRAM; smoke requested four CPU cores
  and 32 GiB host RAM. Training used fp32 and batch size 64.
- [Modal app](https://modal.com/apps/kevork-ysulahian/main/ap-rPcTeWqQF8kcGj17IYooIx)
  completed cleanly. A subsequent app-specific container query returned `[]`.

The completed runner and helper source is frozen under the run's `source/`
directory with hashes, independently of future edits to the working copy.

## Dataset acquired and verified

[LeWAM/lewam-toolhang](https://huggingface.co/datasets/LeWAM/lewam-toolhang/tree/465df45efe1b87aead4f423d3f8670833c5ddaf4)
revision `465df45efe1b87aead4f423d3f8670833c5ddaf4`:

- Compressed HDF5: 5,030,456,346 bytes.
- SHA-256: `98a2578938aae6175a1ab1d28ce308bee45ecda1d662f4109998dfe6e04fca0b`,
  matching the public Hub LFS metadata.
- 200 episodes, 95,962 RGB frames at 224×224, seven action dimensions.
  All action rows are finite; values range from −1 to 1.
- Episode coverage, source IDs/steps, and 400 boundary images checked. The
  upstream decompressor separately decoded every frame.
- Decoded scene NPY: 14,444,968,064 bytes, SHA-256
  `847e4d105c64bf3564072e2cbb6448b44a17fb1aa32ef312d4503f25163ef688`.

The dataset's returned card metadata has no declared license. The acquisition
receipt preserves that absence; no dataset license is inferred from code terms.

## Integration results

| Work | Observed result |
|---|---|
| Local integrity and runner/helper tests | 43 passed |
| Upstream decompressed-data tests | 9 passed in 4.30 seconds |
| Simulator check | Reset/render and 20 random steps completed |
| TC training | Two epochs capped at eight updates each; 43.05 seconds total |
| Training losses | Finite; best validation action loss 1.99415 |
| Checkpoint reload and evaluation | Two full-trajectory TC episodes completed in 119.20 seconds |
| Task successes | 0/2, diagnostic only after 16 training updates |

The smoke keeps the original model and loss configuration, with mmap data,
four workers, seed 42, and a deliberately shortened schedule (two epochs,
one warmup epoch). These schedule changes make it an engineering check. The
120-epoch baseline has not been run.

Checkpoint hashes are in [checkpoint_manifest.json](evidence/modal/bootstrap-20261018-v2/smoke/checkpoint_manifest.json).
Command receipts preserve arguments, exit codes, durations, and complete logs.
Local evaluation artifacts include the results text and both rollout videos.

## Persistence and reproducibility notes

The independent Modal Volume `lewam-rich-supervision-storage` is mounted at
`/vol/lewam`. It retains:

- `datasets/toolhang.h5` and `decomp/toolhang/pixels.npy`.
- `checkpoints/smoke_tc_bootstrap-20261018-v2/`.
- `eval/lewam_policy/smoke_tc_bootstrap-20261018-v2/`.
- `results/rich_supervision/modal/bootstrap-20261018-v2/`.

`pip check` is not clean: old robomimic/DexMimicGen dependency requirements
conflict with the released stack or reference optional missing packages.
The upstream installer also installs these packages with `--no-deps`.
[Dependency findings](evidence/modal/bootstrap-20261018-v2/prepare/dependency_check.log)
remain visible; Tool Hang imports, training, and evaluation nevertheless pass.
The dataset environment metadata reports robosuite 1.4.1 versus installed 1.5.1.
This version warning must accompany any reproduction comparison. OpenGL and
optional unrelated-environment warnings are retained in logs; EGL rendering
succeeded on device 0.

The first image build failed because `egl_probe` needed CMake earlier in the
build. Installing CMake before upstream dependencies resolved it. Earlier
terminal DNS/approval failures predate full access and no longer block Modal.

## Next baseline work

The short warm epoch suggests approximately 10–14 hours and $12–18 of requested
L4/CPU/RAM time for 120 epochs, excluding startup, cold I/O, checkpoints,
evaluation, build, storage, and egress. This is a preliminary extrapolation,
not a measured full-run capacity or billing forecast. Assumptions and resource
rate sources are in [preliminary_resource_forecast.json](evidence/modal/bootstrap-20261018-v2/preliminary_resource_forecast.json).
Measure at least 100 steady-state updates and checkpoint overhead before fixing
the full baseline resource envelope. Full P training/evaluation is the next
milestone; annotation, teacher inference, and rich-supervision pilots follow
the plan's separate gates.
