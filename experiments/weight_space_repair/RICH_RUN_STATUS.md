# Rich LeWAM replay and LLM preparation — 2026-11-08

Update: a separately authorized **new FIT-rich checkpoint has been trained and
verified**; see [RETRAIN_RESULTS.md](RETRAIN_RESULTS.md). Use its explicit
NEW_RICH_DISCOVERY_20261108_CONTRACT.json for replay. The historical-checkpoint
availability record below remains unchanged; its weights were not recovered.

**Prepared; execution stopped before inference because the selected checkpoint
is unavailable. No rich run or live LLM call has occurred.**

The user authorized the rich run followed by LLM preparation. The selected model
is primary D, `D_s7_w5`, pass 5, with SHA-256
`2fa4eefcc8cc668808ee0e0b9f3c2c5b170bd0e48a0442a7da8429a0c3f57f2e`.
Its identity is recorded in Paper 1's fit receipt and development selection;
the historical 75% averages multiple fits/noise draws, not this checkpoint alone.

## Artifact search

- All 67 local `.pt` files were checked by hash; none matches this checkpoint.
- Git history contains no tracked `.pt`/`.pth`/`.ckpt` files. Historical logs,
  publication/readback manifests and older LeWAM conversations point to the
  dedicated Modal Volume, not a verified local copy.
- Saved remote path:
  `lewam-rich-supervision-storage:/checkpoints/rss_rss-progress-20261024-v1/D_s7_w5/pass_5.pt`.
- The configured Modal profile is `rsb-research`, workspace `kevork-ysulahian`,
  environment `main`. The existing Volume lookup returns `NotFoundError`; the
  account exposes no Volumes in this environment. A historical Volume-ID readback
  also returned `NotFoundError`. These observations do not establish deletion or
  prove that another account holds the file.
- No paid jobs were launched, no Volume was created or changed, and no alternate
  rich model was substituted. Historical authorization is not used to retrain.

Raw search/readback receipts are in
`artifacts/research_v2/weight_space_repair_rich_inputs/` outside Git.
The remaining dependency is access to the saved checkpoint bytes through a local
copy or the original Modal storage. Hash receipts cannot reconstruct its weights.

## Ready to execute when the artifact is available

`RICH_DISCOVERY_20261108_CONTRACT.json` pins the checkpoint identity, configuration,
dataset, source code and original discovery evidence. It specifies rich-only
replay on the existing 16 starts/noise streams, at most 6,400 actions, 20 minutes
total and 90 seconds per episode, no retries, no training and $0 paid spend.
These are scope choices for this run. All original outcomes are reused, not rerun.

The runner checks all start states/XML/RGB before rich inference, saves lossless
RGB/history/noise/chunks/states, verifies actual shared-noise prefixes and sampled
prediction replay, recomputes native outcomes and checks model immutability.

From `lewam/`, after acquiring and verifying the exact checkpoint at the contract
path:

```bash
MUJOCO_GL=egl PYTHONPATH=.:experiments/weight_space_repair \
  ../artifacts/research_v2/native_runtime/bin/python \
  -m weight_space_repair.rich_comparison --execute-local \
  --contract experiments/weight_space_repair/RICH_DISCOVERY_20261108_CONTRACT.json
```

Do not execute again if its output directory exists. Current availability is
recorded in [RICH_RUN_READINESS.json](RICH_RUN_READINESS.json).

## LLM preparation implemented, actual rich bundles pending

`weight_space_repair.llm_ready` consumes both completed, verified runs. It applies
each model's own encoder to shared exact RGB histories and actual flow noise,
samples first/middle/last replans from both policies' trajectories symmetrically,
captures activation summaries, zero-ablation prediction effects and the direct
state-output negative control, and creates plain/diagnostic prompts with X/Y
labels swapped in a second ordering. A separate identity key retains provenance.
Action normalization, command units and source-trajectory outcome scope are explicit.

This preparation calls no LLM, executes no simulator actions and changes no weights.
Budget arguments are required explicitly; no new numerical promotion gate is
introduced. Actual rich evidence and prompts cannot be produced without the rich
checkpoint and its completed trajectories. The CLI is documented through:

```bash
PYTHONPATH=.:experiments/weight_space_repair \
  ../artifacts/research_v2/native_runtime/bin/python -m weight_space_repair.llm_ready --help
```

Zero ablations alone do not establish failure specificity or a beneficial repair.
Norm-matched random controls and corrective interventions remain necessary before
a causal mechanism claim. No live LLM call count, paid use or repair sweep is
authorized by preparing these files. Original Paper 1 and completed discovery
results remain unchanged.

Validation: **42 tests passed**, including checkpoint availability/identity gates,
paired-case/noise identity, independent encoding of shared RGB, counterbalanced
prompt construction and exclusion of confirmation inputs. This does not claim
native validation of the unavailable rich model.
