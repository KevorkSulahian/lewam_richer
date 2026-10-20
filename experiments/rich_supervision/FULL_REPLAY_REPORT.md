# Full-trajectory frozen-policy replay

**Measured diagnostic counts:** replay 1 **16/20**, replay 2 **16/20**.
No mismatch observed over shared complete action/state traces. Two agreeing replays do not prove general determinism or resolve earlier differing runs.

The historical reference scores **16/20** and **13/20** remain preserved. These two
instrumented repeats evaluate the same frozen policy, not a newly trained candidate.
They do not replace the staged comparison (frozen 13/20, ordinary 11/20, staged 12/20).

The two complete numeric trace files and per-replan hash streams are byte-identical across distinct physical GPUs. Both new sets of twenty native videos also match the earlier 16/20 recordings byte for byte. Neither new run reproduced the historical 13/20 success vector. The cause of that historical run remains unresolved; full historical action/state traces were not recorded. These measurements do not establish a correction to the earlier run.

![Complete measured replay comparison](figures/full_replay_results.png)

| Diagnostic replay | Complete task success | Global actions recorded | Actual GPU UUID, name, driver |
|---|---:|---:|---|
| 1 | 16/20 | 1080 | `GPU-30a4e377-9f74-9d4b-3fd8-4099ebc86190, NVIDIA L40S, 610.57.04` |
| 2 | 16/20 | 1080 | `GPU-464c55e4-db48-a60c-a269-93faece42607, NVIDIA L40S, 610.57.04` |

These are twenty shared familiar starts, not forty independent tasks. The source
policy already saw the released demonstration pool. No training, checkpoint selection,
sealed-test evaluation, retries of valid outcomes, or final four-arm study occurred.

## Match to existing historical recordings

| Preserved historical reference | Original task success | Native MP4 bytes identical to replay 1 | Identical to replay 2 |
|---|---:|---:|---:|
| Earlier reference | 16/20 | 20/20 | 20/20 |
| Staged-study reference | 13/20 | 0/20 | 0/20 |

These counts compare the complete recorded MP4 file hashes, not sampled frames.
A byte-identical video reproduces that recording exactly; it is not a serialization
of every hidden simulator variable. Historical inputs did not include full action
traces, so numerical ordering can be compared between the two new runs only.
No historical recording or outcome is discarded based on this comparison.

## Comparison by start

![First mismatch by start](figures/full_replay_onsets.png)

The first events are preserved in [the numerical comparison](evidence/modal/full-replay-20261020-v1/full_replay/comparison.json).
Pre-action and post-action state are distinct. Comparisons use the intersection of
actual execution masks on shared steps, while all emitted actions, each stop length,
and masks are also reported separately. An '=' cell means no recorded difference;
it is not a claim that an unrecorded tail was compared. Controller fields and hidden
arrays are selected fields, not a complete serialization of every internal variable.

Each replan records its environment membership, latent-history hashes, normalized
proposals and flow-generator state before and after sampling. The native policy uses
one generator across the batch. After one start ends, later draws for other starts
can depend on batch membership; nominally equal flow seeds are not a guarantee of
matching per-start noise. The diagnostic preserves that native behavior.

First divergence establishes event ordering in these recordings, not a causal proof
or a demonstrated fix for the earlier three task-outcome flips. Read/copy/GPU-sync
instrumentation can affect timing and is identical in both new runs. GPU identities,
CPU/thread and backend settings are recorded, rather than assumed identical.

## Inspect actual inference

[Open all forty native-recording crops](http://127.0.0.1:4177/), with paired playback,
start selection, task flags and the first executed-action mismatch for each start.
Native originals and every derived crop are hashed; clips/models remain outside Git.

![Paired actual inference](figures/full_replay_inference.gif)

This diagnostic preview uses start **1**, recorded frames **0–58**,
selected around the earliest observed per-environment numerical mismatch, or the first
manifest start if none was observed. Recorded frame 0 follows action 0. Playback is
7.5 fps, sampling every second native frame. Videos are lossy and do not establish raw-observation or physics differences.

## Evidence and limits

- [Declared scope](FULL_REPLAY_RUN.md), [executed source hashes](evidence/modal/full-replay-20261020-v1/source_manifest.json),
  [complete comparison and first events](evidence/modal/full-replay-20261020-v1/full_replay/comparison.json).
- Original policy SHA-256: `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`; trace hashes `15c62b602c7237f32aaf9d5ab3d41b63903591d33a3d99f81158d7e1dacf0196`
  and `15c62b602c7237f32aaf9d5ab3d41b63903591d33a3d99f81158d7e1dacf0196`. Per-replan hashes and exact runtime sources are in each outcome.
- Full numeric/replan traces and native videos persist on Modal Volume
  `lewam-rich-supervision-storage`, `/results/rich_supervision/modal/full-replay-20261020-v1/full_replay/`.
  Local bulk traces: `/home/hero/lewam_richer/artifacts/full_replay/full-replay-20261020-v1`; local viewer: `/home/hero/lewam_richer/artifacts/full_replay_viewer`.
- [Combined requested-function compute proxy](evidence/modal/full-replay-20261020-v1/full_replay/total_compute_estimate.json): **$0.79**,
  not an invoice; startup/build, storage and egress excluded. RLM resources and ledgers remain separate.
- Two full instrumented repeats are a bounded engineering check. Agreement here
  would not prove universal determinism; disagreement alone would not identify the
  responsible kernel, simulator variable or RNG. Keep every outcome and resolve
  the trace evidence before attributing small fine-tuning score differences.
