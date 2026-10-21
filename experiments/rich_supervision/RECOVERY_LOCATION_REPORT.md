# Ten full passes with recovery and location supervision

**Measured:** Location supervision improves on the matched recovery-only control at both declared noise seeds; independent training replicas remain necessary.

![Native success](figures/recovery_location_scores.png)

| Policy | Noise70007 | Noise170007 |
|---|---:|---:|
| Frozen P (reused) | 21/30 | 23/30 |
| Recovery · ten passes | 18/30 | 19/30 |
| Recovery + location · ten passes | 19/30 | 22/30 |

| Combined versus matched recovery control | Gained starts | Lost starts | Net |
|---|---:|---:|---:|
| 70007 | 5 | 4 | +1 |
| 170007 | 7 | 4 | +3 |

Both new fits started from the original fully trained P checkpoint. Every eligible
ordinary/recovery action-start row appeared exactly once in each of ten complete
passes: **58,623 rows, 586,230 presentations and 9,160 updates per arm**, including
all120 TRAIN demos and seven verified recovery traces (1,894 actions across five
source demos). These windows are not independent demonstrations. All four pulse
actions are excluded and histories restart afterwards. There was no sampling cap
or dropped final minibatch. Checkpoint endpoints were fixed at pass10.

## What the location supervision changes

Both fits adapt the action generator and final visual block/keypoint/projector,
use the same per-pass example order and initial head, and preserve original P
normalization/config. A 15-value auxiliary predictor learns frame/stand and
hole/frame relative positions and orientations. Both heads train; only the combined
arm sends location gradients into the image encoder. Those additional gradients
are measured and capped at10% of the action+teacher-preservation gradient norm for
both the visual tail and projector before clipping. Nonzero policy gradients are
verified every update. Inputs at inference remain images; no coordinates are supplied.
The shared head first saw five complete TRAIN passes on frozen original P features.

![Learning diagnostics](figures/recovery_location_learning.png)

Diagnostics use512 fixed familiar TRAIN and512 validation histories, while training
coverage includes every eligible row ten times. Lower action loss or location error
alone does not establish higher native task success. Ten passes satisfy the repeated
exposure requirement; they do not prove the optimization or data are exhausted.
The older short-run recovery model used a different trainability/update budget and
is not the matched control here. The new recovery-only control matches both.

## Watch inference

[Open all180 recordings](http://127.0.0.1:4186/):120 newly scored and60 reused frozen
references from the completed recovery pilot. This is the same30 familiar starts
reused across policies and noise seeds. The player crops the actual224px agent
panel from each native composite and trims to actual executed steps; full originals
and source/derived hashes are retained. This example is the first fixed validation
start at noise70007, irrespective of outcome.

![First fixed start](figures/recovery_location_first_demo.gif)

## Verification and limits

The first preparation-only parity check failed because it mixed batch4 native and batch128 cached computations. Its source/error/cost are preserved; no fit ran. The corrected check uses the same128-image batch in both paths with unchanged tolerances. Native cached-tail outputs and gradients agree with the full encoder before and
after an update. Only immutable early blocks are cached; trainable blocks recompute
each update. All21 fixed recovery RGB reconstruction checks passed the preset
MAE<=1/255-scale gate. Ordinary location labels remain simulator-version reconstructed
proxies; they are not human annotations. Independent CPU verification checks every
normalized action/window, exact frozen tensors/config, changed trainable parameters,
all18,320 finite updates, per-update gradient caps and min=max10 row exposures.
Native strict reloads, initial-state/controller/budget and shared episode-noise byte
checks passed. Every native video and numeric trace is independently read back.

Original P saw the entire demonstration pool during pretraining; earlier validation
diagnostics informed this recipe. One fit seed and two action-noise seeds do not
establish independent robust generalization. Recovery targets are success-filtered
self-imitation, not a stronger independent expert. No checkpoint is automatically
promoted. Sealed TEST labels/rollouts and the final four-arm study remain untouched.

[Precommitted contract](RECOVERY_LOCATION_RUN.md),
[coverage/control evidence](evidence/modal/recovery-location-fullpass-20261021-v2/recovery_location/runtime_verification.json),
[matched outcomes](evidence/modal/recovery-location-fullpass-20261021-v2/recovery_location/comparison.json).
Bulky caches/checkpoints/resume states/traces/videos stay outside Git on the dedicated
LeWAM Volume at `/results/rich_supervision/modal/recovery-location-fullpass-20261021-v2/recovery_location/` and
checkpoint paths in `checkpoints.json`. Source/checkpoint hashes are retained.
Requested-function resource proxy: **$4.406**,
not an invoice; build/startup/storage/egress excluded. RLM resources remain separate.
