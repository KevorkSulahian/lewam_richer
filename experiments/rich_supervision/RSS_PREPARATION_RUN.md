# Independent source audit and blinded review packaging

Run after the ONE owned240-attempt collection call. A durable CPU controller waits
for that call and submits ONE CPU preparation, with fail-closed claims. No fitting,
fresh policy rollout or TEST access. It also preserves/reports insufficient-source
outcomes rather than rerunning collection. Human labels cannot be auto-completed.

Audit every paired trace, including unsuccessful continuations: source file/video
hashes, action bounds, state chronology, exact paired prefix/action/image identity,
takeover state/RGB digests, all recorded native success/grasp flags and hand
distances restored from saved post-states. Reproduce final three-step strict
completion. Decode/count every video frame. Render pre-action takeover,+10,last
states; require median RGB MAE<5/255 and maximum<8/255, unchanged from the previous
Square source-alignment standard. Keep exact checks and observed errors.

Store paired successful TRAIN continuations in gzip-compressed HDF5, using terminal
image plus zero dummy terminal action as in the existing native preparation.
Eligible expert starts run from takeover through action_count-5 inclusive; future
targets/masks use native frameskip5/history2/actionchunk10. Learner-prefix actions
are never target starts; preceding images remain valid history. Crop-bank seeds
use pair identity and relative continuation time. Original TRAIN action statistics
are referenced unchanged; supplementary sampling must select pair then expert start.
No flat-window sampling that silently emphasizes longer reset traces.

Choose40 paired unfinished states uniformly from ALL outcomes, seed20261024.
Randomize side; private mapping stays outside the served directory. Public review
has opaque filenames and no outcome/condition labels. Human labels are saved
outside the served directory, bound to the manifest digest, revisable per case.
Reject unknown cases/labels/manifests. Browser QA uses a separate temporary copy,
never fabricates human annotations in the real review dataset.

Count incremental study storage, stop if>12GiB reserved ceiling; do not silently
delete evidence. Raw/prepared arrays/videos outside Git. Manifest includes source
and normalization hashes, row counts, native/RGB/video audit counts, and pending
human-review status. Archive/read back and verify browser playback before handoff.

Bounds: controller1CPU/2GiB <=14520s+600s startup; audit8CPU/16GiB <=2400s+600s
startup (subprocess2340s). Combined conservative requested-resource reservation
< $0.69, charged to collection allocation. CPU-only, max one container/function,
no retries/minimum containers. Exact new apps stopped after final readback.
