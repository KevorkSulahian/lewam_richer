# Six of the eleven lost successes failed at frame insertion

**Measured:** the completed location-supervised model gains8 and loses11 attempts
against frozen P across the two declared action-noise seeds. Lost cases classify
as frame insertion6, unfinished hanging4 and lost assembly1. Every initial image
and terminal native flag passed reconstruction checks. Frame insertion therefore
selects the start stage for the fixed40-new-TRAIN-demo source plan.

![Lost-case stages](figures/preservation_audit_stages.png)

These are19 changed paired cases on the same30 familiar starts tested twice.
Task stages describe the failure; they do not prove which parameter or training
change caused it. Validation recordings are diagnostic only: no correction actions
from them enter training. Original P saw the pool during pretraining.

## Inspect the first fixed lost and gained case

These cases are the first lost and first gained in the declared seed/start order,
not selected for visual impact. Frames come from verified actual-agent recordings,
with frame0, first1cm EEF divergence (or midpoint if none), and the last common frame.

![First lost case](figures/preservation_audit_lost.png)

![First gained case](figures/preservation_audit_gained.png)

All recordings remain in the [previous paired player](http://127.0.0.1:4186/).
The [per-case evidence](evidence/modal/preserve-expand-20261021-v1/audit/records.json) also records first
sustained action difference, stage timings and source/video hashes.

| Noise seed | Familiar start | Change | Frozen stage | Combined stage |
|---|---|---|---|---|
| 70007 | episode_00000 | lost | success | frame_not_inserted |
| 70007 | episode_00034 | lost | success | frame_not_inserted |
| 70007 | episode_00052 | lost | success | hanging_incomplete |
| 70007 | episode_00061 | lost | success | hanging_incomplete |
| 70007 | episode_00063 | gained | frame_not_inserted | success |
| 70007 | episode_00073 | lost | success | frame_not_inserted |
| 70007 | episode_00118 | lost | success | hanging_incomplete |
| 70007 | episode_00128 | gained | hanging_incomplete | success |
| 70007 | episode_00132 | gained | frame_not_inserted | success |
| 70007 | episode_00155 | gained | frame_not_inserted | success |
| 170007 | episode_00033 | lost | success | assembly_lost |
| 170007 | episode_00042 | lost | success | frame_not_inserted |
| 170007 | episode_00052 | lost | success | frame_not_inserted |
| 170007 | episode_00065 | gained | never_tool_grasp | success |
| 170007 | episode_00098 | lost | success | frame_not_inserted |
| 170007 | episode_00112 | gained | hanging_incomplete | success |
| 170007 | episode_00159 | gained | frame_not_inserted | success |
| 170007 | episode_00160 | gained | hanging_incomplete | success |
| 170007 | episode_00193 | lost | success | hanging_incomplete |

## Authorized work now following this audit

The [precommitted contract](PRESERVATION_EXPANSION_RUN.md) specifies the old-data
anchor-weight5 matched pair,160 fixed source attempts across40 new eligible TRAIN
demos, a minimum20-distinct-demo verified-recovery gate, then both expanded-data
arms at three independent training seeds0,1,7. Every fit has ten complete passes,
fixed pass10 endpoint and paired two-noise-seed inference. Those results are
**pending**; this audit reports no new model-success score.

The first audit's repeated NPZ decompression was interrupted after four complete
cases. Their records/source/interruption hashes are preserved; the continuation
loaded each post-state array once and verified the other15 cases with identical
native reconstruction and thresholds. No fit or scored rollout was rerun. The
pre-submission CLI phase-value error is retained separately. Test and full numeric
receipts remain under `evidence/modal/preserve-expand-20261021-v1/` and the dedicated LeWAM Volume.
