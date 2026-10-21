# Preservation and recovery expansion: audit complete; training pending

Run `preserve-expand-20261021-v1`; prior studies remain complete.
The offline audit passed all19 changed cases, reusing four verified partial records
and continuing15 after fixing repeated NPZ decompression. Lost successes classify as
insertion6, hanging4, assembly lost1. Initial images/terminal native flags agree.
See [visual audit](PRESERVATION_AUDIT_REPORT.md) and fixed contract.

The executable sequence is the old-data weight5 matched pair at training seed7,
160 fixed source attempts across40 new TRAIN demos, independent minimum20-source
coverage/trace gate, expanded geometry/cache, then both arms at training seeds0,1,7.
Every fit has ten COMPLETE passes through every eligible action-start row. All
pass10 endpoints are fixed; all two-noise-seed outcomes are retained. Maximum eight
fits/480 new native validation rollouts, with180 prior recordings explicitly reused.

No new training results yet. Source coverage is pending, not assumed. Check the
single-use started markers and controller call IDs before any recovery. Bulky data,
checkpoints, optimizer resumes, gradients, noise and video remain on dedicated LeWAM
Volume, not Git. No validation correction actions, TEST labels/rollouts or RLM jobs.

The bounded completion worker `scripts/rich/finish_preservation.py` never submits
ML. After controller success (or declared coverage-gate failure), it independently
reads back evidence, builds the scientific figures and full native/source inference
players on4187, checks browser playback on desktop/mobile, archives/readbacks results,
stops only exact study apps and commits/pushes. Its state/PID will be recorded at
`/home/hero/lewam_richer/artifacts/preservation/automation_status.json` and
`automation_started.json`. It stops on unexpected failures or concurrent guarded
repository edits. User stop/pause instructions supersede background work.
