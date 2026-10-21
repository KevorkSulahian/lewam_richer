# Matched recovery-learning pilot complete

Run `self-recovery-20261021-v1` completed the fixed 32 TRAIN source attempts, both equal-update
fine-tunes and all six controlled evaluations. Measured: frozen: 21/30 and 23/30; ordinary: 25/30 and 16/30; recovery: 20/30 and 23/30.
Five distinct TRAIN demos qualify; seven accepted traces supply 1,894 actual
post-disturbance actions. This is success-filtered self-imitation, not an independent
stronger expert or an unseen-generalization study. Frozen P remains the reference
pending independent replicas. No checkpoint is automatically promoted.

All 2,560 gradient records, exact frozen encoder/config/normalization, cached action
targets and strict native reloads passed independent checks. All 180 full native
inference recordings and 32 source attempts are hash-verified. Eight canonical fit
tests passed without skips; local suite102 passed with8 optional-dependency skips.
Desktop/mobile browser checks cover both players. Final persistent readback and
exact project-only app shutdown are recorded in `self_recovery_fit/artifact_verification.json`
and `shutdown.json` after completion verification. RLM resources remain untouched.

No more ML work is queued. Do not relaunch completed stages or old failed teachers.
The sealed test and final four-arm study remain untouched. Initial pre-inference
image/frame errors and pre-submission connection/upload failures remain preserved.
Read `SELF_RECOVERY_FIT_REPORT.md`, the fixed manifest and comparison receipts.
Reports/recordings persist on the dedicated LeWAM Volume; full paths and hashes
are in the final artifact receipt. Local players: source4184, learned comparison4185.
