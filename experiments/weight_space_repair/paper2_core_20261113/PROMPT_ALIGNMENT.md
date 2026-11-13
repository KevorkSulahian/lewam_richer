# E/F prompt alignment with the reference (Exp. 8 initial prompt)

2026-11-13. User instruction: "make sure the prompts are almost the same as they
are in the main paper, let's not add shortcuts". `prepare_pilot.py::render` now
follows the pinned Exp. 8 `p50c` turn-1 prompt (`b676831f…`, 10,315 bytes)
section by section, with the same order and headings: TASK, HOW IT WILL BE
MEASURED, WHAT COUNTS, WHAT YOU HAVE, HOW TO WORK, RULES, HOW THE SESSION RUNS.
Generic sentences are kept word for word. RULES matches the reference at 0.99
character similarity, differing only in "practice states" for "practice problems".

## Removed from the earlier draft (it went beyond the reference)

| Removed | Why |
|---|---|
| Model source code (`lewam.py`, `module.py`, ~23 KB) | The reference describes the architecture in one TASK sentence and gives no source code |
| Descriptive analysis reports for E and F (discovery results, failure taxonomy, speed/phase audit) | The reference gives practice data with answers, not analyses of failures. These were interpretive shortcuts |
| Failure categories in the practice catalog | Same reason. The catalog keeps only each start's recorded success and length, like practice answers |
| Added coaching ("a large activation or ablation effect does not establish responsibility", "confirm on starts not used to choose") | Replaced by the reference's own HOW TO WORK wording |

## Substitutions forced by the domain

| Reference | LeWAM prompt |
|---|---|
| Qwen architecture sentence | LeWAM architecture sentence (encoder, 4-block state/action streams, 8-step flow head, action_out) |
| MATH-500/GSM8K decoding protocol | Simulator protocol: RGB only, 10-action chunks, unnormalize, clip, execute 2, fixed flow-noise seed, 400-action limit |
| Out of scope: final norm, embeddings, whole-tensor scaling | Out of scope: everything except the 36 action-stream/head tensors, whole-tensor scaling, and the cumulative limits (65,536 entries, abs 5, L2 53) |
| "Global knobs (sharper/flatter distribution, skipping thinking)" | "Global knobs (every action larger/smaller, shifting one dimension regardless of the situation)" |
| Example "repetition" failure | **Dropped.** Any Square example would hint at a known failure mode |
| Kernel: numpy/scipy/sklearn/pandas/…, 900 s, 96 GB, 300 runs, `/work` files, tokenizer | Kernel: torch/numpy/math, no file access, 300 s, 8 GB, 10 runs, `read_result` for saved arrays |
| Practice problems in `/practice` | Practice catalog inline (16 discovery + 4 D starts, recorded unedited outcome, 3 snapshot points each) |
| 50 forward passes: generation / teacher-forced | 16 episode units (rollout) and 16 snapshot units (prediction at a saved decision point); "both" costs two |
| SE at 128/512 generations | SE at 16 episodes (≈12.5 points) |
| "A lower share of cut-off answers does not mean more correct answers" | "A change in the predicted actions does not by itself mean more successes" |
| HOW TO WORK 5: `/work/notes.md`, copy good edits, vocabulary-printing warning | Dropped (no file access, no vocabulary) |
| Session continues until all 50 passes are used; a reply without code does not end it | **Differs:** at most 12 turns, last announced as FINAL TURN; a reply without code ends the session and submits |
| Submit `/work/edited` | Submit the current edit; accepted only after a paired ("both") run of that exact edit on ≥4 practice states, with 8 episode units reserved for this |

## E versus F

The two prompts are byte-identical up to the end of the PRACTICE section. F then
adds one section, ADDITIONAL EVIDENCE, holding the four pre-existing causal reports
(activation ablation, event-local screen, transport screen, placement oracle,
including the null and negative ones). That section is the experimental
manipulation and is not part of the reference. The event-local report is an
excerpt that drops its summary of earlier Astra diagnosis audits.

## Deviations from CORE_PROTOCOL.json / ACCESS_MATRIX.md

- E no longer receives the descriptive trajectory audit or the discovery
  reports. Both arms receive only the practice catalog with outcomes.
- The final-validation reserve is 8 episode units, not 4. Four paired starts
  cost 8 units, so a 4-unit reserve could not cover the stated minimum.
- Per-session $10 is a warning, not a stop (user instruction). The hard stop is
  the $50 aggregate, with $10 kept for each session that has not started yet
  (see `PILOT_AUTHORIZATION.json`).
