# New rich LeWAM replay and LLM readiness — 2026-11-08

**Completed:** a new rich checkpoint was trained and verified, evaluated on the
same 16 discovery starts as original LeWAM, and used to prepare matched LLM evidence.
No live LLM invocation, sparse repair or confirmation occurred.

![Original versus new FIT-rich discovery results](new_rich_results/paired.png)

| Policy | Successes /16 |
|---|---:|
| Original LeWAM | 10 |
| New FIT-rich LeWAM, seed7/pass5 | 11 |

There are 9 shared successes, 4 shared failures, 2 new-rich-only successes
(cases 00/13) and 1 original-only success (case 12). The observed difference is
+6.25 percentage points; descriptive paired 95% bootstrap interval [−12.5,+25.0],
exact McNemar p = 1.0. This small discovery sample establishes no improvement.
One continuation seed, one flow draw per initialization; no training-method or
cross-task claim. No numerical promotion gate was applied.

[Open paired recordings locally](http://127.0.0.1:4197/) ·
[New rich recordings/stage timelines](http://127.0.0.1:4196/) ·
[Original recordings](http://127.0.0.1:4195/).
All 32 recordings are available; the paired viewer loads one policy at a time.
Both policies start from identical state/XML/RGB and share exact flow-noise
prefixes; their later visited states can differ. Original recordings were reused,
with zero repeated original rollouts. Rich replay executed 3,528 actions in 375.20 seconds.
Saved prediction replay, native outcome recomputation and rich state immutability
passed. Native stage categories are descriptive, not causal explanations.

## Which rich checkpoint

This is **New FIT-rich LeWAM s7/pass5**, SHA-256
`8c48940543f57b38673aefd4a44feb296483ddb8a8c0744c91f425f6fa99d7ad`.
It is not the unavailable historical Paper 1 D_s7_w5 checkpoint. See
[training results](RETRAIN_RESULTS.md) and [recipe/qualification correction](RETRAIN_RUN.md).
The new model used 72 ordinary FIT episodes and 76 jointly successful FIT correction
traces, five complete passes. No development/audit corrections entered training.
Historical Paper 1 scores remain attached to their original checkpoint families.

## LLM packs prepared, not invoked

Eight reviewable prompts: plain/diagnostic for each policy, with X/Y labels swapped
in a second ordering. Counterbalanced pairs match exactly except X/Y; a separate
identity key retains provenance. The packs contain physical task/control context,
action normalization, compact weight entries, actual stage/geometry context,
96matched observations per model, action chunks and activation/zero-ablation evidence.
Identical RGB histories are encoded by each model's own encoder; original cached
latents are not reused for rich predictions. Both source trajectories contribute
symmetrically, with outcomes explicitly scoped to their generating policy.

The preparation measured 2,304 module-zero effects and 192 state-output negative
controls. Every state-output control preserved direct actions exactly. These are
prediction-level controls, not closed-loop repair evidence. No norm-matched random
replacement, corrective intervention or failure-specific mechanism test was run
in this preparation. Prompts are text-only, omit most weights and attention maps,
and require causal validation of any proposed explanation.

Current pack: `artifacts/research_v2/weight_space_repair_llm_ready_20261108_v2/`.
V1 evidence is preserved. V2 only clarified task/architecture/control timing; all
measured inputs/effects are unchanged and no diagnostic computation was repeated.
Draft edit budget 64 coordinates/|delta|0.01/L2<=0.5 is our unfrozen prompt choice,
not a gate from the specification/reference. Prompts have roughly228KB plain and
458KB diagnostic text; these are file sizes, not measured tokens or bills.

Local Codex CLI 0.167.0 supports strict-config/json/ephemeral; private proposer
configuration matches the checked-in tool-less configuration, model gpt-6-astra,
effort high. No live high-effort model preflight or call was performed. First live
use still needs a bounded call/selection decision and actual usage logging.
The archived low-effort pilot remains exploratory and unrelated to these new packs.

[Paired numbers](new_rich_results/summary.json) · [Every case](new_rich_results/cases.json)
· [Replay receipt](new_rich_results/completion.json)
· [LLM evidence validation](new_rich_results/llm_validation.json)
· [CLI readiness](new_rich_results/cli_readiness.json).

Validation: 46 tests passed, independent training ledger/weights/BN/native-reload
checks, all 16 rich saved-noise/native-success checks, exact prompt counterbalancing,
and browser playback/seek/source binding for all 32 paired recordings on desktop,
mobile and dark mode. No owned ML process remains active. Read-only local viewer
servers stay available. All paid spend and live LLM calls in this milestone: 0.
