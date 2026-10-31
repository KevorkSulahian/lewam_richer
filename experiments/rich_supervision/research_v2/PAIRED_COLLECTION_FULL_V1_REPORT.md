# Full paired collection V1 — stopped, no retry

The single authorized local collection invocation stopped after two of 64 fixed FIT episodes. A bookkeeping write attempted to replace `progress.json` through the write-once `write_new` helper, raising `FileExistsError`/`ValueError`. This was a runner failure, not a controller or data-quality gate result.

| Episode | Actions | Teacher pairs | Handbacks | Student actions after handback | Native success |
|---|---:|---:|---:|---:|---|
| demo_118 | 261 | 115 | 1 | 63 | True |
| demo_120 | 149 | 10 | 1 | 10 | True |

The two completed episodes retain their traces, intents, acknowledgments and outcomes. The invocation produced 410 executed actions and 125 teacher pairs before stopping. No remaining episode was attempted. These teacher-assisted outcomes are not learned-policy results.

The contract permits no retry. Full collection is incomplete, the independent full-data audit cannot run, and the matched three-arm training contract/preflight remains blocked. No paid compute or training updates were used.

Raw evidence: `artifacts/research_v2/paired_collection_full_v1/`, especially `failure.json`, both episode directories and the preserved partial trace. The original [contract](PAIRED_COLLECTION_FULL_V1_CONTRACT.json) remains unchanged. Any continuation requires a newly versioned contract and explicit authorization; completed episodes must not be silently repeated.
