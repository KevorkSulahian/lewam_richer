# Blinded calibration results

exposed calibration; delivery counts exclude any partial/failed batch artifacts; no natural-repair or generalization claim

| Session | Source | Condition | Status | Turns launched/audited | Final changed entries |
|---|---|---|---|---:|---:|
| audit_000 | X | unchanged | stopped_no_retry | 2/2 | — |
| audit_001 | X | bias_shift | stopped_no_retry | 2/2 | — |
| audit_002 | Y | unchanged | stopped_no_retry | 2/2 | — |
| audit_003 | Y | bias_shift | stopped_no_retry | 7/6 | — |

Total: 13 launches, 12 audited turns, 8 snapshot units, 2 charged episode units.

Detailed final-patch pairs, failures and counts: [summary](summary.json).

## What happened

Three audits completed initial numerical inspection, then returned a schema-valid forward request inside a `json` fence. The frozen parser requires `forward` and rejected each before inference. This is an interface failure, not evidence that those policies cannot be repaired. The ambiguous new instruction wording and brittle parser should have been exercised together before live use.

The fourth audit (FIT-rich with injected x-flow bias) used the required format. Its audited baseline succeeded on episode000 (119 actions) and failed on episode001 (400 actions). The editor noticed the unusual x-output bias and changed exactly the injected coordinate, replacing0.322540 with the other six biases' median, approximately−0.018289. The true clean value is0.072540. This locates the injected coordinate but does not recover the known inverse.

Four paired snapshot probes used8 policy predictions; the candidate's L2/maximum absolute change was0.340830 in one coordinate. The editor explicitly distinguished prediction sensitivity from task repair. Its seventh launch failed with a recorded subscription usage-limit error before any candidate native test or final submission. No model fallback, additional credits, API/Modal job, or automatic retry was used.

**All four audits are incomplete.** There is no validated final patch, native-tested nonzero candidate, editor-recovery result, natural repair or healthy-copy preservation result. The earlier four successful oracle episodes remain a separate completed qualification.

## Readback and future interface correction

The launch used103 passing scoped tests. An opt-in `calibration_format.parse_calibration_action` now validates a JSON-fenced request before treating it as a forward action. Six additional focused tests pass, covering explicit opt-in, duplicate keys, extra fields, duplicate case IDs, invalid attention requests and non-object payloads. The default old parser remains unchanged; the new adapter is not connected to a live launcher.

Offline replay accepts all three rejected requests under that proposed new protocol; **none was dispatched**. This cannot retroactively convert interrupted sessions into completed ones. See [offline format replay](format_replay.json), [candidate receipt](candidate_receipt.json), and [readback](readback.json).

A future attempt must explicitly version the protocol, include an unambiguous literal forward example, verify the parser against saved responses before calls, and establish available subscription capacity. Existing scope is terminal; unused budget does not authorize silently repeating the failed audits. Preserve these negatives and the unfinished candidate. Do not infer that a suggested provider reset time guarantees availability.

Exact prompts, replies, candidates and requests: `artifacts/research_v2/calibration_live_20261110_v1/`. Archived execution code: `artifacts/research_v2/calibration_source_20261110_v1/`. Source and prepared-input hashes verified at readback; original/rich source checkpoints remain unchanged. Total for this live segment:13 launches/12 audited turns,8 snapshot units,2 completed native episodes/519 actions,$0paid,0training. No audit is running or queued.
