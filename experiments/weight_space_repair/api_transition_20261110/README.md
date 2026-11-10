# API transition — execution and phase correction

Current: initial API attempt stopped on an adapter bug; see
[results](../calibration_api_results_20261110_v1/RESULTS.md). Phase-aware selection
is fixed; 128 tests pass. Only the two never-started rich audits continue under
[continuation receipt](continuation_receipt.json). Aggregate cap remains $100.
Credentials are now available via ignored .env. Historical preparation follows.


The user requested API execution going forward after two subscription quota stops.
The Responses transport is integrated into the calibration/session drivers behind
`transport: openai_responses`. No API requests, paid computation, training, or
new native episodes were performed during this preparation. Account/model access
is unverified; OPENAI_API_KEY was absent at preparation. No SDK is required.

## Authorized next scope

Four fresh blinded audits: unchanged and injected-bias copies of original LeWAM
and new FIT-rich LeWAM. Preserve neutral prompts, exposed practice cases, 12 turns,
10 kernel cells, 16 snapshot units and 8 native episode units per audit; 180s per
episode, 2400s per audit, 9600s total. Reuse the completed inverse qualification.
Do not resume a failed subscription conversation, repeat its completion claim,
open sealed confirmation cases, train, or run natural repair in this scope.
The same controls/practice cases are reused: this is not an independent new-fault
replication. Injected changes are not established behavioral degradations.

Authorized total API ceiling: $100. The user replied “sure” to this exact scope/cap.
Maximum 48 calls; 16,000 output tokens per call (including reasoning). This output
cap is a new experimental constraint, not a reference-paper requirement. A turn
that exhausts it stops without retry. It may be too small at max effort; preserve
that outcome rather than quietly increasing it. Model: gpt-6-astra; effort: max.

The fresh setup/source/input/prompt contract is frozen; see
[authorization receipt](authorization_receipt.json). Before launch, configure
OPENAI_API_KEY privately in the launcher environment (never in chat, source, or
a committed file) and recheck frozen hashes and output absence. No renewed
approval is needed for this scope/cap.
Old $0 subscription contracts stay unchanged. No availability probe is authorized.

## Accounting and continuity

The transport uses Responses with no provider tools, standard service tier,
store=false, full previous output items including encrypted reasoning, and
reasoning.context=all_turns. Neutral instructions are explicit on every request.
This transport/context policy differs from Codex subscription continuation and
must be disclosed; identical underlying sampling behavior is not claimed.

A shared durable ledger reserves $27.45 before every request: the entire 1,050,000
token context at $25/M plus 16,000 output tokens at $75/M. Those deliberately
conservative rates cover standard long-context cache-write/output premiums.
After a valid completed response it releases the difference using reported input
and output counts at those same upper rates. Cached discounts are not assumed.
An ambiguous request retains the reservation and locks the run. Admission stops
when remaining headroom is below the next reservation, even if nominal funds
remain. $100 is an authorized ceiling, not an expected cost or guarantee of completion.
These records are upper-bound accounting, not invoices; reconcile provider billing.
Reverify rates before freezing a paid run.

Raw requests/responses, response IDs, usage (including available reasoning/cache
counts), and stop receipts are saved outside Git. Redirects, automatic retries,
model substitutions and custom endpoints are disabled. Failed/incomplete outputs
cannot reach the kernel. The existing isolated kernel clears its environment.
The final submission gate still requires paired native validation on distinct
practice cases with the exact submitted patch.

Official sources checked 2026-11-10:
- [GPT-6 Astra model, effort, context and pricing](https://developers.openai.com/api/docs/models/gpt-6-astra)
- [Reasoning continuity and stateless output replay](https://developers.openai.com/api/docs/guides/reasoning)

Offline tests use synthetic responses; they do not establish live API access,
actual billing, model recovery, or task success. See verification.json.
Phase handling follows [official response message semantics](https://developers.openai.com/api/reference/resources/responses/methods/retrieve): select the single final_answer for execution, preserve all commentary/reasoning and original phases in subsequent inputs. Ambiguous phases fail closed.
