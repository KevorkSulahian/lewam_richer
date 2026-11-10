# Paper 2: current WSP evidence

Current status (10 November): see [completed-work and remaining-work roadmap](RESEARCH_ROADMAP_20261110.md)
and [offline trajectory audit](trajectory_audit_20261110/REPORT.md). Calibration
practice improvement failed to replicate on8 fresh starts. No run is active.
Historical plans/results below retain their original scope; this update does not
execute the full confirmation protocol or authorize new compute.


Latest: [Retry180 results and plots](WSP_RETRY_180_RESULTS.md). Both natural
sessions now completed correctly. Original tested1,536 MLP weights; FIT-rich
tested one gripper-flow bias. Neither candidate repaired its failure; both were
reverted and submitted validated unchanged weights.34 CLI launches,64 snapshot
units,16 complete native episodes; no errors/timeouts,training or paid jobs.
Both400-step timing checks passed byte-exact beforehand (39.08s/38.17s).84 scoped
tests pass. No process is queued; the fresh8 endpoint seeds remain unopened.
The hypotheses differed, but a fine-tuning mechanism difference is unestablished.

## Historical record before the qualified retry

Updated 2026-11-09 after the user’s continuation. The bounded attempts have ended;
no process or follow-on run is queued. **No natural-failure repair has been
demonstrated.** Both natural sessions stopped during baseline measurement, before
proposing an edit. Their timeouts are engineering failures, not policy failures.

## Which LeWAM checkpoints

| Source | SHA-256 prefix | Meaning |
|---|---|---|
| Original frozen LeWAM | `9a4b1e2971ef` | Original pretrained checkpoint |
| New FIT-rich s7/pass5 | `8c48940543f5` | Separately retrained five-pass continuation using FIT-only supervision |
| Historical Paper1 D | `2fa4eefcc8cc` | Unavailable; not used or substituted in Paper1 |

Each source remains frozen during diagnosis/repair. Controlled audits use isolated
unchanged, bias-injected or head-suppressed copies; `original` in their forward API
means the audited copy before LLM edits. It does not always mean the original
pretrained source. Both natural sessions used the actual corresponding source,
without an injection. No source checkpoint or normalization was overwritten.

## What is measured

- [Native qualification](WSP_QUALIFICATION_RESULTS.md) passed: complete tensor
  kernels, exact predictions with observational hooks, no-op parity, restoration
  and full saved-input access. Fixed engineering direction/dose/random probes
  demonstrate intervention plumbing, not a discovered repair mechanism.
- Controlled bias changes reduced successes to2/8 for both sources on the fixed
  first-eight panel (source5/8 original,6/8 rich). Head suppression produced6/8 and
  7/8, so it is a non-degrading change control rather than a qualified fault.
- [First live segment](WSP_LIVE_PILOT_RESULTS.md): three valid final submissions,
  all unchanged. Both head changes were localized, without a repair claim; the
  rich bias audit did not correct the injected fault. The fourth audit stopped on
  subscription quota. It was not retried.
- A diagnostic edit of the disconnected rich head changed attention probabilities
  by up to0.906 while changing action chunks by exactly0 on four shared inputs.
  This validates a controlled disconnection, not the cause of a natural failure.
- [Continuation](WSP_CONTINUATION_RESULTS.md): all four previously unstarted
  sessions were attempted once using indexed v5 prompts. Two controls and both
  natural sessions stopped at the frozen90-second episode cap.
- All four timeout prefixes—321,355,353,365 actions—match their prior full
  references in array shape, dtype and bytes, including final partial state, RGB,
  actions, latents, padding, noise and chunks. GPU/rendering execution is correct
  over these prefixes; current throughput did not fit the engineering deadline.

![Saved timeout prefixes](wsp_continuation_results/timeouts.png)

## Accounting and interpretation

Across both live segments:48 CLI launches,47 audited completed tool-free turns,
30 snapshot policy units and32 charged episode units. There were25 completed native
episodes and4 saved partial episodes;3 requested cases in failed batches were
never dispatched but remain conservatively charged. One completed episode inside
a failed batch was operator-only and never delivered to the editor. No training,
paid API or Modal work occurred.

Of eight planned sessions, three submitted valid zero-edit patches and five
stopped incomplete (one quota stop, four runtime stops). Neither natural session
reached its edit phase. There is no result comparing original versus rich repair
ability or their natural-failure mechanisms. Both fresh-start evaluation plans
correctly skipped: no valid nonzero natural submission existed. No final starts
or labels were opened, and the original eight endpoint seeds remain unused.

This follows the larger-model WSP Experiment8 pattern, with disclosed LeWAM
adaptations. Our resource/patch caps are not gates from the specification or paper.
The reference’s full budget, full A–F study and independent confirmation remain
unexecuted. Cross-version control audits cannot be pooled as identical prompts.

## Prepared improvements and next dependency

The v5 bundle attaches neutral trajectory-slot/episode/replan metadata to all
snapshot IDs and states the existing sandbox API restrictions upfront. The
continuation’s first numerical cells succeeded without the earlier introspection
refusals. Exact earlier prompts/results remain preserved.

The launcher now accepts an explicit `maximum_episode_seconds` instead of an
unconfigurable90-second ceiling, bounds it by remaining session time, advertises
it in the prompt, and rejects invalid values before a model/runtime call. Archived
live source bytes retain the exact implementation used by each finished segment.

[Next-run template](WSP_NEXT_RUN_TEMPLATE.json) is **disabled, not authorized**.
It proposes180 seconds per native episode while retaining the per-session and
endpoint total-time caps. That deadline has not been qualified with a native run.
The next dependency is a timing check followed by a freshly frozen scope; failed
attempts must not be silently repeated or presented as successful repairs. Full
baseline comparisons, causal rescue/dose controls and independent replication
are still required before a Paper2 submission claim.

Large receipts, exact source archives and lossless traces remain under
`artifacts/research_v2/weight_space_repair_wsp_{live,continuation}_20261109_v1/`.
