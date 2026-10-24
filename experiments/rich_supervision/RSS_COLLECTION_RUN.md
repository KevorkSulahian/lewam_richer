# Paired TRAIN correction collection v1

Frozen after G0 passed and qualification produced16/16 completions in BOTH
controllers, with16/16 progress continuations retaining grasp during the first20
actions. Original reset continuations discarded grasp in all16 qualification
cases. These are controller-source results, not learned policy improvements.

All120 existing TRAIN initializations, two prospective cases each:
takeover action80 / flow seed7007001; action120 / flow seed7007002.
Exactly240 prefix attempts maximum. Native policy uses original pass120,
unchanged normalization, history2/stride1, flow8, execute5. No task-state inputs.
Collect at the fixed time if native completion has NOT already occurred; otherwise
save the successful prefix and skip both continuations. This is intervention on
unfinished policy-visited states, not proof of a policy mistake or failure.
If a recorded TRAIN reference lacks required manipulation stages, record both
planned cases as unavailable without replacing the episode or fabricating a prefix.

Both controllers replay EXACT executed/clipped policy-prefix actions from original
state, verifying full-state maxerror<=1e-10 and exact takeover RGB before continuing.
This preserves OSC history. Total400 actions includes prefix. Controller source
semantics match qualification hashes; no new optimization after qualification.
Strict completion and grasp-loss criteria remain unchanged. Full pixels, states,
actions, metadata and videos outside Git; all failures/skip records retained.

Select ALL paired strict successes for matched data. Gate>=30 paired completions
across>=20 distinct TRAIN initializations. No replacements, post-outcome thresholds,
extra attempts, new TEST, or automatic policy fitting. Report both controllers'
completion rates on all unfinished states to disclose paired-selection bias.

For human review, uniformly select40 paired unfinished states from all outcomes
with fixed seed20261024, then randomize side. Do not condition selection on success
or simulator quality labels. Save private assignment key outside served web root;
expose only opaque media IDs. If fewer than40 paired unfinished states exist,
report an incomplete audit and stop dependent fitting. User supplies judgments.

Bound: oneL40S/8CPU/96GiB, function10,860s +600s startup, subprocess10,800s,
no retries. Reserve$9.86 requested-resource upper estimate against collection$40.
Storage/egress is separately reserved and reconciled before subsequent stages.
Incremental source artifacts capped by240*(400steps)*two continuations;
reserve up to12GiB storage through April and2GiB download before launch, without
assuming free credits. Do not increase total$300 or spend extension$40 reserve.

Save raw traces to `/results/rich_supervision/modal/rss-progress-20261024-v1/collection-v1/`
in `lewam-rich-supervision-storage`. Durable single-use submission claim prevents
restart duplicates. Unknown partial attempts require audit, not automatic replay.
After completion, independently verify numeric/video/source and prepare blinded
review. Human review and native data parity gate precede ALL policy fitting.
