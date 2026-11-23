# Paper 1 SUBMITTED to IEEE RA-L: 26-7499 (2026-11-24)

Status Received, version 1 (docs/ral_paper1/paper.pdf, sha 05d38ff1...). Paper 2 submitted to RSS 2027 Stage 1 by the user (paper ID not yet recorded). Do not submit Paper 1 elsewhere while under review. Conference presentation (ICRA/IROS) is chosen after acceptance.

# Cleanup done; keep artifacts until reviews (2026-11-19)

Caches removed; tests 212 passed (native_runtime python, PYTHONPATH=.:experiments/weight_space_repair) and 302 passed/25 skipped (tests/rich_supervision). User chose to KEEP all ../artifacts (incl. ~106 GB panel K/L traces) until RSS/RA-L reviews are back. Nothing submitted yet.

# Paper 1 RA-L package + Paper 2 RSS fields prepared; NOT submitted (2026-11-18)

Venue plan: Paper 2 -> RSS 2027 Stage 1 (Dec 4, docs/rss2027_paper2/SUBMISSION_FIELDS.md); Paper 1 -> IEEE RA-L (rolling, double-anonymous, IROS 2027 presentation option; docs/ral_paper1/SUBMISSION_FIELDS.md). Paper 1 must NOT also go to RSS. Portal uploads need the author's own logins; record paper IDs here once submitted.

# Grasp sessions COMPLETE: 3/3 REVERT (2026-11-18 18:30)

Read paper2_grasp_20261118/GRASP_RESULTS.md. $24.17 of the new $50 cap ($25.83 left; program total $62.19). All three editors independently found the byte-identical edit (block-3 head-2 query rows x0.25), saw 1 repair / 1 regression on 16 held-out starts, and reverted. Nothing submitted; no panel evaluation required by the spec. Any further paid call needs user OK.

# Grasp sessions G1-G3 LAUNCHING (paid, new $50 cap) (2026-11-18)

User "ok do 1". Read paper2_grasp_20261118/GRASP_SESSIONS_SPEC.md and GRASP_AUTHORIZATION.json. Output artifacts/research_v2/paper2_grasp_20261118_v1. No retries; do not relaunch. Panel M for head screen skipped (user chose option 1).

# Two-stage scores added (2026-11-18 05:45)

Read paper2_regression_20261116/TWO_STAGE_SCORES.md (user-suggested split: lift rate x success given lift). No intervention raised the lift rate (73-81% vs 80.3% unedited, panel K); the regression is mostly in lifting. Paper Table IV + head-screen paragraph; body ends on page 5. Panel M still pending user OK.

# Step 2 combo stage COMPLETE; HS frozen; panel M PENDING user OK (2026-11-18 02:15)

GPU recovered after WSL restart. HS = b2h1x0+b2h2x3 (29/40 vs unedited 29/40 on dev 64-103); 4-head combos worse (22-23/40). See SCREEN_RULE.md. Panel K edit breakdown running in 3 parts (failure_modes_K_edits_part{1,2,3}.json). $0.

# GPU LOST mid combo stage (2026-11-17 ~22:40) - needs WSL/laptop restart

All three combo processes (dev 64-103) died with "CUDA error: unknown error"; nvidia-smi: "Failed to initialize NVML"; dmesg shows the GPU PCI bus re-enumerated (WSL GPU loss, infrastructure, not policy). 120 rows written, 35 are CUDA error rows (no outcome). Plan after the GPU is back: preserve head_combos/ as is; run only the (spec, start) pairs without a valid outcome into head_combos_v2 (rollouts are deterministic, so completed episodes would replay identically), merge, and disclose the crash. Panel-K edit breakdown (failure_modes_K_edits) may need a rerun (writes only at the end). $0.

# Step 2 head screen done; combo selection RUNNING (2026-11-17 22:30)

See paper2_regression_20261116/SCREEN_RULE.md outcome: shifts small (best −0.3 cm mean); 5 combos + base on dev 64-103 per rule. Panel K edit failure-mode breakdown also running (failure_modes_K_edits.json). $0.

# Failure analysis + paper update (2026-11-17)

Read paper2_regression_20261116/FAILURE_MODES.md: never-lifted is 63-74% of failures of both checkpoints and 22 of the 23 extra rich failures on panel L; gripper first closes a median 2.5 cm from the handle in never-lifted episodes vs 1.3 cm in successes. Repair/regression rates added to PANEL_300_RESULTS.md (blog-reader suggestion). Paper now has a regression-repair section, the rates, and Abbas & Seraj / Hu et al. / Mirani related work; body ends on page 5. Next (user-approved): step 2 local head screen on dev starts against grasp distance, confirmed on a NEW panel (K and L were inspected). $50 new cap still unspent.

# Regression repair panel L COMPLETE (2026-11-17 ~12:15)

Read experiments/weight_space_repair/paper2_regression_20261116/PANEL_L_RESULTS.md. A_rich 71.8, A_original 76.6 (+4.6 pp, p=0.028: regression replicates), CF1 68.8 (−3.0 pp, p=0.19: H1 not supported), CF1_B0 0% (random edit as large as the head itself destroys the policy; H2 uninformative). $0. Next (user-approved): failure-mode check, then local head screen on dev only. No paid call without user OK.

# Regression repair: CF1 frozen; panel L PAUSED by user at 22:30 (2026-11-16)

User: "ok stop it and i will tell you to resume" (laptop restart). Stopped pid 404093: A_rich 500/500, A_original 189/500 complete, 1 A_original episode interrupted (never rerun, disclosed). CF1/CF1_B0 not started. Resume only on user instruction with the same eval_panel.py run command (skips started episodes). RESUMED 2026-11-17 01:18 after laptop restart (user: "continue"), pid 2533, log ..._operator/run2.log.

## Earlier state

Dev selection (starts 64-127): rich 50/64, CF1 43/64, CF2 43/64 -> CF1 frozen per SELECTION_RULE.md. PANEL_L_CONTRACT.json (A_rich, A_original, CF1, CF1_B0 seed 20261116000; 500 starts) committed before launch; output artifacts/research_v2/paper2_panel_L_eval_20261116_v1; ~2,000 episodes, ~13 h, $0. Do not relaunch; restart runs only unstarted episodes.

# Paper 2 REGRESSION REPAIR authorized; NEW $50 direct-API cap (2026-11-16)

User: "update the 50 from scatch ... i want at least some postive findings, before a run also research again online"; AskUserQuestion: new $50 cap (on top of $38.02 spent), direction "Regression repair, then LLM". Read experiments/weight_space_repair/paper2_regression_20261116/REGRESSION_REPAIR_PLAN.md and REGRESSION_AUTHORIZATION.json. Step 1 local $0 (closed-form distillation of original into rich; dev seeds 814160000-127; new panel L 815160000-499, n=500). Step 2 paid Astra sessions need a frozen session spec committed first. 0 retries; no paid Modal.

# Paper 2 panel on ALL 300 STARTS COMPLETE (2026-11-16 14:10 +04)

Read experiments/weight_space_repair/paper2_core_20261113/PANEL_300_RESULTS.md (primary result). 20 endpoints x 300 starts, 5,999 rows, 0 errors, $0; A_original start 163 missing (interrupted by Nov 14 pause, never rerun). A_original 74.6, A_rich 69.0; 7 LLM edits −2.3 to +3.0 pp vs A, all p >= 0.29. rich_E_r3 beats its random control +11.7 pp (Holm 0.003) only because that control hurts (−8.7 pp, p=0.007). F−E 0, 0, −5.3 pp. C/D within noise. Stage 2 contracts were committed (ae03145) before their episodes. Spend stays $38.02 of $50.

# Paper 2 replication panel COMPLETE (2026-11-15 09:33 +04)

Read experiments/weight_space_repair/paper2_core_20261113/REPLICATION_RESULTS.md. 800 new episodes, 0 errors, $0. Panel (A_rich 71): rich_E_r2 72, rich_E_r3 73, rich_F_r2 69, rich_F_r3 67; B0 74/65/68/68; all p >= 0.45. With pilot, n=3/cell: E 215/300, F 203/300; all 6 rich sessions gained in practice, 0/6 on the panel; F below E in 3/3 pairs (descriptive). Claims: repair, practice-predicts and F>E all Not supported. Spend stays $38.02 of $50.

# Paper 2 replication sessions COMPLETE; panel eval contract frozen (2026-11-15)

User authorized ("im chill with extra session...", then "go for it") four extra rich sessions within the remaining $50 cap. Run artifacts/research_v2/paper2_replication_20261115_v1: rich_E_r2, rich_F_r2, rich_E_r3, rich_F_r3 all valid_edited, 12 calls each, 0 retries, no warnings, $17.4743 (conservative upper bound, not an invoice). Cumulative direct-API spend $38.0159 of $50; any further paid call needs a new user dollar figure. Contract paper2_core_20261113/PANEL_K_EVAL_CONTRACT_replication.json (4 edits + 4 B0 controls seeds 20261115000-3, starts 0-99, A_rich rows reused) frozen and committed before panel evaluation (local, $0).

# Paper 2 panel stages 2/3 SKIPPED by user; drafting RSS Stage 1 paper (2026-11-15)

User: "yeah i would skip and move to draft". Recorded in paper2_core_20261113/STAGED_EVAL_PLAN.md (decision made after stage-1 results were known; disclosed as a deviation). Stage 1 is the only panel analysis. Draft lives in docs/rss2027_paper2/ (IEEEtran, tectonic from artifacts/rss_progress/paper_tools). No runs, $0.

# Paper 2 panel-K STAGE 1 COMPLETE (2026-11-15 00:44 +04)

Read experiments/weight_space_repair/paper2_core_20261113/PANEL_RESULTS.md (panel_stage1_results.json from pre-fixed analyze_panel.py). 12 endpoints x starts 0-99, 1,200 rows, 0 errors, $0. A_original 76, A_rich 71; original_E 76 (+4/-4), rich_E 70 (+8/-9), rich_F 67 (+4/-8); B0 controls 76/71/71; C r0 71/73; D s0 73/76; all McNemar p >= 0.125. No edit improves; practice gains did not replicate. Stages 2/3 not run and not decided; any launch needs a recorded time-based decision first. Paid spend unchanged at $20.54 of $50.

# Paper 2 panel-K STAGE 1 running (2026-11-14 17:38 +04)

Frozen PANEL_K_EVAL_CONTRACT_stage1.json (commit b3afe84): 12 endpoints x panel starts 0-99, nested in the full 26-endpoint contract; see paper2_core_20261113/STAGED_EVAL_PLAN.md. Resumed into artifacts/research_v2/paper2_panel_K_eval_20261114_v1 (pid in _operator/launch_receipt_stage1.json); reuses A_original 0-99; ~1,100 new episodes, ~7.6 h, $0. On completion: completion_paper2_panel_K_stage1.json, then analyze_panel.py with the stage-1 contract. Stage 2/3 not authorized to start automatically; decision by time/deadline, recorded before launch.

# Paper 2 panel-K evaluation PAUSED by user (2026-11-14 02:25)

Contract PANEL_K_EVAL_CONTRACT.json (26 endpoints; commit 7da2d8c message says 24 in error). Run artifacts/research_v2/paper2_panel_K_eval_20261114_v1: 163 rows, all A_original (indices 0-162); index 163 interrupted (counted missing, never rerun); no edited/control endpoint has outcomes. Stop receipt in _operator/stop_receipt.json. User wants to continue later on a smaller set with the option of going larger: any reduced/extendable design must be frozen and committed before the next resume, then resume with eval_panel.py run (skips started episodes). $0.

# Paper 2 P2 pilot COMPLETE; arms B/C/D prepared, panel pending (2026-11-14)

User authorized the 4-session E/F pilot ($10/session = warning only, $50 hard cap) and local $0 runs; "use whatever that will get us to finish the paper" read as: stay within $50, ask for a figure before exceeding it. Read experiments/weight_space_repair/paper2_core_20261113/PILOT_RESULTS.md. v2 (artifacts/research_v2/paper2_pilot_20261113_v2): original_E edited, original_F unchanged (reverted after 2 practice regressions), rich_E edited, rich_F edited; $19.51 + v1 $1.03 = **$20.54 of $50 spent**; no warnings, no retries. Practice outcomes only, no repair claim. Two editors wanted to revert but the final turn cannot execute; disclosed, endpoints taken as recorded. Arm B: 9 norm-matched controls in artifacts/research_v2/paper2_arm_b_20261114_v1. Arms C/D (arms_cd.py, local) running into artifacts/research_v2/paper2_arms_cd_20261114_v1 (pid in _operator). Next: build_contract.py -> freeze/commit contract -> eval_panel.py run on PANEL_K (300 starts, ~26 endpoints, ~60 GPU-h local). Do not relaunch the pilot.

# Paper 2 P0/P1 prepared; pilot NOT launched (2026-11-13)

User "finish the paper with our plan". Local-only milestone; 0 API/0 native/0 training/$0. See experiments/weight_space_repair/paper2_core_20261113/README.md. P0 drafts: CORE_PROTOCOL.json (review_draft_not_launchable; support 36 action-stream tensors, <=65,536 coords, |d|<=5, L2<=53), ACCESS_MATRIX.md, REFERENCE_ALIGNMENT.md (Exp4/8 prompts re-hashed), BUDGET_TABLE.json. P1: wsp_api_bounded.py (text-byte + replayed-output input bound, published tiered rates, shared locked ledger, final reserve, ambiguous charges retained), validated on 27/27 saved real requests (2.9-3.7x); wsp_session_v3.py (final-only turn, endpoint classes, forward refusals, 4-unit final-validation reserve); EVIDENCE_MANIFEST.json (F = E + 4 causal tables); HARNESS_ACCEPTANCE.md; PAPER2_STAGE1_SKELETON.md. 195 WSP tests pass. $10 session guarantees 3+1 calls worst case; historical sessions replay at ~$3.4-4.0. Blocking P2: rendered E/F prompts, 64 local D baseline rollouts + v3 native smoke (need local authorization), execution contract, fresh user approval of 4x$10 pilot under the $50 ceiling. Commit 0679d3d accidentally included an uncommitted REVIEWER_HANDOFF edit; 2252bf2 restores it in history, working copy untouched.

# Paper 2 reset to Astra-led core; planning only (2026-11-13)

User requested an exact completion/paper plan before further runs. Read experiments/weight_space_repair/PAPER2_COMPLETION_PLAN_20261113.md. Original spec A–F restored; failed helper qualification gates optional recovery data only, not natural Astra E/F editing. No new runs authorized by this planning milestone. $50 direct-API ceiling remains unspent; proposed four-session pilot needs safe bounded-request accounting and concrete protocol review. Full replication/confirmation cost is separate. Preserve H assessment-only and all historical results. RSS2027 CFP checked; Stage1 Dec4,2026, proposed provisional venue pending user answer.

# Stage H complete — neither source admitted (2026-11-13)

Independent helper assessment completed: 384/384 episodes, 88,143 actions, about 2.94 hours. Original baseline 46/64 versus helper 47/64: two repairs and one regression, so preservation admission failed. Rich baseline/helper both 50/64: no repairs, no regressions, and no triggered baseline failures, so failure coverage is insufficient. Neither source qualifies for downstream recovery collection/training/W1 under this contract. No dependent runs launched; $0 API spent, with the separately authorized $50 ceiling retained. Numerical readback verified 1,920 artifact and 230 input hashes. These are helper results, not weight-space repair results. Earlier live notes below are historical.

# Direct-API budget update (2026-11-13)

User authorized **$50 total for direct-API Astra** in the current three-stage study. See experiments/weight_space_repair/three_stage_execution_20261113/API_AUTHORIZATION.json. No paid calls yet; no subscription or paid Modal. Source/data gates, an affordable matched W0/W1 scope and validated aggregate budget enforcement remain prerequisites. The full proposed 12-session maximum could cost $115.20 in standard output alone, before inputs; completion within $50 is not promised. Existing transport conservatively reserves full context per request, so admission must be checked before launch. Older scopes remain closed. This supersedes pending-cap notes below.

# Stage H LIVE; durable readback prepared (2026-11-13)

See experiments/weight_space_repair/three_stage_execution_20261113/STATUS.md. Native initialPID11015 with exact receipts in artifacts/research_v2/helper_assessment_20261113_v1_preparation;no duplicate. Readback-only finisher verifies/reports and commits only H_results.json/H_REPORT.md after native completion,never submits dependent compute. Check readback_launch/terminal receipts. Partition/helpergate3tests and execution-manifest2tests passed;target quality not yet approved. Direct-API cap requested asynchronously,pending. No collection/training/WSP/final evaluation launched;runall proceeds only through dependency gates.

# Unified research execution: Stage H AUTHORIZED (2026-11-13)

User run it all authorizes local gated plan execution. Frozen first-stage contract in experiments/weight_space_repair/three_stage_execution_20261113/H_CONTRACT.json and STAGE_H_PLAN.md:64fresh sharedHstarts,2sources×3arms,384episodes/153600actions/8h/180s each,0paid/API/retries.304seed registryH/C/D/V/T frozen;122oldcasefiles excluded. Full source-specific results;engineering collection gate2repairs,0regressions,1specificrepair,2triggeredpreservationcases. Gate is not statistical confirmation. H cannot train;later scopes depend on gates. Output artifacts/research_v2/helper_assessment_20261113_v1;exact launch/terminal receipt sibling _preparation;check before action,no duplicate. Astra direct-API dollarcap asked asynchronously,pending;no paid calls or Modal authorization.169scoped tests pass.

# Unified three-stage + Astra WSP plan ADDED (2026-11-13)

Read experiments/weight_space_repair/THREE_STAGE_WSP_PLAN_20261113.md and companion planning JSON. User requested plan for helper validation,recovery collection/repair,independent evaluation with WSP. W0failure-only and W1recovery-informed Astra direct-API arms are core alongside G0ordinary/G1self-rollout/G2recovery training;LP/ridge/bias conditional. H/C/D/V/T disjoint;helper off for student evaluation. Proposed sample/replica/budget numbers are not frozen authorization;API model/cap unresolved,execution disabled.0new inference/actions/API/paid. No collection/training/editor launch;prior scopes stay closed.

# Automatic recovery-to-policy-repair approach ADDED (2026-11-13)

User requested adding automatic intervention/recovery collection/student repair to existing research. Read experiments/weight_space_repair/AUTOMATIC_RECOVERY_TO_POLICY_REPAIR_20261113.md. Documentation-only extension;0new inference/actions/API/paid. Keep runtime helper vs recovery bank vs helper-free student gains separate. Current4/4 exposed original result is not independent validation or acceptance evidence;rich no repair. Prior self-recovery training negative remains. New assessment/collection/final-test pools must stay disjoint;do not promote exposed data into training. Closely related autonomous recovery-learning work exists;no novelty guarantee. No collection/training/new runs launched;completed scopes closed and paid hold remains.

# Grasp-loss-only comparison TERMINAL (2026-11-12)

Read experiments/weight_space_repair/grasp_only_run_20261112/REPORT.md.6episodes/1614actions/192.45s;original4/4 vs baseline2/4 and priorcombined3/4:2repairs(051,059),0regressions. Rich1/2,no intervention/no repairs. Five full traces exact to priorcombined;059exact through oldabort193,then exact to priortrigger-only rescue.30new artifact+247input/source hashes verified;166tests pass.0paid/API/subscription/weight edits. Candidate frozen in CANDIDATE.json;exposed development result only,not independent validation or qualified fitting bank. New-start comparison is next,not launched. Scope CLOSED;worker exited0;no retries/automatic collection/fitting.

# Grasp-loss-only comparison launch history (2026-11-12)

User ok authorizes six exposed development cases with only28-action alignment abort removed (set60,total cap60unchanged). See experiments/weight_space_repair/grasp_only_run_20261112/PLAN.md and LOCAL_CONTRACT.json.6episodes/2400actions/30min/180s each,0paid/API/subscription/no retries;unchanged trigger/grasp-loss fallback/horizon. Prior results reused,no control relaunch. Output artifacts/research_v2/grasp_only_comparison_20261112_v1;exactPID/launch/terminal receipts sibling _preparation. Check before action;single-use.166scoped tests pass;no independent validation/fitting in this scope.

# Placement guard comparison TERMINAL (2026-11-12)

Read experiments/weight_space_repair/placement_guard_run_20261112/REPORT.md.28episodes/8486actions/909s,0paid/API/subscription/weight edits. Both source qualifications exact;140new artifact hashes and210input/source hashes verified. Exposed original4cases: baseline2/4,oldoracle1/4,trigger-only3/4(repair059),teacher-only2/4(repair051/regression055),combined3/4(repair051/no regressions). Rich1/2all arms;new-trigger arms never intervene.051handback at237 helps;059alignment timeout at193 removes trigger-only rescue; exact paired switch prefixes/states verified. No single arm4/4, no independent repair claim. Next proposed grasp-loss-only guard with60action cap is untested;no automatic followup/fitting. Scope CLOSED;worker exited0.164tests passed before launch.

# Placement guard comparison launch history (2026-11-12)

New user do it authorizes bounded local exposed-case engineering comparison in experiments/weight_space_repair/placement_guard_run_20261112/PLAN.md and LOCAL_CONTRACT.json.6known cases (original051/055/059/063,rich007/030),4qualification episodes then24new comparison arms;cap28episodes/11200actions/90min/180s each,0paid/API/subscription/no retries. Prior scopes closed; original034 stays unknown. New output artifacts/research_v2/placement_guard_comparison_20261112_v1; exact detached PID/launch/terminal receipt in sibling _preparation. Check before launching; single-use. Historical references reused; native equivalence checks are explicit new adapter qualification, not new outcome evidence. No independent-generalization claim or weight fitting.164tests pass; native gates pending.

# Placement safeguards PREPARED (2026-11-12)

User requested trigger/teacher improvements. Separate placement_safeguards.py and placement_guard_screen.py added; historical modules hash-unchanged. See experiments/weight_space_repair/placement_guards_20261112/README.md.164scoped tests passed before input-hardening,6affected tests after. Saved127baseline scan reproduced all old trigger times: successful triggers original24→5,rich16→3; failures2→2,1→0. Both prior original regressions still trigger later. No repair/safety claim:0new inference/actions/API/subscription/$0paid. Native adapter unqualified; SETUP execution_disabled, no launcher/new run/fitting queued. A native comparison needs a new concrete frozen contract; old completed scopes stay closed.

# Saved placement-trace audit COMPLETE (2026-11-12)

Read experiments/weight_space_repair/enriched_oracle_20261112/trace_audit/REPORT.md. All6selected cases/18arms audited from saved data;90artifact hashes,phase/event arithmetic and6contact sheets checked. All4original oracle branches used60alignment actions without release;051success occurred67actions after policy resumed. Harmed055/063 baselines were descending and would finish within teacher window. Trigger ignores vertical progress; teacher lacks grasp-loss exit. Proposed progress-aware trigger/teacher safeguards are unvalidated, no thresholds fit or new runs.0inference/actions/API/subscription/$0paid. Existing scopes remain closed; no fitting/new collection scheduled.

# Failure-enriched FIT screen TERMINAL (2026-11-12)

Read experiments/weight_space_repair/enriched_oracle_20261112/REPORT.md. Amended completion:127 scored baselines + original034 unknown/unretried;145 known completed episodes/33168 actions. Original51/63 baseline successes, rich51/64. Selected original2/4→1/4:1repair(051),2regressions(055,063); rich1/2→1/2,0repairs. Rich007 trigger398 leaves only2action slots. Neither qualifies; both benefit probes lack label coverage (unmeasured).725artifact hashes,6full/feature replays,12prefixes verified. V2 worker exited0; no active work. Real fitting/final evaluation not run.0API/subscription/$0paid. Scope CLOSED; no automatic retries/new collection. See closeout.json and REPORT next steps; do not relaunch completed work.

# Failure-enriched continuation v2 launch history (superseded by terminal entry)

Server restart left v1 with34verified baselines/7920known actions and original034 intent only (unknown,no retry).170artifact hashes reconciled. User repeated continue/recovery instruction: continue ONLY93untouched baselines (original035–063,rich000–063),then unchanged selection/oracle controls. See experiments/weight_space_repair/enriched_oracle_20261112/CONTINUATION.md and CONTINUATION_CONTRACT.json. v2 output artifacts/research_v2/enriched_oracle_20261112_v2, detached exactPID/command/terminal receipts in sibling _preparation (initialPID11439). Check ownership and receipts, never infer completion from missing waiter. Cap189new episodes/75600actions/6h,0paid/API/subscription;unknown debited1episode/400actions. Reuse64lockedstarts;no replacement. Final baseline inventory127scored+1unknown,not unchanged original completion. V1 files read-only. No automatic retry.

# Failure-enriched FIT oracle screen LIVE (2026-11-12)

User do it authorized a new bounded screen. Contract/PLAN: experiments/weight_space_repair/enriched_oracle_20261112/.64new sharedFIT starts,128baselines completed before selecting up to32source/start cases;selected cases get exact replay/oracle/release-only. Maximum224episodes/89600actions/8h/180s each;0API/0subscription/$0paid/no retry. Output artifacts/research_v2/enriched_oracle_20261112_v1;archive/log in sibling _preparation. Check exact intent/progress/selection/completion/failure before any continuation;never duplicate. Oracle and rollout reused unchanged;selection FIT-only and locked before interventions. Prior scopes closed. No automatic fitting or added starts.

# Oracle bottleneck screen TERMINAL (2026-11-12)

Read experiments/weight_space_repair/oracle_bottleneck_20261112/REPORT.md.128episodes/25737actions/2684.02s;640artifact hashes verified,76full replays/20prefixes/32feature replays exact. Original14/16→15/16:one specific repair(newFIT011),0regressions,below2-start progression rule. Rich14/16→13/16:0repairs/1regression;failed cases never triggered. Original trigger probe AUC image.733/head.718/clock.728;not a benefit detector. Rich coverage insufficient. 154scoped tests pass. Real fitting/independent evaluation NOT RUN;no qualifiedFIT bank.0API/0subscription/$0paid;scope CLOSED,no retries/automatic additions. Next proposed failure-enriched FIT screen must be separately frozen; no posthoc gate relaxation.

# Oracle bottleneck screen LIVE (2026-11-12)

User authorized failure separation/oracle/observability/conditional compilation. See experiments/weight_space_repair/oracle_bottleneck_20261112/PLAN.md and LOCAL_CONTRACT.json. New16 FIT starts,2sources×4arms:128episodes/51200actions/6h/180s each maximum;0API/0subscription/$0paid/no retry. Output artifacts/research_v2/oracle_bottleneck_20261112_v1, archived source/log in sibling _preparation. Never resubmit: inspect exact intent/progress/completion/failure. Previous120episode screen remains closed. Real fitting requires prespecified causal and observability prerequisites; no discovery correction fitting.

# Transport causal screen TERMINAL (2026-11-11)

Read experiments/weight_space_repair/transport_causal_20261111/RESULTS.md and STEP4_STATUS.md.120episodes/27711actions/2904.29s;30full no-op and120prefix replays exact;360output hashes verified. XY attenuation original10/15→9/15 (2repairs/3regressions),rich11/15→11/15 (1/1);all repairs shared by Z control. No qualified mechanism; step4 realFIT fitting/candidate/independent evaluation not run. LP/ridge/bias compiler tools synthetic-tested;150tests pass.0API/0subscription/$0paid; scope CLOSED, no automatic retries or followups. Review of nathanrs/weight-space-lp in LP_REVIEW.md.

# Transport causal screen LIVE (2026-11-11)

User authorized steps3/4. New local transport screen contract: experiments/weight_space_repair/transport_causal_20261111/LOCAL_CONTRACT.json; output artifacts/research_v2/transport_causal_20261111_v1. Maximum120episodes/48000actions/6h,180s each;0API/0subscription/$0paid/no retry.30eligible source/start pairs;20-action raw preclip XY attenuation/converse/Z control plus exact no-op. Check exact intent/progress/failure/completion before any continuation; never duplicate. Compilation conditional on qualified effect and FIT-only provenance; exposed discovery corrections forbidden as fitting targets.

# Latest weight-space repair milestone (2026-11-11)

Complete-outcomes v2 driver integrated and locally tested; archived drivers untouched. Saved-data first-loss and transport-stage audits cover all32 trajectories/16 starts. Phase confounding weakens the speed hypothesis; no established repair mechanism. See experiments/weight_space_repair/evidence_refresh_20261111/REPORT.md. Steps3/4 prepared as disabled protocols; native adapter, FIT targets and fresh concrete execution authorization still required. This milestone used0API/0model predictions/0simulator actions/$0paid. No automatic runs or retries.

# Project collaboration preferences

- Diagnosis-only scope TERMINAL (2026-11-11): see experiments/weight_space_repair/
  three_stage_20261110/DIAGNOSIS_RESULTS.md.3valid finals: original/rich unchanged
  no_localized_anomaly; original+1 localized action_out.1.bias[0]. Rich+1 v1 stopped
  on __doc__ inspection and was never repeated.27API Astra/max calls,24native
  episodes/5872actions,30snapshots,$22.30815 conservative accounting(not invoice),
  no ambiguity/0subscription/0retained edits. Original diagnostic zero-bias edit
  raw4pairs:1/4→2/4,2repairs/1regression; final edits removed.10k feedback cutoff
  omitted last case; don't mistake model summary for complete raw outcome count.
  New complete_feedback.py preserves all4 outcomes in2210characters in OFFLINE
  replay; future driver integration/new-condition freeze pending, not retroactive.
  Scope consumed, no automatic retry or unused-budget authorization. Natural
  causal screen remains negative; real compilation still lacks qualified FIT targets.

- Diagnosis continuation v2 (2026-11-10): v1 network_000 stopped after2settled
  API responses on forbidden __doc__ inspection;0native episodes/no final.
  Preserve it; never repeat it. Conservative debit$1.22285. Only untouched
  network_001/002/003 continue under existing four-audit authorization, <=36calls,
  24episodes/48snapshots/7200s/$98.77715, aggregate <=$100. V2 returns counted
  pre-execution kernel refusals and clarifies API; sandbox unchanged. Contracts
  in three_stage_20261110; output artifacts/research_v2/three_stage_diagnosis_20261110_v2.
  Compare versions explicitly; no repair claim or automatic repeat of stopped work.

- Diagnosis-only audits AUTHORIZED (2026-11-10 user “do it” after explicit$100
  scope): four original/rich × unchanged/+1 sessions, direct API Astra/max,
  <=48calls/32practice episode units/64snapshots/9600s/$100;0subscription/no retry.
  Contract and authorization: experiments/weight_space_repair/three_stage_20261110/.
  Output artifacts/research_v2/three_stage_diagnosis_20261110_v1. Check exact
  receipts before continuation; no duplicate sessions. Native causal screen is
  complete and must not rerun. This measures localization, not retained repair.

- Three-stage follow-up LOCAL SCREEN TERMINAL (2026-11-10): read experiments/
  weight_space_repair/three_stage_20261110/RESULTS.md.16episodes/4153actions/464.91s,
  original/new-rich selected success001 and failure002; no-op,+/-1gripper,+1coord4.
  All success cases preserved;0repairs/0regressions for every intervention.
  Four full no-op and12nonzero prefixes exact;16trace hashes/source pins verified.
  In failed cases grasp-proxy loss precedes next strong opening by59/43actions;
  no established corrective mechanism. Real compilation remains gated; synthetic
  FIT-only compiler/checkpoint tests pass. Four diagnosis-only API audits PREPARED,
  not launched; fresh$100scope/cap answer pending.0paid/0API. Do not rerun local
  screen or train on exposed discovery corrections. No queued native work.

- Three-stage follow-up LIVE locally (2026-11-10 user “do all 3”): read
  experiments/weight_space_repair/three_stage_20261110/PLAN.md. New event-local
  causal screen: first shared discovery success001/failure002, original/new-rich,
  no-op/+1 gripper/-1 gripper/+1 coordinate4,20-action window;16episodes/6400actions,
  180s each/3600s total,$0paid/0LLM/no retry. Full no-op and every branch prefix
  must match saved traces exactly. Output artifacts/research_v2/
  three_stage_causal_20261110_v1. Do not duplicate or modify pinned run sources.
  Four diagnosis-only API audits are prepared, NOT authorized: proposed$100 cap,
  48calls/32practiceepisodes; approval pending. Compiler is synthetic-tested;
  real FIT fitting requires qualified causal targets, never exposed corrections.

- Qualified original blind test TERMINAL (2026-11-10):read experiments/weight_space_repair/
  qualified_blind_test_20261110/results/RESULTS.md. Fault found injected coordinate,
  zeroed bias:1 repair/1 regression/1 persistent failure;reverted;final rejected
  because native validation missing for reverted current patch after8-unit budget.
  Healthy valid unchanged.19APIcalls,16native episodes/5122actions,$16.16 conservative
  accounting(not invoice),0subscription;independent panel skipped,0fresh episodes.
  Scope closed,no retry/automatic newcalls. Preserve gate failure and negative result.

- Qualified original blind test LIVE (2026-11-10 user go for it):new $50 ceiling
  approved,24 directAPI Astra/max calls max,16 practice+24 independent native
  episodes max;0subscription. Root artifacts/research_v2/
  qualified_blind_test_20261110_v1;AUTHORIZED_PLAN.json and source archive under
  qualified_blind_test_20261110_v1_preparation.128 tests pass; all pins verified.
  Two healthy/+1 original audits; only valid nonzero fixed fault final enters
  locked8-start independent panel. No retry,fallback,training or auto expansion.
  Check root/audits completion or failure receipts before continuation.

- Qualified original blind test PREPARED (2026-11-10 user do it): see experiments/
  weight_space_repair/qualified_blind_test_20261110/README.md and receipt.json.
  Two fresh healthy/+1 original-source audits,Astra/max directAPI,24 calls max,
  16 practice+24 independent native episodes max. New proposed $50 cap awaits
  explicit spend authorization; old paid scope closed. Draft disabled;0calls.

- Fault qualification TERMINAL (2026-11-10):96 local episodes completed,2936.58s,
  0API/0subscription/$0paid; all hashes verified. Original clean14/16,+.25 9/16,
  +1 0/16;rich clean9/16,+.25 8/16,+1 0/16. Only original+1 passes frozen rule
  (Holm p=.03125);rich+1 does not (p=.09375),despite observed total failure.
  Read experiments/weight_space_repair/fault_qualification_20261110/RESULTS.md.
  No thresholds relaxed,no queued editor run;scope consumed. New panel exposed.

- Fault qualification LIVE (2026-11-10 user do it after preparation):96 local
  episodes,original+new-rich,8 fresh starts×2 flow draws×3 conditions per source
  (clean,x-bias+.25,x-bias+1). Frozen plan in artifacts/research_v2/
  fault_qualification_20261110_v1_preparation;output fault_qualification_20261110_v1.
 0API/0subscription/$0paid;180s/episode,5400s/source,10800s total. Exact inverse
  tensors verified; no repeated native oracle. Qualification rule/limitations in
  experiments/weight_space_repair/fault_qualification_20261110/README.md. No retry,
  tuning,replacement starts or automatic LLM promotion. Check receipts first.

- Next-stage preparation COMPLETE (2026-11-10): experiments/weight_space_repair/
  next_stage_preparation_20261110/README.md.19 admitted top-level attempts indexed,
  225 unique saved Square states consolidated,32 command-event packs hash-verified.
  Command bands are observations, not grasp/contact labels. Qualification protocol
  prepared disabled; sample sizes/magnitudes/caps unresolved. Billing unreconciled
  pending provider records.0API/0native steps/$0paid; no new run authorized here.

- Offline trajectory audit COMPLETE (2026-11-10): read experiments/weight_space_repair/
  trajectory_audit_20261110/REPORT.md and RESEARCH_ROADMAP_20261110.md.32 trace
  hashes/initial RGB/noise prefixes verified;0 historical state-hash overlaps.
  First x command reduced onall8 starts(mean−0.07983 controller units),but1repair/
  2regressions.7 exported figures,all discordant cases; contact causation unmeasured.
  Saved-data analysis only,0API/0simulatorsteps/$0paid. Full stages0–7 completion
  and future branches listed; no new execution authorization or queued work.

- Independent calibration TERMINAL (2026-11-10):32 local episodes/8 fresh starts
  complete,0API/0subscription/$0paid,761.57s. Damaged7/8,LLM6/8,clean5/8,
  matched-coordinate control4/8. Primary LLM-vs-damaged:1 repair,2 regressions,
  −12.5pp,bootstrap95%[−50,+25]pp. Practice improvement did not replicate;
  injected perturbation not consistently harmful. Read experiments/weight_space_repair/
  calibration_independent_results_20261110_v1/RESULTS.md. All hashes verified.
  No tuning/retry/new run; panel now exposed; old sealed8 remain unopened.

- Independent calibration LIVE (2026-11-10 user write interpretation and start
  independent starts): local GPU only,$0paid,0LLM/0subscription,32 episodes across
  8 fresh starts and4 fixed arms: damaged rich,submitted editor,clean/exact inverse,
  same signed scalar delta on seeded non-x coordinate5. Frozen contract/selection
  lock in artifacts/research_v2/calibration_independent_20261110_v1_preparation;
  output calibration_independent_20261110_v1;7200s total,180s/episode. No tuning,
  retry,training,replacement starts or opening old sealed8 paper-pilot seeds.
  See calibration_api_results_20261110_v2/MECHANISTIC_INTERPRETATION.md and
  independent_start_receipt.json under experiments/weight_space_repair. This is
  small development-stage independent calibration, not full six-arm confirmation.

- API calibration TERMINAL (2026-11-10): direct Responses Astra/max; read
  experiments/weight_space_repair/calibration_api_results_20261110_v2/RESULTS.md.
  Rich unchanged abstains (0 edits,2/4→2/4); injected rich one-coordinate median
  bias edit improves1/4→3/4 on exposed starts, not exact inverse or confirmed
  natural repair. Both submitted;18 completed continuation calls,16 native episodes/
  4211 actions. Original audits remain incomplete. Aggregate20 calls:19 completed,
  1 operator-interrupted; conservative $44.1618 includes $27.45 ambiguity reserve,
  not invoice. Scope consumed; no active audit or automatic retry.128 tests pass.

- API continuation LIVE (2026-11-10): only never-started audit_002/audit_003
  under calibration_api_contract_20261110_v2.json, output calibration_api_20261110_v2
  in artifacts/research_v2. Phase-aware adapter selects final_answer, retains full
  history;128 tests pass. v1 stopped on adapter concatenation plus operator interrupt;
 0 native episodes; see calibration_api_results_20261110_v1. Prior conservative
  charge $28.0579 includes ambiguous-call $27.45 reservation; continuation cap
  $71.9421, aggregate <=$100. No repeat of stopped original-source audits.
  Key loaded privately from ignored .env; never print or stage credentials.

- API calibration AUTHORIZED (2026-11-10 user sure): four fresh audits,
  $100 total ceiling,48 calls/64 snapshots/32 native episode units/9600s,
  Astra/max,16000 output tokens/call; no retry/training/oracle repeat/sealed cases.
  Contract: artifacts/research_v2/calibration_api_contract_20261110_v1.json
  (workspace-relative). See experiments/weight_space_repair/api_transition_20261110/
  authorization_receipt.json. Frozen inputs/source/qualification/prompt hashes
  verified; not launched because OPENAI_API_KEY is absent. Approval persists;
  do not ask again for this scope/cap. Confirm output absence before launching.

- Calibration v2 TERMINAL (2026-11-10): subscription quota stopped audit_000
  at turn7 after6 audited turns,4 snapshots,8 episodes/2648 actions;0 final
  submissions,3 audits never started. See calibration_results_20261110_v2 under
  experiments/weight_space_repair. Source/input hashes verified before API edits.
  User requests API going forward. API transport implemented, offline-tested;
  no paid requests. See api_transition_20261110/README.md for disabled concrete
  four-audit scope and proposed $100 ceiling. Requires explicit scope/cap approval,
  secure API key, and freshly frozen setup/source pins before launch. No subscription
  retry, oracle repeat, natural-repair promotion, training or sealed evaluation.

- Calibration format fix COMPLETE (2026-11-10): see experiments/weight_space_repair/
  calibration_format_fix_20261110/README.md. JSON-fence alias now wired through
  session driver only with new contract allow_json_forward=true; literal forward
  example added to matching prompt.113 scoped tests pass, all3 rejected replies
  parse offline;0 new calls or dispatch. Existing attempts stay incomplete.
  New execution needs new source/setup/prompt pins and capacity; no silent retry.

- Blinded calibration TERMINAL (2026-11-10): read experiments/weight_space_repair/
  calibration_results_20261110/RESULTS.md. Three audits stopped on json-vs-forward
  fence mismatch before inference; fourth hit subscription quota after noticing
  and editing the injected rich x-bias.13 launches/12 audited turns,8 snapshot
  units,2 baseline episodes/519 actions,0 final submissions,0 candidate native
  tests,$0paid,0training. No editor recovery claim. Sources unchanged; no active
  audit. Keep all failures. An offline tested opt-in JSON-fence adapter exists
  but is not wired into execution; no automatic retry under unused reservations.

- Blinded calibration LIVE (2026-11-10 user ok lets do it): four fresh audits
  under artifacts/research_v2/calibration_live_contract_20261110.json and output
  calibration_live_20261110_v1.48 CLI turns/64 snapshots/32 native episode units,
  9600s remaining cap,$0paid,0training; oracle already complete, never repeat.
  Neutral prompts, isolated copies, guarded service and paired final validation.
  103 scoped tests passed before launch. Inspect terminal/status receipts before
  continuation; no silent retry or automatic natural repair.

- Calibration oracle COMPLETE (2026-11-10): see calibration_preparation_20261110/
  README.md under experiments/weight_space_repair. Four restored native traces
  byte-match all9 arrays;1,339 actions/174.66s,$0paid,0LLM,0training.99 scoped
  tests pass; sources unchanged. Neutral public prompts prepared and leak-audited;
  clean temporal packs stay evaluator-private. This is known-inverse qualification,
  not editor recovery. Oracle scope consumed; no automatic repeat or queued audit.

- Calibration service/evidence (2026-11-10): new guarded CalibrationService,
  eight saved-trace packs/270 temporal observations, and CALIBRATION_BOUNDED_SCOPE.json
  are prepared.97 scoped tests pass. Scope is disabled:4 audits,48 CLI launches,
  64 snapshot units,36 total policy episodes including4 oracle,3h cap,$0paid.
  Needs frozen neutral exports/prompts and native oracle qualification before
  separately authorized execution. Private packs must not enter blind prompts.

- Calibration preparation (2026-11-10): see experiments/weight_space_repair/
  calibration_preparation_20261110/README.md. Initial exposure registry, temporal
  schema, private bias inverse and disabled draft contract are implemented;
  93 scoped tests pass. Synthetic oracle restoration is not native recovery.
  New-service integration, temporal pack population, private export audit and
  frozen scope remain prerequisites. No new experiments or paid work launched.

- Paper2 completion planning (2026-11-09): read
  experiments/weight_space_repair/RESEARCH_COMPLETION_PLAN.md. The appended
  reviewer answer is external feedback, not established causal evidence or an
  adopted numerical protocol. Next milestone prepares calibration and evidence
  interfaces; execution remains disabled until a fresh concrete run scope.
  Preserve the user-added answer and historical handoff evidence index.

- Paper2 reviewer handoff (2026-11-09): start with
  experiments/weight_space_repair/REVIEWER_HANDOFF_20261109.md for the consolidated
  history, checkpoint lineage, failed/incomplete attempts, reference adaptations,
  related work and proposed next steps. Its evidence index reconciles three WSP
  execution segments:82 launches/81 audited completed turns/94 snapshot units/
  48 charged episode units;41 complete and4 partial episodes,3 never dispatched;
  5 valid unchanged finals and5 incomplete sessions. No successful repair or
  causal fine-tuning difference. This is documentation/local saved-data review
  only; no experiment is launched or newly authorized. Earlier milestone notes
  retain their historical scope; read the newest terminal results first.

- New closest robot literature found2026-11-09: read the first section of
  experiments/weight_space_repair/WSP_METHOD_NOTES.md before planning Paper2.
  arXiv2611.09376 and the Robotics Weight Editing author report directly overlap
  robot WSP. Distinguish lexical repair, motor-policy repair and predictive-world
  dynamics; do not claim first robot/VLA WSP. No new experimental scope is implied.

- Retry180 COMPLETE: read experiments/weight_space_repair/WSP_RETRY_180_RESULTS.md.
  Both17-turn sessions completed: original tested1,536-weight MLP attenuation;
  rich tested1-weight gripper-flow bias. Both preserved the selected success but
  repaired0 failures,then reverted and validated zero-edit final patches on
  separate paired starts. Rich failed-case grasp/lift progress deteriorated.
 34 CLI launches/64snapshot units/16 complete native episodes,no errors/timeouts,
  no training/paid API/Modal.84 scoped tests pass. Timing gate passed both400-step
  baselines byte-exact (39.08s/38.17s). Fresh8 endpoint seeds remain unopened;
  evaluation skipped both valid zero patches. No driver/kernel is running or
  queued. This authorization is consumed; preserve all rejected edits and prior
  stops,no automatic retries. No successful repair or causal fine-tuning
  difference is demonstrated. Full A-F and confirmation remain pending.

- Fresh user "then do it again" (2026-11-09) authorizes a new bounded retry of
  the TWO NATURAL sessions, not old control audits. First qualify180s native
  deadline on2 exposed400-action baselines under WSP_TIMING_180_20261109_CONTRACT.json
  (600s local,$0paid,0LLM). Only after exact full replay passes: original+new FIT-rich,
  gpt-6-astra/max subscription CLI,40 launches/4800s total,180s episodes; same
  patch/snapshot/episode limits and unused8 endpoint seeds. Endpoint total cap
 3600s/profile accommodates16 episodes at180s plus setup; no extra seeds/cases.
  No training,paid API/Modal,model fallback,old audit rerun or silent retry. Preserve
  all previous stops. Freeze actual retry contract/hashes after timing passes.
  Earlier consumed scopes below are history; this is fresh explicit authorization.

- WSP bounded continuation COMPLETE (2026-11-09): read
  experiments/weight_space_repair/WSP_CURRENT_STATUS.md and
  WSP_CONTINUATION_RESULTS.md. All four continuation sessions stopped at the
  frozen90s native episode cap; no natural edit or endpoint result. Combined
  segments48 CLI launches/47 audited turns,3 zero-edit finals,5 incomplete
  sessions (1quota/4timeouts),30snapshot units/32charged episode units.25 full
  episodes+4partial prefixes preserved. All4 prefixes match prior references
  byte-for-byte across9 arrays; source checkpoints unchanged.80 scoped tests pass.
  No WSP driver/kernel remains running,no paid API/Modal,no training. No retry.
  Earlier live/continuation authorization is consumed. WSP_NEXT_RUN_TEMPLATE.json
  is DISABLED: proposed180s configurable cap is unit-tested but not qualified
  natively; requires a fresh concrete scope and timing check before further runs.
  Do not present runtime stops as task failures,negative repair evidence or a
  completed original-versus-rich mechanism comparison. Exact used sources were
  archived before deadline plumbing changed. Paper1 remains untouched.

- WSP continuation (2026-11-09 user "continue") is frozen in
  experiments/weight_space_repair/WSP_CONTINUATION_20261109_CONTRACT.json.
  V1 stopped on subscription quota:41 launches,3 zero-edit final submissions,
  fourth audit incomplete. Preserve that audit; never retry it. Only previously
  unstarted audit_network_004/005 and repair_X/Y may run once,64 additional CLI
  launches/7200s maximum,combined <=105 versus original112 cap,$0paid,no training.
  Indexed v5 setup adds neutral snapshot/episode/replan metadata and explicit
  existing API restrictions; v1 remains unchanged. Do not pool cross-version
  audits as identical prompts. Both natural sessions use the same v5 protocol.
  Original eight-start endpoint seeds remain locked and unopened.
  See WSP_LIVE_PILOT_RESULTS.md for the preserved interrupted first segment.

- WSP live pilot now frozen under the current do-it task (2026-11-09):
  WSP_LIVE_PILOT_20261109_CONTRACT.json. Native and full-feedback gates passed.
  Up to6 blinded audits +2 natural repair sessions,112 CLI launches/4h admission
  cap,ChatGPT subscription/local GPU,$0paid API/Modal,no training,no retries.
  Fixed per-session tensor/episode/turn limits and neutral active prompts.
  Head-suppressed copies are NONDEGRADING controls,not qualified faults; only
  bias copies qualify for fault-recovery claims. New8-start pilot endpoint seeds
  locked before editing; evaluate only valid nonzero natural submissions.
  No full A-F confirmation or general repair claim from this bounded pilot.

- WSP native qualification COMPLETE (2026-11-09): read
  experiments/weight_space_repair/WSP_QUALIFICATION_RESULTS.md. Both full kernels,
 192 exact attention chunks,noop parity,prefixes and direction grid passed.224
  predictions,4 short prefixes,32 fault episodes,8267actions/1193.23s,$0paid,no LLM.
  First8: original5/8,rich6/8; injected bias both2/8; head suppression6/8,7/8.
  Bias changes qualify descriptively; head changes do NOT qualify as faults.
  Preserve all; no significance/mechanism/repair claim. New feedback qualifier
  checks4 snapshots with full activations plus2 saved-state summaries,0newactions,
  before bounded live WSP under the current do-it task. Earlier no-run notes
  describe completed preparation, not a request to stop current authorized work.

- Fresh user do it (2026-11-09) authorizes WSP native qualification first.
  WSP_QUALIFICATION_20261109_CONTRACT.json freezes one local hour/$0paid/no LLM:
  both models,192 matched attention snapshots,noop/kernel/prefix parity,20
  direction-grid predictions and32 faulted episodes on first8 exposed starts.
  No training,old full-source rerun,confirmation or scored retries. Preserve all
  failures; qualify injected faults before blind LLM audits. Earlier preparation
  no-run notes remain historical; this is a new concrete scope.

- Four WSP setups PREPARED ONLY (2026-11-09 user: plan all, make setups
  available before any runs). Read experiments/weight_space_repair/WSP_RUN_PLAN.md,
  WSP_PROMPT_ALIGNMENT.md and WSP_SETUP_STATUS.json. Full tensor sandbox/store,
  direct-edit session/launcher, direction/dose/random grid, observational attention
  + head interventions, blind copy/injection/localization helpers implemented.
  MainX/Y and six blind audit prompts, inventories/catalogs/keys/diffs are under
  artifacts/research_v2/weight_space_repair_wsp_setup_20261109_v4.63 scoped tests
  pass including real OS-isolated SYNTHETIC kernel and mocked three-turn session.
  No new LLM/LeWAM prediction/rollout/training/real checkpoint edit or paid job.
  Launchers reject prepared contracts. Native adapter qualification, actual budgets,
  patch limits, minimum validation and final partitions/locks remain to freeze.
  Candidate identity binds validation: an earlier patch cannot qualify a later one.
  This instruction authorizes preparation, not research execution; no job queued.

- User narrowed literature to Weight-Space Programming and direct follow-ups
  (2026-11-09); retain useful techniques, avoid substituting generic editing papers.
  Read experiments/weight_space_repair/WSP_METHOD_NOTES.md first. OpenWSP is a
  relevant independent Exp8 implementation, not the original unpublished harness;
  its new live edit and replayed author edit have different results. Retain full
  tensor kernel, direction/column edits, dose-response, paired native behavior,
  attention probes, healthy/planted-fault controls and versioned dtype-exact patches.
  All LeWAM transfers remain proposed; no new call/job/install during this review.

- User requested reference-matched actual repair, then steered: check larger-model
  literature FIRST (2026-11-08). Review: experiments/weight_space_repair/
  LARGE_MODEL_METHOD_REVIEW.md. ReferenceExp8 uses full tensor kernel + counted
  inference,max effort,no gradients/training; independent WeightLoop restricts
  editing to128 readout weights. No new model call/rollout/update. Repair request
  remains open; do not call diagnosis-only/top-entry summaries an exact replication.
  Original has15,891,308 stored entries including buffers; no full serialization
  tokenizer preflight was measured. Large-model/subnetwork protocol choice not frozen.

- Reference audit CORRECTION (2026-11-08): published Experiment4 explicitly
  accepts the identical disabled-Code-Mode startup notice. Our0/2 strict-valid
  count is an extra local gate, not failed LLM calls/reference violations. Both
  calls completed tool-free; original receipts preserved. See diagnosis_results/
  reference_audit.json and DIAGNOSIS_PILOT_RESULTS.md addendum. No live rerun is
  needed to resolve this notice. Future harness alignment should distinguish
  this exact documented startup notice from genuine turn/model/tool failures.

- Diagnosis pilot COMPLETE (2026-11-08). Read
  experiments/weight_space_repair/DIAGNOSIS_PILOT_RESULTS.md. Two blinded
  gpt-6-astra/high subscription attempts returned no justified edit and nominated
  original block0 out_action / new FIT-rich block1 out_action. Strict calls0/2
  valid due to pre-turn disabled-Code-Mode error, despite no tool use/completed
  replies. Original failures retained; separately schema/citation-checked replies
  received exploratory controls:96 exact baselines,288 random predictions,
  both contrast intervals include0. No mechanism/repair,weight update,rollout,
  paid job or retry. Scope consumed; never repeat these calls/controls as pending.

- Fresh user “do it” (2026-11-08) authorizes the bounded diagnosis pilot in
  experiments/weight_space_repair/DIAGNOSIS_PILOT_20261108_CONTRACT.json:
  one tool-free gpt-6-astra/high attempt per blinded original/new FIT-rich model,
  followed by fixed-input random controls for at most two nominated modules/model.
  Local/subscription CLI only, $0 paid API/Modal, no retries, weight edits, training
  or simulator actions. Abstention is valid. Earlier no-live-call notes are
  historical; completed training/replay/zero-ablation runs must not be repeated.

- New FIT-rich replay and LLM preparation COMPLETE (2026-11-08). Read
  experiments/weight_space_repair/NEW_RICH_RESULTS.md and receipt. New checkpoint
  SHA8c489405:11/16 vs original10/16;2gains/1loss,9shared successes/4shared failures.
  Discovery only,pairedCI[-12.5,+25]pp,p=1,oneFTseed; no improvement/repair claim.
  Rich3528actions/375.20s,original16recordings reused without reruns. LLMpackv2
  has96matched snapshots/model,2304zero effects,192exact state-output controls,
  eight counterbalanced plain/diagnostic prompts. No live LLM call. Packs under
  artifacts/research_v2/weight_space_repair_llm_ready_20261108_v2; budgets unfrozen.
  Viewers original4195/rich4196/paired4197 passed desktop/mobile/dark/playback.
  No ML process queued/active; never repeat completed training/replay/diagnostics.
  Historical D checkpoint still unavailable; Paper1 unchanged.

- New FIT-rich training COMPLETE (2026-11-08): see experiments/weight_space_repair/
  RETRAIN_RESULTS.md. New checkpoint SHA8c489405,1665updates,5 exact complete
  passes:53200ordinary/31325joint-corrective presentations. BN buffers/native
  reload/source snapshot/row ledger independently verified;588.06s local/$0paid.
  This is NEW FIT-rich s7/pass5, not historical D. NEW_RICH_DISCOVERY_20261108_CONTRACT.json
  pins rich-only same16 replay; original rollouts reused. All live LLM calls
  remain outside scope. Never relaunch this completed fit.

- Training preflight correction (2026-11-08): V1 stopped before any optimizer
  update because113cached progress successes include37progress-only cases.
  RETRAIN_20261108_V2_CONTRACT.json preserves the joint-success criterion and
  selects76joint FIT corrections/6265starts,57episodes, alongside10640ordinary
  FIT starts. New output weight_space_repair_retrain_20261108_v2. V1 receipt
  retained; no source/score gate relaxed, no model update repeated.

- New Paper 2 training AUTHORIZED (2026-11-08 user: recheck Modal, then train).
  Name/ID readbacks again failed. RETRAIN_20261108_CONTRACT.json under
  experiments/weight_space_repair locks one NEW FIT-rich checkpoint from original
  source, seed7,5 complete passes over10640ordinary/7791corrective FIT rows,
  policy-preservation5, full native weights with source BN buffers fixed,
  batch32,1665updates, local3600s/$0paid. Explicitly differs from historicalD.
  Original131 joint correction traces survive but this run preserves the72FIT
  episode boundary and113FIT correction traces. Read RETRAIN_RUN.md before
  continuing; never overwrite old artifacts or claim the deleted checkpoint was
  recovered. No live LLM call is authorized. This fresh user authorization
  supersedes the earlier no-retraining note for this separately named new run.

- Paper 2 rich replay PREPARED, ASSET UNAVAILABLE (2026-11-08). User authorized
  rich-only same16 discovery replay and LLM preparation. Read
  experiments/weight_space_repair/RICH_RUN_STATUS.md and RICH_RUN_READINESS.json.
  Exact primary D_s7_w5/pass5 SHA2fa4eefc was absent from all67 local pt files;
  current Modal profile rsb-research/main exposes no Volumes and both historical
  name/ID lookups failed. Repo and older conversations establish path/identity
  only. Rich runner and matched own-encoder/counterbalanced LLM-preparation tools
  implemented;42 tests pass. No rich inference, new simulator action, model fit,
  live LLM call or paid job occurred. Never substitute another checkpoint or
  retrain to recreate the missing artifact. Restore verified bytes to continue
  the committed RICH_DISCOVERY_20261108_CONTRACT.json. Paper1/results unchanged.

- Paper 2 direction (2026-11-08): user wants original-versus-rich fine-tuned
  mechanistic/LLM comparison. See experiments/weight_space_repair/ORIGINAL_VS_RICH.md.
  Keep training origin and checkpoint identity explicit; both are frozen during
  diagnosis. Proposed first rich checkpoint is primary D_s7_w5/pass5, expected
  SHA2fa4eefc; verify bytes before use. Reuse original16 discovery recordings,
  separately encode shared RGB with each model, counterbalance model labels,
  and causally test LLM hypotheses. Design only; no new rollout or LLM call.

- Paper 2 discovery COMPLETE (2026-11-08): 16 new locked Square starts, frozen
  policy 10 successes/6 failures, 4,091 actions in477.66s, local/$0paid/no retries.
  Read experiments/weight_space_repair/DISCOVERY_RESULTS.md and receipt. Native
  outcomes and sampled saved-noise predictions reproduced; source model and27
  hash-pinned implementation files verified unchanged. Raw exact RGB/noise/states
  and all16 videos stay under artifacts/research_v2/weight_space_repair_discovery_20261108_v1.
  Viewer localhost:4195 checked desktop/mobile/dark, playback/seeking/all cases.
  Discovery only, no repair/mechanism/confirmation claim. Do not rerun collection,
  extend to40/40, invoke LLM or fit under this completed scope. Next exact-input
  causal controls require their own locked diagnostic scope. Paper1 unchanged.

- Paper 2 engineering milestone (2026-11-08): CUDA/EGL and native Square prefix
  replay verified locally; exact copied-checkpoint state/RGB/action/noise parity.
  B/C/D generation, A-F checkpoint evaluator, paired failure-evidence prompts and
  clustered analysis implemented under experiments/weight_space_repair. Read
  ENGINEERING_STATUS.md, its receipt and PIPELINE.md there. Only 24 engineering
  simulator actions and a synthetic-target gradient check; no repair claim, live
  LLM rerun, fresh corpus, research sweep, confirmation or paid work. First dtype
  and boolean-mask preflight failures retained outside Git. Numeric gates remain
  unfrozen; Paper 1 unchanged.

- Tool Hang generality v2 COMPLETE, SOURCE GATE FAILED (2026-11-03). Eight TRAIN-only starts,16prefixes,32source attempts local RTX4090/$0 paid. Reset0/16, progress0/16, joint0/8 vs required4. All32 traces independently verified. No takeover had assembled frame, so all16 reset/progress traces byte-identical; no preservation effect or learned-policy second-task result. Fits/evaluation stopped. Read research_v2/TOOL_HANG_GENERALITY_REPORT.md and STATUS. Return to mechanism decision; no job active.

- Tool Hang generality v2 COLLECTION ACTIVE locally (2026-11-03). Canonical no-update preflight passed; raw-to-canonical state error0, RGB MAE9.904/255, exact canonical repeat reset. Contract ab74ed2. Local PID7255/task bash-3oyp3kuz, output artifacts/research_v2/toolhang_generality_v2. Do not edit pinned collector/module during execution or duplicate scored cases. Training/evaluation remain gated.

- Tool Hang generality v2 AUTHORIZED (2026-11-03 user local retries fine). Exact TOOL_HANG_GENERALITY_CONTRACT_V2.json, local GPU/$0 paid. Canonicalize once then require exact state/RGB repeat reset; completed prefixes need no correction. Engineering retries allowed, no scored-case/outcome retries. Same eight TRAIN-only starts/two takeovers/two sources/four-initialization joint gate. V1 failure preserved; no v2 native action yet.

- Tool Hang generality v1 PREFLIGHT FAILED/STOPPED (2026-11-03). Exact packed-state restoration passed, initial-versus-restored RGB equality failed. Zero simulator actions, policy forwards, source attempts, updates or scored rollouts. No qualification outcome. Frozen no-retry scope consumed; preserve failure and do not rerun without separately versioned authorization. Read research_v2/TOOL_HANG_GENERALITY_STATUS.md. Preparation commit 0f74bcc.

- Tool Hang generality qualification PREPARED (2026-11-03 user start with Tool Hang/local GPU). Read research_v2/next_steps/17_TOOL_HANG_GENERALITY.md and TOOL_HANG_GENERALITY_CONTRACT.json. New eight-case TRAIN-only native-factory paired reset/progress source qualification; local RTX4090, $0 paid, six-hour cap, no retries/training/scored evaluation. Assets fetched read-only to artifacts/research_v2/toolhang_generality_v1/storage and hash-verified. No native preflight or source action has run yet. Preserve all outcomes; failed source gate stops dependent fits. Do not reuse old opened panels.

- Final submission handoff (2026-11-03): docs/submission_20261102/FINAL_HANDOFF.md.
  Final upload PDF is docs/submission_20261102/paper.pdf (6pages), NOT the13page
  extended record or original frozen manuscript. Submit current bounded negative
  study without new simulator-start corrections; those remain future work.
  Paper prepared and reviewed, NOT submitted. No experiment queued.


- Final saved-failure/coverage audit COMPLETE (2026-11-03). Read
  research_v2/FRESH_FAILURE_COVERAGE_REPORT.md under experiments/rich_supervision.
  All110failed+48successful-counterpart trajectories restored; all7791FIT
  correction starts audited. No actions/inference/training/paid jobs. Ordinary
  candidate did not use corrective data. No new fit selected from this audit;
  close this paper campaign and submit. Native-factory source qualification
  remains a separate future hypothesis. Fresh200panel now diagnostically used;
  never reuse as untouched confirmation for a newly designed method.


- Fresh paired checkpoint confirmation COMPLETE. Frozen 148/200; pooled ordinary 142/200. Paired difference -3.0pp,95%CI [-10.0,+4.0], exact McNemar p=0.470879.
  No improvement established by the predeclared criterion. Read research_v2/FRESH_CHECKPOINT_CONFIRMATION_REPORT.md.
  No training/paid work;400rollouts saved. Papers rebuilt with automated
  checks; updated pages and result chart visually reviewed2026-11-03. No automatic expansion.
  Earlier running/authorized entries below are historical.


- Fresh paired checkpoint confirmation AUTHORIZED (2026-11-02 user do that).
  FRESH_CHECKPOINT_CONFIRMATION_CONTRACT.json locks pooled ordinary26600 vs
  original frozen,200new factory starts/400rollouts,local6h,$0paid,no training
  or retries. Check artifacts/research_v2/fresh_checkpoint_confirmation_v1 and
  exact user service lewam-fresh-confirmation-v1 before continuing. Never
  duplicate. No method-level claim from this single candidate checkpoint.


- Latest teacher information-gap diagnostic COMPLETE (2026-11-02). See
  experiments/rich_supervision/research_v2/TEACHER_GAP_REPORT.md. All5208 saved
  pairs analyzed with frozen27/9/9 episode split. Long-history MSE0.5313,
  plus-memory0.4710, persistence0.2896; no privileged block passed its screen.
  Saved-score/model reconstruction audit passed. Diagnostic closed without
  sweeps; no policy training, simulator actions or paid jobs. Submission PDF
  updated (6pages), extended record12pages; original frozen paper unchanged.
  Earlier authorized/unexecuted statuses below are historical, superseded.


- Teacher information-gap diagnostic AUTHORIZED (2026-11-02 user start and
  finish next experiment). TEACHER_GAP_CONTRACT.json: existing5208FIT pairs,
  frozen64keypoint coordinates,27/9/9episode split; observable short/long
  histories then crossed privileged state/pre-action memory ridge readouts.
  Local extraction30min/readouts20min,$0paid,no simulator/policy updates/retries.
  Check artifacts/research_v2/teacher_gap_execution_v1 before continuation.
  Preserve development selection before evaluation;not fresh confirmation.

- Latest (2026-11-02): submission/read-only audit/design milestone COMPLETE.
  New six-page RSS Stage1 candidate docs/submission_20261102/paper.pdf; original
  frozen paper unchanged. Extended11-page record includes all follow-ups/audit.
  Original1900confirmation records independently rechecked. Saved paired-data
  audit:16exact two-frame-history groups with standardized action MSE>=.01,
  across15episodes; all also change teacher phase AND simulator state, so no
  isolated mechanism or policy improvement. Read TEACHER_OBSERVABILITY_REPORT.md
  and next_steps/14_TEACHER_INFORMATION_GAP.md under research_v2. Next offline
  crossed state/memory diagnostic is SPECIFIED, NOT EXECUTED. Failed paired
  corpus remains barred from policy training. No jobs queued/no paid work.
  Candidate not uploaded: authenticated OpenReview access is unavailable.

- Latest correction-weight screen COMPLETE. Read research_v2/CORRECTIVE_WEIGHT_REPORT.md
  under experiments/rich_supervision. All fitting/evaluation/reporting completed;
  screen failed, tested coefficient/recipe closed. No automatic new work.

- Correction-weight recovery AUTHORIZED (2026-11-02 user "do it"). Original
  host environment restarted; no owned services/processes or exit receipt.
  Saved checkpoint6800 verified with optimizer/coverage/source encoder intact.
  CORRECTIVE_WEIGHT_RECOVERY_CONTRACT.json: one local resume to26600, one
  unstarted48-case evaluation,$0paid,no further retry. Check
  corrective_weight_recovery_execution_v1 and its supervisor receipts.
  Original checkpoint/evidence immutable; no control reruns or confirmation.

- Correction-weight screen AUTHORIZED (2026-11-02 user "do them all").
  CORRECTIVE_WEIGHT_CONTRACT.json locks one local encoder-locked rich fit
  at coefficient0.1 and48evaluations; preserve ordinary43/48 and weight1
  rich41/48 controls. No paid jobs/retries/extra coefficients/confirmation.
  Native unit-weight exact model/optimizer/metric parity passed;6disposable
  engineering updates, no research endpoints or simulator actions. Inspect
  corrective_weight_execution_v1 and corrective_weight_supervisor_v1 receipts
  before continuation; never duplicate started work.

- Spatial screen COMPLETE, closed: ordinary45/48 each, pooled rich43/48,
  spatial rich44/48. Original screen failed; no correction benefit established.
  Report SPATIAL_RECOVERY_REPORT.md; extended11-page paper visually reviewed.

- Spatial recovery V2 AUTHORIZED by explicit reply "Authorize one corrected
  attempt" (2026-11-02). V1 stopped before fit output because systemd lacked
  nvidia-smi on PATH; no research updates/evaluations. Preserve its failure.
  V2 fixes only optional telemetry with a nonfatal WSL path fallback; exact
  scope in SPATIAL_RECOVERY_V2_CONTRACT.json under research_v2. Check
  spatial_recovery_execution_v2 and spatial_recovery_supervisor_v2 receipts.
  One resume from5000, then two48-case evaluations; no further retry/$0paid.

- Spatial recovery AUTHORIZED (2026-11-02 user "do it"): one local resume
  from5000 to26600 and two previously unstarted48-case rich evaluations under
  research_v2/SPATIAL_RECOVERY_CONTRACT.json. No paid work/further retries.
  Check spatial_recovery_execution_v1 status and spatial_recovery_supervisor_v1
  exit/finish receipts before continuation. Never duplicate started work.
  Exact synthetic replay and native no-update model/optimizer load passed.
  Progress watchdog stops after10minutes stale; sleep inhibition unavailable.
  Existing original checkpoints, scores and timeout evidence stay immutable.

- Latest (2026-11-02): spatial screen STOPPED INCOMPLETE on wall-clock timeout.
  Independent partial audit: pooled/spatial ordinary both45/48; pooled-rich fit
  complete, spatial-rich checkpoint at5000/26600; no rich evaluation. Read
  research_v2/SPATIAL_RESIDUAL_PARTIAL_REPORT.md and next_steps/11_SPATIAL_INTERRUPTION_CONTINUATION.md
  under experiments/rich_supervision. Recovery specification only; no automatic
  retry, no paid jobs. Preserve all existing checkpoints/results/failures.

- Spatial residual screen AUTHORIZED (user "ok do all4",2026-11-01): fixed
  SPATIAL_RESIDUAL_CONTRACT.json. Same source backbone, zero-initialized residual
  readout, same90,624parameter pooled control. Two ordinary fits/evaluations first;
  BOTH must reach41/48 before two rich fits/evaluations. Max4fits(2h each),
  4evaluations(1h each),10min grace/call,$0paid,no retries. Never duplicate calls.
  Native6disposable-update preflight passed exact source prediction/loss parity
  and encoder immutability. Check spatial_residual_execution_v1/status.json and
  spatial_residual_supervisor_v1 exit/finish receipts. Contract sources frozen
  during execution. Confirmation requires separate locked design after a pass.
  Paired variant stays closed; failed5,208pair corpus not used. Updated10page
  manuscript now lives in docs/research_update_20261101/paper.pdf.

- Latest (2026-11-01): consolidated research closeout COMPLETE. Read
  docs/research_update_20261101/FINDINGS.md. No rerun was needed: four no-handback
  cases were terminal successes, five never established stable lift, one made
  insufficient grasped progress and one dropped the nut. Current paired variant
  closed; three-arm fits never ran. No paid work or research training updates.

- Latest (2026-11-01): full paired collection COMPLETE, operational gate FAILED.
  64 untouched FIT episodes,15050 actions,5208 independently verified pairs in45
  episodes,34 handbacks,49 teacher-assisted successes. Eleven intervened episodes
  had no handback, so matched three-arm fitting/evaluation is STOPPED. Read
  research_v2/PAIRED_COLLECTION_FULL_REPORT.md and paired_collection_full_results/
  summary.json. V1 stopped on progress overwrite; authorized V2 fixed only that
  bookkeeping and ran the62 unattempted episodes. No paid work/training/retries.

- Latest (2026-11-01): full paired collection V1 STOPPED, no retry. Two of64
  untouched FIT episodes completed (410 actions,125 pairs,2 handbacks) before
  the runner incorrectly reused write-once `write_new` for `progress.json`.
  Read research_v2/PAIRED_COLLECTION_FULL_V1_REPORT.md and preserved failure.json.
  Full collection/audit/three-arm fitting remain blocked; no paid work/training.
  Any continuation needs a new versioned contract and explicit authorization;
  never silently repeat demo_118/demo_120. Preparation commit fc16267.

- Latest: revised paired qualification V2 COMPLETE; operational gate PASSED.
  Four separate FIT episodes,1035actions,331verified pairs,4handbacks; subsequent
  student actions73/236/9/65. Three teacher-assisted successes,one timeout.
  Read research_v2/PAIRED_COLLECTION_V2_REPORT.md. No policy learning gain claimed.
  Full collection/three-arm fitting/fresh confirmation remain unexecuted.
  Extended nine-page paper in docs/research_update_20261031 includes all steps
  and failures; original docs/rss2027 source/assets/PDF stay hash-identical.
  Review RESEARCH_LEDGER.md and build_receipt.json in the revised directory.
  Suite282passed/20skipped;9native targeted passed. No paid work.

- Paired qualification V2 AUTHORIZED (user "DO IT AND ... update the paper"):
  PAIRED_COLLECTION_V2_CONTRACT.json; four separate fixed FIT episodes,1600actions
  maximum,30minutes,no retries,$0paid. Release-aware takeover and stable-grasp/lift
  state-based handback; require actual subsequent student execution. Inspect
  paired_collection_qualification_v2 and its supervisor receipts; never repeat
  old/new cases. Revised manuscript goes in docs/research_update_20261031;
  preserve docs/rss2027 frozen source/PDF and distinguish exploratory findings.

- Latest (2026-10-31): paired collection qualification COMPLETE, gate FAILED.
  Four fixed FIT episodes,857 simulator actions,487 independently aligned pairs;
  zero handbacks;3teacher-assisted completions,1timeout. This is engineering
  evidence, not policy improvement. Read research_v2/PAIRED_COLLECTION_QUALIFICATION_REPORT.md.
  Native preference surrogate check passed with no optimizer update; preserve
  earlier numerical-tolerance failures. Suite278passed/20skipped,5native tests.
  No full collection, research fit, evaluation or fresh confirmation launched.
  Stop dependent stages; next version must address intended release versus loss
  and state-based handback on separate fixed FIT cases. No retry of these four.
  No owned qualification process remains; paid hold and frozen Step1 persist.

- Paired correction program AUTHORIZED (user "do them all",2026-10-31): local
  qualification first under PAIRED_COLLECTION_QUALIFICATION_CONTRACT.json, four
  fixed FIT episodes,1600actions maximum,30minutes,no retries,$0paid. Preserve
  intent/ack pairs and teacher memory; unexecuted proposals are not failures.
  Read next_steps/09_PAIRED_CORRECTION_PROGRAM.md. Dependent full collection,
  three-arm training and fresh confirmation are gated, never launch on failed
  qualification. Inspect paired_collection_qualification_v1 and its supervisor
  before continuation; no duplicate cases. Encoder-lock study complete:43/48
  ordinary,41/48rich, screen failed; original study closed and frozen.

- Source encoder lock AUTHORIZED (2026-10-31 user "do it", "continue"): two
  original-architecture local fits and two48-case evaluations under
  research_v2/SOURCE_ENCODER_LOCK_CONTRACT.json. Full encoder weights/buffers
  locked; no retries/expansion/paid work. Native3disposable-update preflight passed;
  suite275passed/18skipped,9native targeted passed. Inspect
  ../artifacts/research_v2/source_encoder_lock_execution_v1/status.json and
  source_encoder_lock_supervisor_v1/exit.json before continuing. Never duplicate
  started/completed arms. Contract sources immutable during execution.
  Persistent finish service lewam-source-encoder-lock-finish-v1 waits for clean
  exit, validates/reports and commits/pushes only result files. Check supervisor
  finish_complete.json or finish_failure.json; never duplicate report writes.

- Latest (2026-10-31): saved correction signal audit COMPLETE. Read
  experiments/rich_supervision/research_v2/SAVED_CORRECTION_SIGNAL_AUDIT.md.
  All113 fit traces/68episodes/7791starts hash-verified; no rejected-proposal or
  controller-memory fields.1038 post-first-success actions;38 duplicate RGB excess.
  Corrected stage sample490fitrows; observability unresolved, not proven causal.
  Next specification next_steps/08_SOURCE_REPRESENTATION_LOCK.md: full encoder
  lock, matched original ordinary/rich; runner/preflights/execution pending.
  No new fits/inference/simulation/paid work; preserve old contracts and Step1.

- Latest review (2026-10-31): primary-source literature gap review COMPLETE.
  Read research_v2/literature/2026_10_31_RESEARCH_GAP_REVIEW.md under experiments/
  rich_supervision. Next recommended saved-data correction/observability/coverage
  audit before choosing a retention or spatial-token control. Weight0.1 remains
  optional and unlaunched, not an established fix. Existing RSS preservation and
  frozen-statistics arms already tested; do not relabel as untested. Only one
  fit trace schema spot-checked; no full-corpus audit or new inference/fits/
  simulator actions/paid jobs. Step1 freeze and paid hold remain.

- Latest (2026-10-31): buffer recovery COMPLETE. All192 unique outcomes:
  88 preserved +104 recovery; exactly one authorized interrupted-case retry.
  Restored scores original ordinary25/48 (prior34), original rich11/48 (16),
  history ordinary23/48 (35), history rich0/48 (11); no rescue. Systemd clean
  exit verified. All192 traces/videos and four derived checkpoints audited;
  suite275passed/17skipped,6native targeted, frozen paper audit passed. Read
  experiments/rich_supervision/research_v2/PROJECTOR_BUFFER_RECOVERY_REPORT.md.
  Next proposed next_steps/07_CORRECTIVE_WEIGHT_CONTROL.md is preparation only;
  no new fits/rollouts launched or paid scope authorized. Never rerun completed
  recovery cases. Historical interrupted receipts remain preserved.

- Recovery AUTHORIZED (2026-10-31 user "do next st eps"): exact
  research_v2/PROJECTOR_BUFFER_RECOVERY_CONTRACT.json,104 new attempts only:
  original-rich040–047 (040 explicitly retried),48 per history arm. Preserve88
  completed cases; no other retries, fitting or paid compute. Supervisor
  lewam-buffer-recovery-v1.service; synthetic lifecycle check passed. Inspect
  ../artifacts/research_v2/projector_buffer_recovery_v1/status.json heartbeat
  and buffer_recovery_supervisor_v1/recovery_exit.json before continuation.
  Never duplicate a started case; failed arm stops dependents.60min per arm
  plus10min grace,50GiB disk gate. Original interrupted evidence stays immutable.

- Latest status (2026-10-31 local): projector-buffer attempt INTERRUPTED;
  reconciliation COMPLETE. No owned controller/evaluator remains. Original
  ordinary25/48 vs prior34/48; original rich40/48 saved, case040 partial;
  history arms unstarted. See research_v2/PROJECTOR_BUFFER_RESULTS_REPORT.md
  under experiments/rich_supervision and run reconciliation.json; status.json
  is preserved stale history, NOT proof of a live job. All88 complete artifacts
  and four derived checkpoints verified. No retries, training or paid jobs
  during reconciliation. next_steps/06_BUFFER_DIAGNOSTIC_RECOVERY.md proposes
  at most104 remaining attempts including one explicit retry; NOT authorized
  or launched. Preserve88 completed cases, all partial evidence and Step1 paper.

- Projector-buffer diagnostic AUTHORIZED (2026-10-30 user "do"): exact
  research_v2/PROJECTOR_BUFFER_CONTRACT.json, four derived endpoints ×48
  development cases, local only, zero paid spend, no fitting or retries.
  Controller scripts/rich/execute_projector_buffer_diagnostic.py; inspect
  ../artifacts/research_v2/projector_buffer_execution_v1/status.json before
  continuation.60min per arm plus10min grace. Never duplicate a started arm.
  All four two-buffer/native-eval preflights must pass before any rollout.
  Preserve parent checkpoints, all five original scores and frozen Step1 paper.

- Latest (2026-10-30): saved-artifact history-pilot diagnosis COMPLETE. Read
  experiments/rich_supervision/research_v2/HISTORY_PILOT_DIAGNOSIS_REPORT.md.
  Projector variance drift ordinary27–30%, rich58–73%; weight drift also present.
  No causal explanation established. No new policy updates, inference, simulator
  actions or paid jobs. Next proposal: next_steps/05_PROJECTOR_BUFFER_DIAGNOSTIC.md
  under research_v2; four derived-buffer evaluation arms are NOT launched.
  Preserve original checkpoints/scores; no automatic reruns or paid scope.

- Current status (2026-10-30): local history pilot COMPLETE, negative. Four fits
  and all 240 development rollouts finished; no paid jobs. Frozen43/48; original
  ordinary34/48, rich16/48; history ordinary35/48, rich11/48. Neither rich arm
  passed the development screen. Independent saved-artifact and frozen-paper
  audits passed. Read experiments/rich_supervision/research_v2/
  HISTORY_PILOT_RESULTS_REPORT.md and next_steps/04_POST_PILOT_DIAGNOSIS.md.
  No experiment is queued: next is saved-artifact diagnosis only. Never rerun
  completed fits/evaluations. Earlier preparation/execution notes below are
  historical and superseded by this completion. Step1 freeze and paid hold remain.

- Local history pilot EXECUTION AUTHORIZED (2026-10-29 latest user "do it"):
  exact HISTORY_PILOT_CONTRACT.json, four fixed10-pass fits then five48-case
  development evaluations, local GPU only,2h per call plus600s startup/shutdown
  grace, no retry/expansion/paid jobs. Single-use controller
  scripts/rich/execute_history_pilot.py writes ../artifacts/research_v2/
  history_pilot_execution_v1/status.json and per-call receipts. Inspect those
  before any continuation; never launch a duplicate controller or completed arm.
  Preserve all outcomes and stop dependents on any failed/incomplete fit.
  Contract-bound sources must remain unchanged while work is running.

- Matched history pilot PREPARED (2026-10-29 user "do it"): read research_v2/
  HISTORY_PILOT_READINESS_REPORT.md and HISTORY_PILOT_CONTRACT.json under
  experiments/rich_supervision. Four arms, seed7,10completepasses,26600updates each;
  ordinary106400examples per arm and rich77910extra corrective examples. All113fit
  corrections included, development/audit excluded. Runner/recovery/coverage,
  single-use evaluator and fit-only185shard/29616frame cache implemented. Cache
  complete at ../artifacts/research_v2/history_pilot_fit_cache_v1 (3.63GB); don't
  repeat rendering. Six unscored local simulator engineering actions completed,
  reset/executed-history verified; no research policy update or scored rollout.
  Train-mode backward89ms rich update, cached input~3.5ms/B4,566MiB with modeled
  Adam moments; full duration remains extrapolated. Suite268passed/16skipped;
  17native history/model checks plus7pilot checks passed;paper audit passed.
  Local contract has2h per fit invocation/evaluation arm and50GiB free-space
  gate; no execution started, no paid authorization. Next bounded local pilot;
  do not rerun completed preparation checks as pending or use old confirmation.

- Native history integration (2026-10-29): indexed native dataset wrapper and
  explicit execution-acknowledgment policy implemented. Read research_v2/
  ACTION_HISTORY_NATIVE_REPORT.md under experiments/rich_supervision. Four saved
  fit windows pass history/tuple/policy parity; source weights unchanged. Four
  no-update backward repetitions: steady median46.3ms B4,410.1MiB peak allocated;
  excludes optimizer/loading/rollouts, not a total training cost. Fit inventory:
  72ordinary episodes/10640starts,113corrections/68episodes/7791starts (76joint,
  37progress-only). Proposed use all113 fit corrections, never global190 across
  partitions. Suite266passed/11skipped;17native targeted;frozen audit passed.
  No simulator steps, policy updates, scored rollouts or cloud jobs. Next exact
  matched runner/coverage/recovery/scope contract; closed-loop acknowledgment
  integration remains unexercised. Paid hold and Step1 freeze remain.

- Executed-action preparation milestone (2026-10-29): separate blog draft saved
  under `docs/blog_drafts/01_teaching_a_robot_to_recover.md`. Causal per-environment
  executed-command tracker/reference producer and opt-in versioned model adapter
  implemented; native synthetic output/loss parity, adapter gradients, masks and
  reload pass. Suite266 passed/10 skipped;15 native targeted tests; frozen audit
  passed. Read `research_v2/ACTION_HISTORY_PREPARATION_REPORT.md` under experiments.
  Real loader/evaluator acknowledgment wiring, saved-TRAIN native alignment,
  resource profile and full pilot contract remain pending. No policy updates,
  simulator actions, rollouts or cloud jobs. Paid hold and frozen paper remain.

- Fixed-TRAIN component gradients COMPLETE (2026-10-28 user "validate and then
  resume"): read `experiments/rich_supervision/research_v2/COMPONENT_GRADIENT_REPORT.md`.
  Prior492d127 robustness/label evidence, hashes, native timing receipts, clean
  parity and paper independently revalidated. New local run:12 fit episodes,
  24 ordinary +24 strictly post-takeover corrective windows,6 paired batches,
  2 matched flow seeds. Corrective action norms7.6–10.8x ordinary across groups;
  median cosines weakly positive, no broad systematic opposition established.
  Frozen fit-only geometry ridge is a diagnostic head, not historical RSS head.
  Source weights/buffers unchanged; no optimizer updates, simulator actions,
  rollouts, development/audit gradients or cloud jobs. Runtime92.4s;261 tests
  passed/10 skipped plus4 native targeted checks. Restored pinned native runtime
  now lives at `../artifacts/research_v2/native_runtime/` (old /tmp env vanished).
  Next prepare/test causal executed-action history and a matched pilot contract;
  see `research_v2/next_steps/03_MATCHED_PILOT_PREPARATION.md`. No pilot launched
  or paid scope approved; Step1 freeze and paid hold remain. Do not repeat this
  completed gradient run as pending work or reopen consumed old mechanism scopes.

- Research-v2 history robustness and corrected labels COMPLETE (2026-10-28 user
  "do this two plans"): read `research_v2/ACTION_HISTORY_ROBUSTNESS_REPORT.md`
  and `CORRECTED_LABEL_EVIDENCE_REPORT.md`. On167 post-takeover development rows,
  visual+history MSE .0829 clean/.1313 at.25 noise/.2746 at.50 noise; error is
  large under missing/delay and history MLP wins at t-4 (.7325 vs.7457). Corrected
  current-state best visual geometry ridge .1698 vs causal persistence .0038;
  best visual nonlinear stage accuracy/macro-F1 .9399/.9273. Fit/development only,
  no audit rescoring, feature extraction, policy updates, simulator actions or
  cloud jobs. Original features byte-identical; historical results/paper frozen.
  Suite259 passed/10 skipped;10 native targeted tests and independent receipts
  passed. Next fixed-TRAIN component gradients, then one matched pilot contract.
  Paid compute hold and Step1 freeze remain; no task-success gain established.

- Corrective transition/source audit COMPLETE (2026-10-28 user “do the next step”):
  read `experiments/rich_supervision/research_v2/ACTION_TRANSITION_REPORT.md`.
  Prior444 development windows contained277 frozen-policy prefix rows; only167
  were post-takeover. Post-takeover visual residual ridge MSE .0829 vs matched
  history ridge .0901 and persistence .0936; paired descriptive intervals include
  zero. Sharp changes are promising but only16 rows; smooth changes favor
  persistence. Retain all controls; do not imply broad physical-transition gains.
  Found v1 geometry/stage targets at t-1 and geometry baseline at t:444/444 native
  stage checks confirm previous-step labels (13 differ from current). Old reports
  carry correction notices; action targets/features are unaffected. Cache producer
  fixed/versioned v2 with tests; full corrected cache not run. Three readouts were
  reconstructed with exact per-episode parity; initial float32 reconstruction failure
  preserved. Row predictions/readout parameters saved for reuse. No audit scoring,
  policy updates, simulator actions or cloud jobs. Suite251 passed/10 skipped.
  Next: post-takeover history robustness, corrected label evidence, fixed-TRAIN
  component gradients, then one matched pilot contract. Paid hold/Step1 freeze remain.

- Incremental action-information probes COMPLETE (2026-10-28 user requests
  next step, visual results and written next steps): read
  `experiments/rich_supervision/research_v2/INCREMENTAL_ACTION_REPORT.md`.
  Reused saved cache:1356 fit windows/68 source episodes and444 development
  windows/24 episodes; audit excluded before calculations, zero audit scoring.
  Previous action + transformer0 residual ridge development MSE .089526 versus
  persistence .160465 and best learned previous-only .123629:27.6% lower error,
  improved21/24 development episodes. Development-selected exploration, not
  fresh confirmation, causal evidence or task success. Recorded previous actions
  may differ from a learner's own executed actions. All48 comparisons retained;
  do not rerun completed probes as pending. Next: transition/source-population
  analysis, history-perturbation robustness, component gradients, then a bounded
  matched policy contract. Zero policy updates/simulator actions/cloud jobs;
  paid compute hold and frozen Step1 remain. Suite249 passed/10 skipped.

- Local research-v2 feature cache/information probes COMPLETE (2026-10-27 user
  roadmap/step-1 request): read `experiments/rich_supervision/research_v2/INFORMATION_PROBES_REPORT.md`.
  Exactly 3,720 TRAIN-only windows (120 ordinary episodes plus all190 successful
  corrections, including59 progress-only) were cached locally across72/24/24
  fit/development/audit episodes. Geometry/stage/corrective-action probes used
  development-only selection and grouped audit. Best visual geometry ridge MSE
  was0.1644 (keypoint maps); best visual corrective-action ridge was0.4269
  (transformer0), while previous-action persistence was0.1486. Best visual stage
  nonlinear accuracy/macro-F1 was0.9388/0.9138 (keypoint maps). Spatial averaging
  lost stage information. These are readouts, not task-success/causal findings.
  Zero policy updates, scored rollouts, extraction simulator actions or cloud jobs.
  Component gradients, targeted fits, fresh confirmation and Tool Hang remain
  pending. Evidence is under `artifacts/research_v2/`; paid compute stays on hold.

- Local research-v2 native preflight COMPLETE (2026-10-27 user “do next”):
  read `experiments/rich_supervision/research_v2/LOCAL_PREFLIGHT_REPORT.md`.
  A local RTX 4090 Laptop GPU is available. Isolated Python 3.11/CUDA 12.8/
  Torch 2.8.0 and pinned MuJoCo/robosuite/robomimic ran four real TRAIN windows,
  exact source/wrapper predictions and capture-gradient parity, and one recorded
  simulator action/restoration. No optimizer updates, readout fits, scored
  rollouts or cloud jobs. Saved assets were downloaded read-only from the LeWAM
  Volume. Do not rerun this completed check. Full information probes, native
  RSSExperiment worker orchestration and paid-worker parity remain unmeasured.
  The old mechanism gate stays unmeasured; no consumed authorization reopened.
  Paid compute remains on hold. Local saved-data analysis can now use the native
  environment at `/tmp/lewam-native-preflight`; exact packages and receipts are
  retained. Step 1 candidate hashes remain unchanged.

- Research v2 implementation (2026-10-27 user “Implement the plan”): preserve the
  current RSS paper as Step 1, completed negative result. Read
  `experiments/rich_supervision/research_v2/README.md` and `ROADMAP.md`.
  Keep LeWAM core; test richer information against matched ordinary controls;
  sensors allowed with privileged diagnostics distinguished; Square then Tool Hang.
  Local contracts/probes/model adapters and checks are implemented; real-data
  native preflight and all new efficacy experiments remain unexecuted. User chose
  costed stages, cap later: no new paid scope/cap, no old retry authorization.
  Do not equate CPU synthetic checks, variant registration or a shortlist with
  native validation, scientific results or launch permission. Step 1 hashes stay
  frozen. Conditional extensions and execution gaps are listed in the registry.

- Submission preparation completed locally (2026-10-27 user “do them all”). Read
  `docs/rss2027/SUBMISSION_REVIEW.md` and `SUBMISSION_FIELDS.md`. The RSS Stage 1
  candidate has five content pages plus one reference page; no new experiment.
  Sole author Kevork Sulahian, Independent, profile ~Kevork_Sulahian1; author
  confirmed no concurrent submission/publication and agreement. Upload is
  authorized, but no authenticated OpenReview connector is available here;
  **unsubmitted**, no submission receipt. Do not claim upload or invent conflicts.
  Paid compute remains on hold; failed mechanism gate stays unmeasured.

- User "finish the research before we spend more" (2026-10-27) authorizes local
  saved-evidence closeout, manuscript/report revision and verified commit/push,
  not paid execution. Read `experiments/rich_supervision/RESEARCH_CLOSEOUT.md`.
  The RSS policy study is complete with no demonstrated improvement; the
  mechanism follow-up is closed incomplete/gate unmeasured; the original Tool
  Hang semantic/final study is incomplete and deferred. Keep frozen references,
  failed receipts and all outcomes. No retry, pilot, fit, collection or rollout
  is queued by closeout. Paid compute remains on hold; actual invoices/assistant
  credit balance are unknown. The manuscript is for author review, unsubmitted.

- RSS corrected mechanism diagnostic `rss-mechanism-finish-20261026-v3` FAILED PRE-INVOCATION/STOPPED (2026-10-26): submitted commit `b5b19cfb5d43a888591196c7b429e6421a0a390b`, call `fc-01M5WHC2B1T895W676VZWAKTW8`, app `ap-S5hpCiWSyYhN19FJ4ftaVO`. The non-detached Modal run terminated with blank `RemoteError` before invocation or any diagnostic/model computation. Verified readback has zero remote artifacts; exact app STOPPED/zero owned active containers. No optimizer updates, simulator actions, rollouts or pilot; readout gate/gradient hypothesis UNMEASURED. Actual spend unknown; no invoice inferred. The $5/one-run/no-retry scope is consumed and its approval is now locked as `consumed`; local guards reject non-detached invocation before submission. Any future diagnostic needs newly versioned source/contract/approval/output plus new explicit scope/spend cap and detached mode. Read `RSS_MECHANISM_FINISH_V3_RUN.md`, `RSS_MECHANISM_REPORT.md` and v3 receipts.

- RSS corrected mechanism diagnostic `rss-mechanism-finish-20261026-v2` FAILED PREFLIGHT/STOPPED (2026-10-26): submitted commit `a4a12c8ed322aeb7bbfae9665cf59743ee3c314c`, call `fc-01M5W6NJG35VF3B4EN8YN889SK`, app `ap-O8blYyatsOKyCOOMFzEHdg`. Corrected `evaluations` path worked and simulator constructed, then fresh initialization `development_000` was incorrectly looked up in source demonstration HDF5 (`KeyError`). Command39.398846503s; six files/readback verified, exact app STOPPED/zero own containers. No preflight receipt, readout gate, gradients, physical stages, optimizer updates, simulator actions, rollouts or pilot. $5/one-run/no-retry scope consumed; no further paid run without new explicit scope and spend cap. Local repair verifies fresh-evaluation-v2 manifest/XML/state hashes, exact runtime reset/restore states, outcome/trace linkage and shared divergence selection;180-case synthetic reconstruction passed. All180 real traces/videos passed2160 integrity/transition/outcome checks; suite219 passed/8 skipped. Native Torch/MuJoCo execution remains unavailable locally and the diagnostic incomplete. Read `RSS_MECHANISM_REPORT.md`, `RSS_MECHANISM_FINISH_V2_RUN.md` and v2 receipts.

- RSS final mechanism diagnostic `rss-mechanism-finish-20261026-v1` FAILED PREFLIGHT/STOPPED (2026-10-26): submitted commit `069e9b7795c9657e892288b71469b8c37333db5e`, call `fc-01M5W56N7C75B21ZAFGXFAYH45`, app `ap-yPEHqTQE6By0NfmlLgMCd5`. Loader correction and matched ordinary/corrective backward passed, then saved-state preflight failed on missing `development_frozen_p0_n8107001/outcome.json`. No complete preflight, readout gate, gradient result, physical-stage analysis, optimizer update, simulator action, rollout or pilot. Exact app stopped; six files/readback verified; command 29.539571919s. Fresh $5/no-retry scope consumed. Gate remains UNMEASURED. Subsequent local repair uses `evaluations` instead of `fresh-evaluation-v2`; all373 saved development artifacts verified read-only with zero new cloud calls, suite213 passed/8 skipped, but native diagnostic not rerun. No further run without new explicit scope and spend cap. Read `RSS_MECHANISM_REPORT.md`, finish contract, `development_path_audit.json` and receipts.

- RSS mechanism diagnostic completion `rss-mechanism-completion-20261026-v1` FAILED PREFLIGHT/STOPPED (2026-10-26): deterministic visual encode/fixed-noise prediction passed, then native loader `(batch,metadata)` pairs were incorrectly treated as tensors before matched backward/state restoration. No full diagnostic, gate, gradient result, policy update, simulator action or rollout. Exact app `ap-Q07CCKWarjd7zjK64QMfmF` stopped;6 files/readback verified. Scope permits no retry. Shared loader-pair correction now has local regression coverage (210 passed/8 skipped overall), but remains unexecuted in the native GPU diagnostic. Read `RSS_MECHANISM_REPORT.md` and completion receipts. No pilot under either gate outcome; gate remains UNMEASURED. A fresh run needs explicit scope and spend-cap authorization.

- RSS mechanism audit STOPPED INCOMPLETE (2026-10-26): v3 passed the earlier device mismatch but deterministic CUDA then required `CUBLAS_WORKSPACE_CONFIG`; no readout gate/gradient/physical-stage results or policy updates/rollouts. All3 owned apps stopped, v2/v3 artifacts/readbacks preserved. Explicit final-repair scope prohibits further retries. Gate UNMEASURED (not failed); no variant/pilot launched and conditional$10 unused. Read `RSS_MECHANISM_REPORT.md`; do not claim corrective unlearnability or task causation. Any future run needs fresh explicit scope and a tiny native deterministic-GPU end-to-end preflight.

- RSS final code-repair diagnostic explicitly authorized (2026-10-25): v2 failed on two CPU/GPU image-normalization mismatches before optimizer updates/rollouts; exact app stopped/readback preserved. User permits ONE final detached repair run under the SAME $5 diagnostic/$15 total cap, with only device placement fixed, versioned `repair-v3` evidence, no further retry and no automatic pilot. Read `RSS_MECHANISM_REPAIR_APPROVAL.json`.

- RSS infrastructure resubmission explicitly authorized (2026-10-25): original call `fc-01M5T6V7EE0AKASE9PGNP63KBP` / app `ap-y4dneUAiyij2QTrgQzeSVT` terminated before task assignment, invocation, model work or rollouts. User permits ONE detached infrastructure-only resubmission under the SAME $5 diagnostic/$15 total cap, not additional budget. Preserve original failure; all original no-retry-after-execution, zero-update, zero-rollout, source/gate and conditional-pilot rules remain. Read `RSS_MECHANISM_RETRY_APPROVAL.json`.

- RSS mechanism audit `rss-mechanism-20261025-v1` CONTRACT FROZEN (2026-10-25): user selected a separate **$15 TOTAL** audit-plus-conditional-pilot allowance. Read `experiments/rich_supervision/RSS_MECHANISM_RUN.md` and approval. Saved TRAIN corrections/development only for diagnosis and selection; no confirmation/TEST tuning. Offline diagnostic has zero policy updates/simulator actions/new rollouts; at most one new variant fit and120 development rollouts only after the prospective10% episode-held-out readout screen and single-mechanism/exact-control gate. No retries, completed-fit/scored-case duplication, promotion or automatic next stage. Reserve at most$5 diagnostic/$10 conditional pilot, preserve hashes/failures, stop exact owned apps and leave unrelated flexibility work untouched. No diagnostic outcomes or paid job yet; older broad paid-compute holds do not override this concrete new scope.

- state-flexibility-recovery-v1 COMPLETE: exactly2 missing final-block fits finished10 passes/600 updates, combined with2 unchanged reused frozen fits;80 TRAIN fit demos/960 windows each seen10 times,20 adaptation-holdout demos. Final holdout loss frozen image/state=.300978/.300840, final-block image/state=.301087/.301133. Input/interaction exploratory paired intervals include0; no demonstrated benefit from final-block unfreezing, no robot-success/capacity claim. Read STATE_FLEXIBILITY_RECOVERY_REPORT.md. Off/on/off numerical diagnostic passed (max toggle loss difference2.384e-7, repeated frozen exact, source weights exact). New app ap-yuD4SSeQE3HifJeLIx7zJE STOPPED/zero own containers;22 files/readback verified. Original failed attempt/data/completed fits/source preserved. Recovery75-cent allowance consumed; further paid runs on hold. No pending ML, never repeat these completed fits.

- User “do it” authorizes VERSIONED state-flexibility-recovery-v1 (2026-10-25) after the original bitwise-loss guard stopped before either final-block fit. Fresh bounded75-cent CPU continuation: exactly2 missing block fits, reuse2 completed frozen fits/cache byte-for-byte; one8CPU/16GiB worker3600s execution+600s startup, no GPU/retry/rollout/automatic expansion. Record A/B/A gradient-flag forward diagnostics, exact model/input hashes and predeclared FP32 loss tolerance before training. Preserve original failed receipts/checkpoints/source unchanged. Read STATE_FLEXIBILITY_RECOVERY_RUN.md/APPROVAL.json. Commit/push before single-use launch; read back/stop exact new app/consume allowance afterward.

- state-flexibility-v1 FINISHED: Ended failed_no_retry; incomplete comparison, no retry or task-success claim. Exact app ap-SrJQFVm2ubKVXM9jfwmhv4 STOPPED/zero own containers; readback verified. Read STATE_FLEXIBILITY_REPORT.md and receipts. Recovery snapshots remain on dedicated Volume; $2 allowance consumed, no additional paid work authorized. Earlier ACTIVE/pending notes are historical.

- state-flexibility-v1 ACTIVE: exact CPU app ap-SrJQFVm2ubKVXM9jfwmhv4 / call fc-01M5SHR20H28E3N68N3XBMY7PC, submitted commit3e9e74eeee3f8303e052d951af003d4c44a80517. Actual startup/protected54-source checks and first extraction receipt verified. Do not resubmit or edit pinned native/runtime/selection sources while active. Local no-ML publish_state_flexibility.py --wait wraps the completion reader, verifies/reports/commits/pushes saved outcomes and stops on concurrent staged/AGENTS edits; detached compute does not depend on local waiter. Four original fits only, fixed10 passes each;$2 total/3h CPU bound, periodic Volume commits and complete-pass recovery snapshots. No automatic retries, rollout or RLM changes. Read latest call receipt rather than old pending notes.

- User “go even higher if needed so it doesnt stop after we spend money” APPROVES completing state-flexibility-v1 with a bounded$2 TOTAL CPU allowance (2026-10-25). Same four matched fits/80 fit+20 holdout episodes/10 full passes each; extend one8CPU/16GiB worker to10800s execution+600s startup (configured estimate$1.59992864), no GPU/retry/rollout/automatic expansion. Save/verify latest complete-pass recovery snapshots with trainable weights+optimizer+coverage+source hashes on the project Volume; no promotion/deployed model. Read latest STATE_FLEXIBILITY_RUN.md/APPROVAL.json. Commit/push exact sources before launch, verify startup, preserve/read back outcomes and stop only the exact owned app afterward. Prior pending75-cent notes are historical.

- Final-block flexibility comparison PREPARED ONLY (2026-10-25 user “do this”): read STATE_FLEXIBILITY_RUN.md. Four matched offline controls (image/state × frozen/final-block-trainable),80 original TRAIN fit episodes/20 adaptation-holdout episodes,12 windows/episode,10 full passes/600 updates per fit. All previous smoke examples excluded from new adaptation holdout; source pretraining exposure remains.26 local contract tests pass; native runner untested. Proposed separate$0.75 CPU allowance is PENDING explicit budget approval; no new job launched. One8CPU/16GiB worker,3600s total execution/600s startup, no GPU/retry/rollout/model checkpoint/automatic next stage. Do not spend under consumed prior allowances.

- Single$0.25 CPU state-learning smoke COMPLETE (2026-10-25): both128-update image-only/state fits finished,16 TRAIN windows each seen49–80 times; fitting loss fell14.7%/17.3% but adaptation-holdout loss rose23.8%/35.6%. State final holdout loss9.5% higher than image-only. One seed, frozen backbone/output+adapter subset,2 familiar holdout episodes; no robot success evaluation or universal information claim. Read STATE_LEARNING_REPORT.md. App ap-5PpX6HixL1wfaIeLIfPGyz STOPPED/zero own containers;10 evidence files and persistent archive readback verified. Local downloader path repair launched no compute. Approval is consumed; all further paid runs remain on hold. Never rerun this completed check.

- User “do it” explicitly APPROVES the separate$0.25 state-information-learning-smoke-v1 CPU run (2026-10-25): one worker8CPU/16GiB,900s execution/600s startup, two128-update matched offline action-learning variants, no GPU/retry/rollout/deployable checkpoint/automatic next stage. Read STATE_LEARNING_SMOKE.md and STATE_LEARNING_APPROVAL.json. Commit/push exact sources before single-use submission; preserve partial outcomes, read back evidence and stop exact app afterward. Broader paid-compute hold remains.

- State-input matched offline learning smoke PREPARED ONLY (2026-10-25 continuation): read STATE_LEARNING_SMOKE.md and frozen STATE_LEARNING_SELECTION.json. Two matched adapters,16 TRAIN fit windows/8 adaptation-holdout windows,128 updates per variant;49–80 planned presentations/window.20 local contract tests pass and runner compiles; Torch/MuJoCo runtime/training remains untested. Modal wrapper prepared; STATE_LEARNING_APPROVAL.json is pending an explicit separate25-cent budget, rejects submission until approved. No paid job or model fit launched. Paid-compute hold and consumed25-cent preflight allowance remain unchanged. Do not describe planned exposure or offline action loss as measured task improvement.

- Single$0.25 CPU state-information preflight COMPLETE (2026-10-25 user “sure”): app ap-4OUGYoQXFyiaDzGT8zszjP STOPPED, zero own containers; exact source predictions at zero adapter, nonzero state-input/action gradients after temporary perturbation, masked-feature effect0, source weights unchanged. Two recorded TRAIN histories; no optimizer updates, simulator actions, rollout or saved model. Evidence/readback under state-information-preflight-v1; read STATE_INFORMATION_PREFLIGHT_REPORT.md. This establishes a working input path only, not improved success. The one-run approval is consumed; the paid-compute hold remains for any additional run.

- PAID COMPUTE ON HOLD (2026-10-25 user cost concern): the completed RSS study did not achieve its improvement target. Do not launch further paid Modal jobs, training, inference, collection or CPU report jobs under the earlier authorizations. The unused$40 extension reserve is not permission to spend. Continue only read-only status checks and local analysis/reporting from saved data unless the user explicitly authorizes a concrete new spend cap/scope. Retain existing evidence/checkpoints; do not delete persistent storage or touch RLM resources without explicit instructions.

- RSS STUDY COMPLETE (2026-10-25):20 planned fits,1500 development and1900 confirmation rollouts; all1900 recordings/native final outcomes verified, browser4195 desktop/mobile passed, archive readback passed. Native study app ap-mACz8rUPjJfPHr4XIRcC41 and CPU report-recovery app ap-BKoRiQzPtAGMlXA5adHOdm STOPPED, zero own containers. Final report timeout after all ML was recovered CPU-only; no ML retry. Frozen82%, D75%, ordinary80%; primary D−frozen−7pp with paired95% interval[-15.7,+1.3], positive target NOT met. No arm beats frozen on average; do not promote a favorable seed. Read RSS_RESULTS_SUMMARY.md/RSS_STUDY_STATUS.md and completed receipts. No ML remains queued; never relaunch completed fits/rollouts. Manuscript updated from verified confirmation, author review/submission remains. Earlier ACTIVE/pending-review notes are historical. Preserve$40 extension reserve; no RLM changes.

- RSS evaluation recovery ACTIVE (October24 user “do it”): all eight seed7 fits finished10 full passes/3580 updates and must be reused. Original first frozen development attempt stopped before any action on OSMesa-vs-EGL pixel mismatch; no policy scores existed. Both renderer diagnostics are complete/stopped. All80 original physical inputs are unchanged; auxiliary native-EGL RGB hashes passed exact second-runtime checks for all80 and are locked before any policy inference. New controller app ap-mACz8rUPjJfPHr4XIRcC41 / call fc-01M5QKV8X0ESQ85JENWF3G41A0, receipt call_study_recovery_v1.json. It hashes/reuses all eight fits/24 endpoints, preserves only the invocation-only failed slot, then runs original development/confirmation sequence. Never reset old claims, duplicate completed fits or retry scored/ambiguous partial cases. Do not edit controller-pinned code while active. Read RSS_EVALUATION_RECOVERY_RUN.md / RSS_STUDY_STATUS.md. Local no-ML completion reader runs finish_rss_study.py --wait --commit --recovery (artifacts/rss_progress/study_recovery_reader_started.json). Original failed receipts remain; no old TEST or RLM changes. $300 study ceiling and $40 extension reserve remain protected.

- RSS SOURCE COMPLETE: recovered only26 cases; original214 preserved,107 reference checks/1521 immutable-file checks passed. Full240 cases,224 paired interventions,131 common successes across93 TRAIN starts,190 progress vs131 reset completions. Independent448-trace/113122-flag/1344-RGB audit passed. User40-pair review is live at4193 and REQUIRED before policy fitting. Old failed fresh-v1 setup had zero policy calls/updates; canonical fresh-v2 and first GPU parity/profile repair is prepared. Core training/eval pipeline is implemented but not executed. Read latest RSS_STUDY_STATUS.md/call receipts; earlier STOP/ACTIVE source notes are historical.

- Latest user “let's do all4” authorizes completing the four-stage RSS plan. Recovery v1 implements command-aware reference extraction, parity on all107 completed references, immutable214-case/artifact preservation and ONLY26 remaining cases, then independent audit/review. Read RSS_RECOVERY_RUN.md and latest call receipts/status. Human40-pair review still gates policy fitting; no labels may be invented. Full training/evaluation/paper implementation may proceed while awaiting user labels. Budget$300 total with$40 extension reserve. Earlier STOP/ACTIVE notes are historical.

- RSS source study STOPPED after214/240 planned cases on demo_8 reference extraction IndexError (empty closing-command prefix before first native sustained grasp). Partial200 pairs/117 matched successes across85 TRAIN starts preserved; independent preparation/review did not execute, no new policy fits/TEST. Exact four apps STOPPED, zero own containers; read RSS_STUDY_STATUS.md/completion_audit.json/source_shutdown.json. Old ACTIVE notes below are superseded. Do not resubmit original214 cases or entirecollection; remaining26 require a documented versioned recovery. Full RSS plan is not fully implemented.

- RSS progress study rss-progress-20261024-v1: G0 passed and paired-controller qualification16/16 both arms; progress retained16 grasps, reset discarded16. Paired TRAIN collection240 planned cases is ACTIVE: app ap-XxQigYESnvtOseU6mZzqlq / call fc-01M5NPBKRR901A1EXC70JC1D79, source commit f1de0b15ef96fdf50f93bbc211cb15f5b6760f8b. Do not resubmit or modify collection/controller sources during this call. CPU audit and blinded human review follow; no policy fitting before those gates. Read RSS_STUDY_STATUS.md and call receipts.

- User authorized the RSS progress-preservation plan on2026-10-24, with a $300 ceiling for the ENTIRE study and willingness to review40 blinded clip pairs. Read RSS_STUDY_RUN.md/RSS_STUDY_STATUS.md. First milestone is bounded TRAIN-only diagnostics; gate failures stop collection, no old scored reruns, no automatic TEST or paper upload. Original four-arm semantic study is deferred. Preserve $40 extension reserve; RLM resources untouched.

- Square correction study `square-corrections-20261023-v1` is COMPLETE. Read SQUARE_CORRECTIONS_REPORT.md and status. Both20-pass fits and240 validation recordings/60 reused frozen references verified; exact apps stopped, browser4192 and persistent archive/readback retained. Never duplicate completed fits/scored cases. One fitting seed, repeated VAL, no automatic promotion/TEST/RLM changes. Earlier ACTIVE notes below are superseded.

- ACTIVE Square corrections `square-corrections-20261023-v1`: user's “do all4” covers SQUARE_CORRECTIONS_RUN.md. Qualified v5 controller passed14/16 clean,13/16 disturbed,12 physically valid matched pairs; all32 source attempts retained. Current durable Modal queue is app `ap-bvZu2fvwl6P3ry2BJLZhFl` / controller `fc-01M5MP4R97W1BJ519Q0DWG6TNP` / `pipeline-v5`; both20-pass fits are COMPLETE (7,160 updates each; shared initial state and anchor order). Corrective source passed independent checks:15 trajectories/11 TRAIN starts/1,343 overlapping windows, each85–86 presentations; all ordinary starts20 presentations. The fixed240-rollout validation campaign is running. It queues96 fixed attempts, independent curation/native parity, two matched20-pass copies of ordinary Square pass120,240 fixed validation rollouts and cloud visual report/archive readback. Never duplicate stages. Original pass120 file SHA is9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae; initial copied pass60 hash caused a preserved pre-inference gate failure with zero policy actions/updates. All five failed-stage files were archived/read back before clearing the empty slot. Qualified controller algorithm is unchanged by the pin correction. Read SQUARE_CORRECTIONS_STATUS.md and current receipt/heartbeat owner; old controller summaries are historical. Source-quality gates stop dependent fitting. Nine local tests/native CPU window checks passed; actual data/GPU parity remain queued. Final browser4192/readback/exact-app shutdown/Git publication uses finish_square_corrections.py; a local waiter is never proof of cloud completion. No TEST/final-four-arm/RLM changes.

- Saved Square failure audit `square-failure-audit-20261023-v1` is COMPLETE:600 validation trajectories,145,955 reproduced native success flags,57 restored RGB checks. Original-policy12 failures:6 no sustained grasp/raise,3 contact without lift,3 raised/near-peg but too high; classification stable at2/4/6cm. Read `SQUARE_FAILURE_REPORT.md` and status; all12 assistant sampled-frame reviews, paired-source viewer4191, archive/readback and exact CPU-app shutdown retained. This is descriptive diagnosis, not causal attribution or human training gold. No new policy rollout, inference, fit, TEST inspection or correction collection. Do not train on validation traces or relaunch completed work; TRAIN-only reliable corrections remain a future gated proposal. RLM resources untouched.

- COMPLETED: `square-score-20261023-v1` all480 declared new validation rollouts plus120 reused references; `teacher-image-smoke-20261023-v1` all96-image frozen technical/cache smoke. Read `SQUARE_SCORE_REPORT.md` and `TEACHER_FEASIBILITY_REPORT.md`. All seven exact score/teacher apps stopped, zero own containers; browser QA and artifact readback complete. Cloud report folder failure preserved and repaired with CPU-only saved-result readback; no ML stage retried. No calls remain queued. Never relaunch completed stages. Original core semantic-quality/human-gold/C-D/final12-fit gates remain pending; no TEST rerun or RLM changes. Historical ACTIVE notes below are superseded.

- ACTIVE cloud recovery: app `ap-2TIg7cowcnJrzcvpQXJOFx`, controller `fc-01M5KXFJY4SQEK4WKS625B2E31`, run `score-teacher-cloud-20261023-v1`.300 saved scoring episodes retained; only six fixed batches/180 episodes remain. First new batch has real episode receipts and54 protected-source checks pass. Teacher endpoint `lewam-semantic-teacher-feasibility/smoke` is deployed in exact app `ap-1fY7SqsgW82hWEpbCfNEWD`, idle minimum0, for one original GPU smoke only after scoring. No local process required. Poll durable cloud heartbeat/summary and child results; never duplicate calls. CPU numeric/video/report/archive verification is queued on Modal; browser QA/final Git publication and stopping exactly these two new apps require workspace readback. All former local PIDs/automation states below are obsolete. Source receipts are in `evidence/modal/score-teacher-cloud-20261023-v1/`; read `CLOUD_CONTINUATION.md`.

- Workspace restart killed the prior local supervisors after300/480 Square episodes. They are dead; their guarded-edit rule no longer blocks this repair. Read `CLOUD_CONTINUATION.md`: cloud-only controller retains300 episodes, runs ONLY six remaining fixed cases, then one isolated teacher image smoke and CPU report/archive verification. Durable Modal Dict records claims/call IDs and reattaches after CPU preemption; never resubmit ambiguous or failed scored calls. Original source/protocol/checkpoints stay fixed. No local process is required for ML completion. Browser QA/final Git publication and exact app shutdown receipts require workspace readback; do not claim them done from stale local automation files. RLM resources remain untouched.

- Current continuation handoff: Square score app `ap-RKY4B1GD8ILtgAE2IhK9zV` / local supervisor PID25733 retains audit+first completed scored batch after preserved Modal preemption and queues ONLY the15 unexecuted declared cases. Teacher app `ap-WOPHwSkqHAec6wJJwqtHON` / local supervisor PID27567 retains passed CPU preparation, cancelled the old waiting controller and waits locally for score completion before ONE1200s GPU image smoke. Initial pre-GPU local RPC stall was preserved/repaired; no ML stage retried. Both scopes retain original source/contract/checkpoints and no further TEST access (Tool Hang Q remains sealed). `finish_square_score.py` and `finish_teacher_feasibility.py` are no-ML workers; external automation_started/status receipts hold PIDs. Teacher publication waits for Square completion commit; do not edit guarded sources/HEAD while workers are active. Read current status docs; historical ACTIVE notes below are superseded. RLM resources remain separate.

- Checkpoint-feedback validation `square-score-20261023-v1` is ACTIVE in app `ap-dc0zrzN8a2iUQYkWmxWzLj`; six-checkpoint/native-loss and execution-buffer parity gate passed, first scored batch completed30 episodes. Do not duplicate single-use stages. `scripts/rich/finish_square_score.py` is the bounded no-ML completion worker (external `artifacts/square_score/automation_status.json`/started receipt); it reports/verifies/archives/stops exact app/commits/pushes and stops on concurrent guarded changes. Teacher feasibility uses a separate image/app with CPU preparation only until this scoring controller succeeds; at most one1200s teacher GPU smoke, no C/D fit/full cache/TEST. `finish_teacher_feasibility.py` waits for scoring publication before its own commit. Read both fixed run contracts. RLM resources remain untouched.

- The user’s2026-10-23 “start doing it” authorizes the next score/implementation milestones. `SQUARE_SCORE_RUN.md` / `square-score-20261023-v1` fixes16 validation-only calls/480 new rollouts: pass60/90 execute5 and pass120 execute2/1 for both original Square arms/two noise seeds, against reused pass120 execute5 references. No new fit, TEST access, scored retry or automatic promotion. Require six-checkpoint/native-loss and policy-buffer parity audit, bound<$28 requested-function proxy, hashes, visual reports, archival/readback, exact new-app shutdown, commit/push. Semantic-teacher feasibility is a separate isolated gated milestone, serialized after this GPU controller; human-gold review and expert-correction quality gates still apply. Final12-fit study is not launched by this first continuation; RLM resources remain separate.

- Early-endpoint trial `square-early-stop-20261023-v1`: complete_validation_only. Read `SQUARE_EARLY_REPORT.md` and status. No more ML calls queued; never duplicate completed or scored stages. Original pass120 study is unchanged; no new fit, additional seeds, TEST rerun or RLM changes.

- Square early-endpoint validation is ACTIVE in detached app `ap-mjTNgQ6BPkdji6eqMwLvrv`. Both pass30 models reproduced all original native validation losses; the first scored validation call has actual episode receipts. The fixed controller queues only120 new validation rollouts, no fits or TEST rerun. `scripts/rich/finish_square_early.py` is the no-ML completion worker; inspect external `artifacts/square_early/automation_status.json` / `automation_started.json`. It verifies/reports/browser-checks/archives/readbacks, stops exact new app and commits/pushes; stops on errors or concurrent guarded edits. Read `SQUARE_EARLY_STATUS.md`; do not duplicate stages or alter completed original study/RLM resources.

- The user’s 2026-10-23 “can we try to not overfit” authorizes `SQUARE_EARLY_RUN.md` / `square-early-stop-20261023-v1`: audit and reuse BOTH original pass30 models, then120 new validation-only native rollouts at the same30 starts/two noise seeds, against reused original pass120 validation references. No new fit/seed, scored retry, pass120 rerun or further Square/Tool Hang TEST access. Fixed pass30 choice precedes rollout outcomes. Source/native-loss reproduction gate, bound<$8 requested-function proxy, exact new-app shutdown/readback, visual report and commit/push required. Original completed study remains unchanged. Read `SQUARE_EARLY_STATUS.md`; never duplicate a single-use stage. RLM resources remain separate.

- Square study `square-from-scratch-20261022-v1`: complete_first_training_pair. Read `experiments/rich_supervision/SQUARE_REPORT.md` and status before any continuation. No additional ML calls are queued; never duplicate completed fits or scored rollouts. Exact Square-only shutdown/readback receipts and all failed preparation gates are preserved. Extra training seeds, joint multitask, Tool Hang TEST and RLM changes are not launched.

- Square first pair is ACTIVE in detached app `ap-vxwTZoD190IbwllQdVeFZV`: native-policy smoke32steps passed; vanilla completed pass1 on all17,180 TRAIN starts and began pass2 from the verified fresh-seed42 state. Fixed controller runs both120-pass arms, independent checks and320 fixed native rollouts. Read `SQUARE_STATUS.md`; do not duplicate stages. `scripts/rich/finish_square.py` is the no-ML completion worker; external `artifacts/square/automation_status.json` / `automation_started.json` record state/PID. It verifies/reports/archives/readbacks, stops exact Square apps and commits/pushes; stops on errors or concurrent guarded edits. Extra training seeds, joint multitask, existing Tool Hang TEST and RLM changes remain unlaunched.

- The user's 2026-10-22 “ok do that” authorizes `SQUARE_RUN.md` / `square-from-scratch-20261022-v1`: verified Square proficient-human data, whole-episode120/30/50 split, one matched fresh-seed42 vanilla versus relative-location pair, each120 COMPLETE passes over TRAIN, then fixed-endpoint matched validation and Square-only unseen TEST inference. This is a separate specialist; no Tool Hang restart, pretrained-P initialization, joint multitask or extra training seeds. Source/runtime gates and projected full-run resource proxy<$80 must pass before fitting. Read `SQUARE_STATUS.md`; do not duplicate single-use stages. Preserve every failed gate and original XML/action/controller/source hash. Existing Tool Hang TEST remains sealed. Commit/push milestones; archive/read back and stop only exact Square apps. RLM resources/ledgers remain separate.

- Preservation/expansion study `preserve-expand-20261021-v1`: complete. Read `PRESERVATION_EXPANSION_REPORT.md` and status for all outcomes and any failed source gate. No more ML calls queued; do not rerun completed stages. Every executed fit has10 complete data passes; preserve all training/noise seeds and references. Final native/source viewers4187 and artifact/readback/shutdown receipts retained. No sealed TEST/final four-arm or RLM changes.

- Preservation/expansion study is ACTIVE in detached app `ap-lK58BhJSChzidFZExlGbPP`: audit passed (insertion6/hanging4/assembly-loss1), first weight5 recovery fit has actual pass1 exact coverage and pass2 update receipts;14 remote preflight tests passed. Fixed controller sequences the matched preservation pair,160 new TRAIN source attempts, independent minimum20-distinct-demo gate and both expanded arms at seeds0,1,7. Do not duplicate any stage or rerun completed/scored work. `scripts/rich/finish_preservation.py` is the bounded no-ML-submission completion worker; inspect external `artifacts/preservation/automation_status.json`/`automation_started.json`. It verifies all numeric/video artifacts, reports, archives/readbacks, stops exact study apps and commits/pushes. It stops on unexpected errors or concurrent guarded edits; user pause/stop supersedes it. Read `PRESERVATION_EXPANSION_STATUS.md`.

- The user's new “ok let's do all” authorizes `PRESERVATION_EXPANSION_RUN.md` / run `preserve-expand-20261021-v1`: offline audit of19 changed cases; old-data anchor-weight5 matched pair (seed7,10 complete passes);160 fixed attempts across40 NEW eligible TRAIN demos, minimum20 distinct verified recovery-source demos including the original seven traces; then expanded recovery/control versus recovery+location at training seeds0,1,7 with10 complete passes each and matched two-seed native inference. Eight fixed fits/480 new rollouts maximum; all prior references labelled reused. Source/data/numeric gates stop dependent work, no scored retries or source replacements. Bounded requested-function proxy<$40 (not invoice); no sealed TEST/final four-arm study or RLM resources. Commit/push milestones and provide verified visual reports. Earlier pilots stay complete.

- The recovery/location full-pass pilot `recovery-location-fullpass-20261021-v2` is COMPLETE. Scores/limits are in `RECOVERY_LOCATION_REPORT.md` and status; no more ML work is queued. Both arms saw every58,623 eligible action-start row ten times (9,160 updates each). Preserve all outcomes and original P overlap; do not rerun completed stages or promote a favorable seed. Full data/checkpoints/traces stay outside Git on dedicated LeWAM Volume.

- Recovery/location full-pass v2 is ACTIVE under detached app `ap-TTcmyxXiwBOAoZht7Pls74`; preparation passed (exact128-image native/cache outputs+gradients,21 pixel-exact recovery frames,9 canonical tests) and recovery control has actual update receipts. V1 stopped before fitting on a batch4-versus128 numerical parity check; preserve its failure/cache/source. Do not duplicate any fit. `scripts/rich/finish_recovery_location.py` is the bounded no-ML-submission completion worker: inspect external `artifacts/recovery_location/automation_status.json`/`automation_started.json`. It verifies/reports/archives/stops only this app and commits/pushes; stops on errors or concurrent guarded edits. User stop requests supersede background work. Read `RECOVERY_LOCATION_STATUS.md` and contract; every eligible action row must receive10 complete passes per arm.

- The user's new “let's do it” and “train long enough and see enough data more than once” authorize `RECOVERY_LOCATION_RUN.md`: recovery-only versus recovery+relative-location supervision, ten COMPLETE passes of every eligible ordinary/recovery action-start row (58,623 rows, 9,160 updates per arm), matched trainable visual tail/action decoder and original P normalization. New run `recovery-location-fullpass-20261021-v2`; old pilots remain complete. Require exact per-row coverage, capped nonzero location gradients, native/cache equivalence, fixed pass10 endpoints and matched validation/inference. No test labels, scored retries or final four-arm study. Commit/push before bounded Modal launch, keep RLM separate, preserve hashes and visual evidence.

- The matched self-recovery pilot is COMPLETE: frozen: 21/30 and 23/30; ordinary: 25/30 and 16/30; recovery: 20/30 and 23/30. Both P copies received1,280 equal updates; seven verified TRAIN recovery traces across five demos,1,894 actions. All180 scored recordings and32 source attempts retained, eight canonical fit tests and independent CPU weights/data checks passed. Keep frozen P pending independent replicas; no automatic checkpoint promotion. Read `SELF_RECOVERY_FIT_REPORT.md` and `SELF_RECOVERY_STATUS.md`. No more ML calls queued; do not relaunch completed stages or pre-submission failures. Preserve every result, original normalization/pretraining overlap, sealed test and RLM separation.

- Both fixed self-recovery fits and the independent CPU weights/data audit have passed. The six sequential validation jobs are running under detached app `ap-RyJudzXUde9EKXNwJVdbjx`. A local bounded completion worker, `scripts/rich/finish_self_recovery.py`, waits without submitting ML, then synchronizes/validates all180 rollouts, builds the visual report/player, runs browser/readback/shutdown checks and commits/pushes only this milestone's paths. Inspect `/home/hero/lewam_richer/artifacts/self_recovery_fit/automation_status.json` and `automation_started.json` for its state/PID; do not launch duplicate jobs or completion workers. It stops on errors or concurrent repository edits, never force-pushes, and records the final verified GitHub commit in external `completion.json`. User pause/stop requests supersede background work; stop this exact worker and project app if explicitly requested. RLM resources remain separate.

- The new frozen-policy recovery source completed 32 TRAIN attempts and passed independent trace/video/noise/image verification: controls14/16, disturbed7/16, seven qualifying traces across five distinct demos (minimum four), 1,894 post-disturbance actions. This is self-imitation, not an independent expert or policy improvement. The already authorized conditional matched comparison is now concretely locked in `SELF_RECOVERY_FIT.json` / `SELF_RECOVERY_FIT_RUN.md`: ordinary versus48 ordinary+16 recovery per batch, 1,280 equal updates, frozen visual encoder, native non-encoder/action generator adaptable, original P normalization, fixed endpoints, then six30-start controlled validation calls. Preserve initial pre-inference engineering failures, old negative expert study and every outcome. No scored retry, sealed test or final four-arm study.

- The latest 2026-10-21 “ok let's do that” authorizes the new bounded correction-source feasibility in `experiments/rich_supervision/SELF_RECOVERY_RUN.md`: 32 TRAIN-only frozen-policy control/disturbed continuations. This is success-filtered self-imitation, not an independent stronger expert. Keep the minimum four distinct successful matched-control recoveries, all failures, original action normalization and pretraining exposure. Fit only after independent data checks and a committed matched-fitting manifest; no sealed test, scored retries or final four-arm study. The earlier failed scripted-expert pilot remains complete.

- On 2026-10-21 the user paused the recovery pilot, then explicitly said "continue", resuming its existing authorized scope. Read `experiments/rich_supervision/RECOVERY_STATUS.md` for the saved point. Preserve the first offline audit failure; diagnose restoration checks before any dependent recovery collection or fit.

- The recovery pilot has completed diagnosis and bounded expert feasibility and stopped at the failed expert gate. Audit: 60/60 images/outcomes match, with frame insertion 9 / hanging 6 / tool grasp 1 failed recordings. All 64 expert attempts on eight train demonstrations are retained. Initial hand tracker has 2 eligible recoveries; corrected object tracker has 4 disturbed successes but only 1 eligible matched-control recovery; minimum is 4. No threshold relaxation, recovery-data collection, new model fit, learned-policy evaluation or checkpoint promotion. No further ML work is queued; do not relaunch completed checks. Read `experiments/rich_supervision/RECOVERY_STATUS.md` and the visual report. A new verified correction source is needed before fitting; the recovery-learning hypothesis remains untested. Preserve native-cache/release-order repairs and every failed check; no sealed test or RLM changes.

- The user's 2026-10-21 "ok let's do that" authorizes the new bounded recovery-data pilot in `experiments/rich_supervision/RECOVERY_RUN.md`: diagnose existing controlled failures, verify actual successful training-only recovery actions, then a gated equal-update ordinary-versus-recovery comparison. Do not train on validation/test corrections or unverified expert actions. Keep the completed coverage study unchanged; preserve every expert control and failed attempt. An invalid expert gate stops dependent fitting and must be reported honestly. No sealed test or final four-arm study.

- Commit completed changes and push them to the project's GitHub remote at each completed milestone. Verify the push succeeded and include the commit or repository link in the handoff. Do not force-push or rewrite shared history without explicit authorization.
- Prefer visual reports: use useful charts, diagrams, tables, or representative results alongside concise explanations. Label measured results, estimates, and pending work clearly.
- Preserve evidence and source/checkpoint hashes. Keep credentials, datasets, checkpoints, virtual environments, and bulky generated artifacts out of Git; record their persistent storage locations.
- The existing Modal account is authorized for this project's benchmark/simulator setup and bounded engineering runs. Keep RLM project jobs, files, volumes, and budget ledgers separate.

- On 2026-10-19 the user authorized launching the full P seed-42 baseline and going idle after startup verification. This includes the planned initial 50-episode evaluation; it does not authorize launching the four-arm study.

- Later on 2026-10-19 the user said “ok do it all” for the proposed next steps:
  remaining P evaluations at seeds 0 and 1 for both checkpoints, a frozen Q
  held-out pipeline, and the first matched seed-7 supervised pilot. This covers
  bounded A/B-oracle engineering/pilot runs; it does not launch the final four-arm study.

- The user's later “ok let's do that” authorizes fine-tuning two copies of the
  completed P checkpoint: ordinary continued training versus B-oracle supervision.
  The first bounded run is frozen in `experiments/rich_supervision/FINE_TUNING_RUN.md`.
  Preserve pretrained action units; disclose that the source saw the evaluation pool.

- On 2026-10-20 the user authorized the focused grounding-learning checks and separate-head-rate diagnostic in `experiments/rich_supervision/GROUNDING_DIAGNOSTIC_RUN.md`. These completed with no new simulator rollout or full study. Preserve both the weak original-rate and stronger separate-rate box results, the increased auxiliary-gradient measurements, and the distinction from task success.

- The subsequent “let's do it” authorizes `experiments/rich_supervision/STAGED_FINE_TUNING_RUN.md`: one bounded frozen/ordinary/staged warm-head comparison, matched dense labels, ongoing gradient caps, and sixty native rollouts on twenty shared validation starts. This is separate from the final four-arm study; retain all outcomes and familiar-data limitations.

- The staged warm-head comparison completed: frozen 13/20, ordinary 11/20, staged 12/20; no task gain over frozen. All sixty rollouts and hashes are retained. The identical frozen checkpoint previously scored 16/20 on the same nominal setup; investigate evaluation repeatability before larger training. This bounded run is finished and its app stopped; do not relaunch it as pending work. See `experiments/rich_supervision/STAGED_FINE_TUNING_REPORT.md`.

- The user's “resume now” authorizes the bounded evaluation-repeatability diagnostic in `experiments/rich_supervision/REPLAY_DIAGNOSTIC_RUN.md`: six 32-action prefix checks, no training or full success-rate rerun. Preserve historical scores and distinguish instrumented/seeded diagnostics from the original evaluator.

- Replay-prefix diagnostic completed: V1 retained a pre-action constructor error; V2 repaired base-constructor seed injection and executed only four unfinished prefixes, reusing two V1 native prefixes. All six 32-action traces on twenty familiar starts were identical; the historical 16/20 vs 13/20 cause remains unresolved. Apps ended; no new task-success result or training. See `REPLAY_DIAGNOSTIC_REPORT.md` in the experiment folder. Full-trajectory tracing is pending, not part of the completed prefix job.

- The user's following “ok” authorizes `experiments/rich_supervision/FULL_REPLAY_RUN.md`: two sequential single-use full-trajectory frozen-policy trace calls, on the existing twenty familiar starts. Preserve both new diagnostic outcome vectors and all historical scores. No training, sealed-test evaluation or four-arm study.

- Full replay diagnostic completed: two unchanged-policy runs on distinct physical GPUs both 16/20, 1,080 global steps, exact numeric/replan trace equality; all forty videos reproduce the earlier 16/20 recordings byte for byte. Historical 13/20 remains unresolved and retained. No training/test study; the two calls ended. See `experiments/rich_supervision/FULL_REPLAY_REPORT.md`; do not relaunch this completed diagnostic as pending work.

- The following “ok” authorizes `experiments/rich_supervision/MATCHED_EVALUATION_RUN.md`: two new full native evaluations of the completed ordinary/staged final checkpoints against the existing verified frozen reference, plus retrospective task-stage and visual failure analysis. No new training, sealed-test work or four-arm study.

- Matched-evaluation setup audit: original ordinary invocation used 8 Torch inter-op threads versus 4 in frozen/staged. Its valid 11/20 result is retained separately. A documented single ordinary-only control pins 4 before model initialization, with fresh paths and a predeclared primary role regardless of score; it repairs the matched-settings requirement within the existing compute reservation. Preserve interrupted offline-analysis evidence and all historical outcomes; no training or score-based retries.

- Matched evaluation completed: primary frozen 16/20, ordinary thread-4 control 11/20, supervised staged 16/20; staged +3 gained/−3 lost versus frozen, assembly-ever 18/20 versus 16/20. Ordinary thread-8 and thread-4 executed traces exactly match over 1,360 steps. All initial 400 fields match primary candidates to frozen. Historical frozen 13/20 and staged 12/20 remain unexplained. All four milestone apps ended. Preserve all repairs and 60 new rollout outcomes. See `MATCHED_EVALUATION_REPORT.md` in the experiment folder; no further training, supervised replica or final study was launched in this milestone.

- The user's “let's do all 3” authorizes `experiments/rich_supervision/IMPROVEMENT_STUDY_RUN.md`: three fixed weight blends with fresh references, three matched short P-initialized fine-tuning fits separating action anchoring and task-specific labels, and native validation/inference reports. This is a bounded improvement pilot; no sealed-test access or final four-arm study.

- The improvement blend stage completed all 100 native rollouts: fresh frozen 13/20, previous supervised 16/20, blends 25/50/75% = 16/14/15. Preserve all results and the retained 16/20 frozen replay. The next label stage passed 18 tests but stopped before fitting: persistent success had only one training positive. The recorded pre-fit repair in `IMPROVEMENT_STUDY_RUN.md` excludes only that loss in every arm, reuses exact label bytes, and uses bounded CPU-only work before the original three fits. No scored-rollout or fit retry; no sealed-test access.

- The three-improvement pilot is complete: 160 native rollouts on twenty familiar starts, blends 16/14/15, matched recipe 15, action-preserving 15, task-supervised 12. Fresh frozen 13/20 and retained frozen 16/20 remain separate; no robust task gain or checkpoint promotion. Anchoring lowered decoded-action drift 30% without task gain. The pre-fit label-support failure and CPU-only mask repair are preserved; persistence had one training positive and was excluded in every arm, hanging only ten. All three apps stopped. See `experiments/rich_supervision/IMPROVEMENT_STUDY_REPORT.md` and its final verification receipt; do not relaunch this completed pilot. No sealed test or final four-arm study.

- The subsequent “do all 34” is interpreted in context as all three proposed steps and authorizes `experiments/rich_supervision/COVERAGE_DURATION_RUN.md`: complete train/validation label coverage, seeded episode-noise-isolated repeatability checks on all thirty validation starts, and one continuous task-supervised P-initialized fit saved at fixed epochs 5/10/20, evaluated at two declared flow seeds. No sealed test or final four-arm study. Preserve original P action normalization and pretraining overlap.

- Coverage/duration study completed all three authorized steps: the repaired selection retains 280 eligible hanging and 233 persistent-success positives across 118/115 train demonstrations, versus 10/1 previously. The final-five-frame cutoff alone missed 83.9%/97.0%. All five binary losses pass support checks; real-artifact joins and independent per-episode persistence recomputation passed. Test labels remain untouched.

- All 270 declared rollouts completed, including two frozen seed-70007 repeats with exact full numeric/noise/input/video equality on distinct physical GPUs. The changed controlled protocol gives frozen 21/30 and 23/30 at seeds 70007/170007, fixed epoch 5 = 20/30 and 19/30, epoch 10 = 22/30 and 21/30, primary epoch 20 = 15/30 and 23/30. Keep frozen; no consistent gain or checkpoint promotion. Thirty familiar starts are reused at two flow seeds, not sixty independent demos; one fine-tuning seed and one continuous trajectory. Historical native variation remains unresolved and its results stay separate.

- The single fit completed in 773.63 seconds. All 5,120 gradient records, 4,864 active capped updates, frozen decoder/BN state, native reloads, original normalization/config bytes and checkpoint/source hashes were independently verified. All 29 canonical audit/noise/training tests passed without skips; local checks passed 91 with five Torch-module skips. An epoch is a 256-minibatch block, not a full data pass. This constrained recipe does not exhaust full-policy training options.

- The audit app, first repeatability app and durable controller all stopped; query exact recorded IDs because Modal's recent-app listing omits older stopped apps. Preserve the first app-stopped CPU submission error and its bounded continuation; no scored retries or duplicate training. Visual report, all 240 unique inference recordings (local port 4181), desktop/mobile playback checks and final artifact/shutdown receipts are under `experiments/rich_supervision/COVERAGE_DURATION_REPORT.md` and `evidence/modal/coverage-duration-20261020-v1/coverage_duration`. No pending ML calls remain; do not relaunch this completed study. Resource proxy $6.099 is not an invoice. Models, videos, full label caches and per-replan noise streams stay outside Git on the project Volume, with a small tracked SHA/size/location manifest. No sealed test, final four-arm study or RLM-resource changes.
