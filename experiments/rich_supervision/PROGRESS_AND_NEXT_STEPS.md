# Learning plateau, next experiments and original-plan audit

**Historical proposal, superseded for execution by the 2026-10-27
[research closeout](RESEARCH_CLOSEOUT.md).** Later studies and the paid-compute
hold supersede these priorities. Retain this audit as dated evidence; its proposed
experiments are not a current queue or authorization.

**Measured:** both training and validation action losses are nearly flat at the end of the Square120-pass schedule. **Audit:** the original Tool Hang rich-supervision implementation/research plan is not complete. No new ML work was launched for this review.

![Late losses and learning rate](figures/progress_late_losses.png)

| Model | Training loss: pass110 →120 | Validation loss: pass110 →120 |
|---|---:|---:|
| vanilla | 0.344 → 0.341 | 1.026 → 1.032 |
| location | 0.343 → 0.340 | 1.034 → 1.037 |

Training loss decreases only0.83%/0.77%; validation loss increases only0.58%/0.32%. Ten-pass means likewise change little (training about1.2%, validation about1.1–1.3%). The learning rate falls from a peak1e-4 to2.04e-8, approximately4,900 times smaller. The schedule is actively reducing update size; these near-flat curves do not prove the representation or policy has reached its best possible performance. Appending training at the final tiny learning rate is not a meaningful test of a revised training recipe.

Offline validation loss is not a reliable standalone checkpoint selector in this experiment: pass30 had action loss0.753/0.743 versus1.032/1.037 at pass120, yet vanilla completion rose from14/17 to24/24 out30 and location from12/12 to21/23. The earlier offline-overfitting interpretation must not be promoted into a claim that late task performance deteriorated. We only have scored pass30/pass120 endpoints, not a continuous task-success curve.

## Priorities for improving the score — proposed, not launched

1. **Select and compare controllers using actual validation behavior.** Audit and evaluate the already-retained pass60/pass90 snapshots against the existing pass120 references, using the same starts/noise and retaining all outcomes. This tests intermediate policies without another fit. No checkpoint is promised to be better. Predeclare the candidate set, tie rule and comparisons; do not use the already-opened Square TEST for selection.
2. **Try a small inference-only feedback comparison.** Keep weights and action budget fixed; compare the existing five-action execution chunk with a shorter execution chunk. More frequent observations could help approach/grasp errors, but this is an untested hypothesis, not a reported gain. The current rich policy wrapper hardcodes five executed actions, so this needs a separately versioned implementation and protocol. More flow-integration steps are a separate factor, not a simultaneous uncontrolled change.
3. **Improve the action evidence where the policy fails.** Collect additional varied, successful TRAIN demonstrations or verified expert corrections at policy-visited TRAIN states, then use matched update/data controls. Do not feed validation/TEST failures into training and do not call successful self-imitation an independent expert. The previous Tool Hang scripted expert failed its gate; it cannot be assumed to be a ready correction source for Square. The general motivation is policy-induced state distribution shift, as studied by [DAgger](https://proceedings.mlr.press/v15/ross11a.html); that paper does not guarantee our proposed data will improve performance.
4. **Finish the untested semantic branch as a gated research path.** The planned teacher should first pass image inference, crop identity/cache, pose-sensitivity and tiny joint-pilot checks. Only then consider larger C/D fits. The [official EmbeddingGemma2 model card](https://huggingface.co/google/embeddinggemma-2) supports image embeddings; cached configuration availability in this workspace is not a completed implementation. Teacher supervision may help or harm control; the location results make that distinction important.

My first priority is the existing-checkpoint plus bounded feedback check, followed by verified action data if the same failure types remain. Stronger regularization, additional training or more tasks are hypotheses to test with native validation success, not automatic remedies inferred from offline loss alone. If training is extended, freeze a new learning-rate schedule and matched endpoint-selection rule before running it. Independent training seeds are needed before a reproducible improvement claim.

## Original implementation document: incomplete

Audited [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), which is byte-identical to the workspace’s LEWAM_RICH_SUPERVISION_IMPLEMENTATION_PLAN.md. It defines **Tool Hang A/B/C/D**: A=baseline, B=reviewed object grounding, C=frozen semantic-teacher supervision, D=both. Its final study calls for three training seeds per arm (twelve fits), held-out test rollouts and common-space probes. Square is a separate later branch; it is not a substitute for that design.

| Plan component | Current status | Boundary / missing work |
|---|---|---|
| Pinned simulator/data/source infrastructure | Completed | Project-specific Modal runtime, immutable inputs and native-source checks. |
| Original P baseline and author-checkpoint reference | Completed | Three evaluation seeds are not three independent P training runs. |
| Q grouped split, train-only stats, crop bank and allowlists | Implemented and validated | Core human-gold quality gate is separate. |
| Grounding/oracle heads, masks, matched RNG and pilot checks | Implemented for pilots | B-oracle is not the human-reviewed B arm; no blanket claim that every final-study acceptance test is closed. |
| Human-reviewed Tool Hang labels and gold quality gate | Pending | Simulator targets and old Physical AI review receipts do not constitute new Tool Hang human gold. |
| EmbeddingGemma image teacher, exact-crop cache and C/D pilots | Not implemented / not run | A cached revision/config was inventoried; complete weights, image inference, cache validation and distillation were not demonstrated. |
| Final A/B/C/D × three training seeds | Not run | No completed twelve-fit core study. P-initialized recovery replicas and the two Square specialists are different experiments. |
| Matched final-latent / future-state physical probes | Partial diagnostics; core suite pending | Current-image geometry/box readouts exist; matched future-latent5/10/20-action physical probes with persistence/readout floors are unfinished. |
| Per-study evidence, visual reports, archives and shutdown | Completed for executed milestones | Per-study reports do not substitute for the unexecuted full-study FINAL_REPORT.md. |
| Recovery/preservation and separate Square extensions | Completed bounded studies | Useful extra research; it does not close the original teacher or four-arm milestones. |

The cached teacher receipt explicitly limits itself to configuration/revision availability: weights integrity, dependency compatibility and image inference were not checked. References to a frozen LeWAM “teacher” in preservation losses are not the planned EmbeddingGemma semantic teacher. Some recovery experiments used three training seeds, but those are not the twelve required matched core fits. Likewise, current-image geometry-head errors and the dense frozen box diagnostic do not complete the common future-state probe suite.

The original plan’s default best-validation-action checkpoint rule (§9) now needs an explicitly recorded revision before any future final-study lock. The new early-checkpoint evidence shows that this proxy can select a substantially worse controller. Original locks, outcomes and checkpoint identities remain unchanged. Core human-gold review, semantic C/D implementation, final controlled runs and the complete cross-arm physical/probe report remain open; no overall completion percentage is assigned.

The original Tool Hang Q TEST remains sealed; Square’s original final TEST outcomes have already been viewed and cannot serve as a fresh checkpoint-selection set. A genuinely independent final confirmation requires a separately frozen evaluation strategy. No additional task, seed, fit, teacher extraction, scored rollout or paid run was launched by this audit.

[Curve evidence and component audit](evidence/progress-20261023/audit.json) · [Square early-stop evidence](SQUARE_EARLY_REPORT.md) · [Square full result](SQUARE_REPORT.md) · [Tool Hang preservation study](PRESERVATION_EXPANSION_REPORT.md).
