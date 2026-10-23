# Candidate contribution and directly relevant prior work

Reviewed2026-10-24 local. This is a bounded primary-source assessment, not proof
that no related work exists. An improvement score alone would not establish novelty.

| Primary source | Established contribution | Consequence for our study |
|---|---|---|
| [Ross, Gordon, Bagnell2011: DAgger](https://proceedings.mlr.press/v15/ross11a.html) | Dataset aggregation addresses observations affected by learner actions. | Policy-visited correction collection is prior art; our finite, success-filtered paired study does not inherit the theorem automatically. |
| [Kelly et al.2019: HG-DAgger](https://arxiv.org/abs/1810.02890) | Expert takeovers and risk-aware interactive learning address human supervision issues. | Intervening at failures and examining correction quality are established. Simulator controllers are not human experts. |
| [Mandlekar et al.2020: Human-in-the-Loop Imitation Learning using Remote Teleoperation](https://arxiv.org/abs/2012.06733) | Intervention-based training targets manipulation bottlenecks. | Include intervention-weighting comparison; distinguish a flow-loss adaptation from an exact published-policy reproduction. |
| [Liu et al.2023: Sirius](https://ut-austin-rpl.github.io/sirius/) | Trust-based sample reweighting and memory management for learning during deployment. | Correction weighting and selective data reuse are not new claims. Our main variable is paired correction content at the same state. |
| [Li and Hoiem: Learning without Forgetting](https://arxiv.org/abs/1606.09282) | Output preservation during adaptation retains previous capabilities. | Distillation is a control/treatment factor, not our invention; their setting differs from our same-task, old-data-available continuation. |
| [Fu et al.2026: LeWAM](https://le-wam.github.io/) | Joint latent world/action learning; direct-control and planning modes are distinct. | Native direct policy does not plan through future states; preserve routing. Do not compare our Square score with Tool Hang paper numbers. |

## Narrow claim worth testing

From identical policy-visited states, compare successful corrections that restart
the manipulation against corrections that preserve existing progress. Match the
ordinary replay/update budget and independently vary frozen-policy preservation.
Separate source completion, correction content, and learned-policy performance.
Human blinded clip review corroborates automated progress labels without being
called independent multi-rater gold. Successful-pair filtering limits the estimand;
all attempts and controller success rates must also be reported.

Current evidence:15 past traces from11TRAIN starts, four already grasping at takeover;
native completion of a corrective trace does not establish good teaching content.
This motivates a hypothesis, not proof that restarting explains degradation.
Old Tool Hang preservation studies already lacked consistent improvement, so
stronger preservation alone is not a new or guaranteed solution.

## Submission risk

A single task and a single original pretrained checkpoint limit generality. A
careful interaction/measurement result may be a focused scientific contribution;
a minor heuristic with uncertain scores may not meet RSS novelty requirements.
Do not promise a second task, independent pretraining, or real hardware under
the fixed budget. Reassess after diagnostics and source qualification. Keep null
results and submit only claims supported by locked experiments.
